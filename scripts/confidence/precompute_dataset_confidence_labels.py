"""Precompute confidence supervision labels for ConfidenceNet.

Outputs (per frame t):
- labels/{prefix}_c_depth_XXXXXX.npy      : calibrated depth accuracy target c*_depth
- labels/{prefix}_c_covis_XXXXXX.npy      : covisibility target c*_covis (from geometry masks)
- labels/{prefix}_e_u_XXXXXX.npy          : reprojection error proxy E_u
- meta/{prefix}_sigma_rho.npy             : scalar σ_ρ used (same for all frames; saved once)
- meta/{prefix}_u_scale.npy               : percentile scale for E_u normalization (saved once)

Assumptions:
- DepthPro depth maps were precomputed as {prefix}_depth_XXXXXX.npy.
- GT depth available per frame.
- Intrinsics fx, fy, cx, cy and baseline B are known.
- Covisibility masks stored as {prefix}_m_covis_prev_XXXXXX.npy.
"""

import argparse
from pathlib import Path
from typing import List, Optional

import numpy as np
from PIL import Image
from scipy import ndimage as ndi


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Precompute confidence supervision labels.")
    p.add_argument("--rgb-dir", type=Path, required=True, help="Directory with RGB frames (png/jpg).")
    p.add_argument("--depth-pro-dir", type=Path, required=True, help="Directory containing DepthPro npy files.")
    p.add_argument("--gt-depth-dir", type=Path, required=True, help="Directory with GT depth files.")
    p.add_argument("--mgt-dir", type=Path, help="Directory with m_gt masks (optional; otherwise computed from GT).")
    p.add_argument("--mcovis-dir", type=Path, required=True, help="Directory with covisibility masks.")
    p.add_argument("--vis-dir", type=Path, help="Optional directory with visibility discontinuity masks.")
    p.add_argument("--out-dir", type=Path, required=True, help="Root directory to write labels/ and meta/.")
    p.add_argument("--prefix", default="mono", help="Filename prefix used in saved files.")

    intr = p.add_mutually_exclusive_group(required=True)
    intr.add_argument("--intrinsics-npy", type=Path, help="NPY/NPZ with 3x3 K.")
    intr.add_argument("--fx", type=float, help="fx pixel focal length (requires fy/cx/cy).")
    p.add_argument("--fy", type=float, help="fy pixel focal length.")
    p.add_argument("--cx", type=float, help="Principal point cx.")
    p.add_argument("--cy", type=float, help="Principal point cy.")

    p.add_argument("--baseline", type=float, required=True, help="Baseline B in meters.")
    p.add_argument("--delta-u-tol", type=float, default=1.5, help="Pixel reprojection tolerance δu_tol.")
    p.add_argument(
        "--lowres-factor",
        type=float,
        default=1.0,
        help="Downsample factor for runtime gating; δu_tol is scaled by 1/lowres-factor.",
    )
    p.add_argument(
        "--strictness-scale",
        type=float,
        default=1.0,
        help="Scales delta-u-tol and covis-band-px for ablations (e.g., 0.75 stricter, 1.25 looser).",
    )
    p.add_argument("--eps", type=float, default=1e-8, help="Epsilon to avoid divide by zero.")
    p.add_argument(
        "--covis-band-px",
        type=float,
        default=-1.0,
        help="Boundary band width (pixels) for soft covis labels; <0 uses 2*lowres-factor, 0 disables.",
    )
    p.add_argument(
        "--covis-smooth-eps",
        type=float,
        default=0.02,
        help="Label smoothing epsilon used when covis band is disabled.",
    )
    p.add_argument(
        "--covis-depth-edge-quantile",
        type=float,
        default=0.9,
        help="Quantile for inverse-depth edge threshold in covis boundary (0 disables).",
    )
    p.add_argument(
        "--u-scale-percentile",
        type=float,
        default=95.0,
        help="Percentile for u_scale (e.g., 95).",
    )
    p.add_argument(
        "--u-scale-max-samples",
        type=int,
        default=2_000_000,
        help="Max E_u samples for u_scale estimation; <=0 uses all values.",
    )
    p.add_argument("--u-scale", type=float, help="Optional fixed u_scale value (skips percentile estimation).")
    p.add_argument("--seed", type=int, default=0, help="Random seed for u_scale sampling.")
    return p.parse_args()


# -------- I/O helpers --------


def list_rgb(rgb_dir: Path) -> List[Path]:
    exts = {".png", ".jpg", ".jpeg"}
    files = sorted([p for p in rgb_dir.iterdir() if p.suffix.lower() in exts])
    if not files:
        raise ValueError(f"No RGB frames found in {rgb_dir}")
    return files


def load_depth(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        return np.load(path).astype(np.float32)
    if path.suffix.lower() == ".npz":
        with np.load(path) as data:
            return data[list(data.files)[0]].astype(np.float32)
    # png depth
    img = Image.open(path)
    return np.array(img, dtype=np.float32)


def load_mask(path: Path) -> Optional[np.ndarray]:
    if not path.exists():
        return None
    arr = np.load(path)
    return arr.astype(np.uint8)


def load_intrinsics(args: argparse.Namespace) -> np.ndarray:
    if args.intrinsics_npy:
        K = np.load(args.intrinsics_npy)
        if K.shape == (3, 3):
            return K.astype(np.float32)
        if K.ndim == 3 and K.shape[0] == 1:
            return K[0].astype(np.float32)
        raise ValueError(f"Unexpected K shape {K.shape}")
    req = [args.fx, args.fy, args.cx, args.cy]
    if any(v is None for v in req):
        raise ValueError("fx/fy/cx/cy must all be provided when not using --intrinsics-npy.")
    return np.array([[args.fx, 0, args.cx], [0, args.fy, args.cy], [0, 0, 1]], dtype=np.float32)


# -------- Label computation --------


def _depth_edge_mask(
    depth: np.ndarray,
    m_gt: np.ndarray,
    quantile: float,
    eps: float,
) -> np.ndarray:
    if quantile <= 0.0:
        return np.zeros_like(depth, dtype=bool)
    valid = (m_gt > 0.5) & np.isfinite(depth) & (depth > 0)
    if not np.any(valid):
        return np.zeros_like(depth, dtype=bool)
    rho = np.zeros_like(depth, dtype=np.float32)
    rho[valid] = 1.0 / (depth[valid] + eps)
    dx = np.zeros_like(rho, dtype=np.float32)
    dy = np.zeros_like(rho, dtype=np.float32)
    dx[:, 1:] = np.abs(rho[:, 1:] - rho[:, :-1])
    dy[1:, :] = np.abs(rho[1:, :] - rho[:-1, :])
    grad = np.sqrt(dx * dx + dy * dy)
    vals = grad[valid]
    if vals.size == 0:
        return np.zeros_like(depth, dtype=bool)
    thresh = float(np.quantile(vals, np.clip(quantile, 0.0, 1.0)))
    if not np.isfinite(thresh) or thresh <= 0.0:
        return np.zeros_like(depth, dtype=bool)
    return grad >= thresh


def soften_covis(
    mask: np.ndarray,
    band_px: float,
    smooth_eps: float,
    depth: Optional[np.ndarray],
    m_gt: np.ndarray,
    depth_edge_quantile: float,
    eps: float,
    vis_discontinuity: Optional[np.ndarray],
) -> np.ndarray:
    mask_bool = mask > 0.5
    if band_px > 0 and (mask_bool.all() or (~mask_bool).all()):
        return mask.astype(np.float32)
    if band_px > 0:
        boundary = mask_bool ^ ndi.binary_erosion(mask_bool)
        if vis_discontinuity is not None:
            boundary |= vis_discontinuity > 0.5
        if depth is not None and depth_edge_quantile > 0:
            boundary |= _depth_edge_mask(depth, m_gt, depth_edge_quantile, eps)
        if not np.any(boundary):
            return mask.astype(np.float32)
        dist = ndi.distance_transform_edt(~boundary)
        signed = dist * (mask_bool.astype(np.float32) * 2.0 - 1.0)
        scaled = np.clip(signed / float(band_px), -1.0, 1.0)
        soft = 0.5 + 0.5 * scaled
        return soft.astype(np.float32)
    if smooth_eps > 0:
        mask = mask.astype(np.float32)
        return mask * (1.0 - 2.0 * smooth_eps) + smooth_eps
    return mask.astype(np.float32)


def main() -> None:
    args = parse_args()

    rgb_paths = list_rgb(args.rgb_dir)
    n = len(rgb_paths)
    K = load_intrinsics(args)
    fx = float(K[0, 0])
    fy = float(K[1, 1])
    B = float(args.baseline)
    eps = args.eps

    lowres_factor = max(args.lowres_factor, eps)
    strictness_scale = max(args.strictness_scale, eps)
    delta_u_tol = (args.delta_u_tol / lowres_factor) * strictness_scale
    sigma_rho = delta_u_tol / (fx * B + eps)
    if args.covis_band_px < 0:
        covis_band_px = max(1.0, 2.0 * lowres_factor)
    else:
        covis_band_px = args.covis_band_px
    if covis_band_px > 0:
        covis_band_px *= strictness_scale

    labels_dir = args.out_dir / "labels"
    meta_dir = args.out_dir / "meta"
    labels_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    np.save(meta_dir / f"{args.prefix}_sigma_rho.npy", np.array([sigma_rho], dtype=np.float32))

    vis_dir = args.vis_dir
    if vis_dir is None:
        candidate = args.mcovis_dir.parent / "vis"
        if candidate.exists():
            vis_dir = candidate

    collect_u_scale = args.u_scale is None
    rng = np.random.default_rng(args.seed)
    eu_samples: List[np.ndarray] = []
    samples_per_frame: Optional[int] = None
    if collect_u_scale and args.u_scale_max_samples is not None and args.u_scale_max_samples > 0:
        samples_per_frame = max(1, int(args.u_scale_max_samples) // max(1, n))

    for idx, rgb_path in enumerate(rgb_paths):
        depth_pro_path = args.depth_pro_dir / f"{args.prefix}_depth_{idx:06d}.npy"
        gt_depth_path = args.gt_depth_dir / rgb_path.with_suffix(".npy").name if (args.gt_depth_dir / rgb_path.with_suffix(".npy").name).exists() else args.gt_depth_dir / f"{idx:06d}.npy"
        if not depth_pro_path.exists():
            raise FileNotFoundError(f"Missing DepthPro depth: {depth_pro_path}")
        if not gt_depth_path.exists():
            # try prefix-based naming
            gt_depth_path = args.gt_depth_dir / f"{args.prefix}_depth_{idx:06d}.npy"
        if not gt_depth_path.exists():
            raise FileNotFoundError(f"Missing GT depth for frame {idx}: looked for {gt_depth_path}")

        depth_pro = load_depth(depth_pro_path)
        depth_gt = load_depth(gt_depth_path)

        H, W = depth_gt.shape

        # m_gt mask (valid gt)
        m_gt = None
        if args.mgt_dir:
            m_gt_path = args.mgt_dir / f"{args.prefix}_m_gt_{idx:06d}.npy"
            m_gt = load_mask(m_gt_path)
        if m_gt is None:
            m_gt = (np.isfinite(depth_gt) & (depth_gt > 0)).astype(np.uint8)

        # inverse depths
        rho_pro = np.zeros_like(depth_pro, dtype=np.float32)
        rho_gt = np.zeros_like(depth_gt, dtype=np.float32)
        valid_pro = np.isfinite(depth_pro) & (depth_pro > 0)
        valid_gt = np.isfinite(depth_gt) & (depth_gt > 0)
        rho_pro[valid_pro] = 1.0 / (depth_pro[valid_pro] + eps)
        rho_gt[valid_gt] = 1.0 / (depth_gt[valid_gt] + eps)

        E_rho = np.abs(rho_pro - rho_gt)
        E_rho *= m_gt

        c_depth = np.exp(- (E_rho ** 2) / (2 * (sigma_rho ** 2) + eps)).astype(np.float32)
        c_depth *= m_gt

        E_u = (fx * B) * E_rho

        # Covisibility (required)
        mc_path = args.mcovis_dir / f"{args.prefix}_m_covis_prev_{idx:06d}.npy"
        if mc_path.exists():
            c_covis = np.load(mc_path).astype(np.float32)
        elif idx == 0:
            print(f"[warn] missing covisibility mask for frame 0; using zeros: {mc_path}")
            c_covis = np.zeros((H, W), dtype=np.float32)
        else:
            raise FileNotFoundError(f"Missing covisibility mask: {mc_path}")

        vis_disc = None
        if vis_dir is not None:
            vis_path = vis_dir / f"{args.prefix}_vis_disc_prev_{idx:06d}.npy"
            if vis_path.exists():
                vis_disc = np.load(vis_path).astype(np.uint8)

        c_covis = soften_covis(
            c_covis,
            covis_band_px,
            args.covis_smooth_eps,
            depth_gt,
            m_gt,
            args.covis_depth_edge_quantile,
            eps,
            vis_disc,
        )

        # Save
        np.save(labels_dir / f"{args.prefix}_c_depth_{idx:06d}.npy", c_depth)
        np.save(labels_dir / f"{args.prefix}_c_covis_{idx:06d}.npy", c_covis)
        np.save(labels_dir / f"{args.prefix}_e_u_{idx:06d}.npy", E_u.astype(np.float32))

        if collect_u_scale:
            valid_eu = E_u[m_gt > 0]
            if valid_eu.size:
                if samples_per_frame is None:
                    eu_samples.append(valid_eu.reshape(-1))
                else:
                    flat = valid_eu.reshape(-1)
                    if flat.size > samples_per_frame:
                        take = rng.choice(flat.size, size=samples_per_frame, replace=False)
                        eu_samples.append(flat[take])
                    else:
                        eu_samples.append(flat)

        if (idx + 1) % 20 == 0:
            print(f"Processed {idx+1}/{n} frames", end="\r")

    if args.u_scale is not None:
        u_scale = float(args.u_scale)
    elif eu_samples:
        all_eu = np.concatenate(eu_samples, axis=0)
        u_scale = float(np.percentile(all_eu, args.u_scale_percentile))
    else:
        u_scale = 1.0
    np.save(meta_dir / f"{args.prefix}_u_scale.npy", np.array([u_scale], dtype=np.float32))

    print(f"Finished label generation for {n} frames. Labels at {labels_dir}")


if __name__ == "__main__":
    main()
