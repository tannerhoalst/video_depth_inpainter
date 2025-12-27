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
    p.add_argument("--eps", type=float, default=1e-8, help="Epsilon to avoid divide by zero.")
    p.add_argument(
        "--covis-band-px",
        type=float,
        default=12.0,
        help="Boundary band width (pixels) for soft covis labels; <=0 disables band.",
    )
    p.add_argument(
        "--covis-smooth-eps",
        type=float,
        default=0.02,
        help="Label smoothing epsilon used when covis band is disabled.",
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


def soften_covis(mask: np.ndarray, band_px: float, smooth_eps: float) -> np.ndarray:
    mask_bool = mask > 0.5
    if band_px > 0 and (mask_bool.all() or (~mask_bool).all()):
        return mask.astype(np.float32)
    if band_px > 0:
        dist_in = ndi.distance_transform_edt(mask_bool)
        dist_out = ndi.distance_transform_edt(~mask_bool)
        signed = dist_in - dist_out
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
    delta_u_tol = args.delta_u_tol / lowres_factor
    sigma_rho = delta_u_tol / (fx * B + eps)

    labels_dir = args.out_dir / "labels"
    meta_dir = args.out_dir / "meta"
    labels_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    np.save(meta_dir / f"{args.prefix}_sigma_rho.npy", np.array([sigma_rho], dtype=np.float32))

    rng = np.random.default_rng(args.seed)
    eu_samples: List[np.ndarray] = []
    samples_per_frame: Optional[int] = None
    if args.u_scale_max_samples is not None and args.u_scale_max_samples > 0:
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

        c_covis = soften_covis(c_covis, args.covis_band_px, args.covis_smooth_eps)

        # Save
        np.save(labels_dir / f"{args.prefix}_c_depth_{idx:06d}.npy", c_depth)
        np.save(labels_dir / f"{args.prefix}_c_covis_{idx:06d}.npy", c_covis)
        np.save(labels_dir / f"{args.prefix}_e_u_{idx:06d}.npy", E_u.astype(np.float32))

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

    if eu_samples:
        all_eu = np.concatenate(eu_samples, axis=0)
        u_scale = float(np.percentile(all_eu, args.u_scale_percentile))
    else:
        u_scale = 1.0
    np.save(meta_dir / f"{args.prefix}_u_scale.npy", np.array([u_scale], dtype=np.float32))

    print(f"Finished label generation for {n} frames. Labels at {labels_dir}")


if __name__ == "__main__":
    main()
