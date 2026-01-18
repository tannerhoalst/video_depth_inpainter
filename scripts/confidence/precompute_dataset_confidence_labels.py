"""Precompute confidence supervision labels for ConfidenceNet.

Outputs (per frame t):
- labels/{prefix}_c_depth_XXXXXX.npy      : calibrated depth accuracy target c*_depth
- labels/{prefix}_c_covis_XXXXXX.npy      : covisibility target c*_covis (from geometry masks)
- labels/{prefix}_covis_boundary_XXXXXX.npy : occlusion boundary target b*_covis
- labels/{prefix}_covis_dist_XXXXXX.npy   : distance-to-boundary map d_covis
- labels/{prefix}_e_u_XXXXXX.npy          : reprojection error proxy E_u
- meta/{prefix}_sigma_rho.npy             : scalar σ_ρ used (same for all frames; saved once)
- meta/{prefix}_u_scale.npy               : percentile scale for E_u normalization (saved once)

Assumptions:
- DepthPro depth maps were precomputed as {prefix}_depth_XXXXXX.npy.
- GT depth available per frame.
- Intrinsics fx, fy, cx, cy and baseline B are known.
- Geometry maps stored as {prefix}_M_prev_XXXXXX.npy or m_covis_prev masks.
"""

import argparse
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Precompute confidence supervision labels.")
    p.add_argument("--rgb-dir", type=Path, required=True, help="Directory with RGB frames (png/jpg).")
    p.add_argument("--depth-pro-dir", type=Path, required=True, help="Directory containing DepthPro npy files.")
    p.add_argument("--gt-depth-dir", type=Path, required=True, help="Directory with GT depth files.")
    p.add_argument("--mgt-dir", type=Path, help="Directory with m_gt masks (optional; otherwise computed from GT).")
    p.add_argument("--mcovis-dir", type=Path, required=True, help="Directory with covisibility masks.")
    p.add_argument("--mprev-dir", type=Path, help="Directory with M_prev maps (u_prev,v_prev,vflag).")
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


def compute_covis_targets(
    mask: np.ndarray,
    band_px: float,
    smooth_eps: float,
    depth: Optional[np.ndarray],
    m_gt: np.ndarray,
    depth_edge_quantile: float,
    eps: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mask_bool = mask > 0.5
    boundary = mask_bool ^ ndi.binary_erosion(mask_bool)
    if depth is not None and depth_edge_quantile > 0:
        boundary |= _depth_edge_mask(depth, m_gt, depth_edge_quantile, eps)

    if np.any(boundary):
        dist = ndi.distance_transform_edt(~boundary).astype(np.float32)
    else:
        dist = np.full_like(mask, fill_value=max(mask.shape), dtype=np.float32)

    if band_px > 0 and (mask_bool.all() or (~mask_bool).all()) and not np.any(boundary):
        c_covis = mask.astype(np.float32)
    elif band_px > 0 and np.any(boundary):
        signed = dist * (mask_bool.astype(np.float32) * 2.0 - 1.0)
        scaled = np.clip(signed / float(band_px), -1.0, 1.0)
        c_covis = (0.5 + 0.5 * scaled).astype(np.float32)
    elif smooth_eps > 0:
        c_covis = mask.astype(np.float32)
        c_covis = c_covis * (1.0 - 2.0 * smooth_eps) + smooth_eps
    else:
        c_covis = mask.astype(np.float32)

    if band_px > 0 and np.any(boundary):
        b_covis = (dist <= float(band_px)).astype(np.float32)
    else:
        b_covis = boundary.astype(np.float32)

    return c_covis, b_covis, dist


def _resolve_intrinsics(
    *,
    K: Optional[np.ndarray],
    intrinsics_npy: Optional[Path],
    fx: Optional[float],
    fy: Optional[float],
    cx: Optional[float],
    cy: Optional[float],
) -> np.ndarray:
    if K is not None:
        if K.shape != (3, 3):
            raise ValueError(f"Expected intrinsics 3x3, got {K.shape}")
        return K.astype(np.float32)
    if intrinsics_npy is not None:
        arr = np.load(intrinsics_npy)
        if arr.shape == (3, 3):
            return arr.astype(np.float32)
        if arr.ndim == 3 and arr.shape[0] == 1:
            return arr[0].astype(np.float32)
        raise ValueError(f"Unexpected K shape {arr.shape}")
    req = [fx, fy, cx, cy]
    if any(v is None for v in req):
        raise ValueError("Provide K, --intrinsics-npy, or fx/fy/cx/cy.")
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)


def precompute_labels(
    *,
    rgb_dir: Path,
    depth_pro_dir: Path,
    gt_depth_dir: Path,
    mcovis_dir: Path,
    mprev_dir: Optional[Path] = None,
    out_dir: Path,
    baseline: float,
    prefix: str = "mono",
    mgt_dir: Optional[Path] = None,
    K: Optional[np.ndarray] = None,
    intrinsics_npy: Optional[Path] = None,
    fx: Optional[float] = None,
    fy: Optional[float] = None,
    cx: Optional[float] = None,
    cy: Optional[float] = None,
    delta_u_tol: float = 1.5,
    lowres_factor: float = 1.0,
    strictness_scale: float = 1.0,
    eps: float = 1e-8,
    covis_band_px: float = -1.0,
    covis_smooth_eps: float = 0.02,
    covis_depth_edge_quantile: float = 0.9,
    u_scale_percentile: float = 95.0,
    u_scale_max_samples: int = 2_000_000,
    u_scale: Optional[float] = None,
    seed: int = 0,
    progress: Optional[tqdm] = None,
    progress_desc: Optional[str] = None,
) -> None:
    rgb_paths = list_rgb(rgb_dir)
    n = len(rgb_paths)
    K = _resolve_intrinsics(
        K=K,
        intrinsics_npy=intrinsics_npy,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
    )
    fx_val = float(K[0, 0])
    B = float(baseline)

    lowres_factor = max(lowres_factor, eps)
    strictness_scale = max(strictness_scale, eps)
    delta_u_tol = (delta_u_tol / lowres_factor) * strictness_scale
    sigma_rho = delta_u_tol / (fx_val * B + eps)
    if covis_band_px < 0:
        covis_band_px = max(1.0, 2.0 * lowres_factor)
    if covis_band_px > 0:
        covis_band_px *= strictness_scale

    labels_dir = out_dir / "labels"
    meta_dir = out_dir / "meta"
    labels_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    np.save(meta_dir / f"{prefix}_sigma_rho.npy", np.array([sigma_rho], dtype=np.float32))

    if mprev_dir is None:
        candidate = mcovis_dir.parent / "maps"
        if candidate.exists():
            mprev_dir = candidate

    collect_u_scale = u_scale is None
    rng = np.random.default_rng(seed)
    eu_samples: List[np.ndarray] = []
    samples_per_frame: Optional[int] = None
    if collect_u_scale and u_scale_max_samples > 0:
        samples_per_frame = max(1, int(u_scale_max_samples) // max(1, n))

    if progress is None:
        desc = progress_desc or f"{rgb_dir.parent.name}"
        frame_iter = tqdm(
            range(n),
            desc=desc,
            unit="frame",
            position=0,
            leave=False,
            dynamic_ncols=True,
        )
        owns_progress = True
    else:
        if progress_desc:
            progress.set_description(progress_desc)
        progress.reset(total=n)
        frame_iter = range(n)
        owns_progress = False

    try:
        for idx in frame_iter:
            rgb_path = rgb_paths[idx]
            depth_pro_path = depth_pro_dir / f"{prefix}_depth_{idx:06d}.npy"
            gt_depth_path = gt_depth_dir / rgb_path.with_suffix(".npy").name
            if not gt_depth_path.exists():
                gt_depth_path = gt_depth_dir / f"{idx:06d}.npy"
            if not gt_depth_path.exists():
                gt_depth_path = gt_depth_dir / f"{prefix}_depth_{idx:06d}.npy"
            if not depth_pro_path.exists():
                raise FileNotFoundError(f"Missing DepthPro depth: {depth_pro_path}")
            if not gt_depth_path.exists():
                raise FileNotFoundError(f"Missing GT depth for frame {idx}: looked for {gt_depth_path}")

            depth_pro = load_depth(depth_pro_path)
            depth_gt = load_depth(gt_depth_path)

            # m_gt mask (valid gt)
            m_gt = None
            if mgt_dir:
                m_gt_path = mgt_dir / f"{prefix}_m_gt_{idx:06d}.npy"
                m_gt = load_mask(m_gt_path)
            if m_gt is None:
                m_gt = (np.isfinite(depth_gt) & (depth_gt > 0)).astype(np.uint8)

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

            E_u = (fx_val * B) * E_rho

            m_prev = None
            if mprev_dir is not None:
                mprev_path = mprev_dir / f"{prefix}_M_prev_{idx:06d}.npy"
                if mprev_path.exists():
                    m_prev = np.load(mprev_path).astype(np.float32)

            if m_prev is not None and m_prev.ndim == 3 and m_prev.shape[-1] >= 3:
                covis_base = m_prev[..., 2]
            else:
                mc_path = mcovis_dir / f"{prefix}_m_covis_prev_{idx:06d}.npy"
                if mc_path.exists():
                    covis_base = np.load(mc_path).astype(np.float32)
                elif idx == 0:
                    covis_base = np.zeros_like(depth_gt, dtype=np.float32)
                else:
                    raise FileNotFoundError(f"Missing covisibility input: {mc_path}")

            c_covis, b_covis, d_covis = compute_covis_targets(
                covis_base,
                covis_band_px,
                covis_smooth_eps,
                depth_gt,
                m_gt,
                covis_depth_edge_quantile,
                eps,
            )

            np.save(labels_dir / f"{prefix}_c_depth_{idx:06d}.npy", c_depth)
            np.save(labels_dir / f"{prefix}_c_covis_{idx:06d}.npy", c_covis)
            np.save(labels_dir / f"{prefix}_covis_boundary_{idx:06d}.npy", b_covis)
            np.save(labels_dir / f"{prefix}_covis_dist_{idx:06d}.npy", d_covis)
            np.save(labels_dir / f"{prefix}_e_u_{idx:06d}.npy", E_u.astype(np.float32))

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
            if progress is not None:
                progress.update(1)
    finally:
        if owns_progress:
            frame_iter.close()

    if u_scale is not None:
        u_scale_val = float(u_scale)
    elif eu_samples:
        all_eu = np.concatenate(eu_samples, axis=0)
        u_scale_val = float(np.percentile(all_eu, u_scale_percentile))
    else:
        u_scale_val = 1.0
    np.save(meta_dir / f"{prefix}_u_scale.npy", np.array([u_scale_val], dtype=np.float32))


def main() -> None:
    args = parse_args()
    precompute_labels(
        rgb_dir=args.rgb_dir,
        depth_pro_dir=args.depth_pro_dir,
        gt_depth_dir=args.gt_depth_dir,
        mcovis_dir=args.mcovis_dir,
        mprev_dir=args.mprev_dir,
        out_dir=args.out_dir,
        baseline=float(args.baseline),
        prefix=args.prefix,
        mgt_dir=args.mgt_dir,
        intrinsics_npy=args.intrinsics_npy,
        fx=args.fx,
        fy=args.fy,
        cx=args.cx,
        cy=args.cy,
        delta_u_tol=args.delta_u_tol,
        lowres_factor=args.lowres_factor,
        strictness_scale=args.strictness_scale,
        eps=args.eps,
        covis_band_px=args.covis_band_px,
        covis_smooth_eps=args.covis_smooth_eps,
        covis_depth_edge_quantile=args.covis_depth_edge_quantile,
        u_scale_percentile=args.u_scale_percentile,
        u_scale_max_samples=args.u_scale_max_samples or 0,
        u_scale=args.u_scale,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
