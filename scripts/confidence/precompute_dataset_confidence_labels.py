"""Precompute confidence supervision labels for ConfidenceNet.

Outputs (per frame t):
- labels/{prefix}_c_depth_XXXXXX.npy      : calibrated depth accuracy target c*_depth
- labels/{prefix}_c_covis_prev_XXXXXX.npy : directional covisibility target (t-1 -> t support)
- labels/{prefix}_c_covis_next_XXXXXX.npy : directional covisibility target (t+1 -> t support)
- labels/{prefix}_c_covis_bi_XXXXXX.npy   : bidirectional covisibility target
- labels/{prefix}_c_covis_XXXXXX.npy      : legacy alias of c_covis_bi
- labels/{prefix}_covis_boundary_XXXXXX.npy : occlusion boundary target b*_covis
- labels/{prefix}_covis_dist_XXXXXX.npy   : distance-to-boundary map d_covis
- labels/{prefix}_e_u_XXXXXX.npy          : validity-gated bidirectional reprojection error E_u_bi
- labels/{prefix}_m_eu_XXXXXX.npy         : valid E_u supervision mask
- labels/{prefix}_r_warp_teacher_XXXXXX.npy : geometry teacher for proxy r_warp prediction
- meta/{prefix}_sigma_rho.npy             : legacy σ_ρ metadata (kept for compatibility)
- meta/{prefix}_u_scale.npy               : fixed scale for E_u normalization (saved once)

Assumptions:
- DepthPro depth maps were precomputed as {prefix}_depth_XXXXXX.npy.
- GT depth available per frame.
- Intrinsics fx, fy, cx, cy are known.
- GT poses T_wc are available (required for true pose-conditioned E_u labels).
- Geometry maps stored as {prefix}_M_prev_XXXXXX.npy or m_covis_prev masks.
Root mode expects the prepared layout:
  <seq>/{image,depth,depthpro,geometry/} plus K.npy and poses.npy.
"""

import argparse
from pathlib import Path
from typing import List, Optional, Tuple, cast

import numpy as np
from confidence.manifest_schema import load_manifest_sequences
from confidence.utils.u_scale import resolve_u_scale_value
from PIL import Image
from scipy import ndimage as ndi
from tqdm import tqdm

_DEPTH_EXTS: Tuple[str, ...] = (".npy", ".npz", ".png")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Precompute confidence supervision labels.")
    p.add_argument(
        "--root",
        "--roots",
        dest="roots",
        type=Path,
        nargs="+",
        required=True,
        help="Prepared dataset root(s) containing per-sequence folders.",
    )
    p.add_argument("--prefix", default="mono", help="Filename prefix used in saved files.")
    p.add_argument(
        "--baseline-default",
        type=float,
        default=0.065,
        help="Fallback baseline B in meters when baseline.txt is missing.",
    )
    p.add_argument(
        "--delta-u-tol", type=float, default=1.5, help="Pixel reprojection tolerance δu_tol."
    )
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
        help=(
            "Scales delta-u-tol and covis-band-px for ablations (e.g., 0.75 stricter, 1.25 looser)."
        ),
    )
    p.add_argument("--eps", type=float, default=1e-8, help="Epsilon to avoid divide by zero.")
    p.add_argument(
        "--covis-band-px",
        type=float,
        default=-1.0,
        help=(
            "Boundary band width (pixels) for soft covis labels; "
            "<0 uses 2*lowres-factor, 0 disables."
        ),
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
    p.add_argument("--u-scale", type=float, help="Fixed u_scale value.")
    p.add_argument("--u-scale-path", type=Path, help="Path to u_scale JSON/NPY.")
    p.add_argument(
        "--eu-clip-pct",
        type=float,
        default=None,
        help="Optional percentile (0-100) to clip E_u labels per sequence.",
    )
    p.add_argument(
        "--eu-clip-max-samples",
        type=int,
        default=500_000,
        help="Max samples for E_u clip percentile estimation.",
    )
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


def load_intrinsics_file(path: Path) -> np.ndarray:
    if not path.exists():
        raise ValueError(f"Intrinsics file not found: {path}")
    K = np.load(path)
    if isinstance(K, np.lib.npyio.NpzFile):
        K = K[list(K.files)[0]]
    if K.ndim == 3 and K.shape[0] == 1:
        K = K[0]
    if K.shape != (3, 3):
        raise ValueError(f"Expected intrinsics 3x3, got {K.shape} from {path}")
    return K.astype(np.float32)


def load_baseline(path: Path, default: float) -> float:
    if not path.exists():
        return float(default)
    raw = path.read_text().strip().split()
    if not raw:
        raise ValueError(f"Baseline file is empty: {path}")
    return float(raw[0])


def load_poses_file(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Poses file not found: {path}")
    if path.suffix.lower() in {".npy", ".npz"}:
        poses = np.load(path)
        if isinstance(poses, np.lib.npyio.NpzFile):
            poses = poses[list(poses.files)[0]]
    else:
        rows = []
        for line in path.read_text().splitlines():
            tokens = line.strip().split()
            if not tokens:
                continue
            vals = [float(v) for v in tokens]
            if len(vals) == 16:
                mat = np.asarray(vals, dtype=np.float32).reshape(4, 4)
            elif len(vals) == 12:
                mat = np.asarray(vals, dtype=np.float32).reshape(3, 4)
                mat = np.vstack([mat, np.array([0, 0, 0, 1], dtype=np.float32)])
            else:
                raise ValueError(f"Unsupported pose row with {len(vals)} values in {path}")
            rows.append(mat)
        poses = np.stack(rows, axis=0).astype(np.float32)
    poses = poses.astype(np.float32)
    if poses.ndim == 2 and poses.shape == (4, 4):
        poses = poses[None]
    if poses.ndim == 3 and poses.shape[1:] == (3, 4):
        pad = np.array([0, 0, 0, 1], dtype=np.float32).reshape(1, 1, 4)
        poses = np.concatenate([poses, np.repeat(pad, poses.shape[0], axis=0)], axis=1)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4):
        raise ValueError(f"Expected poses shaped (N,4,4), got {poses.shape} from {path}")
    return poses


class ScalarReservoir:
    def __init__(self, capacity: int, rng: np.random.Generator) -> None:
        self.capacity = max(0, int(capacity))
        self.rng = rng
        self.size = 0
        self.seen = 0
        if self.capacity > 0:
            self.values = np.empty(self.capacity, dtype=np.float32)
        else:
            self.values = np.empty(0, dtype=np.float32)

    def update(self, values: np.ndarray) -> None:
        if self.capacity <= 0:
            self.seen += int(values.size)
            return
        values = np.asarray(values, dtype=np.float32).reshape(-1)
        n = values.size
        if n == 0:
            return
        start = 0
        if self.size < self.capacity:
            take = min(n, self.capacity - self.size)
            if take > 0:
                end = self.size + take
                self.values[self.size : end] = values[:take]
                self.size = end
                self.seen += take
                start = take
        remaining = n - start
        if remaining <= 0:
            return
        seen_before = self.seen
        total_seen = seen_before + np.arange(1, remaining + 1, dtype=np.int64)
        j = (self.rng.random(remaining) * total_seen).astype(np.int64)
        sel = j < self.capacity
        if np.any(sel):
            j_sel = j[sel]
            idx_sel = np.flatnonzero(sel)
            order = np.argsort(j_sel, kind="stable")
            j_sorted = j_sel[order]
            idx_sorted = idx_sel[order]
            unique, counts = np.unique(j_sorted, return_counts=True)
            last_positions = np.cumsum(counts) - 1
            last_idx = idx_sorted[last_positions]
            src = start + last_idx
            self.values[unique] = values[src]
        self.seen += remaining


# -------- Label computation --------


def _resolve_gt_depth_path(gt_depth_dir: Path, rgb_path: Path, idx: int, prefix: str) -> Path:
    stem = rgb_path.stem
    base_names = [
        stem,
        f"{idx:06d}",
        f"{prefix}_depth_{idx:06d}",
        f"{prefix}_depth_{stem}",
    ]
    dedup_names: List[str] = []
    for name in base_names:
        if name not in dedup_names:
            dedup_names.append(name)
    candidates = [gt_depth_dir / f"{name}{ext}" for name in dedup_names for ext in _DEPTH_EXTS]
    for cand in candidates:
        if cand.exists():
            return cand
    tried = ", ".join(str(p.name) for p in candidates)
    raise FileNotFoundError(f"Missing GT depth for frame {idx} in {gt_depth_dir}. Tried: {tried}")


def _load_depth_pair(
    depth_pro_dir: Path,
    gt_depth_dir: Path,
    rgb_path: Path,
    idx: int,
    prefix: str,
) -> Tuple[np.ndarray, np.ndarray]:
    depth_pro_path = depth_pro_dir / f"{prefix}_depth_{idx:06d}.npy"
    if not depth_pro_path.exists():
        raise FileNotFoundError(f"Missing DepthPro depth: {depth_pro_path}")
    gt_depth_path = _resolve_gt_depth_path(gt_depth_dir, rgb_path, idx, prefix)
    depth_pro = load_depth(depth_pro_path)
    depth_gt = load_depth(gt_depth_path)
    return depth_pro, depth_gt


def _load_depthpro_invdepth(depth_pro_dir: Path, prefix: str, idx: int, eps: float) -> np.ndarray:
    inv_path = depth_pro_dir / "invdepth" / f"{prefix}_invdepth_{idx:06d}.npy"
    if inv_path.exists():
        inv = np.load(inv_path).astype(np.float32)
        if inv.ndim != 2:
            raise ValueError(f"DepthPro invdepth must be 2D (H,W), got {inv.shape} at {inv_path}.")
        return inv
    depth_path = depth_pro_dir / f"{prefix}_depth_{idx:06d}.npy"
    if not depth_path.exists():
        raise FileNotFoundError(
            f"Missing DepthPro invdepth/depth for frame {idx}: {inv_path} or {depth_path}"
        )
    depth = load_depth(depth_path)
    inv = np.zeros_like(depth, dtype=np.float32)
    valid = np.isfinite(depth) & (depth > 0.0)
    inv[valid] = 1.0 / (depth[valid] + eps)
    return inv


def _sample_map_bilinear(
    image: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    height, width = image.shape
    out = np.zeros_like(image, dtype=np.float32)
    out_valid = np.zeros_like(valid, dtype=bool)
    if not np.any(valid):
        return out, out_valid

    u_valid = u[valid]
    v_valid = v[valid]
    u0 = np.floor(u_valid).astype(np.int32)
    v0 = np.floor(v_valid).astype(np.int32)
    u1 = np.clip(u0 + 1, 0, width - 1)
    v1 = np.clip(v0 + 1, 0, height - 1)

    inside = (u0 >= 0) & (v0 >= 0) & (u0 < width) & (v0 < height)
    if not np.any(inside):
        return out, out_valid

    indices = np.flatnonzero(valid)[inside]
    u0 = u0[inside]
    v0 = v0[inside]
    u1 = u1[inside]
    v1 = v1[inside]
    u_valid = u_valid[inside]
    v_valid = v_valid[inside]

    du = u_valid - u0.astype(np.float32)
    dv = v_valid - v0.astype(np.float32)
    w00 = (1.0 - du) * (1.0 - dv)
    w01 = (1.0 - du) * dv
    w10 = du * (1.0 - dv)
    w11 = du * dv

    s00 = image[v0, u0]
    s01 = image[v1, u0]
    s10 = image[v0, u1]
    s11 = image[v1, u1]

    finite = np.isfinite(s00) & np.isfinite(s01) & np.isfinite(s10) & np.isfinite(s11)
    if not np.any(finite):
        return out, out_valid

    indices = indices[finite]
    out_vals = (
        w00[finite] * s00[finite]
        + w01[finite] * s01[finite]
        + w10[finite] * s10[finite]
        + w11[finite] * s11[finite]
    )
    out.reshape(-1)[indices] = out_vals.astype(np.float32)
    out_valid.reshape(-1)[indices] = True
    return out, out_valid


def _load_m_gt(
    mgt_dir: Optional[Path],
    prefix: str,
    idx: int,
    depth_gt: np.ndarray,
) -> np.ndarray:
    if mgt_dir:
        m_gt_path = mgt_dir / f"{prefix}_m_gt_{idx:06d}.npy"
        m_gt = load_mask(m_gt_path)
        if m_gt is not None:
            return m_gt
    return (np.isfinite(depth_gt) & (depth_gt > 0)).astype(np.uint8)


def _compute_erho(
    depth_pro: np.ndarray,
    depth_gt: np.ndarray,
    m_gt: np.ndarray,
    eps: float,
) -> np.ndarray:
    rho_pro = np.zeros_like(depth_pro, dtype=np.float32)
    rho_gt = np.zeros_like(depth_gt, dtype=np.float32)
    valid_pro = np.isfinite(depth_pro) & (depth_pro > 0)
    valid_gt = np.isfinite(depth_gt) & (depth_gt > 0)
    rho_pro[valid_pro] = 1.0 / (depth_pro[valid_pro] + eps)
    rho_gt[valid_gt] = 1.0 / (depth_gt[valid_gt] + eps)
    E_rho = np.abs(rho_pro - rho_gt)
    E_rho *= m_gt
    return E_rho


def _compute_rel(curr_twc: np.ndarray, nbr_twc: np.ndarray) -> np.ndarray:
    """Return T_curr_to_nbr = inv(T_nbr_wc) @ T_curr_wc."""
    return np.linalg.inv(nbr_twc) @ curr_twc


def _project_depth_under_transform(
    depth: np.ndarray,
    K: np.ndarray,
    T_curr_to_nbr: np.ndarray,
    *,
    min_depth: float = 1e-4,
    eps: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project per-pixel depth from frame t into neighbor frame coordinates."""
    if depth.ndim != 2:
        raise ValueError(f"Expected depth as (H,W), got {depth.shape}.")
    H, W = depth.shape
    fx = float(K[0, 0])
    fy = float(K[1, 1])
    cx = float(K[0, 2])
    cy = float(K[1, 2])

    u, v = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    z = depth.astype(np.float32, copy=False)
    valid_z = np.isfinite(z) & (z > min_depth)
    z_safe = np.where(valid_z, z, 1.0)
    x = (u - cx) / max(fx, eps) * z_safe
    y = (v - cy) / max(fy, eps) * z_safe
    xyz = np.stack([x, y, z_safe], axis=-1).reshape(-1, 3).T  # 3xN

    R = T_curr_to_nbr[:3, :3].astype(np.float32)
    t = T_curr_to_nbr[:3, 3:4].astype(np.float32)
    xyz_nbr = (R @ xyz) + t
    z_nbr = xyz_nbr[2]
    valid_nbr_z = np.isfinite(z_nbr) & (z_nbr > min_depth)
    z_nbr_safe = np.where(valid_nbr_z, z_nbr, 1.0)
    x_nbr = xyz_nbr[0] / z_nbr_safe
    y_nbr = xyz_nbr[1] / z_nbr_safe
    u_nbr = (fx * x_nbr + cx).reshape(H, W)
    v_nbr = (fy * y_nbr + cy).reshape(H, W)
    in_bounds = (
        valid_z
        & valid_nbr_z.reshape(H, W)
        & np.isfinite(u_nbr)
        & np.isfinite(v_nbr)
        & (u_nbr >= 0.0)
        & (u_nbr <= float(W - 1))
        & (v_nbr >= 0.0)
        & (v_nbr <= float(H - 1))
    )
    return u_nbr.astype(np.float32), v_nbr.astype(np.float32), in_bounds


def _compute_directional_eu_raw(
    *,
    depth_gt: np.ndarray,
    depth_pro: np.ndarray,
    K: np.ndarray,
    T_curr_to_nbr: np.ndarray,
    eps: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return raw Euclidean pixel reprojection error and in-bounds masks."""
    u_gt, v_gt, in_gt = _project_depth_under_transform(
        depth_gt,
        K,
        T_curr_to_nbr,
        eps=eps,
    )
    u_pro, v_pro, in_pro = _project_depth_under_transform(
        depth_pro,
        K,
        T_curr_to_nbr,
        eps=eps,
    )
    e_raw = np.sqrt((u_pro - u_gt) ** 2 + (v_pro - v_gt) ** 2).astype(np.float32)
    return e_raw, in_gt, in_pro


def _load_manifest_sequences(path: Path) -> List[dict]:
    return load_manifest_sequences(path)


def _resolve_intrinsics_from_entry(entry: dict) -> np.ndarray:
    if entry.get("intrinsics_npy"):
        return load_intrinsics_file(Path(entry["intrinsics_npy"]))
    if entry.get("intrinsics"):
        intr = entry["intrinsics"]
        if len(intr) != 4:
            raise ValueError("Expected intrinsics as (fx, fy, cx, cy).")
        fx, fy, cx, cy = [float(x) for x in intr]
        return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)
    raise ValueError("Manifest entry missing intrinsics_npy or intrinsics.")


def estimate_eu_clip_from_manifest(
    manifest: Path,
    *,
    prefix: Optional[str],
    pct: float,
    max_samples: int,
    baseline_default: float,
    eps: float,
) -> Optional[float]:
    if not (0.0 < pct < 100.0):
        return None
    sequences = _load_manifest_sequences(manifest)
    rng = np.random.default_rng(0)
    sampler = ScalarReservoir(max_samples, rng)
    seq_iter = tqdm(
        sequences,
        desc="E_u clip (global)",
        unit="seq",
        position=0,
        leave=True,
        dynamic_ncols=True,
    )
    for entry in seq_iter:
        rgb_dir = Path(entry["rgb_dir"])
        depthpro_dir = Path(entry["depthpro_dir"])
        gt_depth_dir = Path(entry.get("depth_dir") or (rgb_dir.parent / "depth"))
        entry_prefix = prefix or entry.get("prefix", "mono")
        mgt_dir = Path(entry["mgt_dir"]) if entry.get("mgt_dir") else depthpro_dir / "m_gt"
        if not mgt_dir.exists():
            mgt_dir = None
        K = _resolve_intrinsics_from_entry(entry)
        poses_path = Path(entry.get("poses_npy") or (rgb_dir.parent / "poses.npy"))
        if not poses_path.exists():
            raise FileNotFoundError(f"Missing poses for E_u clipping: {poses_path}")
        poses = load_poses_file(poses_path)
        maps_dir = rgb_dir.parent / "geometry" / "maps"
        if not maps_dir.exists():
            raise FileNotFoundError(f"Missing geometry maps for E_u clipping: {maps_dir}")

        rgb_paths = list_rgb(rgb_dir)
        frame_iter = tqdm(
            enumerate(rgb_paths),
            total=len(rgb_paths),
            desc=f"{rgb_dir.parent.name}: E_u",
            unit="frame",
            position=1,
            leave=False,
            dynamic_ncols=True,
        )
        for idx, rgb_path in frame_iter:
            depth_pro, depth_gt = _load_depth_pair(
                depthpro_dir, gt_depth_dir, rgb_path, idx, entry_prefix
            )
            m_gt = _load_m_gt(mgt_dir, entry_prefix, idx, depth_gt)
            e_prev_eff = np.full_like(depth_gt, np.inf, dtype=np.float32)
            e_next_eff = np.full_like(depth_gt, np.inf, dtype=np.float32)
            if idx > 0:
                m_prev = np.load(
                    maps_dir / f"{entry_prefix}_M_prev_{idx:06d}.npy"
                ).astype(np.float32)
                T_curr_to_prev = _compute_rel(poses[idx], poses[idx - 1])
                e_prev_raw, in_gt_prev, in_pro_prev = _compute_directional_eu_raw(
                    depth_gt=depth_gt,
                    depth_pro=depth_pro,
                    K=K,
                    T_curr_to_nbr=T_curr_to_prev,
                    eps=eps,
                )
                valid_prev = (
                    (m_prev[..., 2] > 0.5)
                    & in_gt_prev
                    & in_pro_prev
                    & (m_gt > 0.5)
                )
                e_prev_eff = np.where(valid_prev, e_prev_raw, np.inf).astype(np.float32)
            if idx + 1 < len(rgb_paths):
                m_next = np.load(
                    maps_dir / f"{entry_prefix}_M_next_{idx:06d}.npy"
                ).astype(np.float32)
                T_curr_to_next = _compute_rel(poses[idx], poses[idx + 1])
                e_next_raw, in_gt_next, in_pro_next = _compute_directional_eu_raw(
                    depth_gt=depth_gt,
                    depth_pro=depth_pro,
                    K=K,
                    T_curr_to_nbr=T_curr_to_next,
                    eps=eps,
                )
                valid_next = (
                    (m_next[..., 2] > 0.5)
                    & in_gt_next
                    & in_pro_next
                    & (m_gt > 0.5)
                )
                e_next_eff = np.where(valid_next, e_next_raw, np.inf).astype(np.float32)
            e_bi = np.minimum(e_prev_eff, e_next_eff)
            valid = np.isfinite(e_bi)
            if np.any(valid):
                sampler.update(e_bi[valid])
    if sampler.size == 0:
        return None
    return float(np.quantile(sampler.values[: sampler.size], pct / 100.0))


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
    has_mask_transition = bool(np.any(mask_bool) and np.any(~mask_bool))
    if has_mask_transition:
        boundary = mask_bool ^ ndi.binary_erosion(mask_bool)
    else:
        boundary = np.zeros_like(mask_bool, dtype=bool)
    if depth is not None and depth_edge_quantile > 0 and has_mask_transition:
        boundary |= _depth_edge_mask(depth, m_gt, depth_edge_quantile, eps)

    if np.any(boundary):
        dist = np.asarray(ndi.distance_transform_edt(~boundary), dtype=np.float32)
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
    mnext_dir: Optional[Path] = None,
    poses: Optional[np.ndarray] = None,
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
    u_scale: Optional[float] = None,
    eu_clip_pct: Optional[float] = None,
    eu_clip_max_samples: int = 500_000,
    eu_clip_value: Optional[float] = None,
    progress: Optional[tqdm] = None,
    progress_desc: Optional[str] = None,
) -> None:
    if u_scale is None:
        raise ValueError("u_scale is required; compute it once from training data and reuse it.")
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
    use_pose_eu = poses is not None
    poses_arr: Optional[np.ndarray] = None
    if use_pose_eu:
        poses_arr = cast(np.ndarray, poses).astype(np.float32)
        if poses_arr.ndim != 3 or poses_arr.shape[1:] != (4, 4):
            raise ValueError(f"Expected poses shaped (N,4,4), got {poses_arr.shape}.")
        if poses_arr.shape[0] < n:
            raise ValueError(f"Poses count {poses_arr.shape[0]} < frame count {n}.")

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
    mc_dir = out_dir / "mc"
    labels_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)
    mc_dir.mkdir(parents=True, exist_ok=True)

    np.save(meta_dir / f"{prefix}_sigma_rho.npy", np.array([sigma_rho], dtype=np.float32))

    if mprev_dir is None:
        candidate = mcovis_dir.parent / "maps"
        if candidate.exists():
            mprev_dir = candidate
    if mnext_dir is None:
        mnext_dir = mprev_dir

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

    if eu_clip_value is not None:
        eu_clip_value = float(eu_clip_value)
        np.save(meta_dir / f"{prefix}_eu_clip.npy", np.array([eu_clip_value], dtype=np.float32))
    elif eu_clip_pct is not None:
        pct = float(eu_clip_pct)
        if 0.0 < pct < 100.0:
            rng = np.random.default_rng(0)
            sampler = ScalarReservoir(eu_clip_max_samples, rng)
            for idx in range(n):
                rgb_path = rgb_paths[idx]
                depth_pro, depth_gt = _load_depth_pair(
                    depth_pro_dir, gt_depth_dir, rgb_path, idx, prefix
                )
                m_gt = _load_m_gt(mgt_dir, prefix, idx, depth_gt)
                if use_pose_eu:
                    e_prev_eff = np.full_like(depth_gt, np.inf, dtype=np.float32)
                    e_next_eff = np.full_like(depth_gt, np.inf, dtype=np.float32)
                    if idx > 0:
                        if mprev_dir is None:
                            raise FileNotFoundError("mprev_dir is required for E_u clipping.")
                        m_prev = np.load(
                            mprev_dir / f"{prefix}_M_prev_{idx:06d}.npy"
                        ).astype(np.float32)
                        if poses_arr is None:
                            raise RuntimeError("Internal error: poses_arr is required.")
                        T_curr_to_prev = _compute_rel(poses_arr[idx], poses_arr[idx - 1])
                        e_prev_raw, in_gt_prev, in_pro_prev = _compute_directional_eu_raw(
                            depth_gt=depth_gt,
                            depth_pro=depth_pro,
                            K=K,
                            T_curr_to_nbr=T_curr_to_prev,
                            eps=eps,
                        )
                        valid_prev = (
                            (m_prev[..., 2] > 0.5)
                            & in_gt_prev
                            & in_pro_prev
                            & (m_gt > 0.5)
                        )
                        e_prev_eff = np.where(valid_prev, e_prev_raw, np.inf).astype(np.float32)
                    if idx + 1 < n:
                        if mnext_dir is None:
                            raise FileNotFoundError("mnext_dir is required for E_u clipping.")
                        m_next = np.load(
                            mnext_dir / f"{prefix}_M_next_{idx:06d}.npy"
                        ).astype(np.float32)
                        if poses_arr is None:
                            raise RuntimeError("Internal error: poses_arr is required.")
                        T_curr_to_next = _compute_rel(poses_arr[idx], poses_arr[idx + 1])
                        e_next_raw, in_gt_next, in_pro_next = _compute_directional_eu_raw(
                            depth_gt=depth_gt,
                            depth_pro=depth_pro,
                            K=K,
                            T_curr_to_nbr=T_curr_to_next,
                            eps=eps,
                        )
                        valid_next = (
                            (m_next[..., 2] > 0.5)
                            & in_gt_next
                            & in_pro_next
                            & (m_gt > 0.5)
                        )
                        e_next_eff = np.where(valid_next, e_next_raw, np.inf).astype(np.float32)
                    e_bi = np.minimum(e_prev_eff, e_next_eff)
                    valid = np.isfinite(e_bi)
                    if np.any(valid):
                        sampler.update(e_bi[valid])
                else:
                    e_rho = _compute_erho(depth_pro, depth_gt, m_gt, eps)
                    e_u_legacy = (fx_val * B) * e_rho
                    sampler.update(e_u_legacy[m_gt > 0.5])
            if sampler.size > 0:
                eu_clip_value = float(np.quantile(sampler.values[: sampler.size], pct / 100.0))
                np.save(
                    meta_dir / f"{prefix}_eu_clip.npy", np.array([eu_clip_value], dtype=np.float32)
                )

    try:
        for idx in frame_iter:
            rgb_path = rgb_paths[idx]
            depth_pro, depth_gt = _load_depth_pair(
                depth_pro_dir, gt_depth_dir, rgb_path, idx, prefix
            )

            # m_gt mask (valid gt)
            m_gt = _load_m_gt(mgt_dir, prefix, idx, depth_gt)

            e_prev_eff = np.full_like(depth_gt, np.inf, dtype=np.float32)
            e_next_eff = np.full_like(depth_gt, np.inf, dtype=np.float32)
            covis_prev_base = np.zeros_like(depth_gt, dtype=np.float32)
            covis_next_base = np.zeros_like(depth_gt, dtype=np.float32)

            m_prev = None
            mprev_path: Optional[Path] = None
            if mprev_dir is not None:
                mprev_path = mprev_dir / f"{prefix}_M_prev_{idx:06d}.npy"
                if mprev_path.exists():
                    m_prev = np.load(mprev_path).astype(np.float32)

            if m_prev is None or m_prev.ndim != 3 or m_prev.shape[-1] < 3:
                expected_map = (
                    str(mprev_path)
                    if mprev_path is not None
                    else str(mcovis_dir.parent / "maps" / f"{prefix}_M_prev_{idx:06d}.npy")
                )
                raise FileNotFoundError(
                    "Missing or invalid M_prev map required for r_warp teacher labels. "
                    f"Expected {expected_map} with shape (H,W,3)."
                )
            covis_prev_base = m_prev[..., 2]
            if covis_prev_base.shape != depth_pro.shape:
                raise ValueError(
                    f"M_prev covis shape mismatch at frame {idx}: "
                    f"got {covis_prev_base.shape}, expected {depth_pro.shape}."
                )
            if idx > 0 and use_pose_eu:
                if poses_arr is None:
                    raise RuntimeError("Internal error: poses_arr is required.")
                T_curr_to_prev = _compute_rel(poses_arr[idx], poses_arr[idx - 1])
                e_prev_raw, in_gt_prev, in_pro_prev = _compute_directional_eu_raw(
                    depth_gt=depth_gt,
                    depth_pro=depth_pro,
                    K=K,
                    T_curr_to_nbr=T_curr_to_prev,
                    eps=eps,
                )
                valid_prev = (
                    (m_prev[..., 2] > 0.5)
                    & in_gt_prev
                    & in_pro_prev
                    & (m_gt > 0.5)
                )
                e_prev_eff = np.where(valid_prev, e_prev_raw, np.inf).astype(np.float32)

            m_next = None
            mnext_path: Optional[Path] = None
            if mnext_dir is not None:
                mnext_path = mnext_dir / f"{prefix}_M_next_{idx:06d}.npy"
                if mnext_path.exists():
                    m_next = np.load(mnext_path).astype(np.float32)
            if m_next is None and use_pose_eu:
                expected_map = (
                    str(mnext_path)
                    if mnext_path is not None
                    else str(mcovis_dir.parent / "maps" / f"{prefix}_M_next_{idx:06d}.npy")
                )
                raise FileNotFoundError(
                    "Missing or invalid M_next map required for upgraded E_u labels. "
                    f"Expected {expected_map} with shape (H,W,3)."
                )
            if m_next is None:
                m_next = np.zeros_like(m_prev)
                m_next[..., 0] = -1.0
                m_next[..., 1] = -1.0
            covis_next_base = m_next[..., 2]
            if covis_next_base.shape != depth_pro.shape:
                raise ValueError(
                    f"M_next covis shape mismatch at frame {idx}: "
                    f"got {covis_next_base.shape}, expected {depth_pro.shape}."
                )
            if idx + 1 < n and use_pose_eu:
                if poses_arr is None:
                    raise RuntimeError("Internal error: poses_arr is required.")
                T_curr_to_next = _compute_rel(poses_arr[idx], poses_arr[idx + 1])
                e_next_raw, in_gt_next, in_pro_next = _compute_directional_eu_raw(
                    depth_gt=depth_gt,
                    depth_pro=depth_pro,
                    K=K,
                    T_curr_to_nbr=T_curr_to_next,
                    eps=eps,
                )
                valid_next = (
                    (m_next[..., 2] > 0.5)
                    & in_gt_next
                    & in_pro_next
                    & (m_gt > 0.5)
                )
                e_next_eff = np.where(valid_next, e_next_raw, np.inf).astype(np.float32)

            if use_pose_eu:
                e_bi = np.minimum(e_prev_eff, e_next_eff).astype(np.float32)
                m_eu = (np.isfinite(e_bi) & (m_gt > 0.5)).astype(np.float32)
                E_u = np.where(np.isfinite(e_bi), e_bi, 0.0).astype(np.float32)
                if eu_clip_value is not None:
                    E_u = np.where(
                        m_eu > 0.5,
                        np.minimum(E_u, eu_clip_value),
                        0.0,
                    ).astype(np.float32)
                c_depth = np.exp(-(E_u**2) / (2 * (delta_u_tol**2) + eps)).astype(np.float32)
                c_depth *= m_eu
            else:
                E_rho = _compute_erho(depth_pro, depth_gt, m_gt, eps)
                c_depth = np.exp(-(E_rho**2) / (2 * (sigma_rho**2) + eps)).astype(np.float32)
                c_depth *= m_gt
                E_u = (fx_val * B) * E_rho
                if eu_clip_value is not None:
                    E_u = np.minimum(E_u, eu_clip_value)
                m_eu = m_gt.astype(np.float32)

            c_covis_prev, _b_prev, _d_prev = compute_covis_targets(
                covis_prev_base,
                covis_band_px,
                covis_smooth_eps,
                depth_gt,
                m_gt,
                covis_depth_edge_quantile,
                eps,
            )
            c_covis_next, _b_next, _d_next = compute_covis_targets(
                covis_next_base,
                covis_band_px,
                covis_smooth_eps,
                depth_gt,
                m_gt,
                covis_depth_edge_quantile,
                eps,
            )
            c_covis_bi = np.maximum(c_covis_prev, c_covis_next).astype(np.float32)
            _c_bi_aux, b_covis, d_covis = compute_covis_targets(
                np.maximum(covis_prev_base, covis_next_base),
                covis_band_px,
                covis_smooth_eps,
                depth_gt,
                m_gt,
                covis_depth_edge_quantile,
                eps,
            )
            c_covis = c_covis_bi

            rho_t = _load_depthpro_invdepth(depth_pro_dir, prefix, idx, eps)
            if rho_t.shape != depth_pro.shape:
                raise ValueError(
                    f"DepthPro invdepth shape mismatch at frame {idx}: "
                    f"got {rho_t.shape}, expected {depth_pro.shape}."
                )
            rho_resid_prev_mc = np.zeros_like(rho_t, dtype=np.float32)
            rho_resid_next_mc = np.zeros_like(rho_t, dtype=np.float32)
            valid_prev_mc = np.zeros_like(rho_t, dtype=np.float32)
            valid_next_mc = np.zeros_like(rho_t, dtype=np.float32)
            if idx > 0:
                rho_prev = _load_depthpro_invdepth(depth_pro_dir, prefix, idx - 1, eps)
                if rho_prev.shape != rho_t.shape:
                    raise ValueError(
                        f"DepthPro invdepth shape mismatch at frame {idx - 1}: "
                        f"got {rho_prev.shape}, expected {rho_t.shape}."
                    )
                u_prev = m_prev[..., 0].astype(np.float32)
                v_prev = m_prev[..., 1].astype(np.float32)
                vflag = m_prev[..., 2] > 0.5
                rho_prev_warp, warp_valid = _sample_map_bilinear(rho_prev, u_prev, v_prev, vflag)
                teacher_valid = warp_valid & np.isfinite(rho_t)
                r_warp_teacher = np.zeros_like(rho_t, dtype=np.float32)
                r_warp_teacher[teacher_valid] = np.abs(
                    rho_t[teacher_valid] - rho_prev_warp[teacher_valid]
                )
                rho_resid_prev_mc[teacher_valid] = np.abs(
                    rho_t[teacher_valid] - rho_prev_warp[teacher_valid]
                )
                valid_prev_mc[teacher_valid] = 1.0
            else:
                r_warp_teacher = np.zeros_like(rho_t, dtype=np.float32)
            if idx + 1 < n:
                rho_next = _load_depthpro_invdepth(depth_pro_dir, prefix, idx + 1, eps)
                if rho_next.shape != rho_t.shape:
                    raise ValueError(
                        f"DepthPro invdepth shape mismatch at frame {idx + 1}: "
                        f"got {rho_next.shape}, expected {rho_t.shape}."
                    )
                u_next = m_next[..., 0].astype(np.float32)
                v_next = m_next[..., 1].astype(np.float32)
                vflag_next = m_next[..., 2] > 0.5
                rho_next_warp, next_valid = _sample_map_bilinear(
                    rho_next,
                    u_next,
                    v_next,
                    vflag_next,
                )
                next_valid = next_valid & np.isfinite(rho_t)
                rho_resid_next_mc[next_valid] = np.abs(
                    rho_t[next_valid] - rho_next_warp[next_valid]
                )
                valid_next_mc[next_valid] = 1.0

            np.save(labels_dir / f"{prefix}_c_depth_{idx:06d}.npy", c_depth)
            np.save(labels_dir / f"{prefix}_c_covis_prev_{idx:06d}.npy", c_covis_prev)
            np.save(labels_dir / f"{prefix}_c_covis_next_{idx:06d}.npy", c_covis_next)
            np.save(labels_dir / f"{prefix}_c_covis_bi_{idx:06d}.npy", c_covis_bi)
            np.save(labels_dir / f"{prefix}_c_covis_{idx:06d}.npy", c_covis)
            np.save(labels_dir / f"{prefix}_covis_boundary_{idx:06d}.npy", b_covis)
            np.save(labels_dir / f"{prefix}_covis_dist_{idx:06d}.npy", d_covis)
            np.save(labels_dir / f"{prefix}_e_u_{idx:06d}.npy", E_u.astype(np.float32))
            np.save(labels_dir / f"{prefix}_m_eu_{idx:06d}.npy", m_eu.astype(np.float32))
            np.save(labels_dir / f"{prefix}_r_warp_teacher_{idx:06d}.npy", r_warp_teacher)
            np.save(mc_dir / f"{prefix}_rho_resid_prev_mc_{idx:06d}.npy", rho_resid_prev_mc)
            np.save(mc_dir / f"{prefix}_rho_resid_next_mc_{idx:06d}.npy", rho_resid_next_mc)
            np.save(mc_dir / f"{prefix}_valid_prev_mc_{idx:06d}.npy", valid_prev_mc)
            np.save(mc_dir / f"{prefix}_valid_next_mc_{idx:06d}.npy", valid_next_mc)

            if progress is not None:
                progress.update(1)
    finally:
        if owns_progress:
            if progress is not None:
                progress.close()

    u_scale_val = float(u_scale)
    np.save(meta_dir / f"{prefix}_u_scale.npy", np.array([u_scale_val], dtype=np.float32))


def main() -> None:
    args = parse_args()
    u_scale_value = resolve_u_scale_value(args.u_scale, args.u_scale_path)
    if u_scale_value is None:
        raise SystemExit(
            "u_scale is required; compute it once and pass --u-scale or --u-scale-path."
        )
    failures: List[Tuple[str, str]] = []
    total_sequences = 0
    roots = [Path(r) for r in args.roots]

    for root in roots:
        if not root.exists():
            failures.append((str(root), f"Root not found: {root}"))
            print(f"[error] Root not found: {root}")
            continue
        if (root / "image").is_dir():
            seq_dirs = [root]
        else:
            seq_dirs = [p for p in sorted(root.iterdir()) if p.is_dir() and (p / "image").is_dir()]
        if not seq_dirs:
            failures.append((str(root), f"No sequence dirs with image/ under {root}"))
            print(f"[error] No sequence dirs with image/ under {root}")
            continue

        seq_iter = tqdm(
            seq_dirs, desc=str(root), unit="seq", position=0, leave=True, dynamic_ncols=True
        )
        for seq_dir in seq_iter:
            seq_progress = tqdm(
                total=0,
                desc=seq_dir.name,
                unit="frame",
                position=1,
                leave=False,
                dynamic_ncols=True,
            )
            try:
                rgb_dir = seq_dir / "image"
                gt_depth_dir = seq_dir / "depth"
                missing_data = []
                if not rgb_dir.exists():
                    missing_data.append(str(rgb_dir))
                if not gt_depth_dir.exists():
                    missing_data.append(str(gt_depth_dir))
                if missing_data:
                    failures.append((str(seq_dir), f"Missing: {', '.join(missing_data)}"))
                    print(f"[error] {seq_dir}: missing {', '.join(missing_data)}")
                    continue

                depth_pro_dir = seq_dir / "depthpro"
                mcovis_dir = seq_dir / "geometry" / "masks"
                mprev_dir = seq_dir / "geometry" / "maps"
                intr_path = seq_dir / "K.npy"
                poses_path = seq_dir / "poses.npy"

                missing = []
                if not depth_pro_dir.exists():
                    missing.append(str(depth_pro_dir))
                if not mcovis_dir.exists():
                    missing.append(str(mcovis_dir))
                if not intr_path.exists():
                    missing.append(str(intr_path))
                if missing:
                    failures.append((str(seq_dir), f"Missing: {', '.join(missing)}"))
                    print(f"[error] {seq_dir}: missing {', '.join(missing)}")
                    continue
                total_sequences += 1

                mgt_dir = depth_pro_dir / "m_gt"
                if not mgt_dir.exists():
                    mgt_dir = None
                if not mprev_dir.exists():
                    mprev_dir = None

                K = load_intrinsics_file(intr_path)
                poses = load_poses_file(poses_path) if poses_path.exists() else None
                baseline = load_baseline(seq_dir / "baseline.txt", args.baseline_default)

                precompute_labels(
                    rgb_dir=rgb_dir,
                    depth_pro_dir=depth_pro_dir,
                    gt_depth_dir=gt_depth_dir,
                    mcovis_dir=mcovis_dir,
                    mprev_dir=mprev_dir,
                    mnext_dir=mprev_dir,
                    poses=poses,
                    out_dir=seq_dir / "confidence",
                    baseline=float(baseline),
                    prefix=args.prefix,
                    mgt_dir=mgt_dir,
                    K=K,
                    delta_u_tol=args.delta_u_tol,
                    lowres_factor=args.lowres_factor,
                    strictness_scale=args.strictness_scale,
                    eps=args.eps,
                    covis_band_px=args.covis_band_px,
                    covis_smooth_eps=args.covis_smooth_eps,
                    covis_depth_edge_quantile=args.covis_depth_edge_quantile,
                    u_scale=u_scale_value,
                    eu_clip_pct=args.eu_clip_pct,
                    eu_clip_max_samples=args.eu_clip_max_samples,
                    progress=seq_progress,
                    progress_desc=f"{seq_dir.name}: labels",
                )
            except Exception as exc:  # noqa: BLE001
                failures.append((str(seq_dir), repr(exc)))
                print(f"[error] {seq_dir}: {exc}")
            finally:
                seq_progress.close()

    if failures:
        print(f"Finished with {len(failures)} failures (showing up to 20):")
        for name, err in failures[:20]:
            print(f"  - {name}: {err}")
        raise SystemExit(1)

    print(f"Finished preprocessing {total_sequences} sequences under {len(roots)} root(s)")


if __name__ == "__main__":
    main()
