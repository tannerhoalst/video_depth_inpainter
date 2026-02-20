"""Precompute upgraded confidence labels and MC artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from tqdm import tqdm

_DEPTH_EXTS: Tuple[str, ...] = (".npy", ".npz", ".png")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Precompute upgraded confidence supervision labels.")
    p.add_argument(
        "--root",
        "--roots",
        dest="roots",
        type=Path,
        nargs="+",
        required=True,
        help="Prepared dataset root(s) containing per-sequence folders.",
    )
    p.add_argument("--prefix", default="mono")
    p.add_argument("--eps-u", type=float, default=1e-2)
    p.add_argument("--eps-m", type=float, default=1e-3)
    p.add_argument("--eps-d", type=float, default=1e-6)
    p.add_argument("--eps", type=float, default=1e-8)
    p.add_argument("--e-u-cap", type=float, default=35.0)
    p.add_argument("--delta-u-tol", type=float, default=1.5)
    p.add_argument("--delta-rel-tol", type=float, default=0.1)
    p.add_argument("--covis-band-px", type=float, default=8.0)
    p.add_argument("--covis-smooth-eps", type=float, default=0.02)
    p.add_argument("--covis-depth-edge-quantile", type=float, default=0.9)
    p.add_argument(
        "--u-scale",
        type=float,
        default=None,
        help="Optional fixed u_scale (otherwise estimated as sequence P95(E_u)).",
    )
    p.add_argument(
        "--m-scale",
        type=float,
        default=None,
        help="Optional fixed m_scale (otherwise estimated as sequence P95(E_rel)).",
    )
    return p.parse_args()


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
    return np.asarray(Image.open(path), dtype=np.float32)


def load_intrinsics_file(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Intrinsics file not found: {path}")
    K = np.load(path)
    if isinstance(K, np.lib.npyio.NpzFile):
        K = K[list(K.files)[0]]
    if K.ndim == 3 and K.shape[0] == 1:
        K = K[0]
    if K.shape != (3, 3):
        raise ValueError(f"Expected intrinsics 3x3, got {K.shape} from {path}")
    return K.astype(np.float32)


def load_poses_file(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Poses file not found: {path}")
    if path.suffix.lower() in {".npy", ".npz"}:
        poses = np.load(path)
        if isinstance(poses, np.lib.npyio.NpzFile):
            poses = poses[list(poses.files)[0]]
    else:
        mats: List[np.ndarray] = []
        for line in path.read_text().splitlines():
            vals = [float(v) for v in line.split()]
            if len(vals) == 16:
                mat = np.asarray(vals, dtype=np.float32).reshape(4, 4)
            elif len(vals) == 12:
                mat = np.asarray(vals, dtype=np.float32).reshape(3, 4)
                mat = np.vstack([mat, np.array([0, 0, 0, 1], dtype=np.float32)])
            else:
                raise ValueError(f"Unsupported pose row with {len(vals)} values in {path}")
            mats.append(mat)
        poses = np.stack(mats, axis=0)
    poses = poses.astype(np.float32)
    if poses.ndim == 2 and poses.shape == (4, 4):
        poses = poses[None]
    if poses.ndim == 3 and poses.shape[1:] == (3, 4):
        pad = np.array([0, 0, 0, 1], dtype=np.float32).reshape(1, 1, 4)
        poses = np.concatenate([poses, np.repeat(pad, poses.shape[0], axis=0)], axis=1)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4):
        raise ValueError(f"Expected poses shaped (N,4,4), got {poses.shape} from {path}")
    return poses


def _resolve_gt_depth_path(gt_depth_dir: Path, rgb_path: Path, idx: int, prefix: str) -> Path:
    stem = rgb_path.stem
    names = [
        stem,
        f"{idx:06d}",
        f"{prefix}_depth_{idx:06d}",
        f"{prefix}_depth_{stem}",
    ]
    uniq: List[str] = []
    for name in names:
        if name not in uniq:
            uniq.append(name)
    candidates = [gt_depth_dir / f"{name}{ext}" for name in uniq for ext in _DEPTH_EXTS]
    for cand in candidates:
        if cand.exists():
            return cand
    tried = ", ".join(p.name for p in candidates)
    raise FileNotFoundError(f"Missing GT depth for frame {idx} in {gt_depth_dir}. Tried: {tried}")


def _load_depth_pair(
    depth_pro_dir: Path,
    gt_depth_dir: Path,
    rgb_path: Path,
    idx: int,
    prefix: str,
) -> Tuple[np.ndarray, np.ndarray]:
    dp_path = depth_pro_dir / f"{prefix}_depth_{idx:06d}.npy"
    if not dp_path.exists():
        raise FileNotFoundError(f"Missing DepthPro depth: {dp_path}")
    gt_path = _resolve_gt_depth_path(gt_depth_dir, rgb_path, idx, prefix)
    return load_depth(dp_path), load_depth(gt_path)


def _load_invdepth(depth_pro_dir: Path, prefix: str, idx: int, eps: float) -> np.ndarray:
    inv_path = depth_pro_dir / "invdepth" / f"{prefix}_invdepth_{idx:06d}.npy"
    if inv_path.exists():
        inv = np.load(inv_path).astype(np.float32)
        if inv.ndim != 2:
            raise ValueError(f"DepthPro invdepth must be HxW, got {inv.shape} at {inv_path}.")
        return inv
    depth = load_depth(depth_pro_dir / f"{prefix}_depth_{idx:06d}.npy")
    inv = np.zeros_like(depth, dtype=np.float32)
    valid = np.isfinite(depth) & (depth > 0.0)
    inv[valid] = 1.0 / (depth[valid] + eps)
    return inv


def _compute_rel(curr_twc: np.ndarray, nbr_twc: np.ndarray) -> np.ndarray:
    return np.linalg.inv(nbr_twc) @ curr_twc


def _project_depth_under_transform(
    depth: np.ndarray,
    K: np.ndarray,
    T_curr_to_nbr: np.ndarray,
    *,
    min_depth: float = 1e-4,
    eps: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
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
    xyz = np.stack([x, y, z_safe], axis=-1).reshape(-1, 3).T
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
    u_gt, v_gt, in_gt = _project_depth_under_transform(depth_gt, K, T_curr_to_nbr, eps=eps)
    u_pro, v_pro, in_pro = _project_depth_under_transform(depth_pro, K, T_curr_to_nbr, eps=eps)
    e_raw = np.sqrt((u_pro - u_gt) ** 2 + (v_pro - v_gt) ** 2).astype(np.float32)
    return e_raw, in_gt, in_pro


def _sample_map_bilinear(
    image: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    H, W = image.shape
    out = np.zeros_like(image, dtype=np.float32)
    out_valid = np.zeros_like(valid, dtype=bool)
    if not np.any(valid):
        return out, out_valid
    u_valid = u[valid]
    v_valid = v[valid]
    u0 = np.floor(u_valid).astype(np.int32)
    v0 = np.floor(v_valid).astype(np.int32)
    u1 = np.clip(u0 + 1, 0, W - 1)
    v1 = np.clip(v0 + 1, 0, H - 1)
    inside = (u0 >= 0) & (v0 >= 0) & (u0 < W) & (v0 < H)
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
    dx = np.zeros_like(rho)
    dy = np.zeros_like(rho)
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
    has_transition = bool(np.any(mask_bool) and np.any(~mask_bool))
    boundary = (
        mask_bool ^ ndi.binary_erosion(mask_bool) if has_transition else np.zeros_like(mask_bool)
    )
    if depth is not None and depth_edge_quantile > 0 and has_transition:
        boundary |= _depth_edge_mask(depth, m_gt, depth_edge_quantile, eps)
    if np.any(boundary):
        dist = np.asarray(ndi.distance_transform_edt(~boundary), dtype=np.float32)
    else:
        dist = np.full_like(mask, fill_value=max(mask.shape), dtype=np.float32)

    if band_px > 0 and np.any(boundary):
        signed = dist * (mask_bool.astype(np.float32) * 2.0 - 1.0)
        scaled = np.clip(signed / float(band_px), -1.0, 1.0)
        c_covis = (0.5 + 0.5 * scaled).astype(np.float32)
    elif smooth_eps > 0:
        c_covis = mask.astype(np.float32)
        c_covis = c_covis * (1.0 - 2.0 * smooth_eps) + smooth_eps
    else:
        c_covis = mask.astype(np.float32)

    if band_px > 0:
        b_covis = (dist <= float(band_px)).astype(np.float32)
    else:
        b_covis = boundary.astype(np.float32)
    return c_covis, b_covis, dist


def _p95(values: List[np.ndarray], default: float) -> float:
    if not values:
        return float(default)
    cat = np.concatenate(values).astype(np.float32)
    if cat.size == 0:
        return float(default)
    return float(np.quantile(cat, 0.95))


def _safe_log_error(x: np.ndarray, eps: float) -> np.ndarray:
    return np.log(np.maximum(x, 0.0) + eps).astype(np.float32)


def precompute_labels_for_sequence(
    *,
    seq_dir: Path,
    prefix: str,
    eps: float,
    eps_u: float,
    eps_m: float,
    eps_d: float,
    e_u_cap: float,
    delta_u_tol: float,
    delta_rel_tol: float,
    covis_band_px: float,
    covis_smooth_eps: float,
    covis_depth_edge_quantile: float,
    fixed_u_scale: Optional[float],
    fixed_m_scale: Optional[float],
) -> None:
    rgb_dir = seq_dir / "image"
    gt_depth_dir = seq_dir / "depth"
    depth_pro_dir = seq_dir / "depthpro"
    maps_dir = seq_dir / "geometry" / "maps"
    mgt_dir = depth_pro_dir / "m_gt"
    K = load_intrinsics_file(seq_dir / "K.npy")
    poses = load_poses_file(seq_dir / "poses.npy")

    labels_dir = seq_dir / "confidence" / "labels"
    mc_dir = seq_dir / "confidence" / "mc"
    meta_dir = seq_dir / "confidence" / "meta"
    labels_dir.mkdir(parents=True, exist_ok=True)
    mc_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    rgb_paths = list_rgb(rgb_dir)
    n = len(rgb_paths)
    if poses.shape[0] < n:
        raise ValueError(f"Poses count {poses.shape[0]} < frame count {n}")

    u_values: List[np.ndarray] = []
    m_values: List[np.ndarray] = []

    frame_iter = tqdm(
        range(n),
        desc=f"{seq_dir.name}: labels",
        unit="frame",
        leave=False,
        dynamic_ncols=True,
    )
    for idx in frame_iter:
        depth_pro, depth_gt = _load_depth_pair(
            depth_pro_dir,
            gt_depth_dir,
            rgb_paths[idx],
            idx,
            prefix,
        )
        if depth_pro.shape != depth_gt.shape:
            raise ValueError(
                "Depth shape mismatch at frame "
                f"{idx}: depthpro={depth_pro.shape}, gt={depth_gt.shape}"
            )

        m_gt_path = mgt_dir / f"{prefix}_m_gt_{idx:06d}.npy"
        if m_gt_path.exists():
            m_gt = np.load(m_gt_path).astype(np.float32)
        else:
            m_gt = (np.isfinite(depth_gt) & (depth_gt > 0.0)).astype(np.float32)

        m_prev = np.load(maps_dir / f"{prefix}_M_prev_{idx:06d}.npy").astype(np.float32)
        m_next = np.load(maps_dir / f"{prefix}_M_next_{idx:06d}.npy").astype(np.float32)
        if m_prev.shape[:2] != depth_gt.shape or m_next.shape[:2] != depth_gt.shape:
            raise ValueError("Geometry map shape mismatch with depth shape.")

        e_prev_clip = np.zeros_like(depth_gt, dtype=np.float32)
        e_next_clip = np.zeros_like(depth_gt, dtype=np.float32)
        valid_prev = np.zeros_like(depth_gt, dtype=bool)
        valid_next = np.zeros_like(depth_gt, dtype=bool)

        if idx > 0:
            T_curr_to_prev = _compute_rel(poses[idx], poses[idx - 1])
            e_prev_raw, in_gt_prev, in_pro_prev = _compute_directional_eu_raw(
                depth_gt=depth_gt,
                depth_pro=depth_pro,
                K=K,
                T_curr_to_nbr=T_curr_to_prev,
                eps=eps,
            )
            valid_prev = (m_prev[..., 2] > 0.5) & in_gt_prev & in_pro_prev & (m_gt > 0.5)
            e_prev_clip = np.minimum(e_prev_raw, float(e_u_cap)).astype(np.float32)

        if idx + 1 < n:
            T_curr_to_next = _compute_rel(poses[idx], poses[idx + 1])
            e_next_raw, in_gt_next, in_pro_next = _compute_directional_eu_raw(
                depth_gt=depth_gt,
                depth_pro=depth_pro,
                K=K,
                T_curr_to_nbr=T_curr_to_next,
                eps=eps,
            )
            valid_next = (m_next[..., 2] > 0.5) & in_gt_next & in_pro_next & (m_gt > 0.5)
            e_next_clip = np.minimum(e_next_raw, float(e_u_cap)).astype(np.float32)

        valid_temporal = valid_prev | valid_next
        e_prev_eff = np.where(valid_prev, e_prev_clip, np.float32(np.inf))
        e_next_eff = np.where(valid_next, e_next_clip, np.float32(np.inf))
        e_u = np.minimum(e_prev_eff, e_next_eff).astype(np.float32)
        e_u = np.where(valid_temporal, e_u, 0.0).astype(np.float32)
        y_u = np.where(valid_temporal, _safe_log_error(e_u, eps_u), 0.0).astype(np.float32)
        m_eu = valid_temporal.astype(np.float32)

        valid_depth = (
            np.isfinite(depth_pro)
            & (depth_pro > 0.0)
            & np.isfinite(depth_gt)
            & (depth_gt > 0.0)
        )
        e_rel = np.zeros_like(depth_gt, dtype=np.float32)
        e_rel[valid_depth] = np.abs(
            np.log(depth_pro[valid_depth] + eps_d) - np.log(depth_gt[valid_depth] + eps_d)
        ).astype(np.float32)
        y_m = np.where(m_gt > 0.5, _safe_log_error(e_rel, eps_m), 0.0).astype(np.float32)

        covis_prev, _, _ = compute_covis_targets(
            m_prev[..., 2],
            covis_band_px,
            covis_smooth_eps,
            depth_gt,
            m_gt,
            covis_depth_edge_quantile,
            eps,
        )
        covis_next, _, _ = compute_covis_targets(
            m_next[..., 2],
            covis_band_px,
            covis_smooth_eps,
            depth_gt,
            m_gt,
            covis_depth_edge_quantile,
            eps,
        )
        _, b_covis, d_covis = compute_covis_targets(
            np.maximum(m_prev[..., 2], m_next[..., 2]),
            covis_band_px,
            covis_smooth_eps,
            depth_gt,
            m_gt,
            covis_depth_edge_quantile,
            eps,
        )

        rho_t = _load_invdepth(depth_pro_dir, prefix, idx, eps)
        rho_resid_prev_filled = np.ones_like(rho_t, dtype=np.float32)
        rho_resid_next_filled = np.ones_like(rho_t, dtype=np.float32)
        mc_valid_prev = np.zeros_like(rho_t, dtype=np.float32)
        mc_valid_next = np.zeros_like(rho_t, dtype=np.float32)

        if idx > 0:
            rho_prev = _load_invdepth(depth_pro_dir, prefix, idx - 1, eps)
            rho_prev_warp, warp_valid_prev = _sample_map_bilinear(
                rho_prev,
                m_prev[..., 0].astype(np.float32),
                m_prev[..., 1].astype(np.float32),
                m_prev[..., 2] > 0.5,
            )
            valid_prev_mc = warp_valid_prev & np.isfinite(rho_t)
            mc_valid_prev[valid_prev_mc] = 1.0
            rho_resid_prev_filled[valid_prev_mc] = np.abs(
                rho_t[valid_prev_mc] - rho_prev_warp[valid_prev_mc]
            )

        if idx + 1 < n:
            rho_next = _load_invdepth(depth_pro_dir, prefix, idx + 1, eps)
            rho_next_warp, warp_valid_next = _sample_map_bilinear(
                rho_next,
                m_next[..., 0].astype(np.float32),
                m_next[..., 1].astype(np.float32),
                m_next[..., 2] > 0.5,
            )
            valid_next_mc = warp_valid_next & np.isfinite(rho_t)
            mc_valid_next[valid_next_mc] = 1.0
            rho_resid_next_filled[valid_next_mc] = np.abs(
                rho_t[valid_next_mc] - rho_next_warp[valid_next_mc]
            )

        np.save(labels_dir / f"{prefix}_c_covis_prev_{idx:06d}.npy", covis_prev.astype(np.float32))
        np.save(labels_dir / f"{prefix}_c_covis_next_{idx:06d}.npy", covis_next.astype(np.float32))
        np.save(labels_dir / f"{prefix}_covis_boundary_{idx:06d}.npy", b_covis.astype(np.float32))
        np.save(labels_dir / f"{prefix}_covis_dist_{idx:06d}.npy", d_covis.astype(np.float32))
        np.save(labels_dir / f"{prefix}_e_u_{idx:06d}.npy", e_u.astype(np.float32))
        np.save(labels_dir / f"{prefix}_y_u_{idx:06d}.npy", y_u.astype(np.float32))
        np.save(labels_dir / f"{prefix}_m_eu_{idx:06d}.npy", m_eu.astype(np.float32))
        np.save(labels_dir / f"{prefix}_e_rel_{idx:06d}.npy", e_rel.astype(np.float32))
        np.save(labels_dir / f"{prefix}_y_m_{idx:06d}.npy", y_m.astype(np.float32))
        np.save(labels_dir / f"{prefix}_valid_prev_{idx:06d}.npy", valid_prev.astype(np.float32))
        np.save(labels_dir / f"{prefix}_valid_next_{idx:06d}.npy", valid_next.astype(np.float32))
        np.save(
            labels_dir / f"{prefix}_valid_temporal_{idx:06d}.npy",
            valid_temporal.astype(np.float32),
        )

        np.save(
            mc_dir / f"{prefix}_rho_resid_prev_filled_{idx:06d}.npy",
            rho_resid_prev_filled.astype(np.float32),
        )
        np.save(
            mc_dir / f"{prefix}_rho_resid_next_filled_{idx:06d}.npy",
            rho_resid_next_filled.astype(np.float32),
        )
        np.save(mc_dir / f"{prefix}_mc_valid_prev_{idx:06d}.npy", mc_valid_prev.astype(np.float32))
        np.save(mc_dir / f"{prefix}_mc_valid_next_{idx:06d}.npy", mc_valid_next.astype(np.float32))

        if np.any(m_eu > 0.5):
            u_values.append(e_u[m_eu > 0.5].astype(np.float32))
        if np.any(m_gt > 0.5):
            m_values.append(e_rel[m_gt > 0.5].astype(np.float32))

    u_scale = float(fixed_u_scale) if fixed_u_scale is not None else _p95(u_values, default=1.0)
    m_scale = float(fixed_m_scale) if fixed_m_scale is not None else _p95(m_values, default=1.0)
    np.save(meta_dir / f"{prefix}_u_scale.npy", np.array([u_scale], dtype=np.float32))
    np.save(meta_dir / f"{prefix}_m_scale.npy", np.array([m_scale], dtype=np.float32))
    np.save(meta_dir / f"{prefix}_e_u_cap.npy", np.array([float(e_u_cap)], dtype=np.float32))
    np.save(
        meta_dir / f"{prefix}_delta_u_tol.npy",
        np.array([float(delta_u_tol)], dtype=np.float32),
    )
    np.save(
        meta_dir / f"{prefix}_delta_rel_tol.npy",
        np.array([float(delta_rel_tol)], dtype=np.float32),
    )


def _iter_sequences(root: Path) -> List[Path]:
    if (root / "image").is_dir():
        return [root]
    return [p for p in sorted(root.iterdir()) if p.is_dir() and (p / "image").is_dir()]


def main() -> None:
    args = parse_args()
    failures: List[Tuple[str, str]] = []
    total_sequences = 0

    for root in [Path(r) for r in args.roots]:
        if not root.exists():
            failures.append((str(root), f"Root not found: {root}"))
            print(f"[error] Root not found: {root}")
            continue
        seq_dirs = _iter_sequences(root)
        if not seq_dirs:
            failures.append((str(root), f"No sequence dirs with image/ under {root}"))
            print(f"[error] No sequence dirs with image/ under {root}")
            continue

        for seq_dir in tqdm(seq_dirs, desc=str(root), unit="seq", dynamic_ncols=True):
            try:
                required = [
                    seq_dir / "image",
                    seq_dir / "depth",
                    seq_dir / "depthpro",
                    seq_dir / "geometry" / "maps",
                    seq_dir / "K.npy",
                    seq_dir / "poses.npy",
                ]
                missing = [str(p) for p in required if not p.exists()]
                if missing:
                    raise FileNotFoundError(f"Missing required artifacts: {', '.join(missing)}")
                precompute_labels_for_sequence(
                    seq_dir=seq_dir,
                    prefix=args.prefix,
                    eps=float(args.eps),
                    eps_u=float(args.eps_u),
                    eps_m=float(args.eps_m),
                    eps_d=float(args.eps_d),
                    e_u_cap=float(args.e_u_cap),
                    delta_u_tol=float(args.delta_u_tol),
                    delta_rel_tol=float(args.delta_rel_tol),
                    covis_band_px=float(args.covis_band_px),
                    covis_smooth_eps=float(args.covis_smooth_eps),
                    covis_depth_edge_quantile=float(args.covis_depth_edge_quantile),
                    fixed_u_scale=args.u_scale,
                    fixed_m_scale=args.m_scale,
                )
                total_sequences += 1
            except Exception as exc:  # noqa: BLE001
                failures.append((str(seq_dir), repr(exc)))
                print(f"[error] {seq_dir}: {exc}")

    if failures:
        print(f"Finished with {len(failures)} failures (showing up to 20):")
        for name, err in failures[:20]:
            print(f"  - {name}: {err}")
        raise SystemExit(1)
    print(f"Finished preprocessing {total_sequences} sequences.")


if __name__ == "__main__":
    main()
