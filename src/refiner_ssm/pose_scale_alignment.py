from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class PoseScaleAlignmentConfig:
    enabled: bool = True
    align_external_poses: bool = False
    conf_depth_min: float = 0.7
    covis_min: float = 0.7
    static_quantile: float = 0.5
    min_static_pixels: int = 128
    scale_min: float = 0.25
    scale_max: float = 4.0
    search_radius_log: float = 0.7
    num_candidates: int = 9


def pose_vec_to_matrix_np(pose_vec: np.ndarray) -> np.ndarray:
    if pose_vec.shape != (6,):
        raise ValueError(f"Expected pose vector shape (6,), got {pose_vec.shape}.")
    tx, ty, tz, rx, ry, rz = pose_vec.astype(np.float32)
    theta = float(np.linalg.norm([rx, ry, rz]))
    if theta < 1e-8:
        rot = np.eye(3, dtype=np.float32)
    else:
        axis = np.array([rx, ry, rz], dtype=np.float32) / theta
        ax, ay, az = axis
        skew = np.array(
            [[0.0, -az, ay], [az, 0.0, -ax], [-ay, ax, 0.0]],
            dtype=np.float32,
        )
        eye3 = np.eye(3, dtype=np.float32)
        rot = eye3 + np.sin(theta) * skew + (1.0 - np.cos(theta)) * (skew @ skew)
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = rot
    T[:3, 3] = np.array([tx, ty, tz], dtype=np.float32)
    return T


def forward_warp_rho_np(
    rho_prev: np.ndarray,
    depth_prev: np.ndarray,
    T_prev_to_curr: np.ndarray,
    K: np.ndarray,
    *,
    occlusion_tol: float,
    min_depth: float,
    return_flow: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    height, width = depth_prev.shape
    u, v = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    ones = np.ones_like(u)
    pix = np.stack([u, v, ones], axis=0).reshape(3, -1)
    K_inv = np.linalg.inv(K)
    valid = np.isfinite(depth_prev) & (depth_prev > min_depth)
    z = np.where(valid, depth_prev, 0.0).reshape(-1)
    xyz_prev = (K_inv @ pix) * z.reshape(1, -1)

    R = T_prev_to_curr[:3, :3]
    t = T_prev_to_curr[:3, 3:4]
    xyz_curr = R @ xyz_prev + t
    z_curr = xyz_curr[2]
    valid_z = np.isfinite(z_curr) & (z_curr > min_depth)

    x = xyz_curr[0] / (z_curr + 1e-8)
    y = xyz_curr[1] / (z_curr + 1e-8)
    u_proj = K[0, 0] * x + K[0, 2]
    v_proj = K[1, 1] * y + K[1, 2]

    valid_proj = np.isfinite(u_proj) & np.isfinite(v_proj)
    in_bounds_float = (
        valid_proj
        & (u_proj >= 0.0)
        & (u_proj <= (width - 1))
        & (v_proj >= 0.0)
        & (v_proj <= (height - 1))
    )
    u_int = np.full(u_proj.shape, -1, dtype=np.int32)
    v_int = np.full(v_proj.shape, -1, dtype=np.int32)
    if np.any(in_bounds_float):
        u_int[in_bounds_float] = np.round(u_proj[in_bounds_float]).astype(np.int32)
        v_int[in_bounds_float] = np.round(v_proj[in_bounds_float]).astype(np.int32)
    in_bounds_int = (u_int >= 0) & (u_int < width) & (v_int >= 0) & (v_int < height)
    keep = valid.reshape(-1) & valid_z & in_bounds_float & in_bounds_int

    if not np.any(keep):
        zeros = np.zeros_like(rho_prev, dtype=np.float32)
        return zeros, np.zeros_like(rho_prev, dtype=np.uint8), (zeros if return_flow else None)

    idx = v_int[keep] * width + u_int[keep]
    z_keep = z_curr[keep]
    rho_keep = rho_prev.reshape(-1)[keep]

    min_z = np.full(height * width, np.inf, dtype=np.float32)
    np.minimum.at(min_z, idx, z_keep)
    visible = z_keep <= (min_z[idx] + occlusion_tol)

    out = np.zeros(height * width, dtype=np.float32)
    np.maximum.at(out, idx[visible], rho_keep[visible])
    mask = np.zeros(height * width, dtype=np.uint8)
    mask[idx[visible]] = 1

    flow_map: Optional[np.ndarray] = None
    if return_flow:
        u_src = u.reshape(-1)[keep]
        v_src = v.reshape(-1)[keep]
        flow_keep = np.sqrt((u_proj[keep] - u_src) ** 2 + (v_proj[keep] - v_src) ** 2)
        flow = np.zeros(height * width, dtype=np.float32)
        np.maximum.at(flow, idx[visible], flow_keep[visible].astype(np.float32, copy=False))
        flow_map = flow.reshape(height, width)

    return out.reshape(height, width), mask.reshape(height, width), flow_map


def _median_or_default(values: np.ndarray, *, default: float) -> float:
    if values.size == 0:
        return default
    med = float(np.median(values))
    if not np.isfinite(med):
        return default
    return med


def _quantile_or_default(values: np.ndarray, q: float, *, default: float) -> float:
    if values.size == 0:
        return default
    out = float(np.quantile(values, q))
    if not np.isfinite(out):
        return default
    return out


def align_pose_translation_scale_np(
    *,
    rho_prev: np.ndarray,
    rho_curr: np.ndarray,
    depth_prev: np.ndarray,
    T_raw: np.ndarray,
    K: np.ndarray,
    c_depth: np.ndarray,
    c_covis_sharp: np.ndarray,
    cfg: PoseScaleAlignmentConfig,
    occlusion_tol: float,
    min_depth: float,
) -> Tuple[np.ndarray, float, np.ndarray]:
    rho_warp_raw, warp_mask_raw, flow_raw = forward_warp_rho_np(
        rho_prev,
        depth_prev,
        T_raw,
        K,
        occlusion_tol=occlusion_tol,
        min_depth=min_depth,
        return_flow=True,
    )
    if flow_raw is None:
        flow_raw = np.zeros_like(rho_prev, dtype=np.float32)
    r_warp_raw = np.abs(rho_curr - rho_warp_raw).astype(np.float32)
    r_warp_raw = np.where(warp_mask_raw > 0, r_warp_raw, 0.0).astype(np.float32)

    if not cfg.enabled:
        return T_raw, 1.0, r_warp_raw

    static = (
        (warp_mask_raw > 0)
        & (c_depth >= cfg.conf_depth_min)
        & (c_covis_sharp >= cfg.covis_min)
    )
    q = float(np.clip(cfg.static_quantile, 0.05, 0.95))
    if np.any(static):
        r_thr = _quantile_or_default(r_warp_raw[static], q, default=0.0)
        f_thr = _quantile_or_default(flow_raw[static], q, default=0.0)
        static = static & (r_warp_raw <= max(r_thr, 1e-8)) & (flow_raw <= max(f_thr, 1e-8))
    if int(static.sum()) < max(1, int(cfg.min_static_pixels)):
        return T_raw, 1.0, r_warp_raw

    t_raw = T_raw[:3, 3].astype(np.float32)
    t_norm = float(np.linalg.norm(t_raw))
    if not np.isfinite(t_norm) or t_norm < 1e-8:
        return T_raw, 1.0, r_warp_raw

    f_eff = float(0.5 * (K[0, 0] + K[1, 1]))
    f_eff = max(f_eff, 1e-6)
    implied_inv = flow_raw[static] / (f_eff * t_norm + 1e-8)
    observed_inv = r_warp_raw[static]
    implied_med = _median_or_default(implied_inv[implied_inv > 0], default=1.0)
    observed_med = _median_or_default(observed_inv[observed_inv > 0], default=implied_med)
    s0 = observed_med / max(implied_med, 1e-8)
    if not np.isfinite(s0) or s0 <= 0.0:
        s0 = 1.0
    s0 = float(np.clip(s0, cfg.scale_min, cfg.scale_max))

    num = max(3, int(cfg.num_candidates))
    center = np.log(max(s0, 1e-6))
    span = float(max(cfg.search_radius_log, 0.0))
    candidates = np.exp(np.linspace(center - span, center + span, num)).astype(np.float32)
    candidates = np.clip(candidates, cfg.scale_min, cfg.scale_max)
    candidates = np.unique(np.concatenate([candidates, np.array([1.0, s0], dtype=np.float32)]))

    best_scale = 1.0
    best_obj = _median_or_default(r_warp_raw[static], default=np.inf)
    best_r = r_warp_raw
    for scale in candidates.tolist():
        T_try = T_raw.copy()
        T_try[:3, 3] = t_raw * float(scale)
        rho_warp_try, mask_try, _ = forward_warp_rho_np(
            rho_prev,
            depth_prev,
            T_try,
            K,
            occlusion_tol=occlusion_tol,
            min_depth=min_depth,
            return_flow=False,
        )
        r_try = np.abs(rho_curr - rho_warp_try).astype(np.float32)
        r_try = np.where(mask_try > 0, r_try, 0.0).astype(np.float32)
        valid = static & (mask_try > 0)
        if int(valid.sum()) < max(8, int(cfg.min_static_pixels // 4)):
            continue
        obj = _median_or_default(r_try[valid], default=np.inf)
        if obj < best_obj:
            best_obj = obj
            best_scale = float(scale)
            best_r = r_try

    T_aligned = T_raw.copy()
    T_aligned[:3, 3] = t_raw * best_scale
    return T_aligned, best_scale, best_r


def scaled_pose_vec_np(pose_vec: np.ndarray, scale: float) -> np.ndarray:
    if pose_vec.shape != (6,):
        raise ValueError(f"Expected pose vector shape (6,), got {pose_vec.shape}.")
    out = pose_vec.astype(np.float32, copy=True)
    out[:3] *= float(scale)
    return out
