from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
from torch import Tensor
from torch.nn import functional as F

from .geometry import forward_warp, relative_transform


@dataclass
class SSMLossConfig:
    lambda_identity: float = 0.0
    lambda_gt: float = 1.0
    lambda_temp: float = 1.0
    lambda_flicker: float = 1.0
    lambda_anchor: float = 1.0
    lambda_mv: float = 0.0
    lambda_drift: float = 0.1
    lambda_smooth: float = 0.1
    lambda_dyn_spatial: float = 0.0
    lambda_edge_align: float = 0.1
    lambda_edge_static: float = 0.05
    tau_warp: float = 0.02
    beta: float = 0.5
    gamma: float = 0.5
    w_max: float = 2.0
    eta_dyn: float = 0.1
    m_dyn_tau: float = 1.0
    m_dyn_k: float = 8.0
    m_dyn_quantile: float = 0.95
    r_warp_cap_quantile: float = 0.95
    drift_delta: int = 16
    drift_trim: float = 0.05
    smooth_alpha: float = 10.0
    dyn_spatial_alpha: float = 0.0
    flat_tau: float = 0.03
    edge_tau: float = 0.05
    edge_delta_tau: float = 0.02
    use_huber: bool = False
    huber_delta: float = 0.1
    anchor_tau_m: float = 0.25
    anchor_w_min: float = 0.05
    drift_support_tau: float = 0.2
    drift_dyn_tau: float = 0.3
    occlusion_tol: float = 0.01
    min_depth: float = 1e-4


def _masked_mean(x: Tensor, mask: Optional[Tensor]) -> Tensor:
    if mask is None:
        return x.mean()
    mask = mask.to(dtype=x.dtype)
    denom = mask.sum().clamp_min(1.0)
    return (x * mask).sum() / denom


def _masked_reduce_min(
    a: Tensor,
    b: Tensor,
    valid_a: Tensor,
    valid_b: Tensor,
) -> Tuple[Tensor, Tensor]:
    valid_a_b = valid_a > 0
    valid_b_b = valid_b > 0
    both = valid_a_b & valid_b_b
    only_a = valid_a_b & (~valid_b_b)
    only_b = valid_b_b & (~valid_a_b)
    valid = (valid_a_b | valid_b_b).to(dtype=a.dtype)

    out = torch.zeros_like(a)
    out = torch.where(both, torch.minimum(a, b), out)
    out = torch.where(only_a, a, out)
    out = torch.where(only_b, b, out)
    return out, valid


def _huber(x: Tensor, delta: float) -> Tensor:
    abs_x = x.abs()
    quad = torch.clamp(abs_x, max=delta)
    lin = abs_x - quad
    return 0.5 * quad * quad + delta * lin


def _grad_mag(x: Tensor) -> Tensor:
    dx = x[..., :, 1:] - x[..., :, :-1]
    dy = x[..., 1:, :] - x[..., :-1, :]
    dx = F.pad(dx, (0, 1, 0, 0))
    dy = F.pad(dy, (0, 0, 0, 1))
    return torch.sqrt(dx * dx + dy * dy + 1e-6)


def _trimmed_mean(values: Tensor, trim: float) -> Tensor:
    if values.numel() == 0:
        return values.new_tensor(0.0)
    if trim <= 0.0 or values.numel() < 2:
        return values.mean()
    trim = min(float(trim), 0.49)
    vals = values.float()
    lower = torch.quantile(vals, trim)
    upper = torch.quantile(vals, 1.0 - trim)
    keep = (vals >= lower) & (vals <= upper)
    if keep.sum() == 0:
        return values.mean()
    return values[keep].mean()


def _trimmed_mean_batch(x: Tensor, mask: Optional[Tensor], trim: float) -> Tensor:
    bsz = x.shape[0]
    means = []
    for b in range(bsz):
        if mask is None:
            values = x[b].reshape(-1)
        else:
            values = x[b][mask[b] > 0]
        means.append(_trimmed_mean(values, trim))
    return torch.stack(means, dim=0)


def _luma_from_rgb(rgb: Tensor) -> Tensor:
    if rgb.shape[2] != 3:
        raise ValueError("Expected rgb shaped (B,T,3,H,W).")
    r = rgb[:, :, 0]
    g = rgb[:, :, 1]
    b = rgb[:, :, 2]
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _strip_channel(x: Optional[Tensor], *, name: str = "tensor") -> Optional[Tensor]:
    if x is None:
        return None
    if x.ndim == 5 and x.shape[2] == 1:
        return x[:, :, 0]
    if x.ndim == 4:
        return x
    if x.ndim == 5:
        raise ValueError(
            f"{name} must have exactly one channel when 5D, got shape {tuple(x.shape)}."
        )
    raise ValueError(
        f"{name} must be shaped (B,T,H,W) or (B,T,1,H,W), got {tuple(x.shape)}."
    )


def _upsample_weight(x: Optional[Tensor], size: Tuple[int, int]) -> Optional[Tensor]:
    if x is None:
        return None
    x = _strip_channel(x, name="weight")
    if x is None:
        return None
    height, width = size
    if x.shape[-2:] == (height, width):
        return x
    bsz, time, height_in, width_in = x.shape
    x = x.reshape(bsz * time, 1, height_in, width_in)
    x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
    return x.reshape(bsz, time, height, width)


def _quantile_bt(x: Tensor, q: float) -> Tensor:
    q = float(max(0.0, min(1.0, q)))
    bsz, time, _, _ = x.shape
    flat = x.reshape(bsz, time, -1)
    qv = torch.quantile(flat, q, dim=-1, keepdim=True).clamp_min(1e-6)
    return qv.reshape(bsz, time, 1, 1)


def _resolve_dynamic_terms(
    *,
    r_temporal: Tensor,
    r_temporal_max: Tensor,
    support: Optional[Tensor],
    size: Tuple[int, int],
    cfg: SSMLossConfig,
    m_dyn: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor, Tensor]:
    r_geo = _strip_channel(r_temporal, name="r_temporal")
    if r_geo is None:
        raise ValueError("r_temporal is required for dynamic weighting.")
    r_geo_max = _strip_channel(r_temporal_max, name="r_temporal_max")
    if r_geo_max is None:
        raise ValueError("r_temporal_max is required for dynamic weighting.")
    if r_geo.shape[-2:] != size:
        r_geo = _upsample_weight(r_geo, size)
        if r_geo is None:
            raise RuntimeError("Failed to upsample r_temporal.")
    if r_geo_max.shape[-2:] != size:
        r_geo_max = _upsample_weight(r_geo_max, size)
        if r_geo_max is None:
            raise RuntimeError("Failed to upsample r_temporal_max.")

    cap = _quantile_bt(r_geo, cfg.r_warp_cap_quantile)
    r_geo = torch.minimum(torch.clamp(r_geo, min=0.0), cap)
    r_geo_max = torch.clamp(r_geo_max, min=0.0)
    w_geo = torch.exp(-r_geo / max(cfg.tau_warp, 1e-6))

    if m_dyn is not None:
        m_dyn_map = _upsample_weight(m_dyn, size)
        if m_dyn_map is None:
            raise RuntimeError("Failed to upsample m_dyn.")
        m_dyn_map = torch.clamp(m_dyn_map, 0.0, 1.0)
    else:
        q = _quantile_bt(r_geo_max, cfg.m_dyn_quantile)
        r_norm = r_geo_max / (q + 1e-6)
        m_dyn_map = torch.sigmoid(cfg.m_dyn_k * (r_norm - cfg.m_dyn_tau))
        if support is not None:
            support_map = _upsample_weight(support, size)
            if support_map is None:
                raise RuntimeError("Failed to upsample support.")
            m_dyn_map = m_dyn_map * torch.clamp(support_map, 0.0, 1.0)
        m_dyn_map = torch.clamp(m_dyn_map, 0.0, 1.0)

    w_dyn = torch.clamp(1.0 - m_dyn_map + cfg.eta_dyn, cfg.eta_dyn, 1.0)
    return w_geo, w_dyn, m_dyn_map


def _normalize_err_u(err_u: Optional[Tensor], u_scale: Optional[Tensor]) -> Optional[Tensor]:
    if err_u is None:
        return None
    err = _strip_channel(err_u, name="err_u")
    if err is None:
        return None
    if u_scale is None:
        raise ValueError("u_scale is required for err_u normalization.")
    scale = u_scale.to(device=err.device, dtype=err.dtype)
    if scale.dim() == 0:
        scale = scale.view(1, 1, 1, 1)
    elif scale.dim() == 1:
        scale = scale.view(-1, 1, 1, 1)
    elif scale.dim() == 2 and scale.shape[1] == 1:
        scale = scale.view(-1, 1, 1, 1)
    return torch.clamp(err / (scale + 1e-8), 0.0, 1.0)


def _resolve_anchor_frame_weight(
    *,
    e_m_risk_norm: Optional[Tensor],
    p_metric_safe: Optional[Tensor],
    cfg: SSMLossConfig,
    size: Tuple[int, int],
) -> Tensor:
    if e_m_risk_norm is not None:
        e_m = _upsample_weight(e_m_risk_norm, size)
        if e_m is None:
            raise RuntimeError("Failed to upsample e_m_risk_norm.")
        w = torch.exp(-torch.clamp(e_m, 0.0, 1.0) / max(float(cfg.anchor_tau_m), 1e-6))
        return torch.clamp(w, min=float(cfg.anchor_w_min), max=1.0)
    if p_metric_safe is not None:
        p_safe = _upsample_weight(p_metric_safe, size)
        if p_safe is None:
            raise RuntimeError("Failed to upsample p_metric_safe.")
        return torch.clamp(p_safe, min=float(cfg.anchor_w_min), max=1.0)
    raise ValueError(
        "L_anchor_frame requires one calibrated metric confidence signal: "
        "e_m_risk_norm (default) or p_metric_safe (optional)."
    )


def _resolve_transition_weight(
    transition_valid: Optional[Tensor],
    size: Tuple[int, int],
) -> Optional[Tensor]:
    if transition_valid is None:
        return None
    valid = _strip_channel(transition_valid, name="transition_valid")
    if valid is None:
        return None
    return _upsample_weight(valid, size)


def _split_m_prev(m_prev: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    if m_prev.ndim != 5 or int(m_prev.shape[2]) != 3:
        raise ValueError(
            "Expected M_prev shaped (B,T,3,H,W) with channel-first layout; "
            f"got {tuple(m_prev.shape)}."
        )
    u = m_prev[:, :, 0]
    v = m_prev[:, :, 1]
    vflag = m_prev[:, :, 2]
    return u, v, vflag


def _split_m_next(m_next: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    if m_next.ndim != 5 or int(m_next.shape[2]) != 3:
        raise ValueError(
            "Expected M_next shaped (B,T,3,H,W) with channel-first layout; "
            f"got {tuple(m_next.shape)}."
        )
    u = m_next[:, :, 0]
    v = m_next[:, :, 1]
    vflag = m_next[:, :, 2]
    return u, v, vflag


def _sample_prev_map(value_prev: Tensor, m_prev: Tensor) -> Tuple[Tensor, Tensor]:
    u_prev, v_prev, vflag = _split_m_prev(m_prev)
    u_prev = u_prev[:, 1:]
    v_prev = v_prev[:, 1:]
    vflag = vflag[:, 1:]

    bsz, time, height, width = value_prev.shape
    denom_x = max(width - 1, 1)
    denom_y = max(height - 1, 1)
    grid_x = 2.0 * u_prev / float(denom_x) - 1.0
    grid_y = 2.0 * v_prev / float(denom_y) - 1.0
    grid = torch.stack([grid_x, grid_y], dim=-1)
    grid = torch.where(vflag.unsqueeze(-1) > 0, grid, grid.new_full(grid.shape, 2.0))

    value_prev = value_prev.reshape(bsz * time, 1, height, width)
    grid = grid.reshape(bsz * time, height, width, 2)
    warped = F.grid_sample(
        value_prev, grid, mode="bilinear", padding_mode="zeros", align_corners=True
    )
    warped = warped.reshape(bsz, time, height, width)
    return warped, vflag


def _sample_next_map(value_next: Tensor, m_next: Tensor) -> Tuple[Tensor, Tensor]:
    u_next, v_next, vflag_next = _split_m_next(m_next)
    u_next = u_next[:, :-1]
    v_next = v_next[:, :-1]
    vflag_next = vflag_next[:, :-1]

    bsz, time, height, width = value_next.shape
    denom_x = max(width - 1, 1)
    denom_y = max(height - 1, 1)
    grid_x = 2.0 * u_next / float(denom_x) - 1.0
    grid_y = 2.0 * v_next / float(denom_y) - 1.0
    grid = torch.stack([grid_x, grid_y], dim=-1)
    grid = torch.where(vflag_next.unsqueeze(-1) > 0, grid, grid.new_full(grid.shape, 2.0))

    value_next = value_next.reshape(bsz * time, 1, height, width)
    grid = grid.reshape(bsz * time, height, width, 2)
    warped = F.grid_sample(
        value_next, grid, mode="bilinear", padding_mode="zeros", align_corners=True
    )
    warped = warped.reshape(bsz, time, height, width)
    return warped, vflag_next


def _prepare_intrinsics_batch(K: Tensor, batch_size: int) -> Tensor:
    if K.dim() == 2:
        K = K.unsqueeze(0)
    if K.dim() != 3 or K.shape[1:] != (3, 3):
        raise ValueError(f"K must be shaped (B,3,3), got {tuple(K.shape)}.")
    if K.shape[0] == 1 and batch_size > 1:
        K = K.expand(batch_size, -1, -1)
    if K.shape[0] != batch_size:
        raise ValueError(f"K batch mismatch: expected {batch_size}, got {K.shape[0]}.")
    return K


def _warp_invdepth_pull_train(
    rho_src: Tensor,
    depth_ref: Tensor,
    T_t_to_src: Tensor,
    K: Tensor,
    *,
    min_depth: float,
) -> Tuple[Tensor, Tensor]:
    if rho_src.ndim != 3 or depth_ref.ndim != 3:
        raise ValueError(
            "warp_invdepth_pull_train expects rho_src/depth_ref shaped (N,H,W), "
            f"got {tuple(rho_src.shape)} and {tuple(depth_ref.shape)}."
        )
    if rho_src.shape != depth_ref.shape:
        raise ValueError(
            "rho_src and depth_ref must match shape in warp_invdepth_pull_train, "
            f"got {tuple(rho_src.shape)} vs {tuple(depth_ref.shape)}."
        )
    if T_t_to_src.ndim != 3 or T_t_to_src.shape[1:] != (4, 4):
        raise ValueError(f"T_t_to_src must be shaped (N,4,4), got {tuple(T_t_to_src.shape)}.")
    if K.ndim != 3 or K.shape[1:] != (3, 3):
        raise ValueError(f"K must be shaped (N,3,3), got {tuple(K.shape)}.")
    n, height, width = depth_ref.shape
    if n == 0:
        return rho_src, rho_src.new_zeros(rho_src.shape)
    if T_t_to_src.shape[0] != n or K.shape[0] != n:
        raise ValueError(
            "Batch mismatch in warp_invdepth_pull_train: "
            f"rho_src={n}, T={T_t_to_src.shape[0]}, K={K.shape[0]}."
        )

    device = depth_ref.device
    dtype = depth_ref.dtype
    u = torch.arange(width, device=device, dtype=dtype)
    v = torch.arange(height, device=device, dtype=dtype)
    grid_u, grid_v = torch.meshgrid(u, v, indexing="xy")
    grid_u = grid_u.unsqueeze(0).expand(n, -1, -1)
    grid_v = grid_v.unsqueeze(0).expand(n, -1, -1)

    fx = K[:, 0, 0].view(n, 1, 1)
    fy = K[:, 1, 1].view(n, 1, 1)
    cx = K[:, 0, 2].view(n, 1, 1)
    cy = K[:, 1, 2].view(n, 1, 1)

    valid_depth = torch.isfinite(depth_ref) & (depth_ref > float(min_depth))
    depth = torch.where(valid_depth, depth_ref, torch.zeros_like(depth_ref))
    x_t = (grid_u - cx) / (fx + 1e-8) * depth
    y_t = (grid_v - cy) / (fy + 1e-8) * depth
    z_t = depth

    R = T_t_to_src[:, :3, :3]
    t = T_t_to_src[:, :3, 3].view(n, 3, 1, 1)
    x_src = (
        R[:, 0, 0].view(n, 1, 1) * x_t
        + R[:, 0, 1].view(n, 1, 1) * y_t
        + R[:, 0, 2].view(n, 1, 1) * z_t
        + t[:, 0]
    )
    y_src = (
        R[:, 1, 0].view(n, 1, 1) * x_t
        + R[:, 1, 1].view(n, 1, 1) * y_t
        + R[:, 1, 2].view(n, 1, 1) * z_t
        + t[:, 1]
    )
    z_src = (
        R[:, 2, 0].view(n, 1, 1) * x_t
        + R[:, 2, 1].view(n, 1, 1) * y_t
        + R[:, 2, 2].view(n, 1, 1) * z_t
        + t[:, 2]
    )

    valid_z = torch.isfinite(z_src) & (z_src > float(min_depth))
    u_src = fx * (x_src / (z_src + 1e-8)) + cx
    v_src = fy * (y_src / (z_src + 1e-8)) + cy
    valid_proj = (
        valid_depth
        & valid_z
        & torch.isfinite(u_src)
        & torch.isfinite(v_src)
        & (u_src >= 0.0)
        & (u_src <= float(width - 1))
        & (v_src >= 0.0)
        & (v_src <= float(height - 1))
    )

    denom_x = max(width - 1, 1)
    denom_y = max(height - 1, 1)
    grid_x = 2.0 * u_src / float(denom_x) - 1.0
    grid_y = 2.0 * v_src / float(denom_y) - 1.0
    grid = torch.stack([grid_x, grid_y], dim=-1)
    grid = torch.where(valid_proj.unsqueeze(-1), grid, grid.new_full(grid.shape, 2.0))

    rho_src_4d = rho_src.unsqueeze(1)
    sampled = F.grid_sample(
        rho_src_4d,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    ).squeeze(1)
    valid = valid_proj.to(dtype=sampled.dtype)
    return sampled, valid


def _warp_neighbors_to_target(
    rho_final: Tensor,
    poses: Tensor,
    K: Tensor,
    *,
    occlusion_tol: float,
    min_depth: float,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Warp t-1 and t+1 inverse depth maps into frame-t coordinates."""
    bsz, time, height, width = rho_final.shape
    if poses.dim() != 4 or poses.shape[1] != time or poses.shape[2:] != (4, 4):
        raise ValueError(
            "poses must be shaped (B,T,4,4) and aligned to rho_final; "
            f"got poses={tuple(poses.shape)} vs rho_final={tuple(rho_final.shape)}."
        )
    K = _prepare_intrinsics_batch(K, bsz).to(device=rho_final.device, dtype=rho_final.dtype)

    rho_prev_to_t = torch.zeros_like(rho_final)
    valid_prev_to_t = torch.zeros_like(rho_final)
    rho_next_to_t = torch.zeros_like(rho_final)
    valid_next_to_t = torch.zeros_like(rho_final)

    for t in range(1, time):
        rho_prev = rho_final[:, t - 1 : t]
        depth_prev = torch.where(
            rho_prev > 0,
            1.0 / torch.clamp(rho_prev, min=1e-8),
            torch.zeros_like(rho_prev),
        )
        T_prev_to_t = relative_transform(poses[:, t - 1], poses[:, t])
        warp_prev, mask_prev = forward_warp(
            rho_prev,
            depth_prev,
            T_prev_to_t,
            K,
            occlusion_tol=occlusion_tol,
            min_depth=min_depth,
            transform_inverse_depth=True,
        )
        rho_prev_to_t[:, t] = warp_prev[:, 0]
        valid_prev_to_t[:, t] = mask_prev[:, 0]

    for t in range(0, time - 1):
        rho_next = rho_final[:, t + 1 : t + 2]
        depth_next = torch.where(
            rho_next > 0,
            1.0 / torch.clamp(rho_next, min=1e-8),
            torch.zeros_like(rho_next),
        )
        T_next_to_t = relative_transform(poses[:, t + 1], poses[:, t])
        warp_next, mask_next = forward_warp(
            rho_next,
            depth_next,
            T_next_to_t,
            K,
            occlusion_tol=occlusion_tol,
            min_depth=min_depth,
            transform_inverse_depth=True,
        )
        rho_next_to_t[:, t] = warp_next[:, 0]
        valid_next_to_t[:, t] = mask_next[:, 0]

    return rho_prev_to_t, valid_prev_to_t, rho_next_to_t, valid_next_to_t


def compute_temporal_warp(
    value_seq: Tensor,
    depth_seq: Tensor,
    poses: Tensor,
    K: Tensor,
    occlusion_tol: float = 0.01,
    min_depth: float = 1e-4,
) -> Tensor:
    bsz, time, height, width = value_seq.shape
    warped = torch.zeros_like(value_seq)
    for t in range(1, time):
        T_prev_to_curr = relative_transform(poses[:, t - 1], poses[:, t])
        value_prev = value_seq[:, t - 1 : t]
        depth_prev = depth_seq[:, t - 1 : t]
        warp, _ = forward_warp(
            value_prev,
            depth_prev,
            T_prev_to_curr,
            K,
            occlusion_tol=occlusion_tol,
            min_depth=min_depth,
        )
        warped[:, t : t + 1] = warp
    return warped


def loss_gt(
    rho_final: Tensor, rho_gt: Tensor, m_gt: Optional[Tensor], cfg: SSMLossConfig
) -> Tensor:
    diff = rho_final - rho_gt
    if cfg.use_huber:
        diff = _huber(diff, cfg.huber_delta)
    else:
        diff = diff.abs()
    return _masked_mean(diff, m_gt)


def loss_temp(
    rho_final: Tensor,
    rho_gt: Tensor,
    depth_gt: Tensor,
    poses: Optional[Tensor],
    K: Optional[Tensor],
    m_covis_prev: Optional[Tensor],
    m_covis_next: Optional[Tensor],
    m_prev: Optional[Tensor],
    m_next: Optional[Tensor],
    m_gt: Optional[Tensor],
    cfg: SSMLossConfig,
    transition_valid: Optional[Tensor] = None,
) -> Tensor:
    del m_prev, m_next
    if rho_final.shape[1] < 2:
        return rho_final.new_tensor(0.0)
    if poses is None or K is None:
        raise ValueError("loss_temp requires poses and K for pull-warp supervision.")
    if poses.dim() != 4 or poses.shape[2:] != (4, 4):
        raise ValueError(f"poses must be shaped (B,T,4,4), got {tuple(poses.shape)}.")
    if poses.shape[:2] != rho_final.shape[:2]:
        raise ValueError(
            "poses batch/time must match rho_final in loss_temp; "
            f"got poses={tuple(poses.shape[:2])} vs rho_final={tuple(rho_final.shape[:2])}."
        )
    if depth_gt.shape != rho_final.shape:
        raise ValueError(
            "depth_gt must match rho_final shape in loss_temp; "
            f"got depth_gt={tuple(depth_gt.shape)} vs rho_final={tuple(rho_final.shape)}."
        )

    bsz, time, height, width = rho_final.shape
    K_batch = _prepare_intrinsics_batch(K, bsz).to(device=rho_final.device, dtype=rho_final.dtype)
    pair_count = (time - 1) * bsz
    K_pairs = K_batch.unsqueeze(1).expand(-1, time - 1, -1, -1).reshape(pair_count, 3, 3)

    rho_prev_src = rho_final[:, :-1].reshape(pair_count, height, width)
    rho_next_src = rho_final[:, 1:].reshape(pair_count, height, width)
    rho_gt_prev_src = rho_gt[:, :-1].reshape(pair_count, height, width)
    rho_gt_next_src = rho_gt[:, 1:].reshape(pair_count, height, width)
    depth_ref_prev = depth_gt[:, 1:].reshape(pair_count, height, width)
    depth_ref_next = depth_gt[:, :-1].reshape(pair_count, height, width)

    poses_prev = poses[:, :-1].reshape(pair_count, 4, 4)
    poses_curr = poses[:, 1:].reshape(pair_count, 4, 4)
    T_curr_to_prev = relative_transform(poses_curr, poses_prev)
    T_curr_to_next = relative_transform(poses_prev, poses_curr)

    rho_prev_warp, valid_prev = _warp_invdepth_pull_train(
        rho_prev_src,
        depth_ref_prev,
        T_curr_to_prev,
        K_pairs,
        min_depth=float(cfg.min_depth),
    )
    rho_next_warp, valid_next = _warp_invdepth_pull_train(
        rho_next_src,
        depth_ref_next,
        T_curr_to_next,
        K_pairs,
        min_depth=float(cfg.min_depth),
    )
    rho_gt_prev_warp, valid_prev_gt = _warp_invdepth_pull_train(
        rho_gt_prev_src,
        depth_ref_prev,
        T_curr_to_prev,
        K_pairs,
        min_depth=float(cfg.min_depth),
    )
    rho_gt_next_warp, valid_next_gt = _warp_invdepth_pull_train(
        rho_gt_next_src,
        depth_ref_next,
        T_curr_to_next,
        K_pairs,
        min_depth=float(cfg.min_depth),
    )

    rho_prev_warp = rho_prev_warp.reshape(bsz, time - 1, height, width)
    rho_next_warp = rho_next_warp.reshape(bsz, time - 1, height, width)
    rho_gt_prev_warp = rho_gt_prev_warp.reshape(bsz, time - 1, height, width)
    rho_gt_next_warp = rho_gt_next_warp.reshape(bsz, time - 1, height, width)
    valid_prev = valid_prev.reshape(bsz, time - 1, height, width)
    valid_next = valid_next.reshape(bsz, time - 1, height, width)
    valid_prev_gt = valid_prev_gt.reshape(bsz, time - 1, height, width)
    valid_next_gt = valid_next_gt.reshape(bsz, time - 1, height, width)

    diff_prev = (rho_final[:, 1:] - rho_prev_warp) - (rho_gt[:, 1:] - rho_gt_prev_warp)
    diff_next = (rho_final[:, :-1] - rho_next_warp) - (rho_gt[:, :-1] - rho_gt_next_warp)
    if cfg.use_huber:
        diff_prev = _huber(diff_prev, cfg.huber_delta)
        diff_next = _huber(diff_next, cfg.huber_delta)
    else:
        diff_prev = diff_prev.abs()
        diff_next = diff_next.abs()

    w_prev = valid_prev * valid_prev_gt
    if m_covis_prev is not None:
        w_prev = w_prev * m_covis_prev[:, 1:]
    if m_gt is not None:
        w_prev = w_prev * m_gt[:, 1:]

    w_next = valid_next * valid_next_gt
    if m_covis_next is not None:
        w_next = w_next * m_covis_next[:, :-1]
    if m_gt is not None:
        w_next = w_next * m_gt[:, :-1]

    transition_weight = _resolve_transition_weight(
        transition_valid,
        (int(rho_final.shape[-2]), int(rho_final.shape[-1])),
    )
    if transition_weight is not None:
        w_prev = w_prev * transition_weight[:, 1:]
        w_next = w_next * transition_weight[:, :-1]
    return 0.5 * (_masked_mean(diff_prev, w_prev) + _masked_mean(diff_next, w_next))


def loss_identity(
    rho_final: Tensor,
    rho_pro: Tensor,
) -> Tensor:
    d_log = torch.log(torch.clamp(rho_final, min=1e-8)) - torch.log(torch.clamp(rho_pro, min=1e-8))
    return d_log.abs().mean()


def loss_anchor_frame(
    rho_final: Tensor,
    rho_pro: Tensor,
    frame_weight: Tensor,
    m_gt: Optional[Tensor],
) -> Tensor:
    diff = (rho_final - rho_pro).abs()
    w = frame_weight.detach()
    if m_gt is not None:
        w = w * m_gt
    return _masked_mean(diff, w)


def loss_anchor_mv(
    rho_final: Tensor,
    rho_target_mv: Tensor,
    support: Tensor,
    m_gt: Optional[Tensor],
) -> Tensor:
    diff = (rho_final - rho_target_mv).abs()
    w = support.detach()
    if m_gt is not None:
        w = w * m_gt
    return _masked_mean(diff, w)


def loss_drift(
    rho_final: Tensor,
    rho_pro: Tensor,
    support: Tensor,
    m_dyn: Tensor,
    m_gt: Optional[Tensor],
    cfg: SSMLossConfig,
) -> Tensor:
    if rho_final.shape[1] <= cfg.drift_delta:
        return rho_final.new_tensor(0.0)
    m_trust = ((support > cfg.drift_support_tau) & (m_dyn < cfg.drift_dyn_tau)).float()
    if m_gt is not None:
        m_trust = m_trust * m_gt
    residual_log = (
        torch.log(torch.clamp(rho_final, min=1e-8))
        - torch.log(torch.clamp(rho_pro, min=1e-8))
    )
    mu = []
    for t in range(rho_final.shape[1]):
        mu_t = _trimmed_mean_batch(residual_log[:, t], m_trust[:, t], cfg.drift_trim)
        mu.append(mu_t)
    mu = torch.stack(mu, dim=1)
    delta = mu[:, cfg.drift_delta :] - mu[:, : -cfg.drift_delta]
    return (delta * delta).mean()


def loss_smooth(delta_rho_up: Tensor, rgb: Tensor, cfg: SSMLossConfig) -> Tensor:
    if delta_rho_up.ndim == 5:
        delta = delta_rho_up[:, :, 0]
    else:
        delta = delta_rho_up
    g_delta = _grad_mag(delta)
    luma = _luma_from_rgb(rgb)
    g_y = _grad_mag(luma)
    weight = torch.exp(-cfg.smooth_alpha * g_y)
    return _masked_mean(g_delta, weight)


def loss_edge_align(
    delta_rho_up: Tensor,
    rgb: Tensor,
    b_covis: Optional[Tensor],
    d_covis: Optional[Tensor],
    cfg: SSMLossConfig,
) -> Tensor:
    if delta_rho_up.ndim == 5:
        delta = delta_rho_up[:, :, 0]
    else:
        delta = delta_rho_up
    g_delta = _grad_mag(delta)
    if d_covis is not None:
        d_map = _strip_channel(d_covis, name="d_covis")
        if d_map is None:
            raise ValueError("d_covis is invalid.")
        m_flat = (d_map > cfg.flat_tau).float()
    elif b_covis is not None:
        b_map = _strip_channel(b_covis, name="b_covis")
        if b_map is None:
            raise ValueError("b_covis is invalid.")
        m_flat = (b_map < cfg.flat_tau).float()
    else:
        g_y = _grad_mag(_luma_from_rgb(rgb))
        m_flat = (g_y < cfg.flat_tau).float()
    return _masked_mean(g_delta, m_flat)


def loss_edge_static(
    rho_final: Tensor,
    rgb: Tensor,
    m_prev: Tensor,
    m_next: Tensor,
    poses: Optional[Tensor],
    K: Optional[Tensor],
    b_covis: Optional[Tensor],
    r_temporal: Optional[Tensor],
    r_temporal_max: Optional[Tensor],
    support: Optional[Tensor],
    cfg: SSMLossConfig,
    m_dyn: Optional[Tensor] = None,
    transition_valid: Optional[Tensor] = None,
) -> Tensor:
    del poses, K
    if rho_final.shape[1] < 2:
        return rho_final.new_tensor(0.0)
    g_y = _grad_mag(_luma_from_rgb(rgb))
    g_rho = _grad_mag(rho_final)
    m_edge = (g_y > cfg.edge_tau).float()
    spatial_size = (int(g_rho.shape[-2]), int(g_rho.shape[-1]))
    if r_temporal is None or r_temporal_max is None:
        raise ValueError("loss_edge_static requires r_temporal and r_temporal_max.")
    w_geo, w_dyn, _ = _resolve_dynamic_terms(
        r_temporal=r_temporal,
        r_temporal_max=r_temporal_max,
        support=support,
        size=spatial_size,
        cfg=cfg,
        m_dyn=m_dyn,
    )
    g_rho_prev = g_rho[:, :-1]
    g_rho_prev_warp, vflag = _sample_prev_map(g_rho_prev, m_prev)
    g_rho_next = g_rho[:, 1:]
    g_rho_next_warp, vflag_next = _sample_next_map(g_rho_next, m_next)
    e_prev = torch.zeros_like(g_rho)
    valid_prev = torch.zeros_like(g_rho)
    e_prev[:, 1:] = (g_rho[:, 1:] - g_rho_prev_warp).abs()
    valid_prev[:, 1:] = vflag
    e_next = torch.zeros_like(g_rho)
    valid_next = torch.zeros_like(g_rho)
    e_next[:, :-1] = (g_rho[:, :-1] - g_rho_next_warp).abs()
    valid_next[:, :-1] = vflag_next
    diff, valid = _masked_reduce_min(e_prev, e_next, valid_prev, valid_next)
    weight = valid * m_edge * w_geo * w_dyn

    if b_covis is not None:
        b_map = _strip_channel(b_covis, name="b_covis")
        if b_map is not None:
            weight = weight * torch.clamp(1.0 - cfg.beta * b_map, 0.0, 1.0)
    transition_weight = _resolve_transition_weight(transition_valid, spatial_size)
    if transition_weight is not None:
        weight = weight * transition_weight

    return _masked_mean(diff, weight)


def loss_flicker_mc(
    rho_final: Tensor,
    m_prev: Tensor,
    m_next: Tensor,
    poses: Optional[Tensor],
    K: Optional[Tensor],
    f_flicker: Optional[Tensor],
    r_temporal: Optional[Tensor],
    r_temporal_max: Optional[Tensor],
    support: Optional[Tensor],
    b_covis: Optional[Tensor],
    err_u: Optional[Tensor],
    u_scale: Optional[Tensor],
    cfg: SSMLossConfig,
    m_dyn: Optional[Tensor] = None,
    transition_valid: Optional[Tensor] = None,
) -> Tensor:
    del poses, K
    if rho_final.shape[1] < 2:
        return rho_final.new_tensor(0.0)
    spatial_size = (int(rho_final.shape[-2]), int(rho_final.shape[-1]))
    if r_temporal is None or r_temporal_max is None:
        raise ValueError("loss_flicker_mc requires r_temporal and r_temporal_max.")
    w_geo, w_dyn, _ = _resolve_dynamic_terms(
        r_temporal=r_temporal,
        r_temporal_max=r_temporal_max,
        support=support,
        size=spatial_size,
        cfg=cfg,
        m_dyn=m_dyn,
    )
    rho_prev = rho_final[:, :-1]
    rho_prev_warp, vflag = _sample_prev_map(rho_prev, m_prev)
    e_prev = (rho_final[:, 1:] - rho_prev_warp).abs()
    e_prev_full = torch.zeros_like(rho_final)
    valid_prev_full = torch.zeros_like(rho_final)
    e_prev_full[:, 1:] = e_prev
    valid_prev_full[:, 1:] = vflag
    rho_next = rho_final[:, 1:]
    rho_next_warp, vflag_next = _sample_next_map(rho_next, m_next)
    e_next = (rho_final[:, :-1] - rho_next_warp).abs()
    e_next_full = torch.zeros_like(rho_final)
    valid_next_full = torch.zeros_like(rho_final)
    e_next_full[:, :-1] = e_next
    valid_next_full[:, :-1] = vflag_next
    e_bi, valid = _masked_reduce_min(
        e_prev_full,
        e_next_full,
        valid_prev_full,
        valid_next_full,
    )
    weight = valid * w_geo * w_dyn
    if b_covis is not None:
        b_map = _strip_channel(b_covis, name="b_covis")
        if b_map is not None:
            weight = weight * torch.clamp(1.0 - cfg.beta * b_map, 0.0, 1.0)
    err_norm = _normalize_err_u(err_u, u_scale)
    if err_norm is not None:
        weight = weight * torch.clamp(1.0 - err_norm, 0.0, 1.0)
    if f_flicker is not None:
        f_map = _strip_channel(f_flicker, name="f_flicker")
        if f_map is not None:
            weight = weight * torch.clamp(1.0 + cfg.gamma * f_map, 1.0, cfg.w_max)
    transition_weight = _resolve_transition_weight(transition_valid, spatial_size)
    if transition_weight is not None:
        weight = weight * transition_weight

    return _masked_mean(e_bi, weight)


def loss_dyn_spatial(
    delta_rho_up: Tensor,
    rgb: Tensor,
    *,
    m_dyn: Optional[Tensor],
    r_temporal: Optional[Tensor],
    r_temporal_max: Optional[Tensor],
    support: Optional[Tensor],
    cfg: SSMLossConfig,
    transition_valid: Optional[Tensor] = None,
) -> Tensor:
    if delta_rho_up.ndim == 5:
        delta = delta_rho_up[:, :, 0]
    else:
        delta = delta_rho_up
    spatial_size = (int(delta.shape[-2]), int(delta.shape[-1]))
    if m_dyn is None:
        if r_temporal is None or r_temporal_max is None:
            raise ValueError("L_dyn_spatial requires m_dyn or temporal disagreement channels.")
        _, _, m_dyn_map = _resolve_dynamic_terms(
            r_temporal=r_temporal,
            r_temporal_max=r_temporal_max,
            support=support,
            size=spatial_size,
            cfg=cfg,
            m_dyn=None,
        )
    else:
        m_dyn_map = _upsample_weight(m_dyn, spatial_size)
        if m_dyn_map is None:
            raise RuntimeError("Failed to upsample m_dyn for L_dyn_spatial.")
        m_dyn_map = torch.clamp(m_dyn_map, 0.0, 1.0)

    alpha = float(cfg.dyn_spatial_alpha) if cfg.dyn_spatial_alpha > 0 else float(cfg.smooth_alpha)
    g_delta = _grad_mag(delta)
    g_y = _grad_mag(_luma_from_rgb(rgb))
    weight = m_dyn_map * torch.exp(-alpha * g_y)
    transition_weight = _resolve_transition_weight(transition_valid, spatial_size)
    if transition_weight is not None:
        weight = weight * transition_weight
    return _masked_mean(g_delta, weight)


def compute_supervised_losses(
    rho_final: Tensor,
    rho_pro: Tensor,
    rho_gt: Tensor,
    depth_gt: Tensor,
    delta_rho_up: Tensor,
    rgb: Tensor,
    c_final: Tensor,
    cfg: SSMLossConfig,
    support: Optional[Tensor] = None,
    m_gt: Optional[Tensor] = None,
    m_covis_prev: Optional[Tensor] = None,
    m_covis_next: Optional[Tensor] = None,
    m_prev: Optional[Tensor] = None,
    b_covis: Optional[Tensor] = None,
    e_m_risk_norm: Optional[Tensor] = None,
    p_metric_safe: Optional[Tensor] = None,
    err_u: Optional[Tensor] = None,
    u_scale: Optional[Tensor] = None,
    f_flicker: Optional[Tensor] = None,
    r_temporal: Optional[Tensor] = None,
    r_temporal_max: Optional[Tensor] = None,
    poses: Optional[Tensor] = None,
    K: Optional[Tensor] = None,
    rho_anchor_target: Optional[Tensor] = None,
    m_next: Optional[Tensor] = None,
    transition_valid: Optional[Tensor] = None,
    m_dyn: Optional[Tensor] = None,
) -> Dict[str, Tensor]:
    losses: Dict[str, Tensor] = {}
    if cfg.lambda_identity > 0:
        losses["identity"] = loss_identity(rho_final, rho_pro)
    else:
        losses["identity"] = rho_final.new_tensor(0.0)
    losses["gt"] = loss_gt(rho_final, rho_gt, m_gt, cfg)
    if cfg.lambda_temp > 0:
        if poses is None or K is None:
            raise ValueError("L_temp requires poses and K.")
        losses["temp"] = loss_temp(
            rho_final,
            rho_gt,
            depth_gt,
            poses,
            K,
            m_covis_prev,
            m_covis_next,
            m_prev,
            m_next,
            m_gt,
            cfg,
            transition_valid=transition_valid,
        )
    else:
        losses["temp"] = rho_final.new_tensor(0.0)
    if cfg.lambda_flicker > 0:
        if m_prev is None or m_next is None:
            raise ValueError(
                "L_flicker_mc requires M_prev and M_next in canonical training mode."
            )
        if r_temporal is None or r_temporal_max is None:
            raise ValueError("L_flicker_mc requires r_temporal and r_temporal_max.")
        if err_u is None:
            raise ValueError("L_flicker_mc requires err_u.")
        if u_scale is None:
            raise ValueError("L_flicker_mc requires u_scale.")
        if f_flicker is None:
            raise ValueError("L_flicker_mc requires f_flicker.")
        losses["flicker_mc"] = loss_flicker_mc(
            rho_final,
            m_prev,
            m_next,
            poses,
            K,
            f_flicker,
            r_temporal,
            r_temporal_max,
            support,
            b_covis,
            err_u,
            u_scale,
            cfg,
            m_dyn=m_dyn,
            transition_valid=transition_valid,
        )
    else:
        losses["flicker_mc"] = rho_final.new_tensor(0.0)
    if cfg.lambda_anchor > 0:
        spatial_size = (int(rho_final.shape[-2]), int(rho_final.shape[-1]))
        frame_weight = _resolve_anchor_frame_weight(
            e_m_risk_norm=e_m_risk_norm,
            p_metric_safe=p_metric_safe,
            cfg=cfg,
            size=spatial_size,
        )
        losses["anchor_frame"] = loss_anchor_frame(
            rho_final,
            rho_pro,
            frame_weight,
            m_gt,
        )

        if rho_anchor_target is not None and cfg.lambda_mv > 0:
            if support is None:
                raise ValueError("L_anchor_mv requires support.")
            support_w = support
            losses["anchor_mv"] = loss_anchor_mv(
                rho_final,
                rho_anchor_target,
                support_w,
                m_gt,
            )
        else:
            losses["anchor_mv"] = rho_final.new_tensor(0.0)
        losses["anchor_total"] = losses["anchor_frame"] + cfg.lambda_mv * losses["anchor_mv"]
    else:
        losses["anchor_frame"] = rho_final.new_tensor(0.0)
        losses["anchor_mv"] = rho_final.new_tensor(0.0)
        losses["anchor_total"] = rho_final.new_tensor(0.0)
    if cfg.lambda_drift > 0:
        if support is None:
            raise ValueError("L_drift requires support.")
        if m_dyn is None:
            raise ValueError("L_drift requires m_dyn.")
        losses["drift"] = loss_drift(rho_final, rho_pro, support, m_dyn, m_gt, cfg)
    else:
        losses["drift"] = rho_final.new_tensor(0.0)
    if cfg.lambda_smooth > 0:
        losses["smooth"] = loss_smooth(delta_rho_up, rgb, cfg)
    else:
        losses["smooth"] = rho_final.new_tensor(0.0)
    if cfg.lambda_edge_align > 0:
        losses["edge_align"] = loss_edge_align(delta_rho_up, rgb, b_covis, None, cfg)
    else:
        losses["edge_align"] = rho_final.new_tensor(0.0)
    if cfg.lambda_edge_static > 0:
        if m_prev is None or m_next is None:
            raise ValueError(
                "L_edge_static requires M_prev and M_next in canonical training mode."
            )
        if r_temporal is None or r_temporal_max is None:
            raise ValueError("L_edge_static requires r_temporal and r_temporal_max.")
        losses["edge_static"] = loss_edge_static(
            rho_final,
            rgb,
            m_prev,
            m_next,
            poses,
            K,
            b_covis,
            r_temporal,
            r_temporal_max,
            support,
            cfg,
            m_dyn=m_dyn,
            transition_valid=transition_valid,
        )
    else:
        losses["edge_static"] = rho_final.new_tensor(0.0)
    if cfg.lambda_dyn_spatial > 0:
        losses["dyn_spatial"] = loss_dyn_spatial(
            delta_rho_up,
            rgb,
            m_dyn=m_dyn,
            r_temporal=r_temporal,
            r_temporal_max=r_temporal_max,
            support=support,
            cfg=cfg,
            transition_valid=transition_valid,
        )
    else:
        losses["dyn_spatial"] = rho_final.new_tensor(0.0)

    total = (
        cfg.lambda_identity * losses["identity"]
        + cfg.lambda_gt * losses["gt"]
        + cfg.lambda_flicker * losses["flicker_mc"]
        + cfg.lambda_temp * losses["temp"]
        + cfg.lambda_anchor * losses["anchor_total"]
        + cfg.lambda_drift * losses["drift"]
        + cfg.lambda_smooth * losses["smooth"]
        + cfg.lambda_dyn_spatial * losses["dyn_spatial"]
        + cfg.lambda_edge_align * losses["edge_align"]
        + cfg.lambda_edge_static * losses["edge_static"]
    )
    losses["total"] = total
    return losses


__all__ = [
    "SSMLossConfig",
    "compute_supervised_losses",
]
