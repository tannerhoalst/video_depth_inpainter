from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
from torch import Tensor
from torch.nn import functional as F

from .geometry import forward_warp, relative_transform


@dataclass
class SSMLossConfig:
    lambda_temp: float = 1.0
    lambda_flicker: float = 1.0
    lambda_anchor: float = 1.0
    lambda_res_gate: float = 0.5
    lambda_drift: float = 0.1
    lambda_smooth: float = 0.1
    lambda_edge_align: float = 0.1
    lambda_edge_static: float = 0.05
    lambda_static: float = 0.0
    lambda_anchor_real: float = 1.0
    lambda_res_gate_real: float = 1.0
    tau_warp: float = 0.02
    beta: float = 0.5
    gamma: float = 0.5
    w_max: float = 2.0
    drift_delta: int = 16
    drift_trim: float = 0.05
    smooth_alpha: float = 10.0
    flat_tau: float = 0.03
    edge_tau: float = 0.05
    edge_delta_tau: float = 0.02
    static_tau_y: float = 0.02
    static_tau_edge: float = 0.02
    static_mask_mode: str = "ssim"
    static_tau_ssim: float = 0.9
    static_window: int = 7
    use_huber: bool = False
    huber_delta: float = 0.1
    anchor_trust: float = 0.8
    res_gate_power: float = 1.0
    anchor_blur_kernel: int = 5


def _masked_mean(x: Tensor, mask: Optional[Tensor]) -> Tensor:
    if mask is None:
        return x.mean()
    mask = mask.to(dtype=x.dtype)
    denom = mask.sum().clamp_min(1.0)
    return (x * mask).sum() / denom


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


def _blur2d(x: Tensor, kernel: int) -> Tensor:
    if kernel <= 1:
        return x
    kernel = int(kernel)
    if kernel % 2 == 0:
        kernel += 1
    pad = kernel // 2
    if x.dim() == 4:
        bsz, time, height, width = x.shape
        x = x.reshape(bsz * time, 1, height, width)
        x = F.avg_pool2d(x, kernel_size=kernel, stride=1, padding=pad)
        return x.reshape(bsz, time, height, width)
    if x.dim() == 5:
        bsz, time, channels, height, width = x.shape
        x = x.reshape(bsz * time, channels, height, width)
        x = F.avg_pool2d(x, kernel_size=kernel, stride=1, padding=pad)
        return x.reshape(bsz, time, channels, height, width)
    raise ValueError("Expected tensor shaped (B,T,H,W) or (B,T,C,H,W).")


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
    return 0.2989 * r + 0.5870 * g + 0.1140 * b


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


def _warp_weight_from_r_warp(
    r_warp_raw_low: Optional[Tensor], size: Tuple[int, int], tau: float
) -> Optional[Tensor]:
    if r_warp_raw_low is None:
        return None
    r_warp = _strip_channel(r_warp_raw_low, name="r_warp_raw_low")
    if r_warp is None:
        return None
    weight_low = torch.exp(-r_warp / max(tau, 1e-6))
    return _upsample_weight(weight_low, size)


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


def _ssim_map(x: Tensor, y: Tensor, window: int) -> Tensor:
    if x.dim() == 3:
        x = x.unsqueeze(1)
    if y.dim() == 3:
        y = y.unsqueeze(1)
    if x.shape != y.shape:
        raise ValueError("SSIM inputs must have matching shapes.")
    pad = window // 2
    mu_x = F.avg_pool2d(x, window, stride=1, padding=pad)
    mu_y = F.avg_pool2d(y, window, stride=1, padding=pad)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x = F.avg_pool2d(x * x, window, stride=1, padding=pad) - mu_x2
    sigma_y = F.avg_pool2d(y * y, window, stride=1, padding=pad) - mu_y2
    sigma_xy = F.avg_pool2d(x * y, window, stride=1, padding=pad) - mu_xy

    c1 = 0.01 * 0.01
    c2 = 0.03 * 0.03
    num = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    den = (mu_x2 + mu_y2 + c1) * (sigma_x + sigma_y + c2)
    return num / torch.clamp(den, min=1e-6)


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
    m_gt: Optional[Tensor],
    cfg: SSMLossConfig,
    transition_valid: Optional[Tensor] = None,
) -> Tensor:
    if rho_final.shape[1] < 2:
        return rho_final.new_tensor(0.0)
    if poses is None or K is None:
        raise ValueError("loss_temp requires poses and intrinsics.")
    if m_covis_prev is None:
        raise ValueError("loss_temp requires m_covis_prev.")
    rho_prev_warp = compute_temporal_warp(rho_final, depth_gt, poses, K)
    rho_gt_prev_warp = compute_temporal_warp(rho_gt, depth_gt, poses, K)
    diff = (rho_final - rho_prev_warp) - (rho_gt - rho_gt_prev_warp)
    if cfg.use_huber:
        diff = _huber(diff, cfg.huber_delta)
    else:
        diff = diff.abs()
    w_temp = m_covis_prev
    if m_gt is not None:
        w_temp = w_temp * m_gt
    transition_weight = _resolve_transition_weight(
        transition_valid,
        (int(rho_final.shape[-2]), int(rho_final.shape[-1])),
    )
    if transition_weight is not None:
        w_temp = w_temp * transition_weight
    diff = diff[:, 1:]
    w_temp = w_temp[:, 1:]
    return _masked_mean(diff, w_temp)


def loss_anchor(
    rho_final: Tensor, rho_pro: Tensor, c_final: Tensor, m_gt: Optional[Tensor], cfg: SSMLossConfig
) -> Tensor:
    kernel = max(1, int(cfg.anchor_blur_kernel))
    rho_final_blur = _blur2d(rho_final, kernel)
    rho_pro_blur = _blur2d(rho_pro, kernel)
    diff = (rho_final_blur - rho_pro_blur).abs()
    w = c_final.detach()
    if m_gt is not None:
        w = w * m_gt
    return _masked_mean(diff, w)


def loss_res_gate(
    delta_rho_up: Tensor, c_final: Tensor, m_gt: Optional[Tensor], cfg: SSMLossConfig
) -> Tensor:
    delta = delta_rho_up
    if delta.ndim == 5:
        delta = delta[:, :, 0]
    w = c_final.detach()
    if cfg.res_gate_power != 1.0:
        w = w.pow(cfg.res_gate_power)
    if m_gt is not None:
        w = w * m_gt
    return _masked_mean(delta.abs(), w)


def loss_drift(
    rho_final: Tensor, c_final: Tensor, m_gt: Optional[Tensor], cfg: SSMLossConfig
) -> Tensor:
    if rho_final.shape[1] <= cfg.drift_delta:
        return rho_final.new_tensor(0.0)
    m_trust = (c_final > cfg.anchor_trust).float()
    if m_gt is not None:
        m_trust = m_trust * m_gt
    mu = []
    for t in range(rho_final.shape[1]):
        mu_t = _trimmed_mean_batch(rho_final[:, t], m_trust[:, t], cfg.drift_trim)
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
    b_covis: Optional[Tensor],
    r_warp_raw_low: Optional[Tensor],
    cfg: SSMLossConfig,
    transition_valid: Optional[Tensor] = None,
) -> Tensor:
    if rho_final.shape[1] < 2:
        return rho_final.new_tensor(0.0)
    g_y = _grad_mag(_luma_from_rgb(rgb))
    g_rho = _grad_mag(rho_final)
    m_edge = (g_y > cfg.edge_tau).float()

    g_rho_prev = g_rho[:, :-1]
    g_rho_prev_warp, vflag = _sample_prev_map(g_rho_prev, m_prev)
    g_rho_curr = g_rho[:, 1:]

    weight = vflag * m_edge[:, 1:]
    spatial_size = (int(g_rho.shape[-2]), int(g_rho.shape[-1]))
    r_warp_weight = _warp_weight_from_r_warp(r_warp_raw_low, spatial_size, cfg.tau_warp)
    if r_warp_weight is not None:
        weight = weight * r_warp_weight[:, 1:]
    if b_covis is not None:
        b_map = _strip_channel(b_covis, name="b_covis")
        if b_map is not None:
            weight = weight * torch.clamp(1.0 - cfg.beta * b_map[:, 1:], 0.0, 1.0)
    transition_weight = _resolve_transition_weight(transition_valid, spatial_size)
    if transition_weight is not None:
        weight = weight * transition_weight[:, 1:]

    delta = (g_rho_curr - g_rho_prev_warp).abs()
    return _masked_mean(delta, weight)


def loss_flicker_mc(
    rho_final: Tensor,
    m_prev: Tensor,
    f_flicker: Optional[Tensor],
    r_warp_raw_low: Optional[Tensor],
    b_covis: Optional[Tensor],
    err_u: Optional[Tensor],
    u_scale: Optional[Tensor],
    cfg: SSMLossConfig,
    transition_valid: Optional[Tensor] = None,
) -> Tensor:
    if rho_final.shape[1] < 2:
        return rho_final.new_tensor(0.0)
    rho_prev = rho_final[:, :-1]
    rho_curr = rho_final[:, 1:]
    rho_prev_warp, vflag = _sample_prev_map(rho_prev, m_prev)

    weight = vflag
    spatial_size = (int(rho_final.shape[-2]), int(rho_final.shape[-1]))
    r_warp_weight = _warp_weight_from_r_warp(r_warp_raw_low, spatial_size, cfg.tau_warp)
    if r_warp_weight is not None:
        weight = weight * r_warp_weight[:, 1:]
    if b_covis is not None:
        b_map = _strip_channel(b_covis, name="b_covis")
        if b_map is not None:
            weight = weight * torch.clamp(1.0 - cfg.beta * b_map[:, 1:], 0.0, 1.0)
    err_norm = _normalize_err_u(err_u, u_scale)
    if err_norm is not None:
        weight = weight * torch.clamp(1.0 - err_norm[:, 1:], 0.0, 1.0)
    if f_flicker is not None:
        f_map = _strip_channel(f_flicker, name="f_flicker")
        if f_map is not None:
            weight = weight * torch.clamp(1.0 + cfg.gamma * f_map[:, 1:], 1.0, cfg.w_max)
    transition_weight = _resolve_transition_weight(transition_valid, spatial_size)
    if transition_weight is not None:
        weight = weight * transition_weight[:, 1:]

    diff = (rho_curr - rho_prev_warp).abs()
    return _masked_mean(diff, weight)


def loss_static(
    rho_final: Tensor,
    rgb: Tensor,
    cfg: SSMLossConfig,
    transition_valid: Optional[Tensor] = None,
) -> Tensor:
    if rho_final.shape[1] < 2:
        return rho_final.new_tensor(0.0)
    luma = _luma_from_rgb(rgb)
    if cfg.static_mask_mode == "ssim":
        bsz, time, height, width = luma.shape
        x = luma[:, 1:].reshape(-1, 1, height, width)
        y = luma[:, :-1].reshape(-1, 1, height, width)
        ssim = _ssim_map(x, y, window=cfg.static_window)
        ssim = ssim.reshape(bsz, time - 1, height, width)
        m_static = (ssim > cfg.static_tau_ssim).float()
    elif cfg.static_mask_mode == "luma":
        delta_y = (luma[:, 1:] - luma[:, :-1]).abs()
        g_y = _grad_mag(luma)
        delta_g = (g_y[:, 1:] - g_y[:, :-1]).abs()
        m_static = (delta_y < cfg.static_tau_y).float() * (delta_g < cfg.static_tau_edge).float()
    else:
        raise ValueError(f"Unsupported static_mask_mode: {cfg.static_mask_mode}")
    transition_weight = _resolve_transition_weight(
        transition_valid,
        (int(rho_final.shape[-2]), int(rho_final.shape[-1])),
    )
    if transition_weight is not None:
        m_static = m_static * transition_weight[:, 1:]
    diff = (rho_final[:, 1:] - rho_final[:, :-1]).abs()
    return _masked_mean(diff, m_static)


def compute_supervised_losses(
    rho_final: Tensor,
    rho_pro: Tensor,
    rho_gt: Tensor,
    depth_gt: Tensor,
    delta_rho_up: Tensor,
    rgb: Tensor,
    c_final: Tensor,
    m_gt: Optional[Tensor],
    m_covis_prev: Optional[Tensor],
    m_prev: Optional[Tensor],
    b_covis: Optional[Tensor],
    err_u: Optional[Tensor],
    u_scale: Optional[Tensor],
    f_flicker: Optional[Tensor],
    r_warp_raw_low: Optional[Tensor],
    poses: Optional[Tensor],
    K: Optional[Tensor],
    cfg: SSMLossConfig,
    transition_valid: Optional[Tensor] = None,
) -> Dict[str, Tensor]:
    losses: Dict[str, Tensor] = {}
    losses["gt"] = loss_gt(rho_final, rho_gt, m_gt, cfg)
    if cfg.lambda_temp > 0:
        if m_covis_prev is None:
            raise ValueError("L_temp requires m_covis_prev.")
        losses["temp"] = loss_temp(
            rho_final,
            rho_gt,
            depth_gt,
            poses,
            K,
            m_covis_prev,
            m_gt,
            cfg,
            transition_valid=transition_valid,
        )
    else:
        losses["temp"] = rho_final.new_tensor(0.0)
    if cfg.lambda_flicker > 0:
        if m_prev is None:
            raise ValueError("L_flicker_mc requires M_prev.")
        if r_warp_raw_low is None:
            raise ValueError("L_flicker_mc requires r_warp_raw_low.")
        if err_u is None:
            raise ValueError("L_flicker_mc requires err_u.")
        if u_scale is None:
            raise ValueError("L_flicker_mc requires u_scale.")
        if f_flicker is None:
            raise ValueError("L_flicker_mc requires f_flicker.")
        losses["flicker_mc"] = loss_flicker_mc(
            rho_final,
            m_prev,
            f_flicker,
            r_warp_raw_low,
            b_covis,
            err_u,
            u_scale,
            cfg,
            transition_valid=transition_valid,
        )
    else:
        losses["flicker_mc"] = rho_final.new_tensor(0.0)
    if cfg.lambda_anchor > 0:
        losses["anchor"] = loss_anchor(rho_final, rho_pro, c_final, m_gt, cfg)
    else:
        losses["anchor"] = rho_final.new_tensor(0.0)
    if cfg.lambda_res_gate > 0:
        losses["res_gate"] = loss_res_gate(delta_rho_up, c_final, m_gt, cfg)
    else:
        losses["res_gate"] = rho_final.new_tensor(0.0)
    if cfg.lambda_drift > 0:
        losses["drift"] = loss_drift(rho_final, c_final, m_gt, cfg)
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
        if m_prev is None:
            raise ValueError("L_edge_static requires M_prev.")
        if r_warp_raw_low is None:
            raise ValueError("L_edge_static requires r_warp_raw_low.")
        losses["edge_static"] = loss_edge_static(
            rho_final,
            rgb,
            m_prev,
            b_covis,
            r_warp_raw_low,
            cfg,
            transition_valid=transition_valid,
        )
    else:
        losses["edge_static"] = rho_final.new_tensor(0.0)
    if cfg.lambda_static > 0:
        losses["static"] = loss_static(
            rho_final,
            rgb,
            cfg,
            transition_valid=transition_valid,
        )
    else:
        losses["static"] = rho_final.new_tensor(0.0)

    total = (
        losses["gt"]
        + cfg.lambda_flicker * losses["flicker_mc"]
        + cfg.lambda_temp * losses["temp"]
        + cfg.lambda_anchor * losses["anchor"]
        + cfg.lambda_res_gate * losses["res_gate"]
        + cfg.lambda_drift * losses["drift"]
        + cfg.lambda_smooth * losses["smooth"]
        + cfg.lambda_edge_align * losses["edge_align"]
        + cfg.lambda_edge_static * losses["edge_static"]
        + cfg.lambda_static * losses["static"]
    )
    losses["total"] = total
    return losses


__all__ = [
    "SSMLossConfig",
    "compute_supervised_losses",
]
