from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
from torch import Tensor
from torch.nn import functional as F

from .geometry import forward_warp, relative_transform


@dataclass
class SSMLossConfig:
    lambda_temp: float = 1.0
    lambda_anchor: float = 1.0
    lambda_res_gate: float = 0.5
    lambda_drift: float = 0.1
    lambda_smooth: float = 0.1
    lambda_edge_align: float = 0.1
    lambda_edge_static: float = 0.05
    lambda_static: float = 1.0
    lambda_anchor_real: float = 1.0
    lambda_res_gate_real: float = 1.0
    gamma_flicker: float = 0.5
    w_temp_max: float = 2.0
    r_warp_soft: float = 0.02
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
    f_flicker: Optional[Tensor],
    r_warp: Optional[Tensor],
    cfg: SSMLossConfig,
) -> Tensor:
    if rho_final.shape[1] < 2:
        return rho_final.new_tensor(0.0)
    if poses is None or K is None:
        return rho_final.new_tensor(0.0)
    rho_prev_warp = compute_temporal_warp(rho_final, depth_gt, poses, K)
    rho_gt_prev_warp = compute_temporal_warp(rho_gt, depth_gt, poses, K)
    diff = (rho_final - rho_prev_warp) - (rho_gt - rho_gt_prev_warp)
    if cfg.use_huber:
        diff = _huber(diff, cfg.huber_delta)
    else:
        diff = diff.abs()
    if m_covis_prev is None:
        w_temp = torch.ones_like(diff)
    else:
        w_temp = m_covis_prev
    if f_flicker is not None:
        if r_warp is not None and r_warp.ndim == 5:
            r_warp = r_warp[:, :, 0]
        flicker_weight = torch.clamp(1.0 + cfg.gamma_flicker * f_flicker, 1.0, cfg.w_temp_max)
        if r_warp is not None and cfg.r_warp_soft > 0:
            r_w = torch.clamp(r_warp / (r_warp + cfg.r_warp_soft), 0.0, 1.0)
            flicker_weight = 1.0 + (flicker_weight - 1.0) * r_w
        w_temp = w_temp * flicker_weight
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
    delta = mu[:, cfg.drift_delta :] - mu[:, :-cfg.drift_delta]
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


def loss_edge_align(delta_rho_up: Tensor, rgb: Tensor, cfg: SSMLossConfig) -> Tensor:
    if delta_rho_up.ndim == 5:
        delta = delta_rho_up[:, :, 0]
    else:
        delta = delta_rho_up
    g_delta = _grad_mag(delta)
    g_y = _grad_mag(_luma_from_rgb(rgb))
    m_flat = (g_y < cfg.flat_tau).float()
    return _masked_mean(g_delta, m_flat)


def loss_edge_static(rho_final: Tensor, rgb: Tensor, cfg: SSMLossConfig) -> Tensor:
    g_y = _grad_mag(_luma_from_rgb(rgb))
    g_rho = _grad_mag(rho_final)
    m_edge = (g_y > cfg.edge_tau).float()
    if rho_final.shape[1] < 2:
        return rho_final.new_tensor(0.0)
    delta = (g_rho[:, 1:] - g_rho[:, :-1]).abs()
    m_edge_stable = m_edge[:, 1:] * (g_y[:, 1:] - g_y[:, :-1]).abs().lt(cfg.edge_delta_tau).float()
    return _masked_mean(delta, m_edge_stable)


def loss_static(rho_final: Tensor, rgb: Tensor, cfg: SSMLossConfig) -> Tensor:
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
    f_flicker: Optional[Tensor],
    r_warp: Optional[Tensor],
    poses: Optional[Tensor],
    K: Optional[Tensor],
    cfg: SSMLossConfig,
) -> Dict[str, Tensor]:
    losses: Dict[str, Tensor] = {}
    losses["gt"] = loss_gt(rho_final, rho_gt, m_gt, cfg)
    losses["temp"] = loss_temp(
        rho_final, rho_gt, depth_gt, poses, K, m_covis_prev, f_flicker, r_warp, cfg
    )
    losses["anchor"] = loss_anchor(rho_final, rho_pro, c_final, m_gt, cfg)
    losses["res_gate"] = loss_res_gate(delta_rho_up, c_final, m_gt, cfg)
    losses["drift"] = loss_drift(rho_final, c_final, m_gt, cfg)
    losses["smooth"] = loss_smooth(delta_rho_up, rgb, cfg)
    losses["edge_align"] = loss_edge_align(delta_rho_up, rgb, cfg)
    losses["edge_static"] = loss_edge_static(rho_final, rgb, cfg)
    losses["static"] = loss_static(rho_final, rgb, cfg)

    total = (
        losses["gt"]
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
