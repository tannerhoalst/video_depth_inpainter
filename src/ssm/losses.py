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
    lambda_overlap: float = 0.1
    lambda_edge_static: float = 0.05
    lambda_static: float = 1.0
    lambda_anchor_real: float = 1.0
    lambda_res_gate_real: float = 1.0
    gamma_flicker: float = 0.5
    w_temp_max: float = 2.0
    drift_delta: int = 16
    smooth_alpha: float = 10.0
    flat_tau: float = 0.03
    edge_tau: float = 0.05
    edge_delta_tau: float = 0.02
    static_tau_y: float = 0.02
    static_tau_edge: float = 0.02
    use_huber: bool = False
    huber_delta: float = 0.1
    anchor_trust: float = 0.8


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


def _luma_from_rgb(rgb: Tensor) -> Tensor:
    if rgb.shape[2] != 3:
        raise ValueError("Expected rgb shaped (B,T,3,H,W).")
    r = rgb[:, :, 0]
    g = rgb[:, :, 1]
    b = rgb[:, :, 2]
    return 0.2989 * r + 0.5870 * g + 0.1140 * b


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
    cfg: SSMLossConfig,
) -> Tensor:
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
        w_temp = w_temp * torch.clamp(1.0 + cfg.gamma_flicker * f_flicker, 1.0, cfg.w_temp_max)
    return _masked_mean(diff, w_temp)


def loss_anchor(
    rho_final: Tensor, rho_pro: Tensor, c_final: Tensor, m_gt: Optional[Tensor], cfg: SSMLossConfig
) -> Tensor:
    diff = (rho_final - rho_pro).abs()
    w = c_final.detach()
    if m_gt is not None:
        w = w * m_gt
    return _masked_mean(diff, w)


def loss_res_gate(
    delta_rho_guided: Tensor, c_final: Tensor, m_gt: Optional[Tensor], cfg: SSMLossConfig
) -> Tensor:
    delta = delta_rho_guided
    if delta.ndim == 5:
        delta = delta[:, :, 0]
    w = c_final.detach()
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
        mu_t = _masked_mean(rho_final[:, t], m_trust[:, t])
        mu.append(mu_t)
    mu = torch.stack(mu, dim=0)
    delta = mu[cfg.drift_delta :] - mu[:-cfg.drift_delta]
    return (delta * delta).mean()


def loss_smooth(delta_rho_guided: Tensor, rgb: Tensor, cfg: SSMLossConfig) -> Tensor:
    if delta_rho_guided.ndim == 5:
        delta = delta_rho_guided[:, :, 0]
    else:
        delta = delta_rho_guided
    g_delta = _grad_mag(delta)
    luma = _luma_from_rgb(rgb)
    g_y = _grad_mag(luma)
    weight = torch.exp(-cfg.smooth_alpha * g_y)
    return _masked_mean(g_delta, weight)


def loss_edge_align(delta_rho_guided: Tensor, rgb: Tensor, cfg: SSMLossConfig) -> Tensor:
    if delta_rho_guided.ndim == 5:
        delta = delta_rho_guided[:, :, 0]
    else:
        delta = delta_rho_guided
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


def loss_overlap(rho_a: Tensor, rho_b: Tensor, m_gt: Optional[Tensor]) -> Tensor:
    diff = (rho_a - rho_b).abs()
    return _masked_mean(diff, m_gt)


def loss_static(rho_final: Tensor, rgb: Tensor, cfg: SSMLossConfig) -> Tensor:
    if rho_final.shape[1] < 2:
        return rho_final.new_tensor(0.0)
    luma = _luma_from_rgb(rgb)
    delta_y = (luma[:, 1:] - luma[:, :-1]).abs()
    g_y = _grad_mag(luma)
    delta_g = (g_y[:, 1:] - g_y[:, :-1]).abs()
    m_static = (delta_y < cfg.static_tau_y).float() * (delta_g < cfg.static_tau_edge).float()
    diff = (rho_final[:, 1:] - rho_final[:, :-1]).abs()
    return _masked_mean(diff, m_static)


def compute_supervised_losses(
    rho_final: Tensor,
    rho_pro: Tensor,
    rho_gt: Tensor,
    depth_gt: Tensor,
    delta_rho_guided: Tensor,
    rgb: Tensor,
    c_final: Tensor,
    m_gt: Optional[Tensor],
    m_covis_prev: Optional[Tensor],
    f_flicker: Optional[Tensor],
    poses: Optional[Tensor],
    K: Optional[Tensor],
    cfg: SSMLossConfig,
) -> Dict[str, Tensor]:
    losses: Dict[str, Tensor] = {}
    losses["gt"] = loss_gt(rho_final, rho_gt, m_gt, cfg)
    losses["temp"] = loss_temp(
        rho_final, rho_gt, depth_gt, poses, K, m_covis_prev, f_flicker, cfg
    )
    losses["anchor"] = loss_anchor(rho_final, rho_pro, c_final, m_gt, cfg)
    losses["res_gate"] = loss_res_gate(delta_rho_guided, c_final, m_gt, cfg)
    losses["drift"] = loss_drift(rho_final, c_final, m_gt, cfg)
    losses["smooth"] = loss_smooth(delta_rho_guided, rgb, cfg)
    losses["edge_align"] = loss_edge_align(delta_rho_guided, rgb, cfg)
    losses["edge_static"] = loss_edge_static(rho_final, rgb, cfg)

    total = (
        losses["gt"]
        + cfg.lambda_temp * losses["temp"]
        + cfg.lambda_anchor * losses["anchor"]
        + cfg.lambda_res_gate * losses["res_gate"]
        + cfg.lambda_drift * losses["drift"]
        + cfg.lambda_smooth * losses["smooth"]
        + cfg.lambda_edge_align * losses["edge_align"]
        + cfg.lambda_edge_static * losses["edge_static"]
    )
    losses["total"] = total
    return losses


def compute_real_video_losses(
    rho_final: Tensor,
    rho_pro: Tensor,
    delta_rho_guided: Tensor,
    rgb: Tensor,
    c_final: Tensor,
    cfg: SSMLossConfig,
) -> Dict[str, Tensor]:
    losses: Dict[str, Tensor] = {}
    losses["static"] = loss_static(rho_final, rgb, cfg)
    losses["edge_static"] = loss_edge_static(rho_final, rgb, cfg)
    losses["anchor"] = loss_anchor(rho_final, rho_pro, c_final, None, cfg)
    losses["res_gate"] = loss_res_gate(delta_rho_guided, c_final, None, cfg)
    total = (
        cfg.lambda_static * losses["static"]
        + cfg.lambda_edge_static * losses["edge_static"]
        + cfg.lambda_anchor_real * losses["anchor"]
        + cfg.lambda_res_gate_real * losses["res_gate"]
    )
    losses["total"] = total
    return losses


__all__ = [
    "SSMLossConfig",
    "compute_supervised_losses",
    "compute_real_video_losses",
    "loss_overlap",
]
