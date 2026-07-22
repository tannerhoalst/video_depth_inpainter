from __future__ import annotations

from typing import Dict, Optional

import torch
from torch import Tensor

from .geometry import forward_warp, relative_transform
from .losses import _grad_mag, _luma_from_rgb


def mae_rho(rho_pred: Tensor, rho_gt: Tensor, mask: Optional[Tensor] = None) -> Tensor:
    diff = (rho_pred - rho_gt).abs()
    if mask is None:
        return diff.mean()
    denom = mask.sum().clamp_min(1.0)
    return (diff * mask).sum() / denom


def _masked_mean_per_frame(values: Tensor, mask: Optional[Tensor] = None) -> Tensor:
    if mask is None:
        return values.mean(dim=(0, 2, 3))
    mask = mask.to(dtype=values.dtype)
    denom = mask.sum(dim=(0, 2, 3)).clamp_min(1.0)
    return (values * mask).sum(dim=(0, 2, 3)) / denom


def per_frame_mae_rho(rho_pred: Tensor, rho_gt: Tensor, mask: Optional[Tensor] = None) -> Tensor:
    diff = (rho_pred - rho_gt).abs()
    return _masked_mean_per_frame(diff, mask)


def temporal_stability(rho_pred: Tensor, mask: Optional[Tensor] = None) -> Tensor:
    if rho_pred.shape[1] < 2:
        return rho_pred.new_tensor(0.0)
    diff = (rho_pred[:, 1:] - rho_pred[:, :-1]).abs()
    if mask is None:
        return diff.mean()
    m = mask[:, 1:]
    denom = m.sum().clamp_min(1.0)
    return (diff * m).sum() / denom


def per_frame_temporal_stability(rho_pred: Tensor, mask: Optional[Tensor] = None) -> Tensor:
    if rho_pred.shape[1] < 2:
        return rho_pred.new_zeros((rho_pred.shape[1],))
    diff = (rho_pred[:, 1:] - rho_pred[:, :-1]).abs()
    mask_t = mask[:, 1:] if mask is not None else None
    curve = _masked_mean_per_frame(diff, mask_t)
    return torch.cat([curve.new_zeros(1), curve], dim=0)


def motion_compensated_temporal_stability(
    rho_pred: Tensor,
    depth_ref: Tensor,
    poses: Tensor,
    K: Tensor,
    *,
    mask: Optional[Tensor] = None,
    m_covis_prev: Optional[Tensor] = None,
    occlusion_tol: float = 0.01,
    min_depth: float = 1e-4,
) -> Tensor:
    if rho_pred.shape[1] < 2:
        return rho_pred.new_tensor(0.0)
    warped = _compute_temporal_warp(
        rho_pred,
        depth_ref,
        poses,
        K,
        occlusion_tol=occlusion_tol,
        min_depth=min_depth,
    )
    diff = (rho_pred[:, 1:] - warped[:, 1:]).abs()
    w = None
    if mask is not None:
        w = mask[:, 1:]
    if m_covis_prev is not None:
        w = m_covis_prev[:, 1:] if w is None else w * m_covis_prev[:, 1:]
    if w is None:
        return diff.mean()
    denom = w.sum()
    if float(denom.item()) <= 0.0:
        return diff.new_tensor(0.0)
    return (diff * w).sum() / denom


def per_frame_motion_compensated_stability(
    rho_pred: Tensor,
    depth_ref: Tensor,
    poses: Tensor,
    K: Tensor,
    *,
    mask: Optional[Tensor] = None,
    m_covis_prev: Optional[Tensor] = None,
    occlusion_tol: float = 0.01,
    min_depth: float = 1e-4,
) -> Tensor:
    if rho_pred.shape[1] < 2:
        return rho_pred.new_zeros((rho_pred.shape[1],))
    warped = _compute_temporal_warp(
        rho_pred,
        depth_ref,
        poses,
        K,
        occlusion_tol=occlusion_tol,
        min_depth=min_depth,
    )
    diff = (rho_pred - warped).abs()
    w = mask
    if m_covis_prev is not None:
        w = m_covis_prev if w is None else w * m_covis_prev
    diff = diff[:, 1:]
    w = w[:, 1:] if w is not None else None
    curve = _masked_mean_per_frame(diff, w)
    return torch.cat([curve.new_zeros(1), curve], dim=0)


def drift_metric(rho_pred: Tensor, mask: Optional[Tensor] = None) -> Tensor:
    if rho_pred.shape[1] < 2:
        return rho_pred.new_tensor(0.0)
    if mask is None:
        mask = torch.ones_like(rho_pred)
    means = (rho_pred * mask).sum(dim=(-1, -2)) / mask.sum(dim=(-1, -2)).clamp_min(1.0)
    return means.var(dim=1, unbiased=False).mean()


def edge_boiling(
    rho_pred: Tensor, rgb: Tensor, edge_tau: float = 0.05, edge_delta_tau: float = 0.02
) -> Tensor:
    if rho_pred.shape[1] < 2:
        return rho_pred.new_tensor(0.0)
    g_y = _grad_mag(_luma_from_rgb(rgb))
    g_rho = _grad_mag(rho_pred)
    m_edge = (g_y > edge_tau).float()
    m_stable = m_edge[:, 1:] * (g_y[:, 1:] - g_y[:, :-1]).abs().lt(edge_delta_tau).float()
    delta = (g_rho[:, 1:] - g_rho[:, :-1]).abs()
    denom = m_stable.sum().clamp_min(1.0)
    return (delta * m_stable).sum() / denom


def per_frame_edge_boiling(
    rho_pred: Tensor, rgb: Tensor, edge_tau: float = 0.05, edge_delta_tau: float = 0.02
) -> Tensor:
    if rho_pred.shape[1] < 2:
        return rho_pred.new_zeros((rho_pred.shape[1],))
    g_y = _grad_mag(_luma_from_rgb(rgb))
    g_rho = _grad_mag(rho_pred)
    m_edge = (g_y > edge_tau).float()
    m_stable = m_edge[:, 1:] * (g_y[:, 1:] - g_y[:, :-1]).abs().lt(edge_delta_tau).float()
    delta = (g_rho[:, 1:] - g_rho[:, :-1]).abs()
    curve = _masked_mean_per_frame(delta, m_stable)
    return torch.cat([curve.new_zeros(1), curve], dim=0)


def _compute_temporal_warp(
    value_seq: Tensor,
    depth_seq: Tensor,
    poses: Tensor,
    K: Tensor,
    occlusion_tol: float = 0.01,
    min_depth: float = 1e-4,
) -> Tensor:
    _, time, _, _ = value_seq.shape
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
            transform_inverse_depth=True,
        )
        warped[:, t : t + 1] = warp
    return warped


def compute_metrics(
    rho_pred: Tensor,
    rho_gt: Optional[Tensor] = None,
    mask: Optional[Tensor] = None,
    rgb: Optional[Tensor] = None,
    poses: Optional[Tensor] = None,
    K: Optional[Tensor] = None,
    depth_ref: Optional[Tensor] = None,
    m_covis_prev: Optional[Tensor] = None,
) -> Dict[str, Tensor]:
    metrics: Dict[str, Tensor] = {}
    if rho_gt is not None:
        metrics["mae_rho"] = mae_rho(rho_pred, rho_gt, mask)
    metrics["temporal_stability"] = temporal_stability(rho_pred, mask)
    if poses is not None and K is not None and depth_ref is not None:
        metrics["temporal_stability_mc"] = motion_compensated_temporal_stability(
            rho_pred,
            depth_ref,
            poses,
            K,
            mask=mask,
            m_covis_prev=m_covis_prev,
        )
    metrics["drift"] = drift_metric(rho_pred, mask)
    if rgb is not None:
        metrics["edge_boiling"] = edge_boiling(rho_pred, rgb)
    if poses is not None and K is not None:
        metrics.update(warp_artifact_metrics(rho_pred, poses, K))
    return metrics


def warp_artifact_metrics(
    rho_pred: Tensor, poses: Tensor, K: Tensor, occlusion_tol: float = 0.01, min_depth: float = 1e-4
) -> Dict[str, Tensor]:
    if rho_pred.shape[1] < 2:
        return {
            "warp_hole_ratio": rho_pred.new_tensor(0.0),
            "disocclusion_ratio": rho_pred.new_tensor(0.0),
        }
    depth = torch.zeros_like(rho_pred)
    valid = rho_pred > 0
    depth[valid] = 1.0 / (rho_pred[valid] + 1e-8)

    hole_ratios = []
    disocclusion_ratios = []
    for t in range(1, rho_pred.shape[1]):
        T_prev_to_curr = relative_transform(poses[:, t - 1], poses[:, t])
        ones = torch.ones_like(depth[:, t - 1 : t])
        _, mask = forward_warp(
            ones,
            depth[:, t - 1 : t],
            T_prev_to_curr,
            K,
            occlusion_tol=occlusion_tol,
            min_depth=min_depth,
        )
        curr_valid = (depth[:, t : t + 1] > min_depth).float()
        holes = (1.0 - mask) * curr_valid
        hole_ratios.append(holes.mean())
        denom = curr_valid.sum().clamp_min(1.0)
        disocclusion_ratios.append(holes.sum() / denom)

    return {
        "warp_hole_ratio": torch.stack(hole_ratios).mean(),
        "disocclusion_ratio": torch.stack(disocclusion_ratios).mean(),
    }


__all__ = [
    "compute_metrics",
    "mae_rho",
    "per_frame_mae_rho",
    "temporal_stability",
    "per_frame_temporal_stability",
    "motion_compensated_temporal_stability",
    "per_frame_motion_compensated_stability",
    "drift_metric",
    "edge_boiling",
    "per_frame_edge_boiling",
    "warp_artifact_metrics",
]
