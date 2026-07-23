from __future__ import annotations

from typing import Dict, Optional

import torch
from torch import Tensor
from torch.nn import functional as F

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
    warped, warp_valid = _compute_temporal_warp(
        rho_pred,
        depth_ref,
        poses,
        K,
        occlusion_tol=occlusion_tol,
        min_depth=min_depth,
    )
    diff = (rho_pred[:, 1:] - warped[:, 1:]).abs()
    w: Optional[Tensor] = warp_valid[:, 1:]
    if mask is not None:
        w = w * mask[:, 1:]
    if m_covis_prev is not None:
        w = w * m_covis_prev[:, 1:]
    denom = w.sum()
    if float(denom.item()) <= 0.0:
        return diff.new_tensor(0.0)
    return (diff * w).sum() / denom


def disparity_flicker(
    rho_pred: Tensor,
    depth_ref: Tensor,
    poses: Tensor,
    K: Tensor,
    *,
    baseline_m: float = 0.065,
    mask: Optional[Tensor] = None,
    m_covis_prev: Optional[Tensor] = None,
    occlusion_tol: float = 0.01,
    min_depth: float = 1e-4,
) -> Tensor:
    """Motion-compensated horizontal-disparity flicker in pixels."""
    if baseline_m <= 0:
        raise ValueError("baseline_m must be positive.")
    if rho_pred.shape[1] < 2:
        return rho_pred.new_tensor(0.0)
    if K.ndim == 2:
        K = K.unsqueeze(0)
    warped, warp_valid = _compute_temporal_warp(
        rho_pred,
        depth_ref,
        poses,
        K,
        occlusion_tol=occlusion_tol,
        min_depth=min_depth,
    )
    fx_baseline = K[:, 0, 0].to(rho_pred).view(-1, 1, 1, 1) * float(baseline_m)
    diff = (rho_pred[:, 1:] - warped[:, 1:]).abs() * fx_baseline
    weight = warp_valid[:, 1:]
    if mask is not None:
        weight = weight * mask[:, 1:]
    if m_covis_prev is not None:
        weight = weight * m_covis_prev[:, 1:]
    denominator = weight.sum()
    if float(denominator.item()) <= 0.0:
        return diff.new_tensor(0.0)
    return (diff * weight).sum() / denominator


def depth_boundary_f1(
    rho_pred: Tensor,
    rho_gt: Tensor,
    *,
    mask: Optional[Tensor] = None,
    log_gradient_threshold: float = 0.05,
    tolerance_px: int = 1,
) -> Tensor:
    """Depth-boundary F1 with a fixed log-inverse-depth threshold and pixel tolerance."""
    if log_gradient_threshold <= 0:
        raise ValueError("log_gradient_threshold must be positive.")
    if tolerance_px < 0:
        raise ValueError("tolerance_px must be non-negative.")
    pred_log = torch.log(torch.clamp(rho_pred, min=1e-8))
    gt_log = torch.log(torch.clamp(rho_gt, min=1e-8))
    pred_edge = _grad_mag(pred_log) > log_gradient_threshold
    gt_edge = _grad_mag(gt_log) > log_gradient_threshold
    valid = torch.ones_like(pred_edge, dtype=torch.bool)
    if mask is not None:
        valid &= mask > 0
    pred_edge &= valid
    gt_edge &= valid

    if tolerance_px > 0:
        kernel = 2 * tolerance_px + 1
        pred_near = (
            F.max_pool2d(
                pred_edge.reshape(-1, 1, *pred_edge.shape[-2:]).float(),
                kernel,
                stride=1,
                padding=tolerance_px,
            ).reshape_as(pred_edge)
            > 0
        )
        gt_near = (
            F.max_pool2d(
                gt_edge.reshape(-1, 1, *gt_edge.shape[-2:]).float(),
                kernel,
                stride=1,
                padding=tolerance_px,
            ).reshape_as(gt_edge)
            > 0
        )
    else:
        pred_near = pred_edge
        gt_near = gt_edge

    pred_count = pred_edge.sum().to(dtype=rho_pred.dtype)
    gt_count = gt_edge.sum().to(dtype=rho_pred.dtype)
    if float(pred_count.item()) == 0.0 and float(gt_count.item()) == 0.0:
        return rho_pred.new_tensor(1.0)
    precision = (pred_edge & gt_near).sum().to(rho_pred.dtype) / pred_count.clamp_min(1.0)
    recall = (gt_edge & pred_near).sum().to(rho_pred.dtype) / gt_count.clamp_min(1.0)
    return 2.0 * precision * recall / (precision + recall).clamp_min(1e-8)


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
    warped, warp_valid = _compute_temporal_warp(
        rho_pred,
        depth_ref,
        poses,
        K,
        occlusion_tol=occlusion_tol,
        min_depth=min_depth,
    )
    diff = (rho_pred - warped).abs()
    w: Optional[Tensor] = warp_valid
    if mask is not None:
        w = w * mask
    if m_covis_prev is not None:
        w = w * m_covis_prev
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
) -> tuple[Tensor, Tensor]:
    _, time, _, _ = value_seq.shape
    warped = torch.zeros_like(value_seq)
    valid = torch.zeros_like(value_seq)
    for t in range(1, time):
        T_prev_to_curr = relative_transform(poses[:, t - 1], poses[:, t])
        value_prev = value_seq[:, t - 1 : t]
        depth_prev = depth_seq[:, t - 1 : t]
        warp, mask = forward_warp(
            value_prev,
            depth_prev,
            T_prev_to_curr,
            K,
            occlusion_tol=occlusion_tol,
            min_depth=min_depth,
            transform_inverse_depth=True,
        )
        warped[:, t : t + 1] = warp
        valid[:, t : t + 1] = mask
    return warped, valid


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
        metrics["depth_boundary_f1"] = depth_boundary_f1(
            rho_pred,
            rho_gt,
            mask=mask,
        )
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
        metrics["disparity_flicker_px"] = disparity_flicker(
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
    "disparity_flicker",
    "depth_boundary_f1",
    "per_frame_motion_compensated_stability",
    "drift_metric",
    "edge_boiling",
    "per_frame_edge_boiling",
    "warp_artifact_metrics",
]
