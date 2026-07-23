from __future__ import annotations

import math
from typing import Optional

import torch
from torch import Tensor

from .confidence_contract import require_prob_map
from .geometry import forward_warp, relative_transform


def temporal_ema(rho: Tensor, alpha: float) -> Tensor:
    """Apply the locked same-pixel causal EMA baseline."""
    if not 0.0 <= alpha < 1.0:
        raise ValueError(f"alpha must lie in [0,1), got {alpha}.")
    if rho.ndim != 4:
        raise ValueError(f"rho must be shaped (B,T,H,W), got {tuple(rho.shape)}.")
    if rho.shape[1] == 0:
        return rho
    ema = torch.empty_like(rho)
    ema[:, 0] = rho[:, 0]
    for frame_idx in range(1, rho.shape[1]):
        ema[:, frame_idx] = (
            alpha * ema[:, frame_idx - 1] + (1.0 - alpha) * rho[:, frame_idx]
        )
    return ema


def _prepare_support(
    support: Optional[Tensor],
    rho: Tensor,
    *,
    name: str,
) -> Tensor:
    if support is None:
        return torch.ones_like(rho)
    if support.ndim == 5 and support.shape[2] == 1:
        support = support[:, :, 0]
    if support.shape != rho.shape:
        raise ValueError(f"{name} must match rho, got {tuple(support.shape)}.")
    require_prob_map(name, support)
    return support.to(device=rho.device, dtype=rho.dtype)


def geometry_aware_robust_filter(
    rho: Tensor,
    poses: Tensor,
    K: Tensor,
    *,
    support_prev: Optional[Tensor] = None,
    support_next: Optional[Tensor] = None,
    neighbor_weight: float = 1.0,
    residual_scale_log: float = 0.08,
    occlusion_tol: float = 0.01,
    min_depth: float = 1e-4,
) -> Tensor:
    """Fuse immediate neighbors after a physical, visibility-aware depth warp.

    This locked non-learned baseline is symmetric and non-recursive, so it cannot
    accumulate long-horizon drift. Fusion happens in log inverse depth with a
    redescending Gaussian weight on geometric disagreement.
    """
    if rho.ndim != 4:
        raise ValueError(f"rho must be shaped (B,T,H,W), got {tuple(rho.shape)}.")
    batch, time, _, _ = rho.shape
    if poses.shape != (batch, time, 4, 4):
        raise ValueError(
            "poses must be shaped (B,T,4,4), "
            f"got {tuple(poses.shape)} for rho {tuple(rho.shape)}."
        )
    if K.ndim == 2:
        K = K.unsqueeze(0)
    if K.shape != (batch, 3, 3):
        raise ValueError(f"K must be shaped (B,3,3), got {tuple(K.shape)}.")
    if neighbor_weight < 0.0 or not math.isfinite(neighbor_weight):
        raise ValueError("neighbor_weight must be finite and non-negative.")
    if residual_scale_log <= 0.0 or not math.isfinite(residual_scale_log):
        raise ValueError("residual_scale_log must be finite and positive.")
    if time < 2 or neighbor_weight == 0.0:
        return rho.clone()

    support_prev_t = _prepare_support(support_prev, rho, name="support_prev")
    support_next_t = _prepare_support(support_next, rho, name="support_next")
    rho_safe = torch.clamp(rho, min=1e-8)
    log_rho = torch.log(rho_safe)
    numerator = log_rho.clone()
    denominator = torch.ones_like(rho)

    def _accumulate(source_idx: int, target_idx: int, support: Tensor) -> None:
        source_rho = rho[:, source_idx : source_idx + 1]
        source_depth = source_rho.reciprocal()
        transform = relative_transform(poses[:, source_idx], poses[:, target_idx])
        warped, valid = forward_warp(
            source_rho,
            source_depth,
            transform,
            K,
            occlusion_tol=occlusion_tol,
            min_depth=min_depth,
            transform_inverse_depth=True,
        )
        warped = warped[:, 0]
        valid = valid[:, 0]
        log_warped = torch.log(torch.clamp(warped, min=1e-8))
        residual = (log_warped - log_rho[:, target_idx]).abs()
        robust = torch.exp(-0.5 * (residual / residual_scale_log).square())
        weight = neighbor_weight * valid * support[:, target_idx] * robust
        numerator[:, target_idx].add_(weight * log_warped)
        denominator[:, target_idx].add_(weight)

    for frame_idx in range(1, time):
        _accumulate(frame_idx - 1, frame_idx, support_prev_t)
    for frame_idx in range(time - 1):
        _accumulate(frame_idx + 1, frame_idx, support_next_t)

    filtered = torch.exp(numerator / denominator.clamp_min(1e-8))
    valid_input = torch.isfinite(rho) & (rho > 0)
    return torch.where(valid_input, filtered, rho)


__all__ = ["geometry_aware_robust_filter", "temporal_ema"]
