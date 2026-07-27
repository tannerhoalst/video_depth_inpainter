"""Deterministic flow-robust temporal priors for depth stabilization."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .correspondence import sample_with_flow


@dataclass(frozen=True, slots=True)
class TemporalDepthPrior:
    """A raw-anchored temporal prior expressed in log inverse depth."""

    depth_m: Tensor
    log_inverse_depth: Tensor
    valid: Tensor
    robust_log_inverse_depth: Tensor
    temporal_support: Tensor
    blend_weight: Tensor


@dataclass(frozen=True, slots=True)
class CalibratedTemporalDepthPriorConfig:
    """Immutable inference configuration for the calibrated analytic stabilizer."""

    window_size: int = 5
    blend_ratio: float = 0.8
    minimum_depth_m: float = 0.05
    maximum_depth_m: float = 500.0

    def __post_init__(self) -> None:
        if self.window_size < 3 or self.window_size % 2 == 0:
            raise ValueError("window_size must be odd and at least three.")
        if not 0 <= self.blend_ratio <= 1:
            raise ValueError("blend_ratio must lie in [0,1].")
        if not 0 < self.minimum_depth_m < self.maximum_depth_m:
            raise ValueError("Expected 0 < minimum_depth_m < maximum_depth_m.")

    @property
    def target_index(self) -> int:
        return self.window_size // 2


def _log_inverse(depth_m: Tensor, valid: Tensor) -> Tensor:
    safe_depth = torch.where(valid, depth_m, torch.ones_like(depth_m))
    return -safe_depth.clamp_min(1e-6).log()


def flow_robust_log_inverse_depth(
    *,
    raw_depth_m: Tensor,
    raw_depth_valid: Tensor,
    flow_target_to_frame: Tensor,
    correspondence_valid: Tensor,
    context_frame_valid: Tensor,
    target_index: int,
) -> tuple[Tensor, Tensor]:
    """Warp valid neighboring depth to the target and take a robust temporal median.

    The target estimate is always included as one candidate. Unsupported pixels therefore fall
    back exactly to raw target depth, while ``temporal_support`` records where at least one
    trustworthy neighboring observation contributed.
    """

    if raw_depth_m.ndim != 4:
        raise ValueError("raw_depth_m must have shape [B,T,H,W].")
    batch_size, time, height, width = raw_depth_m.shape
    image_shape = (batch_size, time, height, width)
    if raw_depth_valid.shape != image_shape or raw_depth_valid.dtype is not torch.bool:
        raise ValueError("raw_depth_valid must be boolean with shape [B,T,H,W].")
    if flow_target_to_frame.shape != (batch_size, time, 2, height, width):
        raise ValueError("flow_target_to_frame must have shape [B,T,2,H,W].")
    if correspondence_valid.shape != image_shape or correspondence_valid.dtype is not torch.bool:
        raise ValueError("correspondence_valid must be boolean with shape [B,T,H,W].")
    if (
        context_frame_valid.shape != (batch_size, time)
        or context_frame_valid.dtype is not torch.bool
    ):
        raise ValueError("context_frame_valid must be boolean with shape [B,T].")
    if not 0 <= target_index < time:
        raise ValueError("target_index is outside the temporal window.")

    target_valid = raw_depth_valid[:, target_index]
    target_log_inverse = _log_inverse(
        raw_depth_m[:, target_index],
        target_valid,
    )
    candidates = [target_log_inverse]
    candidate_validity = [target_valid]
    neighbor_support = torch.zeros_like(target_valid)
    all_log_inverse = _log_inverse(raw_depth_m, raw_depth_valid)

    for slot in range(time):
        if slot == target_index:
            continue
        sampled_depth, in_bounds = sample_with_flow(
            all_log_inverse[:, slot].unsqueeze(1),
            flow_target_to_frame[:, slot],
        )
        sampled_valid, _ = sample_with_flow(
            raw_depth_valid[:, slot].unsqueeze(1).float(),
            flow_target_to_frame[:, slot],
            mode="nearest",
        )
        valid = (
            target_valid
            & context_frame_valid[:, slot, None, None]
            & correspondence_valid[:, slot]
            & in_bounds
            & sampled_valid[:, 0].bool()
        )
        candidates.append(sampled_depth[:, 0])
        candidate_validity.append(valid)
        neighbor_support |= valid

    values = torch.stack(candidates, dim=1)
    validity = torch.stack(candidate_validity, dim=1)
    values = torch.where(validity, values, torch.full_like(values, float("nan")))
    robust = torch.nanmedian(values.float(), dim=1).values.to(values.dtype)
    robust = torch.where(
        neighbor_support & torch.isfinite(robust),
        robust,
        target_log_inverse,
    )
    return robust, neighbor_support


def build_temporal_depth_prior(
    *,
    raw_depth_m: Tensor,
    raw_depth_valid: Tensor,
    flow_target_to_frame: Tensor,
    correspondence_valid: Tensor,
    context_frame_valid: Tensor,
    target_index: int,
    blend_ratio: float,
    minimum_depth_m: float,
    maximum_depth_m: float,
) -> TemporalDepthPrior:
    """Blend raw and flow-robust estimates linearly in log inverse depth."""

    if not 0 <= blend_ratio <= 1:
        raise ValueError("blend_ratio must lie in [0,1].")
    if not 0 < minimum_depth_m < maximum_depth_m:
        raise ValueError("Expected 0 < minimum_depth_m < maximum_depth_m.")

    target_depth = raw_depth_m[:, target_index]
    target_valid = raw_depth_valid[:, target_index]
    raw_log_inverse = _log_inverse(target_depth, target_valid)
    robust_log_inverse, temporal_support = flow_robust_log_inverse_depth(
        raw_depth_m=raw_depth_m,
        raw_depth_valid=raw_depth_valid,
        flow_target_to_frame=flow_target_to_frame,
        correspondence_valid=correspondence_valid,
        context_frame_valid=context_frame_valid,
        target_index=target_index,
    )
    blend_weight = temporal_support.to(raw_log_inverse.dtype) * blend_ratio
    blended_log_inverse = torch.lerp(
        raw_log_inverse,
        robust_log_inverse,
        blend_weight,
    )
    depth_m = torch.exp(-blended_log_inverse).clamp(
        minimum_depth_m,
        maximum_depth_m,
    )
    depth_m = torch.where(target_valid, depth_m, torch.zeros_like(depth_m))
    return TemporalDepthPrior(
        depth_m=depth_m,
        log_inverse_depth=blended_log_inverse,
        valid=target_valid,
        robust_log_inverse_depth=robust_log_inverse,
        temporal_support=temporal_support & target_valid,
        blend_weight=blend_weight,
    )


__all__ = [
    "CalibratedTemporalDepthPriorConfig",
    "TemporalDepthPrior",
    "build_temporal_depth_prior",
    "flow_robust_log_inverse_depth",
]
