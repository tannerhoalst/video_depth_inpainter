"""Deterministic, conservative temporal priors for metric-depth stabilization."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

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
    """Immutable inference configuration for the conservative analytic stabilizer."""

    window_size: int = 5
    blend_ratio: float = 0.8
    minimum_depth_m: float = 0.05
    maximum_depth_m: float = 500.0
    minimum_supporting_neighbors: int = 2
    maximum_pair_disagreement_log: float = 0.05
    maximum_log_inverse_depth_correction: float = 0.12
    boundary_threshold_log: float = 0.05
    boundary_dilation_px: int = 1

    def __post_init__(self) -> None:
        if self.window_size < 3 or self.window_size % 2 == 0:
            raise ValueError("window_size must be odd and at least three.")
        if not 0 <= self.blend_ratio <= 1:
            raise ValueError("blend_ratio must lie in [0,1].")
        if not 0 < self.minimum_depth_m < self.maximum_depth_m:
            raise ValueError("Expected 0 < minimum_depth_m < maximum_depth_m.")
        maximum_neighbors = self.window_size - 1
        if not 2 <= self.minimum_supporting_neighbors <= maximum_neighbors:
            raise ValueError(
                "minimum_supporting_neighbors must lie between two and window_size - 1."
            )
        if self.maximum_pair_disagreement_log <= 0:
            raise ValueError("maximum_pair_disagreement_log must be positive.")
        if self.maximum_log_inverse_depth_correction <= 0:
            raise ValueError("maximum_log_inverse_depth_correction must be positive.")
        if self.boundary_threshold_log <= 0:
            raise ValueError("boundary_threshold_log must be positive.")
        if self.boundary_dilation_px < 0:
            raise ValueError("boundary_dilation_px must be non-negative.")

    @property
    def target_index(self) -> int:
        return self.window_size // 2


def _log_inverse(depth_m: Tensor, valid: Tensor) -> Tensor:
    safe_depth = torch.where(valid, depth_m, torch.ones_like(depth_m))
    return -safe_depth.to(torch.promote_types(depth_m.dtype, torch.float32)).clamp_min(1e-6).log()


def _depth_boundary_mask(
    log_inverse: Tensor,
    valid: Tensor,
    *,
    threshold: float,
    dilation_px: int,
) -> Tensor:
    """Mark both sides of valid log-depth discontinuities."""

    boundary = torch.zeros_like(valid)
    horizontal = (
        valid[..., 1:]
        & valid[..., :-1]
        & ((log_inverse[..., 1:] - log_inverse[..., :-1]).abs() >= threshold)
    )
    vertical = (
        valid[..., 1:, :]
        & valid[..., :-1, :]
        & ((log_inverse[..., 1:, :] - log_inverse[..., :-1, :]).abs() >= threshold)
    )
    boundary[..., 1:] |= horizontal
    boundary[..., :-1] |= horizontal
    boundary[..., 1:, :] |= vertical
    boundary[..., :-1, :] |= vertical
    if dilation_px > 0:
        flat = boundary.reshape(-1, 1, *boundary.shape[-2:]).float()
        kernel = 2 * dilation_px + 1
        boundary = (
            F.max_pool2d(flat, kernel, stride=1, padding=dilation_px).reshape_as(boundary) > 0
        )
    return boundary


def prior_log_depth_change(prior_m: Tensor, raw_m: Tensor) -> Tensor:
    """Signed log-depth evidence shared by the fixed and learned median rules."""
    return prior_m.clamp_min(1e-6).log() - raw_m.clamp_min(1e-6).log()


def frame_median(values: Tensor, valid: Tensor) -> Tensor:
    """Median over observed pixels in each frame, or zero for an empty frame."""
    # CUDA median-with-indices is nondeterministic. Select the lower midpoint explicitly.
    ordered = values.float().masked_fill(~valid, torch.inf).flatten(1).sort(dim=1).values
    count = valid.flatten(1).sum(dim=1, keepdim=True)
    median = ordered.gather(1, (count - 1).clamp_min(0) // 2)
    return torch.where(count > 0, median, 0.0).unsqueeze(-1)


def _symmetric_masked_median(values: Tensor, valid: Tensor) -> tuple[Tensor, Tensor]:
    """Return the midpoint median, averaging both middle values for even support."""

    if values.shape != valid.shape or valid.dtype is not torch.bool:
        raise ValueError("values and boolean valid must have identical shapes.")
    sorted_values = (
        torch.where(valid, values, torch.full_like(values, float("inf"))).sort(dim=1).values
    )
    count = valid.sum(dim=1)
    lower_index = ((count - 1).clamp_min(0) // 2).unsqueeze(1)
    upper_index = (count // 2).unsqueeze(1)
    lower = sorted_values.gather(1, lower_index).squeeze(1)
    upper = sorted_values.gather(1, upper_index).squeeze(1)
    median = (lower.float() + upper.float()).mul_(0.5).to(values.dtype)
    median = torch.where(count > 0, median, torch.zeros_like(median))
    return median, count


def flow_robust_log_inverse_depth(
    *,
    raw_depth_m: Tensor,
    raw_depth_valid: Tensor,
    flow_target_to_frame: Tensor,
    correspondence_valid: Tensor,
    correspondence_confidence: Tensor,
    context_frame_valid: Tensor,
    target_index: int,
    minimum_supporting_neighbors: int,
    maximum_pair_disagreement_log: float,
    maximum_log_inverse_depth_correction: float,
    boundary_threshold_log: float,
    boundary_dilation_px: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Estimate target-time depth from confidence-weighted, bracketing temporal pairs.

    Each candidate linearly interpolates aligned log inverse depth between one past and one future
    observation. This preserves first-order camera-space depth change instead of assuming that a
    tracked point has constant depth. Candidate pairs must agree, samples touching a depth boundary
    are rejected, and the final correction remains bounded around raw target depth.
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
    if correspondence_confidence.shape != image_shape:
        raise ValueError("correspondence_confidence must have shape [B,T,H,W].")
    if (
        not correspondence_confidence.is_floating_point()
        or not torch.isfinite(correspondence_confidence).all()
    ):
        raise ValueError("correspondence_confidence must be finite and floating.")
    if torch.any((correspondence_confidence < 0) | (correspondence_confidence > 1)):
        raise ValueError("correspondence_confidence must lie in [0,1].")
    if (
        context_frame_valid.shape != (batch_size, time)
        or context_frame_valid.dtype is not torch.bool
    ):
        raise ValueError("context_frame_valid must be boolean with shape [B,T].")
    if not 0 <= target_index < time:
        raise ValueError("target_index is outside the temporal window.")
    if target_index in {0, time - 1}:
        raise ValueError("target_index must have both past and future temporal context.")
    if not 2 <= minimum_supporting_neighbors <= time - 1:
        raise ValueError("minimum_supporting_neighbors must lie in [2,time-1].")
    if maximum_pair_disagreement_log <= 0 or maximum_log_inverse_depth_correction <= 0:
        raise ValueError("Temporal consensus and correction limits must be positive.")
    if boundary_threshold_log <= 0 or boundary_dilation_px < 0:
        raise ValueError("Boundary threshold must be positive and dilation non-negative.")

    target_valid = raw_depth_valid[:, target_index]
    all_log_inverse = _log_inverse(raw_depth_m, raw_depth_valid)
    target_log_inverse = all_log_inverse[:, target_index]
    all_boundaries = _depth_boundary_mask(
        all_log_inverse,
        raw_depth_valid,
        threshold=boundary_threshold_log,
        dilation_px=boundary_dilation_px,
    )
    target_interior = target_valid & ~all_boundaries[:, target_index]

    sampled_values: dict[int, Tensor] = {}
    sampled_confidence: dict[int, Tensor] = {}
    sampled_validity: dict[int, Tensor] = {}
    for slot in range(time):
        if slot == target_index:
            continue
        sampled_depth, in_bounds = sample_with_flow(
            all_log_inverse[:, slot].unsqueeze(1),
            flow_target_to_frame[:, slot],
            mode="nearest",
        )
        sampled_valid, _ = sample_with_flow(
            raw_depth_valid[:, slot].unsqueeze(1).float(),
            flow_target_to_frame[:, slot],
            mode="nearest",
        )
        sampled_boundary, _ = sample_with_flow(
            all_boundaries[:, slot].unsqueeze(1).float(),
            flow_target_to_frame[:, slot],
            mode="nearest",
        )
        confidence = correspondence_confidence[:, slot].to(all_log_inverse.dtype)
        valid = (
            target_interior
            & context_frame_valid[:, slot, None, None]
            & correspondence_valid[:, slot]
            & in_bounds
            & sampled_valid[:, 0].bool()
            & ~sampled_boundary[:, 0].bool()
            & (confidence > 0)
        )
        sampled_values[slot] = sampled_depth[:, 0].to(all_log_inverse.dtype)
        sampled_confidence[slot] = confidence
        sampled_validity[slot] = valid

    candidates: list[Tensor] = []
    candidate_confidence: list[Tensor] = []
    candidate_validity: list[Tensor] = []
    radius = min(target_index, time - target_index - 1)
    for offset in range(1, radius + 1):
        past = target_index - offset
        future = target_index + offset
        candidate = (sampled_values[past] + sampled_values[future]) * 0.5
        confidence = sampled_confidence[past].sqrt() * sampled_confidence[future].sqrt()
        candidates.append(candidate)
        candidate_confidence.append(confidence)
        candidate_validity.append(sampled_validity[past] & sampled_validity[future])

    candidate_values = torch.stack(candidates, dim=1)
    pair_confidence = torch.stack(candidate_confidence, dim=1)
    pair_valid = torch.stack(candidate_validity, dim=1)
    center, pair_count = _symmetric_masked_median(candidate_values, pair_valid)
    deviation = (candidate_values - center.unsqueeze(1)).abs()
    inlier = pair_valid & (deviation <= maximum_pair_disagreement_log)

    # Each symmetric offset owns two distinct frames, including for off-center targets.
    neighbor_count = 2 * inlier.sum(dim=1)

    weights = pair_confidence * inlier.to(pair_confidence.dtype)
    weight_sum = weights.sum(dim=1)
    normalizer = torch.where(weight_sum > 0, weight_sum, 1.0)
    estimate = (candidate_values * weights).sum(dim=1) / normalizer
    mean_confidence = weight_sum / inlier.sum(dim=1).clamp_min(1)
    mean_deviation = (deviation * weights).sum(dim=1) / normalizer
    consensus_strength = (1 - mean_deviation / maximum_pair_disagreement_log).clamp(0, 1)
    support = (
        target_interior
        & (pair_count > 0)
        & (neighbor_count >= minimum_supporting_neighbors)
        & (weight_sum > 0)
    )
    correction = (estimate - target_log_inverse).clamp(
        -maximum_log_inverse_depth_correction,
        maximum_log_inverse_depth_correction,
    )
    robust = torch.where(
        support,
        target_log_inverse + correction,
        target_log_inverse,
    )
    support_confidence = torch.where(
        support,
        (mean_confidence * consensus_strength).clamp(0, 1),
        torch.zeros_like(mean_confidence),
    )
    return robust, support, support_confidence


def build_temporal_depth_prior(
    *,
    raw_depth_m: Tensor,
    raw_depth_valid: Tensor,
    flow_target_to_frame: Tensor,
    correspondence_valid: Tensor,
    correspondence_confidence: Tensor,
    context_frame_valid: Tensor,
    target_index: int,
    blend_ratio: float,
    minimum_depth_m: float,
    maximum_depth_m: float,
    minimum_supporting_neighbors: int = 2,
    maximum_pair_disagreement_log: float = 0.05,
    maximum_log_inverse_depth_correction: float = 0.12,
    boundary_threshold_log: float = 0.05,
    boundary_dilation_px: int = 1,
) -> TemporalDepthPrior:
    """Blend raw depth with a bounded confidence-weighted temporal estimate."""

    if not 0 <= blend_ratio <= 1:
        raise ValueError("blend_ratio must lie in [0,1].")
    if not 0 < minimum_depth_m < maximum_depth_m:
        raise ValueError("Expected 0 < minimum_depth_m < maximum_depth_m.")

    target_depth = raw_depth_m[:, target_index]
    target_valid = raw_depth_valid[:, target_index]
    raw_log_inverse = _log_inverse(target_depth, target_valid)
    robust_log_inverse, temporal_support, support_confidence = flow_robust_log_inverse_depth(
        raw_depth_m=raw_depth_m,
        raw_depth_valid=raw_depth_valid,
        flow_target_to_frame=flow_target_to_frame,
        correspondence_valid=correspondence_valid,
        correspondence_confidence=correspondence_confidence,
        context_frame_valid=context_frame_valid,
        target_index=target_index,
        minimum_supporting_neighbors=minimum_supporting_neighbors,
        maximum_pair_disagreement_log=maximum_pair_disagreement_log,
        maximum_log_inverse_depth_correction=maximum_log_inverse_depth_correction,
        boundary_threshold_log=boundary_threshold_log,
        boundary_dilation_px=boundary_dilation_px,
    )
    blend_weight = support_confidence.to(raw_log_inverse.dtype) * blend_ratio
    blended_log_inverse = torch.lerp(
        raw_log_inverse,
        robust_log_inverse,
        blend_weight,
    )
    depth_m = torch.exp(-blended_log_inverse).clamp(
        minimum_depth_m,
        maximum_depth_m,
    )
    depth_m = torch.where(
        blend_weight > 0, depth_m, target_depth.clamp(minimum_depth_m, maximum_depth_m)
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
