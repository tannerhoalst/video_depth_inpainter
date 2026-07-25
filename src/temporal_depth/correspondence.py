"""Geometry-correct utilities for directional bidirectional optical flow."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F


def _batched_flow(flow: Tensor, name: str) -> tuple[Tensor, bool]:
    squeeze = flow.ndim == 3
    if squeeze:
        flow = flow.unsqueeze(0)
    if flow.ndim != 4 or flow.shape[1] != 2 or not flow.is_floating_point():
        raise ValueError(f"{name} must be floating with shape [B,2,H,W] or [2,H,W].")
    if not torch.isfinite(flow).all():
        raise ValueError(f"{name} must be finite.")
    return flow, squeeze


def resize_flow(flow: Tensor, size: tuple[int, int]) -> Tensor:
    """Resize a pixel-displacement flow field while preserving displacement units."""

    flow_batched, squeeze = _batched_flow(flow, "flow")
    target_height, target_width = size
    if target_height <= 0 or target_width <= 0:
        raise ValueError("Flow output dimensions must be positive.")
    source_height, source_width = flow_batched.shape[-2:]
    if (source_height, source_width) == size:
        return flow.clone()
    resized = F.interpolate(
        flow_batched,
        size=size,
        mode="bilinear",
        align_corners=True,
    )
    resized[:, 0] *= target_width / source_width
    resized[:, 1] *= target_height / source_height
    return resized[0] if squeeze else resized


def _target_coordinates(
    flow: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    batch, _, height, width = flow.shape
    y, x = torch.meshgrid(
        torch.arange(height, device=flow.device, dtype=flow.dtype),
        torch.arange(width, device=flow.device, dtype=flow.dtype),
        indexing="ij",
    )
    sample_x = x.unsqueeze(0) + flow[:, 0]
    sample_y = y.unsqueeze(0) + flow[:, 1]
    in_bounds = (
        (sample_x >= 0)
        & (sample_x <= width - 1)
        & (sample_y >= 0)
        & (sample_y <= height - 1)
    )
    if width == 1:
        grid_x = torch.zeros_like(sample_x)
    else:
        grid_x = 2 * sample_x / (width - 1) - 1
    if height == 1:
        grid_y = torch.zeros_like(sample_y)
    else:
        grid_y = 2 * sample_y / (height - 1) - 1
    return grid_x, grid_y, in_bounds


def sample_with_flow(
    neighbor_field: Tensor,
    flow_target_to_neighbor: Tensor,
    *,
    mode: str = "bilinear",
) -> tuple[Tensor, Tensor]:
    """Sample a neighbor-frame field onto the target grid.

    The returned validity mask records whether the target-to-neighbor sample coordinate lies inside
    the neighbor image. Border padding is used only as a numerical fill and never implies validity.
    """

    field_squeeze = neighbor_field.ndim == 3
    if field_squeeze:
        neighbor_field = neighbor_field.unsqueeze(0)
    if neighbor_field.ndim != 4:
        raise ValueError("neighbor_field must have shape [B,C,H,W] or [C,H,W].")
    flow, flow_squeeze = _batched_flow(flow_target_to_neighbor, "flow_target_to_neighbor")
    if field_squeeze != flow_squeeze:
        raise ValueError(
            "neighbor_field and flow must either both be batched or both be unbatched."
        )
    if neighbor_field.shape[0] != flow.shape[0] or neighbor_field.shape[-2:] != flow.shape[-2:]:
        raise ValueError("neighbor_field and flow batch/resolution must match.")
    grid_x, grid_y, in_bounds = _target_coordinates(flow)
    grid = torch.stack((grid_x, grid_y), dim=-1)
    sampled = F.grid_sample(
        neighbor_field,
        grid,
        mode=mode,
        padding_mode="border",
        align_corners=True,
    )
    if field_squeeze:
        return sampled[0], in_bounds[0]
    return sampled, in_bounds


def forward_backward_cycle_error(
    flow_target_to_neighbor: Tensor,
    flow_neighbor_to_target: Tensor,
) -> tuple[Tensor, Tensor]:
    """Return target-grid cycle error and in-bounds validity in pixel units."""

    forward, squeeze = _batched_flow(flow_target_to_neighbor, "flow_target_to_neighbor")
    backward, backward_squeeze = _batched_flow(
        flow_neighbor_to_target,
        "flow_neighbor_to_target",
    )
    if squeeze != backward_squeeze or forward.shape != backward.shape:
        raise ValueError("Bidirectional flows must have identical shape and batching.")
    sampled_backward, in_bounds = sample_with_flow(
        backward if not squeeze else backward[0],
        forward if not squeeze else forward[0],
    )
    if squeeze:
        residual = forward[0] + sampled_backward
        return torch.linalg.vector_norm(residual, dim=0), in_bounds
    residual = forward + sampled_backward
    return torch.linalg.vector_norm(residual, dim=1), in_bounds


@dataclass(frozen=True, slots=True)
class CorrespondenceValidationConfig:
    """Resolution-aware cycle and confidence policy."""

    absolute_cycle_threshold_px: float = 0.5
    relative_cycle_threshold: float = 0.01
    minimum_confidence: float = 0.5
    maximum_occlusion_probability: float = 0.5

    def __post_init__(self) -> None:
        if self.absolute_cycle_threshold_px < 0 or self.relative_cycle_threshold < 0:
            raise ValueError("Cycle thresholds must be non-negative.")
        if not 0 <= self.minimum_confidence <= 1:
            raise ValueError("minimum_confidence must lie in [0,1].")
        if not 0 <= self.maximum_occlusion_probability <= 1:
            raise ValueError("maximum_occlusion_probability must lie in [0,1].")


@dataclass(frozen=True, slots=True)
class CorrespondenceValidationResult:
    cycle_error_px: Tensor
    in_bounds: Tensor
    cycle_consistent: Tensor
    valid: Tensor


def _as_image_batch(value: Tensor, flow: Tensor, name: str) -> Tensor:
    if value.ndim == 2:
        value = value.unsqueeze(0)
    expected = (flow.shape[0], flow.shape[2], flow.shape[3])
    if value.shape != expected:
        raise ValueError(f"{name} must have shape {expected} or {expected[1:]}.")
    if not value.is_floating_point() or not torch.isfinite(value).all():
        raise ValueError(f"{name} must be finite and floating.")
    if torch.any((value < 0) | (value > 1)):
        raise ValueError(f"{name} must lie in [0,1].")
    return value


def validate_bidirectional_correspondence(
    flow_target_to_neighbor: Tensor,
    flow_neighbor_to_target: Tensor,
    confidence: Tensor,
    occlusion_probability: Tensor,
    *,
    same_shot: bool = True,
    config: CorrespondenceValidationConfig | None = None,
) -> CorrespondenceValidationResult:
    """Apply the canonical directional correspondence validity policy."""

    cfg = config or CorrespondenceValidationConfig()
    forward, squeeze = _batched_flow(flow_target_to_neighbor, "flow_target_to_neighbor")
    confidence_batch = _as_image_batch(confidence, forward, "confidence")
    occlusion_batch = _as_image_batch(
        occlusion_probability,
        forward,
        "occlusion_probability",
    )
    cycle_error, in_bounds = forward_backward_cycle_error(
        flow_target_to_neighbor,
        flow_neighbor_to_target,
    )
    if squeeze:
        cycle_error_batch = cycle_error.unsqueeze(0)
        in_bounds_batch = in_bounds.unsqueeze(0)
    else:
        cycle_error_batch = cycle_error
        in_bounds_batch = in_bounds
    motion = torch.linalg.vector_norm(forward, dim=1)
    cycle_threshold = cfg.absolute_cycle_threshold_px + cfg.relative_cycle_threshold * motion
    cycle_consistent = cycle_error_batch <= cycle_threshold
    valid = (
        in_bounds_batch
        & cycle_consistent
        & (confidence_batch >= cfg.minimum_confidence)
        & (occlusion_batch <= cfg.maximum_occlusion_probability)
    )
    if not same_shot:
        valid = torch.zeros_like(valid)
    if squeeze:
        return CorrespondenceValidationResult(
            cycle_error_px=cycle_error_batch[0],
            in_bounds=in_bounds_batch[0],
            cycle_consistent=cycle_consistent[0],
            valid=valid[0],
        )
    return CorrespondenceValidationResult(
        cycle_error_px=cycle_error_batch,
        in_bounds=in_bounds_batch,
        cycle_consistent=cycle_consistent,
        valid=valid,
    )
