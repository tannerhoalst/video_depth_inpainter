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


def resize_correspondence(
    flow: Tensor,
    confidence: Tensor,
    valid: Tensor,
    size: tuple[int, int],
) -> tuple[Tensor, Tensor, Tensor]:
    """Resize batched flow and its evidence on one grid, rejecting mixed footprints."""
    resized_flow = resize_flow(flow, size)
    evidence = torch.stack((confidence, (~valid).to(confidence.dtype)), dim=1)
    confidence_out, invalid_mass = F.interpolate(
        evidence,
        size=size,
        mode="bilinear",
        align_corners=True,
    ).unbind(dim=1)
    keep = invalid_mass == 0
    return (
        torch.where(keep[:, None], resized_flow, 0.0),
        torch.where(keep, confidence_out.clamp(0, 1), 0.0),
        keep,
    )


def _target_coordinates(
    flow: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    height, width = flow.shape[-2:]
    dtype = torch.promote_types(flow.dtype, torch.float32)
    y, x = torch.meshgrid(
        torch.arange(height, device=flow.device, dtype=dtype),
        torch.arange(width, device=flow.device, dtype=dtype),
        indexing="ij",
    )
    sample_x = x + flow[..., 0, :, :]
    sample_y = y + flow[..., 1, :, :]
    in_bounds = (
        (sample_x >= 0) & (sample_x <= width - 1) & (sample_y >= 0) & (sample_y <= height - 1)
    )
    return sample_x, sample_y, in_bounds


def flow_destinations_in_bounds(flow: Tensor) -> Tensor:
    """Check endpoints against the current raster for flow shaped [...,2,H,W]."""
    return _target_coordinates(flow)[2]


def _bilinear_pixels(field: Tensor, x: Tensor, y: Tensor) -> Tensor:
    """Border-padded sampling in pixel coordinates using deterministic-capable gather."""
    batch, channels, height, width = field.shape
    # grid_sample's border padding has zero coordinate gradient at and beyond the border.
    x = torch.where((x > 0) & (x < width - 1), x, x.detach().clamp(0, width - 1))
    y = torch.where((y > 0) & (y < height - 1), y, y.detach().clamp(0, height - 1))
    left, top = x.floor().long(), y.floor().long()
    right, bottom = (left + 1).clamp_max(width - 1), (top + 1).clamp_max(height - 1)
    wx, wy = (x - left).unsqueeze(1), (y - top).unsqueeze(1)
    flat = field.to(torch.promote_types(field.dtype, x.dtype)).flatten(2)

    def at(row: Tensor, col: Tensor) -> Tensor:
        index = (row * width + col).reshape(batch, 1, -1).expand(-1, channels, -1)
        return flat.gather(2, index).reshape_as(field)

    upper = at(top, left) * (1 - wx) + at(top, right) * wx
    lower = at(bottom, left) * (1 - wx) + at(bottom, right) * wx
    return upper * (1 - wy) + lower * wy


def temporal_log_depth_changes(
    target_m: Tensor,
    neighbor_m: Tensor,
    target_valid: Tensor,
    neighbor_valid: Tensor,
    flow: Tensor,
    correspondence_valid: Tensor,
) -> tuple[Tensor, Tensor]:
    """Aligned change in log inverse depth for co-scored [B,C,H,W] metric fields.

    Every channel shares the same support. Sampling the invalid indicator alongside
    the log fields rejects every invalid contributor with positive bilinear weight.
    """
    if target_m.ndim != 4 or neighbor_m.shape != target_m.shape:
        raise ValueError("Paired depth fields must have the same [B,C,H,W] shape.")
    batch, _, height, width = target_m.shape
    if flow.shape != (batch, 2, height, width):
        raise ValueError("Temporal flow must have shape [B,2,H,W] on the depth grid.")
    flow, _ = _batched_flow(flow, "flow")
    for mask in (target_valid, neighbor_valid, correspondence_valid):
        if mask.shape != (batch, height, width) or mask.dtype != torch.bool:
            raise ValueError("Temporal validity masks must be boolean with shape [B,H,W].")
    target_ok = target_valid & (torch.isfinite(target_m) & (target_m > 0)).all(dim=1)
    neighbor_ok = neighbor_valid & (torch.isfinite(neighbor_m) & (neighbor_m > 0)).all(dim=1)
    target_log = -torch.where(target_ok[:, None], target_m, 1.0).log()
    neighbor_log = -torch.where(neighbor_ok[:, None], neighbor_m, 1.0).log()
    fields = torch.cat((neighbor_log, (~neighbor_ok)[:, None].to(neighbor_log.dtype)), dim=1)
    x, y, inside = _target_coordinates(flow)
    sampled = _bilinear_pixels(fields, x, y)
    valid = correspondence_valid & target_ok & inside & (sampled[:, -1] == 0)
    return target_log - sampled[:, :-1], valid


def _normalized_grid(sample_x: Tensor, sample_y: Tensor) -> Tensor:
    height, width = sample_x.shape[-2:]
    if width == 1:
        grid_x = torch.zeros_like(sample_x)
    else:
        grid_x = 2 * sample_x / (width - 1) - 1
    if height == 1:
        grid_y = torch.zeros_like(sample_y)
    else:
        grid_y = 2 * sample_y / (height - 1) - 1
    return torch.stack((grid_x, grid_y), dim=-1)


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
    x, y, in_bounds = _target_coordinates(flow)
    if mode == "bilinear" and flow.is_cuda and torch.are_deterministic_algorithms_enabled():
        sampled = _bilinear_pixels(neighbor_field, x, y)
    else:
        dtype = torch.promote_types(neighbor_field.dtype, x.dtype)
        sampled = F.grid_sample(
            neighbor_field.to(dtype), _normalized_grid(x.to(dtype), y.to(dtype)),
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
