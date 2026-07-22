from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .artifacts import FlowResult
from .config import FlowConfig


@dataclass(frozen=True)
class ValidatedFlow:
    flow: torch.Tensor
    valid: torch.Tensor
    confidence: torch.Tensor
    fb_error: torch.Tensor


def _sample_vector_field(field: torch.Tensor, coordinates: torch.Tensor) -> torch.Tensor:
    height, width = field.shape[:2]
    x = coordinates[..., 0]
    y = coordinates[..., 1]
    grid_x = 2.0 * x / max(width - 1, 1) - 1.0
    grid_y = 2.0 * y / max(height - 1, 1) - 1.0
    grid = torch.stack((grid_x, grid_y), dim=-1).unsqueeze(0)
    source = field.permute(2, 0, 1).unsqueeze(0)
    sampled = F.grid_sample(
        source,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )
    return sampled[0].permute(1, 2, 0)


def _sample_scalar(field: torch.Tensor, coordinates: torch.Tensor) -> torch.Tensor:
    return _sample_vector_field(field.unsqueeze(-1), coordinates)[..., 0]


def validate_forward_backward_flow(
    forward: FlowResult,
    backward: FlowResult,
    config: FlowConfig,
) -> ValidatedFlow:
    if forward.flow.shape != backward.flow.shape:
        raise ValueError("Forward and backward flows must have identical shapes.")
    if forward.flow.device != backward.flow.device:
        raise ValueError("Forward and backward flows must be on the same device.")

    height, width = forward.flow.shape[:2]
    device = forward.flow.device
    dtype = forward.flow.dtype
    y, x = torch.meshgrid(
        torch.arange(height, device=device, dtype=dtype),
        torch.arange(width, device=device, dtype=dtype),
        indexing="ij",
    )
    coordinates = torch.stack((x, y), dim=-1) + forward.flow
    inside = (
        (coordinates[..., 0] >= 0)
        & (coordinates[..., 0] <= width - 1)
        & (coordinates[..., 1] >= 0)
        & (coordinates[..., 1] <= height - 1)
    )
    backward_sample = _sample_vector_field(backward.flow, coordinates)
    backward_valid = _sample_scalar(backward.valid.float(), coordinates) > 0.999
    backward_confidence = _sample_scalar(backward.confidence, coordinates).clamp(0, 1)
    fb_error = torch.linalg.vector_norm(forward.flow + backward_sample, dim=-1)
    threshold = config.fb_abs_px + config.fb_rel * torch.linalg.vector_norm(
        forward.flow, dim=-1
    )
    valid = (
        forward.valid
        & inside
        & backward_valid
        & torch.isfinite(fb_error)
        & (fb_error <= threshold)
    )
    confidence = (
        forward.confidence
        * backward_confidence
        * torch.exp(-fb_error / config.fb_confidence_scale_px)
    ).clamp(0, 1)
    valid = valid & (confidence >= config.min_confidence)
    confidence = torch.where(valid, confidence, torch.zeros_like(confidence))
    fb_error = torch.where(torch.isfinite(fb_error), fb_error, torch.full_like(fb_error, 1e6))
    return ValidatedFlow(
        flow=forward.flow,
        valid=valid,
        confidence=confidence,
        fb_error=fb_error,
    )
