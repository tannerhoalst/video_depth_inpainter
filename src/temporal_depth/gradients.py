"""Spatial depth boundaries for RGB-D supervision."""

import torch
from torch import Tensor
from torch.nn import functional as F


def depth_boundary_mask(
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
