"""Spatial depth differences shared by the RGB-D encoder and boundary supervision."""

import torch
from torch import Tensor
from torch.nn import functional as F


def valid_forward_differences(value: Tensor, valid: Tensor) -> tuple[Tensor, Tensor]:
    """Return rightward and downward differences only where both endpoints are valid."""
    dx = F.pad(
        torch.where(valid[..., 1:] & valid[..., :-1], value[..., 1:] - value[..., :-1], 0.0),
        (0, 1, 0, 0),
    )
    dy = F.pad(
        torch.where(
            valid[..., 1:, :] & valid[..., :-1, :], value[..., 1:, :] - value[..., :-1, :], 0.0
        ),
        (0, 0, 0, 1),
    )
    return dx, dy
