"""Shot-level physical stereo baseline selection from angular parallax."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .projections import DepthRepresentation, ProjectionModel


@dataclass(frozen=True)
class AngularParallaxConfig:
    """Comfort policy applied once to every frame in a shot."""

    maximum_angle_rad: float
    percentile: float = 0.995
    sample_stride: int = 8
    minimum_baseline_m: float = 0.0
    binary_search_steps: int = 24

    def __post_init__(self) -> None:
        if not 0 < self.maximum_angle_rad < torch.pi:
            raise ValueError("maximum_angle_rad must lie in (0, pi).")
        if not 0 < self.percentile <= 1:
            raise ValueError("percentile must lie in (0,1].")
        if self.sample_stride <= 0 or self.binary_search_steps <= 0:
            raise ValueError("sample_stride and binary_search_steps must be positive.")
        if self.minimum_baseline_m < 0:
            raise ValueError("minimum_baseline_m must be non-negative.")


@dataclass(frozen=True)
class BaselineSelection:
    requested_baseline_m: float
    selected_baseline_m: float
    requested_parallax_rad: float
    selected_parallax_rad: float
    valid_samples: int

    @property
    def scale(self) -> float:
        if self.requested_baseline_m == 0:
            return 1.0
        return self.selected_baseline_m / self.requested_baseline_m


class AngularParallaxBaselineSelector:
    """Choose one left-to-right translation for an entire shot.

    The statistic is computed directly from the angle between left-eye and
    right-eye rays to each reconstructed point, so it is projection-independent.
    """

    def __init__(self, config: AngularParallaxConfig) -> None:
        self.config = config

    @staticmethod
    def right_from_left(
        baseline_m: float,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        transform = torch.eye(4, device=device, dtype=dtype)
        transform[0, 3] = -baseline_m
        return transform

    def select(
        self,
        depth: Tensor,
        source_projection: ProjectionModel,
        requested_baseline_m: float,
        *,
        depth_representation: DepthRepresentation | None = None,
    ) -> BaselineSelection:
        if requested_baseline_m <= 0:
            raise ValueError("requested_baseline_m must be positive.")
        if depth.ndim == 2:
            depth = depth.unsqueeze(0)
        if depth.ndim != 3:
            raise ValueError("depth must have shape [T,H,W] or [H,W].")
        if depth.shape[-2:] != (source_projection.height, source_projection.width):
            raise ValueError("depth size must match source_projection.")

        stride = self.config.sample_stride
        sampled_depth = depth[:, ::stride, ::stride]
        grid = source_projection.pixel_grid(device=depth.device, dtype=depth.dtype)
        pixels = grid[::stride, ::stride].reshape(1, -1, 2).expand(depth.shape[0], -1, -1)
        points, valid = source_projection.unproject(
            pixels,
            sampled_depth.reshape(depth.shape[0], -1),
            depth_representation,
        )
        valid &= torch.isfinite(points).all(dim=-1)
        points = points[valid]
        if points.numel() == 0:
            raise ValueError("The shot contains no valid depth samples for baseline selection.")

        left_rays = torch.nn.functional.normalize(points, dim=-1)

        def statistic(baseline_m: float) -> Tensor:
            offset = points.new_tensor((-baseline_m, 0.0, 0.0))
            right_rays = torch.nn.functional.normalize(points + offset, dim=-1)
            cosine = (left_rays * right_rays).sum(dim=-1).clamp(-1, 1)
            angles = torch.acos(cosine)
            return torch.quantile(angles, self.config.percentile)

        requested_angle = statistic(requested_baseline_m)
        if requested_angle <= self.config.maximum_angle_rad:
            selected = requested_baseline_m
        else:
            low = min(self.config.minimum_baseline_m, requested_baseline_m)
            high = requested_baseline_m
            for _ in range(self.config.binary_search_steps):
                midpoint = 0.5 * (low + high)
                if statistic(midpoint) <= self.config.maximum_angle_rad:
                    low = midpoint
                else:
                    high = midpoint
            selected = low
        selected_angle = statistic(selected)
        return BaselineSelection(
            requested_baseline_m=requested_baseline_m,
            selected_baseline_m=float(selected),
            requested_parallax_rad=float(requested_angle),
            selected_parallax_rad=float(selected_angle),
            valid_samples=points.shape[0],
        )


__all__ = [
    "AngularParallaxBaselineSelector",
    "AngularParallaxConfig",
    "BaselineSelection",
]
