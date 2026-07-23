from __future__ import annotations

import pytest
import torch

from warping import AngularParallaxBaselineSelector, AngularParallaxConfig


def _intrinsics(time: int, height: int, width: int, focal_px: float) -> torch.Tensor:
    matrix = torch.eye(3).repeat(time, 1, 1)
    matrix[:, 0, 0] = focal_px
    matrix[:, 1, 1] = focal_px
    matrix[:, 0, 2] = (width - 1) / 2
    matrix[:, 1, 2] = (height - 1) / 2
    return matrix


def test_selector_preserves_safe_requested_baseline() -> None:
    time, height, width = 2, 12, 16
    depth = torch.full((time, height, width), 10.0)
    selector = AngularParallaxBaselineSelector(
        AngularParallaxConfig(maximum_angle_rad=torch.deg2rad(torch.tensor(2.0)).item())
    )

    result = selector.select(depth, _intrinsics(time, height, width, 20.0), 0.065)

    assert result.selected_baseline_m == pytest.approx(0.065)
    assert result.selected_parallax_rad <= selector.config.maximum_angle_rad
    assert result.valid_samples > 0


def test_selector_reduces_baseline_for_near_geometry() -> None:
    time, height, width = 1, 12, 16
    depth = torch.full((time, height, width), 0.25)
    selector = AngularParallaxBaselineSelector(
        AngularParallaxConfig(
            maximum_angle_rad=torch.deg2rad(torch.tensor(1.0)).item(),
            binary_search_steps=32,
        )
    )

    result = selector.select(depth, _intrinsics(time, height, width, 20.0), 0.065)

    assert 0 < result.selected_baseline_m < result.requested_baseline_m
    assert result.selected_parallax_rad <= selector.config.maximum_angle_rad
