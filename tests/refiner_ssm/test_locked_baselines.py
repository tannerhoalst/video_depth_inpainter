from __future__ import annotations

import pytest
import torch
from refiner_ssm.baselines import geometry_aware_robust_filter, temporal_ema
from refiner_ssm.metrics import depth_boundary_f1, disparity_flicker
from refiner_ssm.promotion import PromotionPolicy, evaluate_refiner_promotion


def test_temporal_ema_is_locked_causal_same_pixel_baseline() -> None:
    rho = torch.tensor([1.0, 3.0, 5.0]).view(1, 3, 1, 1)
    filtered = temporal_ema(rho, alpha=0.5)
    torch.testing.assert_close(
        filtered,
        torch.tensor([1.0, 2.0, 3.5]).view_as(filtered),
        rtol=0.0,
        atol=0.0,
    )


def test_geometry_filter_preserves_axially_consistent_plane() -> None:
    height = width = 9
    rho = torch.empty((1, 2, height, width), dtype=torch.float32)
    rho[:, 0] = 0.5
    rho[:, 1] = 1.0 / 3.0
    poses = torch.eye(4, dtype=torch.float32).view(1, 1, 4, 4).repeat(1, 2, 1, 1)
    poses[:, 1, 2, 3] = -1.0
    intrinsics = torch.tensor(
        [[[20.0, 0.0, 4.0], [0.0, 20.0, 4.0], [0.0, 0.0, 1.0]]],
        dtype=torch.float32,
    )

    filtered = geometry_aware_robust_filter(
        rho,
        poses,
        intrinsics,
        residual_scale_log=0.08,
    )

    torch.testing.assert_close(filtered, rho, rtol=0.0, atol=1e-6)


def test_geometry_filter_rejects_invalid_support_probability() -> None:
    rho = torch.ones((1, 2, 2, 2))
    poses = torch.eye(4).view(1, 1, 4, 4).repeat(1, 2, 1, 1)
    intrinsics = torch.eye(3).unsqueeze(0)
    with pytest.raises(ValueError, match="must be in"):
        _ = geometry_aware_robust_filter(
            rho,
            poses,
            intrinsics,
            support_prev=torch.full_like(rho, 1.1),
        )


def test_locked_metrics_cover_disparity_flicker_and_depth_boundaries() -> None:
    rho = torch.empty((1, 2, 9, 9), dtype=torch.float32)
    rho[:, 0] = 0.5
    rho[:, 1] = 1.0 / 3.0
    poses = torch.eye(4).view(1, 1, 4, 4).repeat(1, 2, 1, 1)
    poses[:, 1, 2, 3] = -1.0
    intrinsics = torch.tensor(
        [[[20.0, 0.0, 4.0], [0.0, 20.0, 4.0], [0.0, 0.0, 1.0]]]
    )
    depth_ref = rho.reciprocal()

    flicker = disparity_flicker(rho, depth_ref, poses, intrinsics)
    boundary_f1 = depth_boundary_f1(rho, rho)

    assert float(flicker) < 1e-6
    assert float(boundary_f1) == pytest.approx(1.0)


def _promotion_summary(*, candidate_scale: float, candidate_mae: float) -> dict:
    def _metrics(scale: float, mae: float) -> dict[str, float]:
        return {
            "temporal_stability_mc": 1.0 * scale,
            "disparity_flicker_px": 2.0 * scale,
            "warp_hole_ratio": 0.2 * scale,
            "depth_boundary_f1": 0.8 / scale,
            "mae_rho": mae,
        }

    return {
        "raw_depth_pro": _metrics(1.0, 1.0),
        "simple_ema": _metrics(0.9, 1.01),
        "geometry_aware_robust": _metrics(0.8, 1.0),
        "refiner_ssm": _metrics(candidate_scale, candidate_mae),
    }


def test_promotion_requires_refiner_to_beat_best_non_learned_baseline() -> None:
    decision = evaluate_refiner_promotion(
        _promotion_summary(candidate_scale=0.7, candidate_mae=1.01),
        PromotionPolicy(min_relative_improvement=0.01),
    )
    assert decision["promoted"] is True


def test_promotion_rejects_accuracy_regression_even_when_temporal_metrics_win() -> None:
    decision = evaluate_refiner_promotion(
        _promotion_summary(candidate_scale=0.7, candidate_mae=1.03),
        PromotionPolicy(min_relative_improvement=0.01, max_mae_relative_regression=0.02),
    )
    assert decision["promoted"] is False
    assert decision["gates"]["mae_rho"]["pass"] is False
