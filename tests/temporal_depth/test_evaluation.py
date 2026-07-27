from __future__ import annotations

import torch
from temporal_depth.evaluation import (
    _blend_temporal_metrics,
    _BlendPredictionRecord,
    _PredictionRecord,
    _select_temporal_plateau_candidate,
    _temporal_metric,
)

from temporal_depth import (
    ConfidenceCalibration,
    PromotionThresholds,
    check_checkpoint_promotion,
    fit_confidence_calibration,
)


def test_confidence_calibration_is_finite_and_schema_versioned() -> None:
    confidence = torch.tensor([0.05, 0.15, 0.25, 0.75, 0.85, 0.95])
    improved = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.float32)

    calibration = fit_confidence_calibration(confidence, improved)

    assert calibration.temperature > 0
    assert calibration.brier_score >= 0
    assert calibration.expected_calibration_error >= 0
    assert calibration.sample_count == 6


def test_promotion_is_fail_closed_on_any_required_gate() -> None:
    evaluation = {
        "checkpoint_sha256": "a" * 64,
        "methods": {
            "raw_depth_pro": {
                "motion_compensated_temporal_gradient_mae": 0.2,
                "metric_log_mae": 0.1,
                "boundary_gradient_mae": 0.1,
            },
            "stabilizer": {
                "motion_compensated_temporal_gradient_mae": 0.1,
                "metric_log_mae": 0.101,
                "boundary_gradient_mae": 0.101,
            },
        }
    }
    calibration = ConfidenceCalibration(
        temperature=1,
        bias=0,
        brier_score=0.05,
        expected_calibration_error=0.02,
        sample_count=100,
    )

    promoted = check_checkpoint_promotion(
        evaluation,
        calibration,
        thresholds=PromotionThresholds(),
        analytic_passed=True,
        smoke_passed=True,
    )
    rejected = check_checkpoint_promotion(
        evaluation,
        calibration,
        thresholds=PromotionThresholds(),
        analytic_passed=False,
        smoke_passed=True,
    )

    assert promoted["decision"] == "promote"
    assert rejected["decision"] == "reject"
    assert not rejected["checks"]["analytic"]
    assert promoted["checkpoint_sha256"] == "a" * 64

    missing_identity = dict(evaluation)
    missing_identity.pop("checkpoint_sha256")
    identity_rejected = check_checkpoint_promotion(
        missing_identity,
        calibration,
        thresholds=PromotionThresholds(),
        analytic_passed=True,
        smoke_passed=True,
    )
    assert identity_rejected["decision"] == "reject"
    assert not identity_rejected["checks"]["checkpoint_identity"]


def test_temporal_prior_selection_prefers_raw_preserving_plateau_candidate() -> None:
    candidates = [
        (
            0.8,
            {"motion_compensated_temporal_gradient_mae": 0.07534},
        ),
        (
            0.85,
            {"motion_compensated_temporal_gradient_mae": 0.07488},
        ),
        (
            0.9,
            {"motion_compensated_temporal_gradient_mae": 0.07469},
        ),
        (
            0.95,
            {"motion_compensated_temporal_gradient_mae": 0.07481},
        ),
    ]

    selected_ratio, _, best_ratio, _, plateau_limit = (
        _select_temporal_plateau_candidate(
            candidates,
            relative_tolerance=0.01,
        )
    )

    assert best_ratio == 0.9
    assert selected_ratio == 0.8
    assert plateau_limit > candidates[0][1][
        "motion_compensated_temporal_gradient_mae"
    ]


def test_blend_and_model_temporal_metrics_use_identical_validity() -> None:
    height, width = 3, 5
    current_depth = torch.full((height, width), 2.0)
    following_depth = torch.full((height, width), 2.5)
    ground_truth = torch.full((height, width), 2.0)
    valid = torch.ones((height, width), dtype=torch.bool)
    valid[:, 0] = False
    flow = torch.zeros((2, height, width))
    correspondence = torch.ones_like(valid)
    key_current = ("sequence", 4)
    key_following = ("sequence", 5)
    blend_records = {
        key_current: _BlendPredictionRecord(
            current_depth,
            current_depth,
            ground_truth,
            valid,
            flow,
            correspondence,
        ),
        key_following: _BlendPredictionRecord(
            following_depth,
            following_depth,
            ground_truth,
            valid,
            flow,
            correspondence,
        ),
    }
    model_records = {
        key_current: _PredictionRecord(
            current_depth,
            ground_truth,
            valid,
            flow,
            correspondence,
        ),
        key_following: _PredictionRecord(
            following_depth,
            ground_truth,
            valid,
            flow,
            correspondence,
        ),
    }

    blend_metric = _blend_temporal_metrics(blend_records, (0.0,))[0]
    model_metric = _temporal_metric(model_records)

    assert blend_metric == model_metric
