from __future__ import annotations

import torch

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
