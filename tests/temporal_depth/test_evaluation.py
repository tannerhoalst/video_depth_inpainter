from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
import torch
from temporal_depth.evaluation import (
    _ConfidenceSample,
    _MetricAccumulator,
    _select_temporal_plateau_candidate,
    _TemporalRecord,
    _TemporalScores,
    same_pixel_depth_average,
)

from temporal_depth import (
    EVALUATION_SCHEMA_VERSION,
    ConfidenceCalibration,
    PromotionThresholds,
    check_checkpoint_promotion,
    fit_confidence_calibration,
    fit_evaluation_calibration,
    motion_compensated_temporal_gradient_loss,
)


def test_same_pixel_smoother_decay_and_missing_neighbors() -> None:
    depth = torch.tensor([float("nan"), 2.0, 8.0, 2.0, float("nan")]).view(1, 5, 1, 1)
    valid = depth.isfinite()
    uniform = same_pixel_depth_average(depth, valid, 2, decay=0.0)
    assert uniform.item() == pytest.approx((2 * 8 * 2) ** (1 / 3))
    original = same_pixel_depth_average(depth, valid, 2)
    weight = math.exp(-1)
    assert original.item() == pytest.approx(2 ** ((3 + 2 * weight) / (1 + 2 * weight)))
    center_only = torch.zeros_like(depth)
    center_only[:, 2] = 1
    assert same_pixel_depth_average(depth, valid, 2, neighbor_weights=center_only).item() == 8.0
    torch.testing.assert_close(
        same_pixel_depth_average(depth, valid, 2, neighbor_weights=torch.ones_like(depth)), original
    )
    with pytest.raises(ValueError, match="decay"):
        same_pixel_depth_average(depth, valid, 2, decay=-1)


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
        "schema_version": EVALUATION_SCHEMA_VERSION,
        "checkpoint_sha256": "a" * 64,
        "manifest_sha256": "b" * 64,
        "split": "validation",
        "calibration_rows": {"confidence": [0.01, 0.99], "improved": [0, 1]},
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
        },
    }
    for name in ("ema", "flow_robust", "temporal_prior", "frame_median"):
        evaluation["methods"][name] = evaluation["methods"]["raw_depth_pro"].copy()
    calibration = ConfidenceCalibration(
        temperature=1,
        bias=0,
        brier_score=0.05,
        expected_calibration_error=0.02,
        sample_count=100,
        checkpoint_sha256="a" * 64,
        manifest_sha256="b" * 64,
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

    for change, failed_gate in (
        ({"split": "calibration"}, "validation_split"),
        ({"checkpoint_sha256": "c" * 64}, "checkpoint_identity"),
        ({"manifest_sha256": "d" * 64}, "manifest_identity"),
        ({"calibration_rows": None}, "confidence_calibration"),
        (
            {"calibration_rows": {"confidence": [0.01, 0.99], "improved": [1, 0]}},
            "confidence_calibration",
        ),
        (
            {"methods": {k: v for k, v in evaluation["methods"].items() if k != "flow_robust"}},
            "baseline_matrix",
        ),
    ):
        result = check_checkpoint_promotion(
            {**evaluation, **change}, calibration, analytic_passed=True, smoke_passed=True
        )
        assert result["decision"] == "reject"
        assert not result["checks"][failed_gate]
    assert promoted["measurements"]["calibration_ece"] == pytest.approx(0.01, abs=1e-6)

    stale = check_checkpoint_promotion(
        {**evaluation, "schema_version": "temporal-depth-evaluation-v6"},
        calibration,
        analytic_passed=True,
        smoke_passed=True,
    )
    assert stale["decision"] == "reject"
    assert not stale["checks"]["evaluation_schema"]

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

    for method in evaluation["methods"].values():
        method["motion_compensated_temporal_gradient_mae"] = 0.0
    for error, expected_percent_change in ((0.0, 0.0), (1e-10, None)):
        evaluation["methods"]["stabilizer"]["motion_compensated_temporal_gradient_mae"] = error
        result = check_checkpoint_promotion(
            evaluation,
            calibration,
            analytic_passed=True,
            smoke_passed=True,
            thresholds=PromotionThresholds(minimum_temporal_improvement=0),
        )
        assert result["decision"] == "reject"
        assert result["measurements"]["temporal_improvement"] == expected_percent_change


def test_confidence_fitting_requires_identified_calibration_split() -> None:
    report = {
        "schema_version": EVALUATION_SCHEMA_VERSION,
        "split": "calibration",
        "checkpoint_sha256": "a" * 64,
        "manifest_sha256": "b" * 64,
        "calibration_rows": {"confidence": [0.1, 0.9], "improved": [0, 1]},
    }
    fit = fit_evaluation_calibration(report)
    assert (fit.checkpoint_sha256, fit.manifest_sha256) == ("a" * 64, "b" * 64)
    for field, value in (
        ("split", "validation"),
        ("checkpoint_sha256", ""),
        ("manifest_sha256", ""),
    ):
        with pytest.raises(ValueError):
            fit_evaluation_calibration({**report, field: value})
    for confidence, improved in (([float("nan"), 0], [0, 1]), ([0, 1], [0.5, 1])):
        with pytest.raises(ValueError):
            fit_confidence_calibration(torch.tensor(confidence), torch.tensor(improved))
    with pytest.raises(ValueError, match="bin"):
        fit_confidence_calibration(torch.zeros(2), torch.ones(2), bins=0)


def test_confidence_sample_is_uniform_across_batch_boundaries() -> None:
    # Compare the stream to a single global draw over all eligible pixels.
    confidence = torch.arange(1000, dtype=torch.float32) / 1000
    improved = torch.arange(1000) % 2
    keys = np.random.default_rng(0).random(1000)
    for capacity in (10, 1500):
        indices = keys.argsort()[:capacity]
        for batch_size in (1, 137, 1000):
            sample = _ConfidenceSample(capacity)
            for start in range(0, len(keys), batch_size):
                end = start + batch_size
                sample.add(confidence[start:end], improved[start:end])
            rows = sample.report_rows()
            assert sample.population == 1000
            assert rows["confidence"] == confidence[indices].tolist()
            assert rows["improved"] == improved[indices].tolist()


@pytest.mark.parametrize("bad_depth", [float("nan"), float("inf"), 0.0, 501.0])
def test_invalid_prediction_cannot_remove_a_scored_pixel(bad_depth: float) -> None:
    target = torch.ones(1, 1, 3)
    valid = torch.ones_like(target, dtype=torch.bool)
    prediction = torch.tensor([[[1.0, 1.0, bad_depth]]])
    metrics = _MetricAccumulator(0.05, 500.0)
    with pytest.raises(ValueError, match="Invalid predicted depth"):
        metrics.add(prediction, target, valid)
    valid[..., -1] = False
    metrics.add(prediction, target, valid)
    assert metrics.result()["valid_pixels"] == 2


def test_boundary_scoring_requires_observed_pairs() -> None:
    metrics = _MetricAccumulator(0.05, 500.0)
    depth = torch.ones(1, 2, 2)
    metrics.add(depth, depth, torch.eye(2, dtype=torch.bool)[None])
    with pytest.raises(ValueError, match="adjacent valid pixel pairs"):
        metrics.result()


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


def _temporal_scores(records, ratios=None):
    count = len(ratios) if ratios else next(iter(records.values())).depths_m.shape[0] - 1
    scores = _TemporalScores(count, ratios)
    for (sequence_id, index), record in records.items():
        scores.add(sequence_id, index, record)
    return scores.result()


def test_temporal_scores_skip_sequence_transitions_and_frame_gaps() -> None:
    depth = torch.ones(1, 2)
    valid = depth.bool()
    scores = _TemporalScores(1)
    for sequence, index, value in (("A", 0, 1), ("A", 2, 3), ("B", 3, 8), ("B", 4, 8)):
        scores.add(
            sequence,
            index,
            _TemporalRecord(
                torch.stack((value * depth, depth)), valid, torch.zeros(2, 1, 2), valid, depth
            ),
        )
    assert scores.result() == [0.0]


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
    model_records = {
        key: _TemporalRecord(
            torch.stack((depth, ground_truth)),
            valid,
            flow,
            correspondence,
            correspondence.float(),
        )
        for key, depth in ((key_current, current_depth), (key_following, following_depth))
    }
    blend_records = {
        key: replace(record, depths_m=record.depths_m[[0, 0, 1]])
        for key, record in model_records.items()
    }
    assert _temporal_scores(blend_records, (0.0,)) == _temporal_scores(model_records)


def test_training_checkpoint_and_blend_scores_agree_at_subpixel_depth_edge() -> None:
    # Only the left pixel flows halfway between 1 m and 9 m. Its geometric mean is 3 m.
    following = torch.tensor([[1.0, 9.0]])
    gt = torch.full_like(following, 4.0)
    valid = torch.ones_like(gt, dtype=torch.bool)
    keep = torch.tensor([[True, False]])
    flow = torch.tensor([[[0.5, 0.0]], [[0.0, 0.0]]])
    confidence = torch.full_like(gt, 0.25)
    records = {}
    for index, depth in enumerate(
        (torch.stack((gt * 0.75, gt * 1.25)), following.expand(2, -1, -1))
    ):
        records["clip", index] = _TemporalRecord(
            torch.cat((depth, gt[None])),
            valid,
            flow,
            keep,
            confidence,
        )
    error = math.log(5 / 3)
    assert _temporal_scores(records) == pytest.approx([0, error], abs=1e-6)
    assert _temporal_scores(records, (0.0, 0.5, 1.0)) == pytest.approx(
        [0, error / 2, error], abs=1e-6
    )
    for depth, expected in ((3.0, 0.0), (5.0, error)):
        loss = motion_compensated_temporal_gradient_loss(
            target_depth_m=torch.full_like(gt[None], depth),
            neighbor_depth_m=following[None],
            target_ground_truth_m=gt[None],
            neighbor_ground_truth_m=gt[None],
            flow_target_to_neighbor=flow[None],
            correspondence_valid=keep[None],
            correspondence_confidence=confidence[None],
            target_valid=valid[None],
            neighbor_valid=valid[None],
            target_ground_truth_valid=valid[None],
            neighbor_ground_truth_valid=valid[None],
        )
        assert loss.item() == pytest.approx(expected, abs=1e-6)

    records["clip", 1] = replace(records["clip", 1], valid=keep)
    with pytest.raises(ValueError, match="valid correspondence"):
        _temporal_scores(records)


def test_checkpoint_scores_weight_each_pixel_by_correspondence_confidence() -> None:
    depth = torch.tensor([[1.0, 1.0]])
    valid = torch.ones_like(depth, dtype=torch.bool)
    confidence = torch.tensor([[0.125, 0.375]])
    records = {
        ("clip", index): _TemporalRecord(
            torch.stack((prediction, depth)), valid, torch.zeros(2, 1, 2), valid, confidence
        )
        for index, prediction in enumerate((torch.tensor([[1.0, 2.0]]), depth))
    }
    assert _temporal_scores(records) == pytest.approx([0.75 * math.log(2.0)])
