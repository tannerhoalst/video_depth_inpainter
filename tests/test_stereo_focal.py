from __future__ import annotations

import json
from pathlib import Path

import pytest
from inpainter.stereo_focal import (
    STEREO_FOCAL_ESTIMATE_SCHEMA_VERSION,
    StereoFocalConfig,
    StereoFocalPrediction,
    estimate_locked_stereo_focal,
    load_locked_stereo_focal,
)


def test_locked_focal_uses_robust_geometric_median() -> None:
    values = [1_440.0, 1_470.0, 1_500.0, 1_530.0, 1_560.0, 1_490.0, 1_510.0, 8_000.0]
    estimate = estimate_locked_stereo_focal(
        [
            StereoFocalPrediction(frame_index=index, focal_length_px=value)
            for index, value in enumerate(values)
        ],
        image_width=2_880,
        config=StereoFocalConfig(minimum_inlier_fraction=0.75),
    )

    assert estimate.focal_length_px == pytest.approx(1_500.0)
    assert estimate.report["input_domain"] == "source-left-unrectified"
    assert estimate.report["inlier_count"] == 7
    assert estimate.report["frame_predictions"][-1]["inlier"] is False


def test_locked_focal_rejects_implausible_width_ratio() -> None:
    with pytest.raises(ValueError, match="outside"):
        estimate_locked_stereo_focal(
            [StereoFocalPrediction(frame_index=index, focal_length_px=100.0) for index in range(8)],
            image_width=2_880,
            config=StereoFocalConfig(),
        )


def test_locked_focal_requires_distinct_calibration_frames() -> None:
    predictions = [
        StereoFocalPrediction(frame_index=index, focal_length_px=1_500.0) for index in range(7)
    ]
    predictions.append(StereoFocalPrediction(frame_index=6, focal_length_px=1_500.0))

    with pytest.raises(ValueError, match="distinct"):
        estimate_locked_stereo_focal(
            predictions,
            image_width=2_880,
            config=StereoFocalConfig(),
        )


def test_locked_focal_loader_accepts_scale_report_wrapper(tmp_path: Path) -> None:
    path = tmp_path / "scale-report.json"
    focal_report = {
        "schema_version": STEREO_FOCAL_ESTIMATE_SCHEMA_VERSION,
        "input_domain": "source-left-unrectified",
        "locked_focal_length_px": 1_384.5,
    }
    path.write_text(json.dumps({"focal_estimate": focal_report}), encoding="utf-8")

    focal = load_locked_stereo_focal(path)

    assert focal.focal_length_px == 1_384.5
    assert focal.report == focal_report


def test_locked_focal_loader_rejects_rectified_domain(tmp_path: Path) -> None:
    path = tmp_path / "focal-report.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": STEREO_FOCAL_ESTIMATE_SCHEMA_VERSION,
                "input_domain": "rectified-left",
                "locked_focal_length_px": 1_384.5,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="source-left"):
        load_locked_stereo_focal(path)
