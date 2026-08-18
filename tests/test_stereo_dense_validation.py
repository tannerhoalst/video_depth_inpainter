from __future__ import annotations

from dataclasses import replace

import pytest
from inpainter.stereo_dense_validation import (
    DenseGeometryValidationConfig,
    DenseGeometryValidationFrame,
    sample_dense_frame_indices,
    validate_dense_geometry,
)
from inpainter.stereo_rectification import RectificationConfig, SampleRectificationMetrics


def _frame(
    frame_index: int,
    *,
    motion: float,
    p95_vertical: float = 0.5,
) -> DenseGeometryValidationFrame:
    return DenseGeometryValidationFrame(
        metrics=SampleRectificationMetrics(
            pair_id="pair",
            frame_index=frame_index,
            relative_timestamp_seconds=frame_index / 60,
            tentative_matches=250,
            local_fundamental_inliers=220,
            shared_fundamental_inliers=200,
            shared_fundamental_inlier_fraction=0.9,
            rectified_evaluation_inliers=210,
            rectified_median_vertical_disparity_px=0.0,
            rectified_p95_absolute_vertical_disparity_px=p95_vertical,
            rectified_median_horizontal_disparity_px=10.0,
            rectified_positive_horizontal_disparity_fraction=0.95,
        ),
        motion_magnitude_p75_px_per_frame=motion,
        motion_track_count=180,
    )


def _validation_config() -> DenseGeometryValidationConfig:
    return DenseGeometryValidationConfig(minimum_samples_per_segment=3)


def test_dense_validation_passes_every_frame_and_reports_motion_strata() -> None:
    report = validate_dense_geometry(
        tuple(_frame(index, motion=float(index)) for index in range(9)),
        rectification_config=RectificationConfig(),
        validation_config=_validation_config(),
    )

    assert report["decision"] == "pass"
    assert report["gates"]["vertical_disparity"] is True
    assert {frame["motion_stratum"] for frame in report["frames"]} == {
        "low",
        "medium",
        "high",
    }
    assert all(stratum["frame_count"] == 3 for stratum in report["motion_strata"].values())


def test_one_dense_vertical_outlier_disqualifies_interval() -> None:
    frames = [_frame(index, motion=float(index)) for index in range(9)]
    frames[7] = replace(
        frames[7],
        metrics=replace(
            frames[7].metrics,
            rectified_p95_absolute_vertical_disparity_px=2.01,
        ),
    )

    report = validate_dense_geometry(
        frames,
        rectification_config=RectificationConfig(),
        validation_config=_validation_config(),
    )

    assert report["decision"] == "fail"
    assert report["gates"]["vertical_disparity"] is False
    assert report["aggregate"]["maximum_frame_p95_vertical_disparity_px"] == pytest.approx(2.01)


def test_dense_sampler_is_unseen_and_triplet_safe() -> None:
    config = DenseGeometryValidationConfig(
        sampling_interval_seconds=1.0,
        edge_margin_seconds=0.1,
        minimum_samples_per_segment=3,
    )
    indices = sample_dense_frame_indices(
        start_frame=0,
        end_frame=100,
        frame_count=100,
        frame_rate=10.0,
        excluded_frame_indices=(1, 31),
        config=config,
    )

    assert indices == (11, 21, 41, 51, 61, 71, 81, 91, 98)
    assert all(1 <= index <= 98 for index in indices)
