from __future__ import annotations

import numpy as np
import pytest
from inpainter.stereo_sync import (
    StereoSynchronizationConfig,
    StereoSynchronizationFrame,
    fit_stereo_synchronization,
)


def _observations(
    *,
    frame_indices: range,
    center_offset: float,
    row_slope: float,
) -> tuple[StereoSynchronizationFrame, ...]:
    frames = []
    for frame_index in frame_indices:
        generator = np.random.default_rng(frame_index)
        count = 300
        x = generator.uniform(-1, 1, count)
        y = generator.uniform(-1, 1, count)
        velocity = generator.normal(0, 2.0, count)
        segment_index = frame_index % 3
        static = 0.08 * segment_index + 0.05 * x - 0.04 * y
        residual = (
            static - (center_offset + row_slope * y) * velocity + generator.normal(0, 0.03, count)
        )
        frames.append(
            StereoSynchronizationFrame(
                segment_id=f"segment-{segment_index}",
                frame_index=frame_index,
                normalized_x=x,
                normalized_y=y,
                vertical_residual_px=residual,
                right_vertical_velocity_px_per_frame=velocity,
            )
        )
    return tuple(frames)


def test_nonzero_sync_and_readout_model_pass_unseen_frames() -> None:
    report = fit_stereo_synchronization(
        _observations(frame_indices=range(0, 12), center_offset=0.25, row_slope=0.05),
        _observations(frame_indices=range(12, 24), center_offset=0.25, row_slope=0.05),
        config=StereoSynchronizationConfig(
            minimum_calibration_frames=9,
            minimum_validation_frames=9,
            minimum_validation_median_improvement_fraction=0.2,
        ),
    )

    assert report["decision"] == "pass-correction"
    assert report["apply_correction"] is True
    assert report["center_offset_frames"] == pytest.approx(0.25, abs=0.01)
    assert report["readout_top_to_bottom_span_frames"] == pytest.approx(0.1, abs=0.02)
    assert report["validation"]["median_improvement_fraction"] > 0.7
    assert report["sample_partition"]["disjoint"] is True


def test_synchronized_model_retains_zero_correction() -> None:
    report = fit_stereo_synchronization(
        _observations(frame_indices=range(0, 12), center_offset=0.0, row_slope=0.0),
        _observations(frame_indices=range(12, 24), center_offset=0.0, row_slope=0.0),
        config=StereoSynchronizationConfig(
            minimum_calibration_frames=9,
            minimum_validation_frames=9,
        ),
    )

    assert report["decision"] == "pass-zero-correction"
    assert report["apply_correction"] is False
    assert abs(report["center_offset_frames"]) < 0.01
    assert abs(report["readout_top_to_bottom_span_frames"]) < 0.02


def test_sync_fit_rejects_partition_overlap() -> None:
    frames = _observations(frame_indices=range(0, 12), center_offset=0.0, row_slope=0.0)

    with pytest.raises(ValueError, match="overlap"):
        fit_stereo_synchronization(
            frames,
            frames,
            config=StereoSynchronizationConfig(
                minimum_calibration_frames=9,
                minimum_validation_frames=9,
            ),
        )
