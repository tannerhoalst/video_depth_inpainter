from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from inpainter.stereo_scale import (
    StereoScaleConfig,
    StereoScaleFrameObservations,
    fit_effective_stereo_scale,
    load_effective_stereo_scale,
    save_effective_stereo_scale,
)


def _observations(
    frame_index: int,
    *,
    alpha: float = 40.0,
    beta: float = -3.0,
    bias: float = 0.0,
) -> StereoScaleFrameObservations:
    inverse_depth = np.linspace(0.05, 1.0, 200, dtype=np.float64)
    disparity = alpha * inverse_depth + beta + bias
    return StereoScaleFrameObservations(
        frame_index=frame_index,
        inverse_depth_per_m=inverse_depth,
        horizontal_disparity_px=disparity,
        vertical_disparity_px=np.zeros_like(disparity),
    )


def test_effective_scale_fit_round_trip_and_fail_closed_load(tmp_path: Path) -> None:
    scale = fit_effective_stereo_scale(
        segment_id="segment",
        rectification_artifact_sha256="a" * 64,
        depth_checkpoint_sha256="b" * 64,
        depth_focal_length_px=1_500.0,
        depth_input_domain="source-left-unrectified",
        calibration=(_observations(1), _observations(2)),
        validation=(_observations(3), _observations(4)),
        config=StereoScaleConfig(),
    )

    assert scale.alpha_px_m == pytest.approx(40)
    assert scale.beta_px == pytest.approx(-3)
    assert scale.report["decision"] == "pass"
    path = tmp_path / "scale.json"
    save_effective_stereo_scale(path, scale)
    assert load_effective_stereo_scale(path).alpha_px_m == pytest.approx(40)

    failing = fit_effective_stereo_scale(
        segment_id="segment",
        rectification_artifact_sha256="a" * 64,
        depth_checkpoint_sha256="b" * 64,
        depth_focal_length_px=1_500.0,
        depth_input_domain="source-left-unrectified",
        calibration=(_observations(1), _observations(2)),
        validation=(_observations(3, bias=20), _observations(4, bias=20)),
        config=StereoScaleConfig(),
    )
    save_effective_stereo_scale(path, failing)
    with pytest.raises(ValueError, match="did not pass"):
        load_effective_stereo_scale(path)
    assert load_effective_stereo_scale(path, require_pass=False).report["decision"] == "fail"


def test_effective_scale_rejects_overlapping_frame_partitions() -> None:
    with pytest.raises(ValueError, match="overlap"):
        fit_effective_stereo_scale(
            segment_id="segment",
            rectification_artifact_sha256="a" * 64,
            depth_checkpoint_sha256="b" * 64,
            depth_focal_length_px=1_500.0,
            depth_input_domain="source-left-unrectified",
            calibration=(_observations(1),),
            validation=(_observations(1),),
            config=StereoScaleConfig(),
        )
