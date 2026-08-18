from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from inpainter.stereo_rectification import (
    CALIBRATED_RECTIFICATION_SCHEMA_VERSION,
    RECTIFICATION_SCHEMA_VERSION,
    CalibratedRectificationConfig,
    RectificationConfig,
    StereoFrameSample,
    StereoMatchedSample,
    StereoRectification,
    _sample_metrics,
    calibrate_matched_pinhole_rectification,
    evaluate_stereo_rectification_sample,
    load_stereo_rectification,
    rectify_stereo_frames,
    rectify_stereo_points,
    save_stereo_rectification,
)


def _rectification(*, decision: str = "pass") -> StereoRectification:
    return StereoRectification(
        rectification_unit_id="recording:group/pair",
        rig_id="rig",
        width=8,
        height=6,
        left_homography=np.eye(3, dtype=np.float64),
        right_homography=np.eye(3, dtype=np.float64),
        common_crop_xywh=(1, 1, 6, 4),
        report={
            "schema_version": RECTIFICATION_SCHEMA_VERSION,
            "rectification_unit_id": "recording:group/pair",
            "rig_id": "rig",
            "image_size": [8, 6],
            "fundamental_matrix": [[0, 0, 0], [0, 0, -1], [0, 1, 0]],
            "decision": decision,
        },
    )


def test_rectification_configuration_rejects_unusable_gate() -> None:
    with pytest.raises(ValueError, match="positive"):
        RectificationConfig(maximum_p95_vertical_disparity_px=0)


def test_validation_error_includes_matches_rejected_by_shared_model(
    tmp_path: Path,
) -> None:
    left_points = np.float64([[20 + index, 30 + index] for index in range(20)])
    right_points = left_points - np.float64([5, 0])
    right_points[-4:, 1] += 10
    sample = StereoFrameSample(
        pair_id="group/pair",
        left_path=str((tmp_path / "left.mp4").resolve()),
        right_path=str((tmp_path / "right.mp4").resolve()),
        frame_index=0,
        relative_timestamp_seconds=0,
    )
    horizontal_epipolar_geometry = np.float64([[0, 0, 0], [0, 0, -1], [0, 1, 0]])
    matched = StereoMatchedSample(
        sample=sample,
        left_points=left_points,
        right_points=right_points,
        tentative_matches=24,
        local_fundamental=horizontal_epipolar_geometry,
    )

    metrics = _sample_metrics(
        matched,
        fundamental=horizontal_epipolar_geometry,
        left_homography=np.eye(3),
        right_homography=np.eye(3),
        shared_threshold_px=1.5,
    )

    assert metrics.shared_fundamental_inliers == 16
    assert metrics.shared_fundamental_inlier_fraction == pytest.approx(0.8)
    assert metrics.rectified_p95_absolute_vertical_disparity_px == pytest.approx(10)


def test_identity_rectification_applies_one_common_crop() -> None:
    left = np.arange(6 * 8 * 3, dtype=np.uint8).reshape(6, 8, 3)
    right = np.flip(left, axis=1).copy()

    left_rectified, right_rectified = rectify_stereo_frames(
        left,
        right,
        _rectification(),
    )

    assert np.array_equal(left_rectified, left[1:5, 1:7])
    assert np.array_equal(right_rectified, right[1:5, 1:7])


def test_unseen_sample_evaluation_uses_artifact_geometry(tmp_path: Path) -> None:
    left_points = np.column_stack((np.linspace(2.0, 6.0, 20), np.full(20, 2.0)))
    right_points = left_points - np.float64([0.25, 0.0])
    fundamental = np.float64([[0, 0, 0], [0, 0, -1], [0, 1, 0]])
    matched = StereoMatchedSample(
        sample=StereoFrameSample(
            pair_id="group/pair",
            left_path=str((tmp_path / "left.mp4").resolve()),
            right_path=str((tmp_path / "right.mp4").resolve()),
            frame_index=10,
            relative_timestamp_seconds=1.0,
        ),
        left_points=left_points,
        right_points=right_points,
        tentative_matches=20,
        local_fundamental=fundamental,
    )

    metrics = evaluate_stereo_rectification_sample(
        matched,
        _rectification(),
        shared_threshold_px=1.5,
    )

    assert metrics.shared_fundamental_inliers == 20
    assert metrics.rectified_p95_absolute_vertical_disparity_px == pytest.approx(0.0)
    assert metrics.rectified_positive_horizontal_disparity_fraction == pytest.approx(1.0)


def test_rectification_artifact_round_trip_and_fail_closed_load(tmp_path: Path) -> None:
    path = tmp_path / "rectification.npz"
    passing = _rectification()

    save_stereo_rectification(path, passing)

    loaded = load_stereo_rectification(path)
    assert loaded.rectification_unit_id == passing.rectification_unit_id
    assert loaded.rig_id == passing.rig_id
    assert loaded.common_crop_xywh == passing.common_crop_xywh
    assert np.array_equal(loaded.left_homography, passing.left_homography)
    failing = _rectification(decision="fail")
    save_stereo_rectification(path, failing)
    with pytest.raises(ValueError, match="did not pass"):
        load_stereo_rectification(path)
    assert load_stereo_rectification(path, require_pass=False).report["decision"] == "fail"


def test_shared_focal_pinhole_rectification_preserves_metric_geometry(tmp_path: Path) -> None:
    width, height = 640, 480
    focal = 420.0
    intrinsics = np.float64([[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1]])
    rotation, _ = cv2.Rodrigues(np.float64([0.002, 0.012, -0.001]))
    translation = np.float64([[-0.065], [0.001], [0.0]])
    translation_cross = np.float64(
        [
            [0, -translation[2, 0], translation[1, 0]],
            [translation[2, 0], 0, -translation[0, 0]],
            [-translation[1, 0], translation[0, 0], 0],
        ]
    )
    fundamental = (
        np.linalg.inv(intrinsics).T @ translation_cross @ rotation @ np.linalg.inv(intrinsics)
    )

    def matched(frame_index: int) -> StereoMatchedSample:
        generator = np.random.default_rng(frame_index)
        points = np.column_stack(
            (
                generator.uniform(-1.0, 1.0, 300),
                generator.uniform(-0.7, 0.7, 300),
                generator.uniform(3.0, 8.0, 300),
            )
        )

        def project(camera_points: np.ndarray) -> np.ndarray:
            pixels = camera_points @ intrinsics.T
            return pixels[:, :2] / pixels[:, 2:]

        left = project(points)
        right = project(points @ rotation.T + translation.reshape(1, 3))
        sample = StereoFrameSample(
            pair_id="group/pair",
            left_path=str((tmp_path / "left.mp4").resolve()),
            right_path=str((tmp_path / "right.mp4").resolve()),
            frame_index=frame_index,
            relative_timestamp_seconds=float(frame_index),
        )
        return StereoMatchedSample(
            sample=sample,
            left_points=left,
            right_points=right,
            tentative_matches=300,
            local_fundamental=fundamental,
        )

    rectification = calibrate_matched_pinhole_rectification(
        rectification_unit_id="recording:group/pair:frames:0-4",
        rig_id="rig",
        matched_calibration=(matched(0), matched(2)),
        matched_validation=(matched(1), matched(3)),
        image_size=(width, height),
        focal_length_px=focal,
        config=RectificationConfig(
            maximum_p95_vertical_disparity_px=0.5,
            minimum_validation_inliers=100,
            minimum_validation_inlier_fraction=0.9,
        ),
        calibrated_config=CalibratedRectificationConfig(
            minimum_cheirality_fraction=0.9,
            minimum_validation_positive_horizontal_fraction=0.9,
        ),
        manifest_sha256="c" * 64,
        focal_estimate_sha256="d" * 64,
    )

    assert rectification.report["schema_version"] == CALIBRATED_RECTIFICATION_SCHEMA_VERSION
    assert rectification.report["decision"] == "pass"
    assert rectification.report["pinhole_geometry_available"] is True
    assert rectification.report["metric_baseline_available"] is False
    path = tmp_path / "calibrated.npz"
    save_stereo_rectification(path, rectification)
    assert load_stereo_rectification(path).report["calibration_kind"] == (
        "pinhole-shared-focal-unit-baseline"
    )


@pytest.mark.parametrize(
    ("radial_bound", "active_tail"),
    [
        (0.0, []),
        (0.05, ["left_radial_k1", "right_radial_k1"]),
    ],
)
def test_bounded_intrinsics_are_fitted_without_validation_leakage(
    tmp_path: Path,
    radial_bound: float,
    active_tail: list[str],
) -> None:
    width, height = 640, 480
    focal = 420.0
    left_intrinsics = np.float64([[focal, 0, 336.0], [0, focal, 231.0], [0, 0, 1]])
    right_intrinsics = np.float64([[focal, 0, 307.0], [0, focal, 247.0], [0, 0, 1]])
    rotation, _ = cv2.Rodrigues(np.float64([0.008, 0.018, -0.004]))
    translation = np.float64([[-0.065], [0.002], [0.001]])
    translation_cross = np.float64(
        [
            [0, -translation[2, 0], translation[1, 0]],
            [translation[2, 0], 0, -translation[0, 0]],
            [-translation[1, 0], translation[0, 0], 0],
        ]
    )
    fundamental = (
        np.linalg.inv(right_intrinsics).T
        @ translation_cross
        @ rotation
        @ np.linalg.inv(left_intrinsics)
    )

    def matched(frame_index: int) -> StereoMatchedSample:
        generator = np.random.default_rng(frame_index)
        points = np.column_stack(
            (
                generator.uniform(-1.0, 1.0, 400),
                generator.uniform(-0.7, 0.7, 400),
                generator.uniform(3.0, 8.0, 400),
            )
        )

        def project(camera_points: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
            pixels = camera_points @ intrinsics.T
            return pixels[:, :2] / pixels[:, 2:]

        left = project(points, left_intrinsics)
        right = project(
            points @ rotation.T + translation.reshape(1, 3),
            right_intrinsics,
        )
        sample = StereoFrameSample(
            pair_id="group/pair",
            left_path=str((tmp_path / "left.mp4").resolve()),
            right_path=str((tmp_path / "right.mp4").resolve()),
            frame_index=frame_index,
            relative_timestamp_seconds=float(frame_index),
        )
        return StereoMatchedSample(
            sample=sample,
            left_points=left,
            right_points=right,
            tentative_matches=len(left),
            local_fundamental=fundamental,
        )

    rectification = calibrate_matched_pinhole_rectification(
        rectification_unit_id="recording:group/pair:frames:0-4",
        rig_id="rig",
        matched_calibration=(matched(0), matched(2)),
        matched_validation=(matched(1), matched(3)),
        image_size=(width, height),
        focal_length_px=focal,
        config=RectificationConfig(
            maximum_p95_vertical_disparity_px=0.5,
            minimum_validation_inliers=100,
            minimum_validation_inlier_fraction=0.9,
        ),
        calibrated_config=CalibratedRectificationConfig(
            minimum_cheirality_fraction=0.9,
            minimum_validation_positive_horizontal_fraction=0.9,
            principal_point_bound_fraction=0.05,
            maximum_radial_distortion_coefficient=radial_bound,
        ),
        manifest_sha256="c" * 64,
    )

    optimization = rectification.report["intrinsics_optimization"]
    assert rectification.report["decision"] == "pass", rectification.report["gates"]
    validation_sample = matched(1)
    left_rectified, right_rectified = rectify_stereo_points(
        validation_sample.left_points,
        validation_sample.right_points,
        rectification,
    )
    assert np.percentile(np.abs(left_rectified[:, 1] - right_rectified[:, 1]), 95) < 0.5
    if radial_bound > 0:
        blank = np.zeros((height, width, 3), dtype=np.uint8)
        left_frame, right_frame = rectify_stereo_frames(blank, blank, rectification)
        crop_width, crop_height = rectification.common_crop_xywh[2:]
        assert left_frame.shape == right_frame.shape == (crop_height, crop_width, 3)
    assert optimization["active_parameters"] == [
        "left_principal_x",
        "left_principal_y",
        "right_principal_x",
        "right_principal_y",
        *active_tail,
    ]
    assert optimization["calibration_correspondence_count"] == 800
    assert optimization["export_scales"] == {"left": 1.0, "right": 1.0}
    assert rectification.report["sample_partition"]["calibration_frame_indices"] == [0, 2]
    assert rectification.report["sample_partition"]["validation_frame_indices"] == [1, 3]
    assert rectification.report["sample_partition"]["frame_sets_disjoint"] is True


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"principal_point_bound_fraction": 0.11}, "principal_point_bound_fraction"),
        ({"maximum_export_scale_deviation": 0.11}, "maximum_export_scale_deviation"),
        (
            {"maximum_radial_distortion_coefficient": 0.21},
            "maximum_radial_distortion_coefficient",
        ),
        ({"optimization_maximum_correspondences": 127}, "correspondences"),
    ],
)
def test_calibrated_rectification_rejects_unsafe_optimization_bounds(
    kwargs: dict[str, float | int],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        CalibratedRectificationConfig(**kwargs)
