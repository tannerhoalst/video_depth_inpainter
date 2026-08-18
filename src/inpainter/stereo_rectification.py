"""Multi-frame uncalibrated rectification for rectangular stereo dataset preparation."""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass
from functools import lru_cache, partial
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import cv2
import numpy as np
from scipy.optimize import least_squares

RECTIFICATION_SCHEMA_VERSION = "rectangular-stereo-rectification-v2"
CALIBRATED_RECTIFICATION_SCHEMA_VERSION = "rectangular-stereo-rectification-v3"
_METADATA_KEY = "__metadata_utf8__"


@dataclass(frozen=True, slots=True)
class RectificationConfig:
    max_analysis_dimension: int = 1440
    maximum_features: int = 8_000
    maximum_matches_per_sample: int = 2_000
    ratio_threshold: float = 0.75
    local_ransac_threshold_px: float = 1.5
    shared_ransac_threshold_px: float = 1.5
    rectification_threshold_px: float = 5.0
    maximum_p95_vertical_disparity_px: float = 2.0
    minimum_validation_inliers: int = 100
    minimum_validation_inlier_fraction: float = 0.5
    crop_analysis_max_dimension: int = 1440

    def __post_init__(self) -> None:
        if self.max_analysis_dimension < 256 or self.crop_analysis_max_dimension < 256:
            raise ValueError("Rectification analysis dimensions must be at least 256 pixels.")
        if self.maximum_features < 128 or self.maximum_matches_per_sample < 32:
            raise ValueError("Rectification feature and match budgets are too small.")
        if not 0 < self.ratio_threshold < 1:
            raise ValueError(
                "Rectification ratio_threshold must lie strictly between zero and one."
            )
        for name in (
            "local_ransac_threshold_px",
            "shared_ransac_threshold_px",
            "rectification_threshold_px",
            "maximum_p95_vertical_disparity_px",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive.")
        if self.minimum_validation_inliers < 16:
            raise ValueError("minimum_validation_inliers must be at least 16.")
        if not 0 < self.minimum_validation_inlier_fraction <= 1:
            raise ValueError("minimum_validation_inlier_fraction must lie in (0, 1].")


@dataclass(frozen=True, slots=True)
class CalibratedRectificationConfig:
    minimum_cheirality_fraction: float = 0.5
    minimum_validation_positive_horizontal_fraction: float = 0.5
    zero_disparity: bool = True
    alpha: float = 0.0
    principal_point_bound_fraction: float = 0.0
    maximum_export_scale_deviation: float = 0.0
    maximum_radial_distortion_coefficient: float = 0.0
    optimization_maximum_correspondences: int = 2_000
    optimization_maximum_evaluations: int = 80
    intrinsics_prior_residual_px: float = 0.25

    def __post_init__(self) -> None:
        if not 0 < self.minimum_cheirality_fraction <= 1:
            raise ValueError("minimum_cheirality_fraction must lie in (0, 1].")
        if not 0 < self.minimum_validation_positive_horizontal_fraction <= 1:
            raise ValueError("minimum_validation_positive_horizontal_fraction must lie in (0, 1].")
        if not -1 <= self.alpha <= 1:
            raise ValueError("Calibrated rectification alpha must lie in [-1, 1].")
        if not 0 <= self.principal_point_bound_fraction <= 0.1:
            raise ValueError("principal_point_bound_fraction must lie in [0, 0.1].")
        if not 0 <= self.maximum_export_scale_deviation <= 0.1:
            raise ValueError("maximum_export_scale_deviation must lie in [0, 0.1].")
        if not 0 <= self.maximum_radial_distortion_coefficient <= 0.2:
            raise ValueError("maximum_radial_distortion_coefficient must lie in [0, 0.2].")
        if self.optimization_maximum_correspondences < 128:
            raise ValueError("optimization_maximum_correspondences must be at least 128.")
        if self.optimization_maximum_evaluations < 1:
            raise ValueError("optimization_maximum_evaluations must be positive.")
        if self.intrinsics_prior_residual_px < 0:
            raise ValueError("intrinsics_prior_residual_px cannot be negative.")


@dataclass(frozen=True, slots=True)
class StereoFrameSample:
    pair_id: str
    left_path: str
    right_path: str
    frame_index: int
    relative_timestamp_seconds: float

    def __post_init__(self) -> None:
        if not self.pair_id or not Path(self.left_path).is_absolute():
            raise ValueError("Stereo rectification samples require absolute source identities.")
        if not Path(self.right_path).is_absolute() or self.left_path == self.right_path:
            raise ValueError("Stereo rectification samples require distinct absolute eye paths.")
        if self.frame_index < 0 or self.relative_timestamp_seconds < 0:
            raise ValueError("Stereo rectification sample timing must be non-negative.")


@dataclass(frozen=True, slots=True)
class SampleRectificationMetrics:
    pair_id: str
    frame_index: int
    relative_timestamp_seconds: float
    tentative_matches: int
    local_fundamental_inliers: int
    shared_fundamental_inliers: int
    shared_fundamental_inlier_fraction: float
    rectified_evaluation_inliers: int
    rectified_median_vertical_disparity_px: float
    rectified_p95_absolute_vertical_disparity_px: float
    rectified_median_horizontal_disparity_px: float
    rectified_positive_horizontal_disparity_fraction: float


@dataclass(frozen=True, slots=True)
class StereoRectification:
    rectification_unit_id: str
    rig_id: str
    width: int
    height: int
    left_homography: np.ndarray
    right_homography: np.ndarray
    common_crop_xywh: tuple[int, int, int, int]
    report: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not self.rectification_unit_id or not self.rig_id or self.width < 1 or self.height < 1:
            raise ValueError("Rectification unit, rig identity, and dimensions must be valid.")
        for matrix in (self.left_homography, self.right_homography):
            if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
                raise ValueError("Rectification homographies must be finite 3x3 matrices.")
        x, y, width, height = self.common_crop_xywh
        if x < 0 or y < 0 or width < 1 or height < 1:
            raise ValueError("Rectification common crop must be positive and in bounds.")
        if x + width > self.width or y + height > self.height:
            raise ValueError("Rectification common crop exceeds the output canvas.")


@dataclass(frozen=True, slots=True)
class StereoMatchedSample:
    sample: StereoFrameSample
    left_points: np.ndarray
    right_points: np.ndarray
    tentative_matches: int
    local_fundamental: np.ndarray

    def __post_init__(self) -> None:
        point_count = self.left_points.shape[0]
        if (
            self.left_points.shape != self.right_points.shape
            or self.left_points.ndim != 2
            or self.left_points.shape[1] != 2
            or point_count < 16
        ):
            raise ValueError("Matched stereo points must be corresponding Nx2 arrays.")
        if self.tentative_matches < point_count:
            raise ValueError("Tentative stereo matches cannot be fewer than retained matches.")
        if self.local_fundamental.shape != (3, 3) or not np.isfinite(self.local_fundamental).all():
            raise ValueError("The frame-local fundamental matrix must be finite and 3x3.")


class _FrameReaderPool:
    def __init__(self) -> None:
        self._captures: dict[str, cv2.VideoCapture] = {}

    def read(self, path: str, frame_index: int) -> np.ndarray:
        capture = self._captures.get(path)
        if capture is None:
            capture = cv2.VideoCapture(path)
            if not capture.isOpened():
                raise RuntimeError(f"Could not open stereo video: {path}")
            self._captures[path] = capture
        if not capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index):
            raise RuntimeError(f"Could not seek {path} to frame {frame_index}.")
        ok, frame = capture.read()
        if not ok or frame is None:
            raise RuntimeError(f"Could not decode {path} frame {frame_index}.")
        return frame

    def close(self) -> None:
        for capture in self._captures.values():
            capture.release()
        self._captures.clear()

    def __enter__(self) -> _FrameReaderPool:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _resize(image: np.ndarray, maximum_dimension: int) -> tuple[np.ndarray, float]:
    height, width = image.shape[:2]
    scale = min(1.0, maximum_dimension / max(height, width))
    if scale == 1:
        return image, scale
    return (
        cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA),
        scale,
    )


def _mutual_ratio_matches(
    left_descriptors: np.ndarray,
    right_descriptors: np.ndarray,
    ratio_threshold: float,
) -> list[cv2.DMatch]:
    matcher = cv2.BFMatcher(cv2.NORM_L2)

    def accepted(source: np.ndarray, target: np.ndarray) -> dict[int, cv2.DMatch]:
        result = {}
        for candidates in matcher.knnMatch(source, target, k=2):
            if (
                len(candidates) == 2
                and candidates[0].distance < ratio_threshold * candidates[1].distance
            ):
                result[candidates[0].queryIdx] = candidates[0]
        return result

    forward = accepted(left_descriptors, right_descriptors)
    reverse = accepted(right_descriptors, left_descriptors)
    return [
        match
        for match in forward.values()
        if (candidate := reverse.get(match.trainIdx)) is not None
        and candidate.trainIdx == match.queryIdx
    ]


def _find_fundamental(
    left_points: np.ndarray,
    right_points: np.ndarray,
    *,
    threshold_px: float,
) -> tuple[np.ndarray, np.ndarray]:
    fundamental, mask = cv2.findFundamentalMat(
        left_points,
        right_points,
        cv2.USAC_MAGSAC,
        threshold_px,
        0.999,
        100_000,
    )
    if fundamental is None or fundamental.shape != (3, 3) or mask is None:
        raise RuntimeError("Fundamental-matrix estimation failed.")
    inliers = mask.ravel().astype(bool)
    if int(inliers.sum()) < 16:
        raise RuntimeError(f"Fundamental matrix retained only {int(inliers.sum())} inliers.")
    return fundamental.astype(np.float64), inliers


def _match_sample(
    sample: StereoFrameSample,
    reader: _FrameReaderPool,
    config: RectificationConfig,
) -> tuple[StereoMatchedSample, tuple[int, int]]:
    left = reader.read(sample.left_path, sample.frame_index)
    right = reader.read(sample.right_path, sample.frame_index)
    return match_stereo_frame_pair(left, right, sample=sample, config=config)


def match_stereo_frame_pair(
    left: np.ndarray,
    right: np.ndarray,
    *,
    sample: StereoFrameSample,
    config: RectificationConfig,
) -> tuple[StereoMatchedSample, tuple[int, int]]:
    """Match one decoded rectangular eye pair with the standard geometry policy."""
    if left.shape != right.shape:
        raise ValueError(
            f"Stereo frame shapes disagree for {sample.pair_id}: {left.shape}, {right.shape}."
        )
    height, width = left.shape[:2]
    left_small, scale = _resize(left, config.max_analysis_dimension)
    right_small, right_scale = _resize(right, config.max_analysis_dimension)
    if not math.isclose(scale, right_scale, abs_tol=1e-12):
        raise RuntimeError("Stereo analysis resize scales disagree.")
    detector = cv2.SIFT_create(nfeatures=config.maximum_features)
    left_keypoints, left_descriptors = detector.detectAndCompute(
        cv2.cvtColor(left_small, cv2.COLOR_BGR2GRAY), None
    )
    right_keypoints, right_descriptors = detector.detectAndCompute(
        cv2.cvtColor(right_small, cv2.COLOR_BGR2GRAY), None
    )
    if left_descriptors is None or right_descriptors is None:
        raise RuntimeError(
            f"No stereo descriptors for {sample.pair_id} frame {sample.frame_index}."
        )
    matches = _mutual_ratio_matches(
        left_descriptors,
        right_descriptors,
        config.ratio_threshold,
    )
    if len(matches) < 32:
        raise RuntimeError(
            f"Only {len(matches)} tentative matches for {sample.pair_id} "
            f"frame {sample.frame_index}."
        )
    left_points = np.float64([left_keypoints[match.queryIdx].pt for match in matches]) / scale
    right_points = np.float64([right_keypoints[match.trainIdx].pt for match in matches]) / scale
    local_fundamental, local_inliers = _find_fundamental(
        left_points,
        right_points,
        threshold_px=config.local_ransac_threshold_px,
    )
    left_points = left_points[local_inliers]
    right_points = right_points[local_inliers]
    if left_points.shape[0] > config.maximum_matches_per_sample:
        indices = np.linspace(
            0,
            left_points.shape[0] - 1,
            config.maximum_matches_per_sample,
            dtype=np.int64,
        )
        left_points = left_points[indices]
        right_points = right_points[indices]
    return (
        StereoMatchedSample(
            sample=sample,
            left_points=left_points,
            right_points=right_points,
            tentative_matches=len(matches),
            local_fundamental=local_fundamental,
        ),
        (width, height),
    )


def _transform_points(points: np.ndarray, homography: np.ndarray) -> np.ndarray:
    transformed = cv2.perspectiveTransform(
        points.reshape(1, -1, 2).astype(np.float64),
        homography,
    )
    return transformed.reshape(-1, 2)


def _sample_metrics(
    matched: StereoMatchedSample,
    *,
    fundamental: np.ndarray,
    left_homography: np.ndarray,
    right_homography: np.ndarray,
    shared_threshold_px: float,
    common_crop_xywh: tuple[int, int, int, int] | None = None,
    left_point_transform: Callable[[np.ndarray], np.ndarray] | None = None,
    right_point_transform: Callable[[np.ndarray], np.ndarray] | None = None,
) -> SampleRectificationMetrics:
    left_points = matched.left_points
    right_points = matched.right_points
    # Shared-model support is a separate gate. Rectification error is measured over every
    # correspondence accepted by the frame-local geometry, including disagreements with the rig.
    left_h = np.concatenate((left_points, np.ones((left_points.shape[0], 1))), axis=1)
    right_h = np.concatenate((right_points, np.ones((right_points.shape[0], 1))), axis=1)
    f_left = left_h @ fundamental.T
    numerator = np.abs(np.sum(right_h * f_left, axis=1))
    denominator = np.sqrt(f_left[:, 0] ** 2 + f_left[:, 1] ** 2)
    rig_inliers = numerator / np.maximum(denominator, np.finfo(np.float64).eps)
    rig_inliers = rig_inliers <= shared_threshold_px
    if (left_point_transform is None) != (right_point_transform is None):
        raise ValueError("Rectified point transforms must be provided for both eyes.")
    if left_point_transform is None or right_point_transform is None:
        left_rectified = _transform_points(left_points, left_homography)
        right_rectified = _transform_points(right_points, right_homography)
    else:
        left_rectified = left_point_transform(left_points)
        right_rectified = right_point_transform(right_points)
    if common_crop_xywh is not None:
        x, y, width, height = common_crop_xywh

        def inside_crop(points: np.ndarray) -> np.ndarray:
            return (
                (points[:, 0] >= x)
                & (points[:, 0] < x + width)
                & (points[:, 1] >= y)
                & (points[:, 1] < y + height)
            )

        retained = inside_crop(left_rectified) & inside_crop(right_rectified)
        if int(retained.sum()) < 16:
            raise RuntimeError(
                "The common rectification crop retained fewer than 16 validation matches."
            )
        left_rectified = left_rectified[retained]
        right_rectified = right_rectified[retained]
    vertical = left_rectified[:, 1] - right_rectified[:, 1]
    horizontal = left_rectified[:, 0] - right_rectified[:, 0]
    return SampleRectificationMetrics(
        pair_id=matched.sample.pair_id,
        frame_index=matched.sample.frame_index,
        relative_timestamp_seconds=matched.sample.relative_timestamp_seconds,
        tentative_matches=matched.tentative_matches,
        local_fundamental_inliers=matched.left_points.shape[0],
        shared_fundamental_inliers=int(rig_inliers.sum()),
        shared_fundamental_inlier_fraction=float(np.mean(rig_inliers)),
        rectified_evaluation_inliers=left_rectified.shape[0],
        rectified_median_vertical_disparity_px=float(np.median(vertical)),
        rectified_p95_absolute_vertical_disparity_px=float(np.percentile(np.abs(vertical), 95)),
        rectified_median_horizontal_disparity_px=float(np.median(horizontal)),
        rectified_positive_horizontal_disparity_fraction=float(np.mean(horizontal > 0)),
    )


def _scaled_homography(homography: np.ndarray, scale: float) -> np.ndarray:
    scaling = np.diag([scale, scale, 1.0])
    return scaling @ homography @ np.linalg.inv(scaling)


def _largest_rectangle(mask: np.ndarray) -> tuple[int, int, int, int]:
    if mask.ndim != 2 or mask.dtype != np.bool_:
        raise ValueError("Largest-rectangle input must be a two-dimensional boolean mask.")
    heights = np.zeros(mask.shape[1], dtype=np.int32)
    best_area = 0
    best = (0, 0, 0, 0)
    for row_index, row in enumerate(mask):
        heights = np.where(row, heights + 1, 0)
        stack: list[tuple[int, int]] = []
        for column_index in range(mask.shape[1] + 1):
            height = int(heights[column_index]) if column_index < mask.shape[1] else 0
            start = column_index
            while stack and stack[-1][1] > height:
                start, previous_height = stack.pop()
                area = previous_height * (column_index - start)
                if area > best_area:
                    best_area = area
                    best = (
                        start,
                        row_index - previous_height + 1,
                        column_index - start,
                        previous_height,
                    )
            if not stack or stack[-1][1] < height:
                stack.append((start, height))
    if best_area == 0:
        raise RuntimeError("Rectification homographies have no common valid crop.")
    return best


def _common_crop(
    left_homography: np.ndarray,
    right_homography: np.ndarray,
    *,
    width: int,
    height: int,
    maximum_dimension: int,
) -> tuple[int, int, int, int]:
    scale = min(1.0, maximum_dimension / max(width, height))
    scaled_width = max(1, round(width * scale))
    scaled_height = max(1, round(height * scale))
    source_mask = np.full((scaled_height, scaled_width), 255, dtype=np.uint8)
    left_mask = cv2.warpPerspective(
        source_mask,
        _scaled_homography(left_homography, scale),
        (scaled_width, scaled_height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    right_mask = cv2.warpPerspective(
        source_mask,
        _scaled_homography(right_homography, scale),
        (scaled_width, scaled_height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    x, y, crop_width, crop_height = _largest_rectangle((left_mask > 0) & (right_mask > 0))
    margin = 2
    native_x = min(width - 1, math.ceil((x + margin) / scale))
    native_y = min(height - 1, math.ceil((y + margin) / scale))
    native_right = max(native_x + 1, math.floor((x + crop_width - margin) / scale))
    native_bottom = max(native_y + 1, math.floor((y + crop_height - margin) / scale))
    native_right = min(width, native_right)
    native_bottom = min(height, native_bottom)
    return native_x, native_y, native_right - native_x, native_bottom - native_y


def _rectify_calibrated_points(
    points: np.ndarray,
    intrinsics: np.ndarray,
    distortion: np.ndarray,
    rotation: np.ndarray,
    projection: np.ndarray,
) -> np.ndarray:
    return cv2.undistortPoints(
        points[:, None, :],
        intrinsics,
        distortion,
        R=rotation,
        P=projection[:, :3],
    ).reshape(-1, 2)


def _common_calibrated_crop(
    left_intrinsics: np.ndarray,
    left_distortion: np.ndarray,
    left_rotation: np.ndarray,
    left_projection: np.ndarray,
    right_intrinsics: np.ndarray,
    right_distortion: np.ndarray,
    right_rotation: np.ndarray,
    right_projection: np.ndarray,
    *,
    width: int,
    height: int,
    maximum_dimension: int,
) -> tuple[int, int, int, int]:
    scale = min(1.0, maximum_dimension / max(width, height))
    scaled_width = max(1, round(width * scale))
    scaled_height = max(1, round(height * scale))
    scaling = np.diag([scale, scale, 1.0])
    common = np.ones((scaled_height, scaled_width), dtype=bool)
    for intrinsics, distortion, rotation, projection in (
        (left_intrinsics, left_distortion, left_rotation, left_projection),
        (right_intrinsics, right_distortion, right_rotation, right_projection),
    ):
        map_x, map_y = cv2.initUndistortRectifyMap(
            scaling @ intrinsics,
            distortion,
            rotation,
            scaling @ projection[:, :3],
            (scaled_width, scaled_height),
            cv2.CV_32FC1,
        )
        common &= (
            (map_x >= 0) & (map_x < scaled_width - 1) & (map_y >= 0) & (map_y < scaled_height - 1)
        )
    x, y, crop_width, crop_height = _largest_rectangle(common)
    margin = 2
    native_x = min(width - 1, math.ceil((x + margin) / scale))
    native_y = min(height - 1, math.ceil((y + margin) / scale))
    native_right = min(width, max(native_x + 1, math.floor((x + crop_width - margin) / scale)))
    native_bottom = min(
        height,
        max(native_y + 1, math.floor((y + crop_height - margin) / scale)),
    )
    return native_x, native_y, native_right - native_x, native_bottom - native_y


def match_stereo_samples(
    samples: Sequence[StereoFrameSample],
    *,
    config: RectificationConfig,
    progress: Callable[[int, int, StereoFrameSample], None] | None = None,
) -> tuple[tuple[StereoMatchedSample, ...], tuple[int, int]]:
    """Decode and geometrically match synchronized stereo samples exactly once."""
    if not samples:
        raise ValueError("Stereo matching requires at least one frame sample.")
    matched_samples: list[StereoMatchedSample] = []
    image_size: tuple[int, int] | None = None
    with _FrameReaderPool() as reader:
        for index, sample in enumerate(samples, start=1):
            matched, current_size = _match_sample(sample, reader, config)
            if image_size is None:
                image_size = current_size
            elif image_size != current_size:
                raise ValueError(
                    f"Stereo samples mix image dimensions {image_size} and {current_size}."
                )
            matched_samples.append(matched)
            if progress is not None:
                progress(index, len(samples), sample)
    assert image_size is not None
    return tuple(matched_samples), image_size


def calibrate_stereo_rectification(
    *,
    rectification_unit_id: str,
    rig_id: str,
    calibration_samples: Sequence[StereoFrameSample],
    validation_samples: Sequence[StereoFrameSample],
    config: RectificationConfig,
    manifest_sha256: str,
) -> StereoRectification:
    all_samples = (*calibration_samples, *validation_samples)
    matched, image_size = match_stereo_samples(all_samples, config=config)
    calibration_count = len(calibration_samples)
    return calibrate_matched_stereo_rectification(
        rectification_unit_id=rectification_unit_id,
        rig_id=rig_id,
        matched_calibration=matched[:calibration_count],
        matched_validation=matched[calibration_count:],
        image_size=image_size,
        config=config,
        manifest_sha256=manifest_sha256,
    )


def calibrate_matched_stereo_rectification(
    *,
    rectification_unit_id: str,
    rig_id: str,
    matched_calibration: Sequence[StereoMatchedSample],
    matched_validation: Sequence[StereoMatchedSample],
    image_size: tuple[int, int],
    config: RectificationConfig,
    manifest_sha256: str,
) -> StereoRectification:
    """Fit and gate a rectification from reusable, pre-matched frame samples."""
    if not rectification_unit_id or not rig_id or not matched_calibration or not matched_validation:
        raise ValueError(
            "Rectification requires unit and rig identities plus non-empty "
            "calibration/validation samples."
        )
    if image_size[0] < 1 or image_size[1] < 1:
        raise ValueError("Rectification image dimensions must be positive.")
    calibration_samples = tuple(matched.sample for matched in matched_calibration)
    validation_samples = tuple(matched.sample for matched in matched_validation)
    calibration_left = np.concatenate(
        [matched.left_points for matched in matched_calibration], axis=0
    )
    calibration_right = np.concatenate(
        [matched.right_points for matched in matched_calibration], axis=0
    )
    fundamental, shared_inliers = _find_fundamental(
        calibration_left,
        calibration_right,
        threshold_px=config.shared_ransac_threshold_px,
    )
    calibration_left = calibration_left[shared_inliers]
    calibration_right = calibration_right[shared_inliers]
    success, left_homography, right_homography = cv2.stereoRectifyUncalibrated(
        calibration_left,
        calibration_right,
        fundamental,
        image_size,
        threshold=config.rectification_threshold_px,
    )
    if not success or left_homography is None or right_homography is None:
        raise RuntimeError(f"Uncalibrated rectification failed for unit {rectification_unit_id!r}.")
    left_homography = left_homography.astype(np.float64)
    right_homography = right_homography.astype(np.float64)
    for name, homography in (
        ("left", left_homography),
        ("right", right_homography),
    ):
        scale = homography[2, 2]
        if not np.isfinite(scale) or abs(scale) <= np.finfo(np.float64).eps:
            raise RuntimeError(f"The {name} rectification homography cannot be normalized.")
        homography /= scale
    width, height = image_size
    crop = _common_crop(
        left_homography,
        right_homography,
        width=width,
        height=height,
        maximum_dimension=config.crop_analysis_max_dimension,
    )
    calibration_metrics = [
        _sample_metrics(
            matched,
            fundamental=fundamental,
            left_homography=left_homography,
            right_homography=right_homography,
            shared_threshold_px=config.shared_ransac_threshold_px,
            common_crop_xywh=crop,
        )
        for matched in matched_calibration
    ]
    validation_metrics = [
        _sample_metrics(
            matched,
            fundamental=fundamental,
            left_homography=left_homography,
            right_homography=right_homography,
            shared_threshold_px=config.shared_ransac_threshold_px,
            common_crop_xywh=crop,
        )
        for matched in matched_validation
    ]
    validation_p95 = max(
        metric.rectified_p95_absolute_vertical_disparity_px for metric in validation_metrics
    )
    minimum_inliers = min(metric.shared_fundamental_inliers for metric in validation_metrics)
    minimum_inlier_fraction = min(
        metric.shared_fundamental_inlier_fraction for metric in validation_metrics
    )
    vertical_gate = validation_p95 <= config.maximum_p95_vertical_disparity_px
    inlier_count_gate = minimum_inliers >= config.minimum_validation_inliers
    inlier_fraction_gate = minimum_inlier_fraction >= config.minimum_validation_inlier_fraction
    crop_fraction = crop[2] * crop[3] / (width * height)
    report: dict[str, Any] = {
        "schema_version": RECTIFICATION_SCHEMA_VERSION,
        "rectification_unit_id": rectification_unit_id,
        "rig_id": rig_id,
        "manifest_sha256": manifest_sha256,
        "config": asdict(config),
        "image_size": [width, height],
        "fundamental_matrix": fundamental.tolist(),
        "left_homography": left_homography.tolist(),
        "right_homography": right_homography.tolist(),
        "common_crop_xywh": list(crop),
        "common_crop_area_fraction": crop_fraction,
        "calibration_samples": [asdict(metric) for metric in calibration_metrics],
        "validation_samples": [asdict(metric) for metric in validation_metrics],
        "sample_partition": {
            "calibration_pair_ids": sorted({sample.pair_id for sample in calibration_samples}),
            "validation_pair_ids": sorted({sample.pair_id for sample in validation_samples}),
            "calibration_frame_indices": sorted(
                {sample.frame_index for sample in calibration_samples}
            ),
            "validation_frame_indices": sorted(
                {sample.frame_index for sample in validation_samples}
            ),
            "frame_sets_disjoint": not (
                {sample.frame_index for sample in calibration_samples}
                & {sample.frame_index for sample in validation_samples}
            ),
            "pair_sets_disjoint": not (
                {sample.pair_id for sample in calibration_samples}
                & {sample.pair_id for sample in validation_samples}
            ),
        },
        "gates": {
            "maximum_validation_p95_vertical_disparity_px": validation_p95,
            "maximum_allowed_p95_vertical_disparity_px": (config.maximum_p95_vertical_disparity_px),
            "minimum_validation_shared_inliers": minimum_inliers,
            "minimum_required_validation_inliers": config.minimum_validation_inliers,
            "minimum_validation_shared_inlier_fraction": minimum_inlier_fraction,
            "minimum_required_validation_inlier_fraction": (
                config.minimum_validation_inlier_fraction
            ),
            "vertical_disparity": vertical_gate,
            "validation_inlier_count": inlier_count_gate,
            "validation_inlier_fraction": inlier_fraction_gate,
        },
        "decision": (
            "pass" if vertical_gate and inlier_count_gate and inlier_fraction_gate else "fail"
        ),
        "calibration_kind": "projective-uncalibrated",
        "metric_calibration_available": False,
    }
    return StereoRectification(
        rectification_unit_id=rectification_unit_id,
        rig_id=rig_id,
        width=width,
        height=height,
        left_homography=left_homography,
        right_homography=right_homography,
        common_crop_xywh=crop,
        report=report,
    )


def calibrate_matched_pinhole_rectification(
    *,
    rectification_unit_id: str,
    rig_id: str,
    matched_calibration: Sequence[StereoMatchedSample],
    matched_validation: Sequence[StereoMatchedSample],
    image_size: tuple[int, int],
    focal_length_px: float,
    config: RectificationConfig,
    calibrated_config: CalibratedRectificationConfig,
    manifest_sha256: str,
    focal_estimate_sha256: str | None = None,
) -> StereoRectification:
    """Fit shared-focal pinhole pose and gate calibrated rectification on unseen frames."""
    if not rectification_unit_id or not rig_id or not matched_calibration or not matched_validation:
        raise ValueError(
            "Calibrated rectification requires identities plus non-empty "
            "calibration and validation samples."
        )
    width, height = image_size
    if width < 1 or height < 1:
        raise ValueError("Calibrated rectification image dimensions must be positive.")
    if not np.isfinite(focal_length_px) or focal_length_px <= 0:
        raise ValueError("Calibrated rectification focal length must be finite and positive.")
    if focal_estimate_sha256 is not None and len(focal_estimate_sha256) != 64:
        raise ValueError("Focal-estimate identity must be a SHA-256 digest when provided.")

    calibration_samples = tuple(matched.sample for matched in matched_calibration)
    validation_samples = tuple(matched.sample for matched in matched_validation)
    calibration_left = np.concatenate(
        [matched.left_points for matched in matched_calibration],
        axis=0,
    )
    calibration_right = np.concatenate(
        [matched.right_points for matched in matched_calibration],
        axis=0,
    )
    fundamental, shared_inliers = _find_fundamental(
        calibration_left,
        calibration_right,
        threshold_px=config.shared_ransac_threshold_px,
    )
    calibration_left = calibration_left[shared_inliers]
    calibration_right = calibration_right[shared_inliers]

    principal_x = (width - 1) / 2
    principal_y = (height - 1) / 2
    centered_intrinsics = np.float64(
        [
            [focal_length_px, 0, principal_x],
            [0, focal_length_px, principal_y],
            [0, 0, 1],
        ]
    )

    def intrinsics_from_parameters(parameters: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        principal_bound = calibrated_config.principal_point_bound_fraction
        export_scale_bound = calibrated_config.maximum_export_scale_deviation
        left_scale = 1.0 + export_scale_bound * parameters[4]
        right_scale = 1.0 + export_scale_bound * parameters[5]
        left_principal = (
            principal_x + width * principal_bound * parameters[0],
            principal_y + height * principal_bound * parameters[1],
        )
        right_principal = (
            principal_x + width * principal_bound * parameters[2],
            principal_y + height * principal_bound * parameters[3],
        )
        left = np.float64(
            [
                [focal_length_px * left_scale, 0, left_principal[0]],
                [0, focal_length_px * left_scale, left_principal[1]],
                [0, 0, 1],
            ]
        )
        right = np.float64(
            [
                [focal_length_px * right_scale, 0, right_principal[0]],
                [0, focal_length_px * right_scale, right_principal[1]],
                [0, 0, 1],
            ]
        )
        return left, right

    def distortions_from_parameters(parameters: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        bound = calibrated_config.maximum_radial_distortion_coefficient
        return (
            np.float64([bound * parameters[6], 0, 0, 0, 0]),
            np.float64([bound * parameters[7], 0, 0, 0, 0]),
        )

    def essential_from_intrinsics(
        left: np.ndarray,
        right: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        raw = right.T @ fundamental @ left
        u, singular_values, vt = np.linalg.svd(raw)
        if np.linalg.det(u @ vt) < 0:
            vt[-1] *= -1
        scale = float(np.mean(singular_values[:2]))
        return u @ np.diag([scale, scale, 0.0]) @ vt, singular_values

    def essential_from_undistorted_points(
        left_points: np.ndarray,
        right_points: np.ndarray,
        left: np.ndarray,
        right: np.ndarray,
        left_distortion: np.ndarray,
        right_distortion: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        normalized_left = cv2.undistortPoints(
            left_points[:, None, :], left, left_distortion
        ).reshape(-1, 2)
        normalized_right = cv2.undistortPoints(
            right_points[:, None, :], right, right_distortion
        ).reshape(-1, 2)
        raw, _ = cv2.findFundamentalMat(
            normalized_left,
            normalized_right,
            cv2.FM_8POINT,
        )
        if raw is None or raw.shape != (3, 3):
            raise RuntimeError("Radial essential-matrix estimation failed.")
        u, singular_values, vt = np.linalg.svd(raw)
        if np.linalg.det(u @ vt) < 0:
            vt[-1] *= -1
        return u @ np.diag([1.0, 1.0, 0.0]) @ vt, singular_values

    def recover_pose(
        essential_matrix: np.ndarray,
        left: np.ndarray,
        right: np.ndarray,
        left_points: np.ndarray,
        right_points: np.ndarray,
        left_distortion: np.ndarray,
        right_distortion: np.ndarray,
        mask: np.ndarray | None = None,
    ) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
        left_normalized = cv2.undistortPoints(
            left_points[:, None, :], left, left_distortion
        ).reshape(-1, 2)
        right_normalized = cv2.undistortPoints(
            right_points[:, None, :], right, right_distortion
        ).reshape(-1, 2)
        result = cv2.recoverPose(
            essential_matrix,
            left_normalized,
            right_normalized,
            np.eye(3, dtype=np.float64),
            distanceThresh=1e6,
            mask=mask,
        )
        count, recovered_rotation, recovered_translation, recovered_mask, _ = result
        if recovered_rotation is None or recovered_translation is None or recovered_mask is None:
            raise RuntimeError("Shared-focal stereo pose recovery failed.")
        translation_norm = float(np.linalg.norm(recovered_translation))
        if not np.isfinite(translation_norm) or translation_norm <= np.finfo(np.float64).eps:
            raise RuntimeError("Recovered stereo translation direction is degenerate.")
        return (
            int(count),
            recovered_rotation.astype(np.float64),
            recovered_translation.astype(np.float64) / translation_norm,
            recovered_mask,
        )

    flags = cv2.CALIB_ZERO_DISPARITY if calibrated_config.zero_disparity else 0

    def rectify_geometry(
        left: np.ndarray,
        right: np.ndarray,
        left_distortion: np.ndarray,
        right_distortion: np.ndarray,
        recovered_rotation: np.ndarray,
        recovered_translation: np.ndarray,
    ) -> tuple[np.ndarray, ...]:
        stereo = cv2.stereoRectify(
            left,
            left_distortion,
            right,
            right_distortion,
            image_size,
            recovered_rotation,
            recovered_translation,
            flags=flags,
            alpha=calibrated_config.alpha,
            newImageSize=image_size,
        )
        (
            recovered_left_rotation,
            recovered_right_rotation,
            recovered_left_projection,
            recovered_right_projection,
            recovered_disparity_to_depth,
            _,
            _,
        ) = stereo
        recovered_left_homography = (
            recovered_left_projection[:, :3] @ recovered_left_rotation @ np.linalg.inv(left)
        )
        recovered_right_homography = (
            recovered_right_projection[:, :3] @ recovered_right_rotation @ np.linalg.inv(right)
        )
        for homography in (recovered_left_homography, recovered_right_homography):
            homography /= homography[2, 2]
        return (
            recovered_left_rotation,
            recovered_right_rotation,
            recovered_left_projection,
            recovered_right_projection,
            recovered_disparity_to_depth,
            recovered_left_homography,
            recovered_right_homography,
        )

    optimize_principal_points = calibrated_config.principal_point_bound_fraction > 0
    optimize_export_scales = calibrated_config.maximum_export_scale_deviation > 0
    optimize_radial_distortion = calibrated_config.maximum_radial_distortion_coefficient > 0
    intrinsics_optimization: dict[str, Any] | None = None
    if optimize_principal_points or optimize_export_scales or optimize_radial_distortion:
        active_indices = [0, 1, 2, 3] if optimize_principal_points else []
        if optimize_export_scales:
            active_indices.extend((4, 5))
        if optimize_radial_distortion:
            active_indices.extend((6, 7))
        correspondence_count = min(
            len(calibration_left),
            calibrated_config.optimization_maximum_correspondences,
        )
        selected = np.linspace(
            0,
            len(calibration_left) - 1,
            correspondence_count,
            dtype=np.int64,
        )
        optimization_left = calibration_left[selected]
        optimization_right = calibration_right[selected]
        prior = calibrated_config.intrinsics_prior_residual_px

        def unpack(active_parameters: np.ndarray) -> np.ndarray:
            parameters = np.zeros(8, dtype=np.float64)
            parameters[active_indices] = active_parameters
            return parameters

        def objective(
            active_parameters: np.ndarray,
            *,
            radial_geometry: bool = optimize_radial_distortion,
        ) -> np.ndarray:
            try:
                parameters = unpack(active_parameters)
                candidate_left, candidate_right = intrinsics_from_parameters(parameters)
                candidate_left_distortion, candidate_right_distortion = distortions_from_parameters(
                    parameters
                )
                if not radial_geometry:
                    candidate_left_distortion.fill(0.0)
                    candidate_right_distortion.fill(0.0)
                if radial_geometry:
                    candidate_essential, _ = essential_from_undistorted_points(
                        optimization_left,
                        optimization_right,
                        candidate_left,
                        candidate_right,
                        candidate_left_distortion,
                        candidate_right_distortion,
                    )
                else:
                    candidate_essential, _ = essential_from_intrinsics(
                        candidate_left,
                        candidate_right,
                    )
                _, candidate_rotation, candidate_translation, _ = recover_pose(
                    candidate_essential,
                    candidate_left,
                    candidate_right,
                    optimization_left,
                    optimization_right,
                    candidate_left_distortion,
                    candidate_right_distortion,
                )
                (
                    candidate_left_rotation,
                    candidate_right_rotation,
                    candidate_left_projection,
                    candidate_right_projection,
                    *_,
                ) = rectify_geometry(
                    candidate_left,
                    candidate_right,
                    candidate_left_distortion,
                    candidate_right_distortion,
                    candidate_rotation,
                    candidate_translation,
                )
                left_rectified = _rectify_calibrated_points(
                    optimization_left,
                    candidate_left,
                    candidate_left_distortion,
                    candidate_left_rotation,
                    candidate_left_projection,
                )
                right_rectified = _rectify_calibrated_points(
                    optimization_right,
                    candidate_right,
                    candidate_right_distortion,
                    candidate_right_rotation,
                    candidate_right_projection,
                )
                vertical_residuals = left_rectified[:, 1] - right_rectified[:, 1]
                if not np.isfinite(vertical_residuals).all():
                    raise RuntimeError("Non-finite optimized rectification residuals.")
                return np.concatenate((vertical_residuals, prior * active_parameters))
            except (cv2.error, np.linalg.LinAlgError, RuntimeError, ValueError):
                return np.full(correspondence_count + len(active_indices), 1e4)

        initial = np.zeros(len(active_indices), dtype=np.float64)
        initialization_optimization = None
        if optimize_radial_distortion:
            initialization_optimization = least_squares(
                partial(objective, radial_geometry=False),
                initial,
                bounds=(-np.ones_like(initial), np.ones_like(initial)),
                loss="huber",
                f_scale=1.0,
                max_nfev=calibrated_config.optimization_maximum_evaluations,
            )
            initial = initialization_optimization.x.copy()
            initial[-2:] = 0.0
        optimization = least_squares(
            objective,
            initial,
            bounds=(-np.ones_like(initial), np.ones_like(initial)),
            loss="huber",
            f_scale=1.0,
            max_nfev=calibrated_config.optimization_maximum_evaluations,
        )
        optimized_parameters = unpack(optimization.x)
        left_intrinsics, right_intrinsics = intrinsics_from_parameters(optimized_parameters)
        left_distortion, right_distortion = distortions_from_parameters(optimized_parameters)
        if optimize_radial_distortion:
            essential, essential_singular_values = essential_from_undistorted_points(
                calibration_left,
                calibration_right,
                left_intrinsics,
                right_intrinsics,
                left_distortion,
                right_distortion,
            )
        else:
            essential, essential_singular_values = essential_from_intrinsics(
                left_intrinsics,
                right_intrinsics,
            )
        cheirality_count, rotation, translation, cheirality_mask = recover_pose(
            essential,
            left_intrinsics,
            right_intrinsics,
            calibration_left,
            calibration_right,
            left_distortion,
            right_distortion,
        )
        essential_inliers = np.ones(len(calibration_left), dtype=bool)
        pose_estimator = "fundamental-derived-essential-bounded-intrinsics"
        normalized_parameters = {
            "left_principal_x": float(optimized_parameters[0]),
            "left_principal_y": float(optimized_parameters[1]),
            "right_principal_x": float(optimized_parameters[2]),
            "right_principal_y": float(optimized_parameters[3]),
            "left_export_scale": float(optimized_parameters[4]),
            "right_export_scale": float(optimized_parameters[5]),
            "left_radial_k1": float(optimized_parameters[6]),
            "right_radial_k1": float(optimized_parameters[7]),
        }
        intrinsics_optimization = {
            "active_parameters": [
                "left_principal_x",
                "left_principal_y",
                "right_principal_x",
                "right_principal_y",
                *(["left_export_scale", "right_export_scale"] if optimize_export_scales else []),
                *(["left_radial_k1", "right_radial_k1"] if optimize_radial_distortion else []),
            ],
            "calibration_correspondence_count": correspondence_count,
            "normalized_parameters": normalized_parameters,
            "principal_point_offsets_px": {
                "left": [
                    float(left_intrinsics[0, 2] - principal_x),
                    float(left_intrinsics[1, 2] - principal_y),
                ],
                "right": [
                    float(right_intrinsics[0, 2] - principal_x),
                    float(right_intrinsics[1, 2] - principal_y),
                ],
            },
            "export_scales": {
                "left": float(left_intrinsics[0, 0] / focal_length_px),
                "right": float(right_intrinsics[0, 0] / focal_length_px),
            },
            "radial_distortion_k1": {
                "left": float(left_distortion[0]),
                "right": float(right_distortion[0]),
            },
            "near_active_bound": any(abs(value) >= 0.98 for value in optimization.x),
            "success": bool(optimization.success),
            "status": int(optimization.status),
            "message": str(optimization.message),
            "cost": float(optimization.cost),
            "optimality": float(optimization.optimality),
            "function_evaluations": int(optimization.nfev),
            "initialization_function_evaluations": (
                int(initialization_optimization.nfev)
                if initialization_optimization is not None
                else 0
            ),
        }
    else:
        left_intrinsics = centered_intrinsics
        right_intrinsics = centered_intrinsics
        left_distortion = np.zeros(5, dtype=np.float64)
        right_distortion = np.zeros(5, dtype=np.float64)
        raw_essential, essential_mask = cv2.findEssentialMat(
            calibration_left,
            calibration_right,
            centered_intrinsics,
            method=cv2.USAC_MAGSAC,
            prob=0.999,
            threshold=config.shared_ransac_threshold_px,
            maxIters=100_000,
        )
        if raw_essential is None or raw_essential.shape != (3, 3) or essential_mask is None:
            raise RuntimeError("Direct shared-focal essential-matrix estimation failed.")
        essential_inliers = essential_mask.ravel().astype(bool)
        if int(essential_inliers.sum()) < config.minimum_validation_inliers:
            raise RuntimeError(
                "Direct essential-matrix estimation retained only "
                f"{int(essential_inliers.sum())} calibration correspondences."
            )
        essential_u, essential_singular_values, essential_vt = np.linalg.svd(raw_essential)
        if np.linalg.det(essential_u @ essential_vt) < 0:
            essential_vt[-1] *= -1
        essential_scale = float(np.mean(essential_singular_values[:2]))
        essential = essential_u @ np.diag([essential_scale, essential_scale, 0.0]) @ essential_vt
        cheirality_count, rotation, translation, cheirality_mask = recover_pose(
            essential,
            left_intrinsics,
            right_intrinsics,
            calibration_left,
            calibration_right,
            left_distortion,
            right_distortion,
            mask=essential_mask,
        )
        pose_estimator = "direct-shared-focal-essential"

    fundamental_essential = right_intrinsics.T @ fundamental @ left_intrinsics
    fundamental_essential_singular_values = np.linalg.svd(
        fundamental_essential,
        compute_uv=False,
    )
    cheirality_fraction = cheirality_count / int(essential_inliers.sum())
    (
        left_rotation,
        right_rotation,
        left_projection,
        right_projection,
        disparity_to_depth,
        left_homography,
        right_homography,
    ) = rectify_geometry(
        left_intrinsics,
        right_intrinsics,
        left_distortion,
        right_distortion,
        rotation,
        translation,
    )

    left_point_transform = None
    right_point_transform = None
    if optimize_radial_distortion:
        crop = _common_calibrated_crop(
            left_intrinsics,
            left_distortion,
            left_rotation,
            left_projection,
            right_intrinsics,
            right_distortion,
            right_rotation,
            right_projection,
            width=width,
            height=height,
            maximum_dimension=config.crop_analysis_max_dimension,
        )
        left_point_transform = partial(
            _rectify_calibrated_points,
            intrinsics=left_intrinsics,
            distortion=left_distortion,
            rotation=left_rotation,
            projection=left_projection,
        )
        right_point_transform = partial(
            _rectify_calibrated_points,
            intrinsics=right_intrinsics,
            distortion=right_distortion,
            rotation=right_rotation,
            projection=right_projection,
        )
    else:
        crop = _common_crop(
            left_homography,
            right_homography,
            width=width,
            height=height,
            maximum_dimension=config.crop_analysis_max_dimension,
        )
    calibration_metrics = [
        _sample_metrics(
            matched,
            fundamental=fundamental,
            left_homography=left_homography,
            right_homography=right_homography,
            shared_threshold_px=config.shared_ransac_threshold_px,
            common_crop_xywh=crop,
            left_point_transform=left_point_transform,
            right_point_transform=right_point_transform,
        )
        for matched in matched_calibration
    ]
    validation_metrics = [
        _sample_metrics(
            matched,
            fundamental=fundamental,
            left_homography=left_homography,
            right_homography=right_homography,
            shared_threshold_px=config.shared_ransac_threshold_px,
            common_crop_xywh=crop,
            left_point_transform=left_point_transform,
            right_point_transform=right_point_transform,
        )
        for matched in matched_validation
    ]
    validation_p95 = max(
        metric.rectified_p95_absolute_vertical_disparity_px for metric in validation_metrics
    )
    minimum_inliers = min(metric.shared_fundamental_inliers for metric in validation_metrics)
    minimum_inlier_fraction = min(
        metric.shared_fundamental_inlier_fraction for metric in validation_metrics
    )
    minimum_positive_horizontal_fraction = min(
        metric.rectified_positive_horizontal_disparity_fraction for metric in validation_metrics
    )
    gates = {
        "vertical_disparity": validation_p95 <= config.maximum_p95_vertical_disparity_px,
        "validation_inlier_count": minimum_inliers >= config.minimum_validation_inliers,
        "validation_inlier_fraction": minimum_inlier_fraction
        >= config.minimum_validation_inlier_fraction,
        "cheirality": cheirality_fraction >= calibrated_config.minimum_cheirality_fraction,
        "positive_horizontal_disparity": minimum_positive_horizontal_fraction
        >= calibrated_config.minimum_validation_positive_horizontal_fraction,
    }
    crop_fraction = crop[2] * crop[3] / (width * height)
    report: dict[str, Any] = {
        "schema_version": CALIBRATED_RECTIFICATION_SCHEMA_VERSION,
        "rectification_unit_id": rectification_unit_id,
        "rig_id": rig_id,
        "manifest_sha256": manifest_sha256,
        "config": asdict(config),
        "calibrated_config": asdict(calibrated_config),
        "image_size": [width, height],
        "focal_length_px": focal_length_px,
        "focal_estimate_sha256": focal_estimate_sha256,
        "shared_physical_focal_length_px": focal_length_px,
        "centered_principal_point_px": [principal_x, principal_y],
        "centered_intrinsics": centered_intrinsics.tolist(),
        "left_intrinsics": left_intrinsics.tolist(),
        "right_intrinsics": right_intrinsics.tolist(),
        "left_distortion_coefficients": left_distortion.tolist(),
        "right_distortion_coefficients": right_distortion.tolist(),
        "intrinsics_optimization": intrinsics_optimization,
        "fundamental_matrix": fundamental.tolist(),
        "fundamental_essential_singular_values": (fundamental_essential_singular_values.tolist()),
        "pose_estimator": pose_estimator,
        "pose_estimation_inlier_count": int(essential_inliers.sum()),
        "pose_estimation_inlier_fraction": float(np.mean(essential_inliers)),
        "pose_estimation_essential_singular_values": essential_singular_values.tolist(),
        "essential_matrix": essential.tolist(),
        "rotation_left_to_right": rotation.tolist(),
        "translation_left_to_right_unit": translation.reshape(3).tolist(),
        "cheirality_count": int(cheirality_count),
        "cheirality_fraction": cheirality_fraction,
        "left_rectification_rotation": left_rotation.tolist(),
        "right_rectification_rotation": right_rotation.tolist(),
        "left_projection_unit_baseline": left_projection.tolist(),
        "right_projection_unit_baseline": right_projection.tolist(),
        "disparity_to_depth_unit_baseline": disparity_to_depth.tolist(),
        "left_homography": left_homography.tolist(),
        "right_homography": right_homography.tolist(),
        "common_crop_xywh": list(crop),
        "common_crop_area_fraction": crop_fraction,
        "calibration_samples": [asdict(metric) for metric in calibration_metrics],
        "validation_samples": [asdict(metric) for metric in validation_metrics],
        "sample_partition": {
            "calibration_pair_ids": sorted({sample.pair_id for sample in calibration_samples}),
            "validation_pair_ids": sorted({sample.pair_id for sample in validation_samples}),
            "calibration_frame_indices": sorted(
                {sample.frame_index for sample in calibration_samples}
            ),
            "validation_frame_indices": sorted(
                {sample.frame_index for sample in validation_samples}
            ),
            "frame_sets_disjoint": not (
                {sample.frame_index for sample in calibration_samples}
                & {sample.frame_index for sample in validation_samples}
            ),
            "pair_sets_disjoint": not (
                {sample.pair_id for sample in calibration_samples}
                & {sample.pair_id for sample in validation_samples}
            ),
        },
        "gates": {
            "maximum_validation_p95_vertical_disparity_px": validation_p95,
            "maximum_allowed_p95_vertical_disparity_px": (config.maximum_p95_vertical_disparity_px),
            "minimum_validation_shared_inliers": minimum_inliers,
            "minimum_required_validation_inliers": config.minimum_validation_inliers,
            "minimum_validation_shared_inlier_fraction": minimum_inlier_fraction,
            "minimum_required_validation_inlier_fraction": (
                config.minimum_validation_inlier_fraction
            ),
            "calibration_cheirality_fraction": cheirality_fraction,
            "minimum_required_cheirality_fraction": (calibrated_config.minimum_cheirality_fraction),
            "minimum_validation_positive_horizontal_disparity_fraction": (
                minimum_positive_horizontal_fraction
            ),
            "minimum_required_positive_horizontal_disparity_fraction": (
                calibrated_config.minimum_validation_positive_horizontal_fraction
            ),
            **gates,
        },
        "decision": "pass" if all(gates.values()) else "fail",
        "calibration_kind": "pinhole-shared-focal-unit-baseline",
        "pinhole_geometry_available": True,
        "metric_baseline_available": False,
    }
    return StereoRectification(
        rectification_unit_id=rectification_unit_id,
        rig_id=rig_id,
        width=width,
        height=height,
        left_homography=left_homography,
        right_homography=right_homography,
        common_crop_xywh=crop,
        report=report,
    )


def _radial_eye_model(
    rectification: StereoRectification,
    eye: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    distortion_raw = rectification.report.get(f"{eye}_distortion_coefficients")
    if distortion_raw is None:
        return None
    calibrated_config = rectification.report.get("calibrated_config", {})
    if not isinstance(calibrated_config, Mapping):
        return None
    radial_bound = float(calibrated_config.get("maximum_radial_distortion_coefficient", 0.0))
    if radial_bound <= 0:
        return None
    distortion = np.asarray(distortion_raw, dtype=np.float64)
    return (
        np.asarray(rectification.report[f"{eye}_intrinsics"], dtype=np.float64),
        distortion,
        np.asarray(
            rectification.report[f"{eye}_rectification_rotation"],
            dtype=np.float64,
        ),
        np.asarray(
            rectification.report[f"{eye}_projection_unit_baseline"],
            dtype=np.float64,
        ),
    )


def rectify_stereo_points(
    left_points: np.ndarray,
    right_points: np.ndarray,
    rectification: StereoRectification,
) -> tuple[np.ndarray, np.ndarray]:
    """Rectify corresponding source pixels with the artifact's complete eye models."""
    left_model = _radial_eye_model(rectification, "left")
    right_model = _radial_eye_model(rectification, "right")
    if (left_model is None) != (right_model is None):
        raise ValueError("Radial rectification must define models for both eyes.")
    if left_model is None or right_model is None:
        return (
            _transform_points(left_points, rectification.left_homography),
            _transform_points(right_points, rectification.right_homography),
        )
    return (
        _rectify_calibrated_points(left_points, *left_model),
        _rectify_calibrated_points(right_points, *right_model),
    )


def evaluate_stereo_rectification_sample(
    matched: StereoMatchedSample,
    rectification: StereoRectification,
    *,
    shared_threshold_px: float,
) -> SampleRectificationMetrics:
    """Evaluate one unseen correspondence set with an artifact's complete geometry."""
    fundamental = np.asarray(rectification.report.get("fundamental_matrix"), dtype=np.float64)
    if fundamental.shape != (3, 3) or not np.isfinite(fundamental).all():
        raise ValueError("Rectification artifact has no finite 3x3 fundamental matrix.")
    left_rectified, right_rectified = rectify_stereo_points(
        matched.left_points,
        matched.right_points,
        rectification,
    )
    return _sample_metrics(
        matched,
        fundamental=fundamental,
        left_homography=rectification.left_homography,
        right_homography=rectification.right_homography,
        shared_threshold_px=shared_threshold_px,
        common_crop_xywh=rectification.common_crop_xywh,
        left_point_transform=lambda _: left_rectified,
        right_point_transform=lambda _: right_rectified,
    )


@lru_cache(maxsize=8)
def _cached_rectification_map(
    intrinsics_values: tuple[float, ...],
    distortion_values: tuple[float, ...],
    rotation_values: tuple[float, ...],
    projection_values: tuple[float, ...],
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray]:
    intrinsics = np.asarray(intrinsics_values, dtype=np.float64).reshape(3, 3)
    distortion = np.asarray(distortion_values, dtype=np.float64)
    rotation = np.asarray(rotation_values, dtype=np.float64).reshape(3, 3)
    projection = np.asarray(projection_values, dtype=np.float64).reshape(3, 4)
    return cv2.initUndistortRectifyMap(
        intrinsics,
        distortion,
        rotation,
        projection[:, :3],
        (width, height),
        cv2.CV_32FC1,
    )


def rectify_stereo_frames(
    left: np.ndarray,
    right: np.ndarray,
    rectification: StereoRectification,
) -> tuple[np.ndarray, np.ndarray]:
    expected_shape = (rectification.height, rectification.width)
    if left.shape[:2] != expected_shape or right.shape[:2] != expected_shape:
        raise ValueError(
            f"Stereo frame geometry must be {expected_shape}; "
            f"got {left.shape[:2]}, {right.shape[:2]}."
        )
    output_size = (rectification.width, rectification.height)
    models = (
        _radial_eye_model(rectification, "left"),
        _radial_eye_model(rectification, "right"),
    )
    if (models[0] is None) != (models[1] is None):
        raise ValueError("Radial rectification must define models for both eyes.")
    if models[0] is None or models[1] is None:
        left_rectified = cv2.warpPerspective(
            left,
            rectification.left_homography,
            output_size,
            flags=cv2.INTER_LANCZOS4,
            borderMode=cv2.BORDER_CONSTANT,
        )
        right_rectified = cv2.warpPerspective(
            right,
            rectification.right_homography,
            output_size,
            flags=cv2.INTER_LANCZOS4,
            borderMode=cv2.BORDER_CONSTANT,
        )
    else:
        rectified_frames = []
        for frame, model in zip((left, right), models, strict=True):
            assert model is not None
            intrinsics, distortion, rotation, projection = model
            map_x, map_y = _cached_rectification_map(
                tuple(intrinsics.ravel()),
                tuple(distortion),
                tuple(rotation.ravel()),
                tuple(projection.ravel()),
                rectification.width,
                rectification.height,
            )
            rectified_frames.append(
                cv2.remap(
                    frame,
                    map_x,
                    map_y,
                    interpolation=cv2.INTER_LANCZOS4,
                    borderMode=cv2.BORDER_CONSTANT,
                )
            )
        left_rectified, right_rectified = rectified_frames
    x, y, width, height = rectification.common_crop_xywh
    return (
        left_rectified[y : y + height, x : x + width],
        right_rectified[y : y + height, x : x + width],
    )


def save_stereo_rectification(path: Path, rectification: StereoRectification) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = json.dumps(
        dict(rectification.report),
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w+b",
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            np.savez_compressed(
                handle,
                left_homography=rectification.left_homography,
                right_homography=rectification.right_homography,
                common_crop_xywh=np.asarray(rectification.common_crop_xywh, dtype=np.int64),
                **{_METADATA_KEY: np.frombuffer(metadata, dtype=np.uint8)},
            )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def load_stereo_rectification(path: Path, *, require_pass: bool = True) -> StereoRectification:
    with np.load(path, allow_pickle=False) as payload:
        if _METADATA_KEY not in payload.files:
            raise ValueError(f"Rectification artifact has no metadata: {path}.")
        report = json.loads(bytes(payload[_METADATA_KEY].tolist()).decode("utf-8"))
        if report.get("schema_version") not in {
            RECTIFICATION_SCHEMA_VERSION,
            CALIBRATED_RECTIFICATION_SCHEMA_VERSION,
        }:
            raise ValueError(f"Incompatible rectification artifact: {path}.")
        if require_pass and report.get("decision") != "pass":
            raise ValueError(f"Rectification artifact did not pass locked gates: {path}.")
        width, height = (int(value) for value in report["image_size"])
        return StereoRectification(
            rectification_unit_id=str(report["rectification_unit_id"]),
            rig_id=str(report["rig_id"]),
            width=width,
            height=height,
            left_homography=payload["left_homography"].copy(),
            right_homography=payload["right_homography"].copy(),
            common_crop_xywh=tuple(int(value) for value in payload["common_crop_xywh"]),
            report=report,
        )


__all__ = [
    "CALIBRATED_RECTIFICATION_SCHEMA_VERSION",
    "RECTIFICATION_SCHEMA_VERSION",
    "CalibratedRectificationConfig",
    "RectificationConfig",
    "SampleRectificationMetrics",
    "StereoFrameSample",
    "StereoMatchedSample",
    "StereoRectification",
    "calibrate_matched_stereo_rectification",
    "calibrate_matched_pinhole_rectification",
    "calibrate_stereo_rectification",
    "evaluate_stereo_rectification_sample",
    "load_stereo_rectification",
    "match_stereo_samples",
    "match_stereo_frame_pair",
    "rectify_stereo_frames",
    "rectify_stereo_points",
    "save_stereo_rectification",
]
