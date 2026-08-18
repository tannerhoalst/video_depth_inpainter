"""Dense held-out qualification for fitted rectangular stereo geometry."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from .stereo_rectification import RectificationConfig, SampleRectificationMetrics

DENSE_GEOMETRY_VALIDATION_SCHEMA_VERSION = "rectangular-stereo-dense-validation-v1"
_MOTION_STRATA = ("low", "medium", "high")


@dataclass(frozen=True, slots=True)
class DenseGeometryValidationConfig:
    sampling_interval_seconds: float = 2.0
    edge_margin_seconds: float = 0.5
    minimum_samples_per_segment: int = 12
    motion_analysis_max_dimension: int = 480
    motion_maximum_features: int = 1_000
    motion_minimum_tracks: int = 32
    motion_maximum_lk_error: float = 30.0

    def __post_init__(self) -> None:
        if self.sampling_interval_seconds <= 0 or self.edge_margin_seconds < 0:
            raise ValueError("Dense validation sampling timing is invalid.")
        if self.minimum_samples_per_segment < 3:
            raise ValueError("Dense validation requires at least three samples per segment.")
        if self.motion_analysis_max_dimension < 256 or self.motion_maximum_features < 128:
            raise ValueError("Dense validation motion-analysis budgets are too small.")
        if self.motion_minimum_tracks < 16 or self.motion_maximum_lk_error <= 0:
            raise ValueError("Dense validation motion-track gates are invalid.")


@dataclass(frozen=True, slots=True)
class DenseGeometryValidationFrame:
    metrics: SampleRectificationMetrics
    motion_magnitude_p75_px_per_frame: float
    motion_track_count: int

    def __post_init__(self) -> None:
        if (
            not np.isfinite(self.motion_magnitude_p75_px_per_frame)
            or self.motion_magnitude_p75_px_per_frame < 0
            or self.motion_track_count < 0
        ):
            raise ValueError(
                "Dense validation motion observations must be finite and non-negative."
            )


def sample_dense_frame_indices(
    *,
    start_frame: int,
    end_frame: int,
    frame_count: int,
    frame_rate: float,
    excluded_frame_indices: Sequence[int],
    config: DenseGeometryValidationConfig,
) -> tuple[int, ...]:
    """Sample one interval densely while preserving strict unseen-frame separation."""
    if start_frame < 0 or end_frame <= start_frame or end_frame > frame_count:
        raise ValueError("Dense validation segment bounds are invalid.")
    if frame_rate <= 0:
        raise ValueError("Dense validation frame rate must be positive.")
    interval = max(1, round(config.sampling_interval_seconds * frame_rate))
    margin = max(1, round(config.edge_margin_seconds * frame_rate))
    first = max(start_frame + margin, 1)
    last = min(end_frame - margin - 1, frame_count - 2)
    if last < first:
        raise ValueError("Dense validation segment has no triplet-safe interior frames.")
    candidates = list(range(first, last + 1, interval))
    if candidates and last - candidates[-1] > interval // 2:
        candidates.append(last)
    excluded = set(excluded_frame_indices)
    selected = tuple(index for index in candidates if index not in excluded)
    if len(selected) < config.minimum_samples_per_segment:
        raise ValueError(
            "Dense validation retained only "
            f"{len(selected)} unseen samples; {config.minimum_samples_per_segment} required."
        )
    return selected


def _resize_gray(frame: np.ndarray, maximum_dimension: int) -> tuple[np.ndarray, float]:
    height, width = frame.shape[:2]
    scale = min(1.0, maximum_dimension / max(width, height))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return gray, scale


def measure_temporal_motion(
    previous: np.ndarray,
    center: np.ndarray,
    following: np.ndarray,
    *,
    config: DenseGeometryValidationConfig,
) -> Mapping[str, float | int]:
    """Measure centered monocular feature motion for descriptive validation strata."""
    center_gray, scale = _resize_gray(center, config.motion_analysis_max_dimension)
    previous_gray, previous_scale = _resize_gray(previous, config.motion_analysis_max_dimension)
    following_gray, following_scale = _resize_gray(following, config.motion_analysis_max_dimension)
    if not np.isclose(scale, previous_scale) or not np.isclose(scale, following_scale):
        raise RuntimeError("Dense validation motion-analysis scales disagree.")
    features = cv2.goodFeaturesToTrack(
        center_gray,
        maxCorners=config.motion_maximum_features,
        qualityLevel=0.01,
        minDistance=5,
        blockSize=7,
    )
    if features is None:
        return {"track_count": 0, "motion_magnitude_p75_px_per_frame": 0.0}
    points = features.reshape(-1, 2)

    def track(target: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        tracked, status, error = cv2.calcOpticalFlowPyrLK(
            center_gray,
            target,
            points[:, None, :].astype(np.float32),
            None,
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )
        if tracked is None or status is None or error is None:
            return np.empty((0, 2)), np.zeros(len(points), dtype=bool), np.full(len(points), np.inf)
        return tracked.reshape(-1, 2), status.ravel().astype(bool), error.ravel()

    previous_points, previous_valid, previous_error = track(previous_gray)
    following_points, following_valid, following_error = track(following_gray)
    valid = (
        previous_valid
        & following_valid
        & (previous_error <= config.motion_maximum_lk_error)
        & (following_error <= config.motion_maximum_lk_error)
    )
    track_count = int(valid.sum())
    if track_count < config.motion_minimum_tracks:
        return {"track_count": track_count, "motion_magnitude_p75_px_per_frame": 0.0}
    velocity = (following_points[valid] - previous_points[valid]) / (2 * scale)
    return {
        "track_count": track_count,
        "motion_magnitude_p75_px_per_frame": float(
            np.percentile(np.linalg.norm(velocity, axis=1), 75)
        ),
    }


def _summary(frames: Sequence[DenseGeometryValidationFrame]) -> Mapping[str, float | int]:
    p95 = np.asarray(
        [frame.metrics.rectified_p95_absolute_vertical_disparity_px for frame in frames]
    )
    motion = np.asarray([frame.motion_magnitude_p75_px_per_frame for frame in frames])
    return {
        "frame_count": len(frames),
        "maximum_frame_p95_vertical_disparity_px": float(np.max(p95)),
        "median_frame_p95_vertical_disparity_px": float(np.median(p95)),
        "minimum_motion_magnitude_p75_px_per_frame": float(np.min(motion)),
        "median_motion_magnitude_p75_px_per_frame": float(np.median(motion)),
        "maximum_motion_magnitude_p75_px_per_frame": float(np.max(motion)),
    }


def validate_dense_geometry(
    frames: Sequence[DenseGeometryValidationFrame],
    *,
    rectification_config: RectificationConfig,
    validation_config: DenseGeometryValidationConfig,
) -> Mapping[str, Any]:
    """Apply locked rectification gates to every densely sampled unseen frame."""
    if len(frames) < validation_config.minimum_samples_per_segment:
        raise ValueError("Dense geometry validation has insufficient frames.")
    frame_indices = [frame.metrics.frame_index for frame in frames]
    if len(set(frame_indices)) != len(frame_indices):
        raise ValueError("Dense geometry validation frame indices must be unique.")

    ranked = sorted(
        frames,
        key=lambda frame: (frame.motion_magnitude_p75_px_per_frame, frame.metrics.frame_index),
    )
    stratum_by_frame = {
        frame.metrics.frame_index: _MOTION_STRATA[min(2, rank * 3 // len(ranked))]
        for rank, frame in enumerate(ranked)
    }
    strata = {
        stratum: _summary(
            [frame for frame in ranked if stratum_by_frame[frame.metrics.frame_index] == stratum]
        )
        for stratum in _MOTION_STRATA
    }
    maximum_p95 = max(
        frame.metrics.rectified_p95_absolute_vertical_disparity_px for frame in frames
    )
    minimum_inliers = min(frame.metrics.shared_fundamental_inliers for frame in frames)
    minimum_inlier_fraction = min(
        frame.metrics.shared_fundamental_inlier_fraction for frame in frames
    )
    minimum_positive_fraction = min(
        frame.metrics.rectified_positive_horizontal_disparity_fraction for frame in frames
    )
    gates = {
        "vertical_disparity": (
            maximum_p95 <= rectification_config.maximum_p95_vertical_disparity_px
        ),
        "validation_inlier_count": (
            minimum_inliers >= rectification_config.minimum_validation_inliers
        ),
        "validation_inlier_fraction": (
            minimum_inlier_fraction
            >= rectification_config.minimum_validation_inlier_fraction
        ),
        "positive_horizontal_disparity": minimum_positive_fraction >= 0.5,
    }
    return {
        "schema_version": DENSE_GEOMETRY_VALIDATION_SCHEMA_VERSION,
        "sampling_config": asdict(validation_config),
        "locked_thresholds": {
            "maximum_p95_vertical_disparity_px": (
                rectification_config.maximum_p95_vertical_disparity_px
            ),
            "minimum_validation_inliers": rectification_config.minimum_validation_inliers,
            "minimum_validation_inlier_fraction": (
                rectification_config.minimum_validation_inlier_fraction
            ),
            "minimum_positive_horizontal_disparity_fraction": 0.5,
        },
        "aggregate": {
            **_summary(frames),
            "minimum_shared_fundamental_inliers": minimum_inliers,
            "minimum_shared_fundamental_inlier_fraction": minimum_inlier_fraction,
            "minimum_positive_horizontal_disparity_fraction": minimum_positive_fraction,
        },
        "motion_strata": strata,
        "frames": [
            {
                **asdict(frame.metrics),
                "motion_magnitude_p75_px_per_frame": (
                    frame.motion_magnitude_p75_px_per_frame
                ),
                "motion_track_count": frame.motion_track_count,
                "motion_stratum": stratum_by_frame[frame.metrics.frame_index],
            }
            for frame in sorted(frames, key=lambda frame: frame.metrics.frame_index)
        ],
        "gates": gates,
        "decision": "pass" if all(gates.values()) else "fail",
    }


__all__ = [
    "DENSE_GEOMETRY_VALIDATION_SCHEMA_VERSION",
    "DenseGeometryValidationConfig",
    "DenseGeometryValidationFrame",
    "measure_temporal_motion",
    "sample_dense_frame_indices",
    "validate_dense_geometry",
]
