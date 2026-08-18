"""Recording-level focal estimation for rectangular stereo preparation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

STEREO_FOCAL_ESTIMATE_SCHEMA_VERSION = "rectangular-stereo-focal-estimate-v1"


@dataclass(frozen=True, slots=True)
class StereoFocalConfig:
    """Robust recording-level focal policy in source-image pixels."""

    minimum_samples: int = 8
    outlier_sigma: float = 3.5
    minimum_inlier_fraction: float = 0.75
    minimum_focal_width_ratio: float = 0.25
    maximum_focal_width_ratio: float = 3.0

    def __post_init__(self) -> None:
        if self.minimum_samples < 3:
            raise ValueError("minimum_samples must be at least three.")
        if self.outlier_sigma <= 0:
            raise ValueError("outlier_sigma must be positive.")
        if not 0 < self.minimum_inlier_fraction <= 1:
            raise ValueError("minimum_inlier_fraction must lie in (0, 1].")
        if not 0 < self.minimum_focal_width_ratio < self.maximum_focal_width_ratio:
            raise ValueError("Focal-to-width bounds are invalid.")


@dataclass(frozen=True, slots=True)
class StereoFocalPrediction:
    frame_index: int
    focal_length_px: float

    def __post_init__(self) -> None:
        if self.frame_index < 0:
            raise ValueError("Focal calibration frame indices must be non-negative.")
        if not np.isfinite(self.focal_length_px) or self.focal_length_px <= 0:
            raise ValueError("Focal predictions must be finite and positive.")


@dataclass(frozen=True, slots=True)
class LockedStereoFocal:
    focal_length_px: float
    report: dict[str, Any]
    schema_version: str = STEREO_FOCAL_ESTIMATE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != STEREO_FOCAL_ESTIMATE_SCHEMA_VERSION:
            raise ValueError(f"Unsupported stereo focal schema: {self.schema_version!r}.")
        if not np.isfinite(self.focal_length_px) or self.focal_length_px <= 0:
            raise ValueError("The locked focal length must be finite and positive.")


def estimate_locked_stereo_focal(
    predictions: Sequence[StereoFocalPrediction],
    *,
    image_width: int,
    config: StereoFocalConfig,
) -> LockedStereoFocal:
    """Estimate the log-L1-optimal fixed focal from calibration-only predictions."""
    if image_width < 1:
        raise ValueError("Focal estimation requires a positive image width.")
    if len(predictions) < config.minimum_samples:
        raise ValueError(
            f"Focal estimation requires at least {config.minimum_samples} samples; "
            f"got {len(predictions)}."
        )
    frame_indices = [prediction.frame_index for prediction in predictions]
    if len(frame_indices) != len(set(frame_indices)):
        raise ValueError("Focal calibration frame indices must be distinct.")

    values = np.asarray(
        [prediction.focal_length_px for prediction in predictions],
        dtype=np.float64,
    )
    log_values = np.log(values)
    log_median = float(np.median(log_values))
    log_mad = float(np.median(np.abs(log_values - log_median)))
    robust_sigma = 1.4826 * log_mad
    if robust_sigma <= np.finfo(np.float64).eps:
        inliers = np.ones(values.shape, dtype=bool)
    else:
        inliers = np.abs(log_values - log_median) <= config.outlier_sigma * robust_sigma
    inlier_count = int(inliers.sum())
    minimum_inliers = max(3, int(np.ceil(config.minimum_inlier_fraction * len(predictions))))
    if inlier_count < minimum_inliers:
        raise ValueError(
            f"Focal estimation retained only {inlier_count}/{len(predictions)} predictions; "
            f"requires {minimum_inliers}."
        )

    locked_focal = float(np.exp(np.median(log_values[inliers])))
    focal_width_ratio = locked_focal / image_width
    if not (
        config.minimum_focal_width_ratio <= focal_width_ratio <= config.maximum_focal_width_ratio
    ):
        raise ValueError(
            f"Estimated focal ratio {focal_width_ratio:.6f} lies outside "
            f"[{config.minimum_focal_width_ratio}, {config.maximum_focal_width_ratio}]."
        )

    report = {
        "schema_version": STEREO_FOCAL_ESTIMATE_SCHEMA_VERSION,
        "policy": "recording-locked-geometric-median",
        "input_domain": "source-left-unrectified",
        "selection": "calibration-frames-only",
        "image_width": image_width,
        "config": asdict(config),
        "sample_count": len(predictions),
        "inlier_count": inlier_count,
        "frame_predictions": [
            {
                "frame_index": prediction.frame_index,
                "focal_length_px": prediction.focal_length_px,
                "inlier": bool(is_inlier),
            }
            for prediction, is_inlier in zip(predictions, inliers, strict=True)
        ],
        "raw_minimum_focal_length_px": float(values.min()),
        "raw_median_focal_length_px": float(np.median(values)),
        "raw_maximum_focal_length_px": float(values.max()),
        "log_mad": log_mad,
        "locked_focal_length_px": locked_focal,
        "locked_focal_width_ratio": focal_width_ratio,
    }
    return LockedStereoFocal(focal_length_px=locked_focal, report=report)


def load_locked_stereo_focal(path: Path) -> LockedStereoFocal:
    """Load the immutable source-domain focal from a focal or scale report."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Locked focal report must contain a JSON object.")
    focal_report = raw.get("focal_estimate", raw)
    if not isinstance(focal_report, dict):
        raise ValueError("Locked focal report has no focal_estimate mapping.")
    if focal_report.get("input_domain") != "source-left-unrectified":
        raise ValueError("Locked focal was not calibrated in the source-left domain.")
    try:
        focal_length_px = float(focal_report["locked_focal_length_px"])
    except (KeyError, TypeError, ValueError) as exception:
        raise ValueError("Locked focal report has no valid locked_focal_length_px.") from exception
    return LockedStereoFocal(
        focal_length_px=focal_length_px,
        report=dict(focal_report),
        schema_version=str(focal_report.get("schema_version", "")),
    )


__all__ = [
    "STEREO_FOCAL_ESTIMATE_SCHEMA_VERSION",
    "LockedStereoFocal",
    "StereoFocalConfig",
    "StereoFocalPrediction",
    "estimate_locked_stereo_focal",
    "load_locked_stereo_focal",
]
