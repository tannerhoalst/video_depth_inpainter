"""Robust effective stereo-scale fitting for rectified dataset segments."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

EFFECTIVE_STEREO_SCALE_SCHEMA_VERSION = "rectangular-stereo-effective-scale-v2"


@dataclass(frozen=True, slots=True)
class StereoScaleConfig:
    minimum_depth_m: float = 0.05
    maximum_depth_m: float = 500.0
    maximum_vertical_disparity_px: float = 2.0
    minimum_correspondences_per_frame: int = 100
    huber_delta: float = 1.5
    maximum_irls_iterations: int = 30
    maximum_validation_median_error_px: float = 2.0
    maximum_validation_p95_error_px: float = 8.0
    minimum_validation_r_squared: float = 0.5

    def __post_init__(self) -> None:
        if not 0 < self.minimum_depth_m < self.maximum_depth_m:
            raise ValueError("Stereo-scale depth bounds are invalid.")
        if self.maximum_vertical_disparity_px <= 0:
            raise ValueError("maximum_vertical_disparity_px must be positive.")
        if self.minimum_correspondences_per_frame < 16:
            raise ValueError("minimum_correspondences_per_frame must be at least 16.")
        if self.huber_delta <= 0 or self.maximum_irls_iterations < 1:
            raise ValueError("Stereo-scale robust-fit settings are invalid.")
        if (
            self.maximum_validation_median_error_px <= 0
            or self.maximum_validation_p95_error_px < self.maximum_validation_median_error_px
        ):
            raise ValueError("Stereo-scale validation error gates are invalid.")
        if not 0 <= self.minimum_validation_r_squared <= 1:
            raise ValueError("minimum_validation_r_squared must lie in [0, 1].")


@dataclass(frozen=True, slots=True)
class StereoScaleFrameObservations:
    frame_index: int
    inverse_depth_per_m: np.ndarray
    horizontal_disparity_px: np.ndarray
    vertical_disparity_px: np.ndarray

    def __post_init__(self) -> None:
        if self.frame_index < 0:
            raise ValueError("Stereo-scale frame indices must be non-negative.")
        shape = self.inverse_depth_per_m.shape
        if (
            self.inverse_depth_per_m.ndim != 1
            or self.horizontal_disparity_px.shape != shape
            or self.vertical_disparity_px.shape != shape
            or shape[0] < 2
        ):
            raise ValueError("Stereo-scale observations must be corresponding vectors.")
        if not all(
            np.isfinite(values).all()
            for values in (
                self.inverse_depth_per_m,
                self.horizontal_disparity_px,
                self.vertical_disparity_px,
            )
        ):
            raise ValueError("Stereo-scale observations must be finite.")


@dataclass(frozen=True, slots=True)
class EffectiveStereoScale:
    segment_id: str
    rectification_artifact_sha256: str
    depth_checkpoint_sha256: str
    depth_focal_length_px: float
    depth_input_domain: str
    alpha_px_m: float
    beta_px: float
    report: Mapping[str, Any]
    schema_version: str = EFFECTIVE_STEREO_SCALE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != EFFECTIVE_STEREO_SCALE_SCHEMA_VERSION:
            raise ValueError(f"Unsupported effective-scale schema: {self.schema_version!r}.")
        if (
            not self.segment_id
            or len(self.rectification_artifact_sha256) != 64
            or len(self.depth_checkpoint_sha256) != 64
            or not np.isfinite(self.depth_focal_length_px)
            or self.depth_focal_length_px <= 0
            or self.depth_input_domain != "source-left-unrectified"
            or not np.isfinite(self.alpha_px_m)
            or not np.isfinite(self.beta_px)
        ):
            raise ValueError("Effective stereo-scale identity or parameters are invalid.")


def _stack(
    observations: Sequence[StereoScaleFrameObservations],
    config: StereoScaleConfig,
) -> tuple[np.ndarray, np.ndarray, tuple[dict[str, Any], ...]]:
    if not observations:
        raise ValueError("Effective stereo-scale fitting requires frame observations.")
    inverse_depth_parts = []
    disparity_parts = []
    frame_reports = []
    minimum_inverse_depth = 1 / config.maximum_depth_m
    maximum_inverse_depth = 1 / config.minimum_depth_m
    for observation in observations:
        valid = (
            (observation.inverse_depth_per_m >= minimum_inverse_depth)
            & (observation.inverse_depth_per_m <= maximum_inverse_depth)
            & (np.abs(observation.vertical_disparity_px) <= config.maximum_vertical_disparity_px)
        )
        retained = int(valid.sum())
        if retained < config.minimum_correspondences_per_frame:
            raise ValueError(
                f"Frame {observation.frame_index} retained only {retained} scale correspondences."
            )
        inverse_depth_parts.append(observation.inverse_depth_per_m[valid])
        disparity_parts.append(observation.horizontal_disparity_px[valid])
        frame_reports.append(
            {
                "frame_index": observation.frame_index,
                "input_correspondences": int(observation.inverse_depth_per_m.size),
                "retained_correspondences": retained,
            }
        )
    return (
        np.concatenate(inverse_depth_parts),
        np.concatenate(disparity_parts),
        tuple(frame_reports),
    )


def _huber_line_fit(
    inverse_depth: np.ndarray,
    disparity: np.ndarray,
    config: StereoScaleConfig,
) -> tuple[float, float, int]:
    design = np.column_stack((inverse_depth, np.ones_like(inverse_depth)))
    coefficients, *_ = np.linalg.lstsq(design, disparity, rcond=None)
    iterations = 0
    for iterations in range(1, config.maximum_irls_iterations + 1):
        residual = disparity - design @ coefficients
        centered = residual - np.median(residual)
        robust_scale = 1.4826 * np.median(np.abs(centered))
        robust_scale = max(float(robust_scale), np.finfo(np.float64).eps)
        cutoff = config.huber_delta * robust_scale
        weights = np.minimum(1.0, cutoff / np.maximum(np.abs(centered), cutoff))
        weighted_design = design * np.sqrt(weights[:, None])
        weighted_disparity = disparity * np.sqrt(weights)
        updated, *_ = np.linalg.lstsq(
            weighted_design,
            weighted_disparity,
            rcond=None,
        )
        if np.allclose(updated, coefficients, rtol=1e-8, atol=1e-8):
            coefficients = updated
            break
        coefficients = updated
    return float(coefficients[0]), float(coefficients[1]), iterations


def _metrics(
    inverse_depth: np.ndarray,
    disparity: np.ndarray,
    *,
    alpha_px_m: float,
    beta_px: float,
) -> dict[str, Any]:
    prediction = alpha_px_m * inverse_depth + beta_px
    residual = prediction - disparity
    absolute = np.abs(residual)
    total_variance = float(np.sum((disparity - np.mean(disparity)) ** 2))
    residual_variance = float(np.sum(residual**2))
    r_squared = 1 - residual_variance / total_variance if total_variance > 0 else 0.0
    return {
        "correspondences": int(disparity.size),
        "median_absolute_error_px": float(np.median(absolute)),
        "p95_absolute_error_px": float(np.percentile(absolute, 95)),
        "mean_signed_error_px": float(np.mean(residual)),
        "r_squared": r_squared,
        "observed_disparity_p05_px": float(np.percentile(disparity, 5)),
        "observed_disparity_p95_px": float(np.percentile(disparity, 95)),
    }


def fit_effective_stereo_scale(
    *,
    segment_id: str,
    rectification_artifact_sha256: str,
    depth_checkpoint_sha256: str,
    depth_focal_length_px: float,
    depth_input_domain: str,
    calibration: Sequence[StereoScaleFrameObservations],
    validation: Sequence[StereoScaleFrameObservations],
    config: StereoScaleConfig,
) -> EffectiveStereoScale:
    calibration_inverse_depth, calibration_disparity, calibration_frames = _stack(
        calibration,
        config,
    )
    validation_inverse_depth, validation_disparity, validation_frames = _stack(
        validation,
        config,
    )
    calibration_indices = {observation.frame_index for observation in calibration}
    validation_indices = {observation.frame_index for observation in validation}
    if calibration_indices & validation_indices:
        raise ValueError("Stereo-scale calibration and validation frames overlap.")
    alpha_px_m, beta_px, iterations = _huber_line_fit(
        calibration_inverse_depth,
        calibration_disparity,
        config,
    )
    calibration_metrics = _metrics(
        calibration_inverse_depth,
        calibration_disparity,
        alpha_px_m=alpha_px_m,
        beta_px=beta_px,
    )
    validation_metrics = _metrics(
        validation_inverse_depth,
        validation_disparity,
        alpha_px_m=alpha_px_m,
        beta_px=beta_px,
    )
    gates = {
        "positive_stereo_scale": alpha_px_m > 0,
        "validation_median_error": validation_metrics["median_absolute_error_px"]
        <= config.maximum_validation_median_error_px,
        "validation_p95_error": validation_metrics["p95_absolute_error_px"]
        <= config.maximum_validation_p95_error_px,
        "validation_r_squared": validation_metrics["r_squared"]
        >= config.minimum_validation_r_squared,
    }
    report: dict[str, Any] = {
        "schema_version": EFFECTIVE_STEREO_SCALE_SCHEMA_VERSION,
        "segment_id": segment_id,
        "rectification_artifact_sha256": rectification_artifact_sha256,
        "depth_checkpoint_sha256": depth_checkpoint_sha256,
        "depth_focal_length_px": depth_focal_length_px,
        "depth_input_domain": depth_input_domain,
        "model": "horizontal_disparity_px = alpha_px_m / depth_m + beta_px",
        "alpha_px_m": alpha_px_m,
        "beta_px": beta_px,
        "config": asdict(config),
        "irls_iterations": iterations,
        "calibration_frames": calibration_frames,
        "validation_frames": validation_frames,
        "calibration_metrics": calibration_metrics,
        "validation_metrics": validation_metrics,
        "gates": gates,
        "decision": "pass" if all(gates.values()) else "fail",
    }
    return EffectiveStereoScale(
        segment_id=segment_id,
        rectification_artifact_sha256=rectification_artifact_sha256,
        depth_checkpoint_sha256=depth_checkpoint_sha256,
        depth_focal_length_px=depth_focal_length_px,
        depth_input_domain=depth_input_domain,
        alpha_px_m=alpha_px_m,
        beta_px=beta_px,
        report=report,
    )


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(payload, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def save_effective_stereo_scale(path: Path, scale: EffectiveStereoScale) -> None:
    _atomic_json(path, dict(scale.report))


def load_effective_stereo_scale(
    path: Path,
    *,
    require_pass: bool = True,
) -> EffectiveStereoScale:
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("schema_version") != EFFECTIVE_STEREO_SCALE_SCHEMA_VERSION:
        raise ValueError(f"Incompatible effective stereo-scale artifact: {path}.")
    if require_pass and report.get("decision") != "pass":
        raise ValueError(f"Effective stereo-scale artifact did not pass gates: {path}.")
    return EffectiveStereoScale(
        segment_id=str(report["segment_id"]),
        rectification_artifact_sha256=str(report["rectification_artifact_sha256"]),
        depth_checkpoint_sha256=str(report["depth_checkpoint_sha256"]),
        depth_focal_length_px=float(report["depth_focal_length_px"]),
        depth_input_domain=str(report["depth_input_domain"]),
        alpha_px_m=float(report["alpha_px_m"]),
        beta_px=float(report["beta_px"]),
        report=report,
    )


__all__ = [
    "EFFECTIVE_STEREO_SCALE_SCHEMA_VERSION",
    "EffectiveStereoScale",
    "StereoScaleConfig",
    "StereoScaleFrameObservations",
    "fit_effective_stereo_scale",
    "load_effective_stereo_scale",
    "save_effective_stereo_scale",
]
