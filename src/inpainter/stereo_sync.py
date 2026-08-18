"""Held-out temporal synchronization and rolling-readout calibration for stereo video."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np

STEREO_SYNCHRONIZATION_SCHEMA_VERSION = "rectangular-stereo-synchronization-v1"


@dataclass(frozen=True, slots=True)
class StereoSynchronizationConfig:
    minimum_calibration_frames: int = 6
    minimum_validation_frames: int = 6
    minimum_vertical_motion_p75_px_per_frame: float = 0.25
    maximum_absolute_center_offset_frames: float = 1.0
    maximum_absolute_readout_span_frames: float = 1.0
    zero_offset_tolerance_frames: float = 0.1
    minimum_validation_median_improvement_fraction: float = 0.05
    maximum_validation_p95_vertical_disparity_px: float = 2.0
    maximum_bootstrap_interval_width_frames: float = 0.5
    bootstrap_samples: int = 128
    huber_delta: float = 1.5
    maximum_irls_iterations: int = 30

    def __post_init__(self) -> None:
        if self.minimum_calibration_frames < 3 or self.minimum_validation_frames < 3:
            raise ValueError("Synchronization partitions require at least three frames.")
        if self.minimum_vertical_motion_p75_px_per_frame <= 0:
            raise ValueError("Synchronization motion support must be positive.")
        if (
            self.maximum_absolute_center_offset_frames <= 0
            or self.maximum_absolute_readout_span_frames <= 0
            or self.zero_offset_tolerance_frames <= 0
        ):
            raise ValueError("Synchronization offset bounds must be positive.")
        if not 0 <= self.minimum_validation_median_improvement_fraction < 1:
            raise ValueError("Synchronization improvement fraction must lie in [0, 1).")
        if self.maximum_validation_p95_vertical_disparity_px <= 0:
            raise ValueError("Synchronization vertical-disparity gate must be positive.")
        if self.maximum_bootstrap_interval_width_frames <= 0 or self.bootstrap_samples < 16:
            raise ValueError("Synchronization bootstrap settings are invalid.")
        if self.huber_delta <= 0 or self.maximum_irls_iterations < 1:
            raise ValueError("Synchronization robust-fit settings are invalid.")


@dataclass(frozen=True, slots=True)
class StereoSynchronizationFrame:
    segment_id: str
    frame_index: int
    normalized_x: np.ndarray
    normalized_y: np.ndarray
    vertical_residual_px: np.ndarray
    right_vertical_velocity_px_per_frame: np.ndarray

    def __post_init__(self) -> None:
        shape = self.vertical_residual_px.shape
        if not self.segment_id or self.frame_index < 0 or shape[0] < 16:
            raise ValueError("Synchronization observations require identity and 16 matches.")
        if any(
            values.ndim != 1 or values.shape != shape or not np.isfinite(values).all()
            for values in (
                self.normalized_x,
                self.normalized_y,
                self.vertical_residual_px,
                self.right_vertical_velocity_px_per_frame,
            )
        ):
            raise ValueError("Synchronization observations must be finite corresponding vectors.")
        if np.any(np.abs(self.normalized_x) > 1.05) or np.any(np.abs(self.normalized_y) > 1.05):
            raise ValueError("Synchronization normalized coordinates must lie near [-1, 1].")


def _design(
    frames: Sequence[StereoSynchronizationFrame],
    segment_ids: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = []
    targets = []
    base_weights = []
    for frame in frames:
        count = frame.vertical_residual_px.size
        static = np.zeros((count, len(segment_ids) * 6), dtype=np.float64)
        segment_index = segment_ids.index(frame.segment_id)
        start = segment_index * 6
        x = frame.normalized_x
        y = frame.normalized_y
        static[:, start : start + 6] = np.column_stack((np.ones(count), x, y, x * y, x * x, y * y))
        velocity = frame.right_vertical_velocity_px_per_frame
        rows.append(np.column_stack((static, velocity, y * velocity)))
        targets.append(frame.vertical_residual_px)
        base_weights.append(np.full(count, 1.0 / count, dtype=np.float64))
    return (
        np.concatenate(rows),
        np.concatenate(targets),
        np.concatenate(base_weights),
    )


def _robust_fit(
    design: np.ndarray,
    target: np.ndarray,
    base_weights: np.ndarray,
    config: StereoSynchronizationConfig,
) -> tuple[np.ndarray, int]:
    sqrt_weights = np.sqrt(base_weights)
    coefficients, *_ = np.linalg.lstsq(
        design * sqrt_weights[:, None],
        target * sqrt_weights,
        rcond=None,
    )
    iterations = 0
    for iterations in range(1, config.maximum_irls_iterations + 1):
        residual = target - design @ coefficients
        centered = residual - np.median(residual)
        scale = max(
            float(1.4826 * np.median(np.abs(centered))),
            np.finfo(np.float64).eps,
        )
        cutoff = config.huber_delta * scale
        robust_weights = np.minimum(1.0, cutoff / np.maximum(np.abs(centered), cutoff))
        sqrt_weights = np.sqrt(base_weights * robust_weights)
        updated, *_ = np.linalg.lstsq(
            design * sqrt_weights[:, None],
            target * sqrt_weights,
            rcond=None,
        )
        if np.allclose(updated, coefficients, rtol=1e-8, atol=1e-8):
            coefficients = updated
            break
        coefficients = updated
    return coefficients, iterations


def _metrics(
    frames: Sequence[StereoSynchronizationFrame],
    *,
    center_offset_frames: float,
    row_offset_slope_frames: float,
) -> dict[str, Any]:
    baseline_parts = []
    corrected_parts = []
    frame_reports = []
    velocity_parts = []
    for frame in frames:
        baseline = frame.vertical_residual_px
        time_offset = center_offset_frames + row_offset_slope_frames * frame.normalized_y
        corrected = baseline + time_offset * frame.right_vertical_velocity_px_per_frame
        baseline_parts.append(baseline)
        corrected_parts.append(corrected)
        velocity_parts.append(np.abs(frame.right_vertical_velocity_px_per_frame))
        frame_reports.append(
            {
                "segment_id": frame.segment_id,
                "frame_index": frame.frame_index,
                "correspondences": int(baseline.size),
                "baseline_median_absolute_vertical_disparity_px": float(
                    np.median(np.abs(baseline))
                ),
                "corrected_median_absolute_vertical_disparity_px": float(
                    np.median(np.abs(corrected))
                ),
                "baseline_p95_absolute_vertical_disparity_px": float(
                    np.percentile(np.abs(baseline), 95)
                ),
                "corrected_p95_absolute_vertical_disparity_px": float(
                    np.percentile(np.abs(corrected), 95)
                ),
            }
        )
    baseline = np.concatenate(baseline_parts)
    corrected = np.concatenate(corrected_parts)
    baseline_median = float(np.median(np.abs(baseline)))
    corrected_median = float(np.median(np.abs(corrected)))
    improvement = (baseline_median - corrected_median) / max(
        baseline_median,
        np.finfo(np.float64).eps,
    )
    return {
        "frame_count": len(frames),
        "correspondences": int(baseline.size),
        "vertical_motion_p75_px_per_frame": float(
            np.percentile(np.concatenate(velocity_parts), 75)
        ),
        "baseline_median_absolute_vertical_disparity_px": baseline_median,
        "corrected_median_absolute_vertical_disparity_px": corrected_median,
        "median_improvement_fraction": improvement,
        "baseline_p95_absolute_vertical_disparity_px": float(np.percentile(np.abs(baseline), 95)),
        "corrected_p95_absolute_vertical_disparity_px": float(np.percentile(np.abs(corrected), 95)),
        "maximum_frame_corrected_p95_absolute_vertical_disparity_px": max(
            report["corrected_p95_absolute_vertical_disparity_px"] for report in frame_reports
        ),
        "frames": frame_reports,
    }


def _bootstrap_intervals(
    frames: Sequence[StereoSynchronizationFrame],
    segment_ids: tuple[str, ...],
    config: StereoSynchronizationConfig,
) -> tuple[tuple[float, float], tuple[float, float]]:
    generator = np.random.default_rng(0)
    estimates = []
    for _ in range(config.bootstrap_samples):
        selected = [frames[index] for index in generator.integers(0, len(frames), len(frames))]
        if set(frame.segment_id for frame in selected) != set(segment_ids):
            continue
        design, target, weights = _design(selected, segment_ids)
        coefficients, _ = _robust_fit(design, target, weights, config)
        estimates.append((-coefficients[-2], -coefficients[-1]))
    if len(estimates) < 16:
        raise RuntimeError("Synchronization bootstrap retained fewer than 16 complete resamples.")
    values = np.asarray(estimates, dtype=np.float64)
    center = tuple(float(value) for value in np.percentile(values[:, 0], (2.5, 97.5)))
    readout_span_values = 2 * values[:, 1]
    span = tuple(float(value) for value in np.percentile(readout_span_values, (2.5, 97.5)))
    return center, span


def fit_stereo_synchronization(
    calibration: Sequence[StereoSynchronizationFrame],
    validation: Sequence[StereoSynchronizationFrame],
    *,
    config: StereoSynchronizationConfig,
) -> dict[str, Any]:
    """Fit temporal/readout offsets on calibration frames and gate them on unseen frames."""
    if len(calibration) < config.minimum_calibration_frames:
        raise ValueError("Insufficient synchronization calibration frames.")
    if len(validation) < config.minimum_validation_frames:
        raise ValueError("Insufficient synchronization validation frames.")
    calibration_keys = {(frame.segment_id, frame.frame_index) for frame in calibration}
    validation_keys = {(frame.segment_id, frame.frame_index) for frame in validation}
    if calibration_keys & validation_keys:
        raise ValueError("Synchronization calibration and validation frames overlap.")
    segment_ids = tuple(sorted({frame.segment_id for frame in calibration}))
    if {frame.segment_id for frame in validation} - set(segment_ids):
        raise ValueError("Validation contains a segment absent from synchronization calibration.")

    design, target, weights = _design(calibration, segment_ids)
    coefficients, iterations = _robust_fit(design, target, weights, config)
    center_offset = float(-coefficients[-2])
    row_slope = float(-coefficients[-1])
    readout_span = 2 * row_slope
    center_interval, readout_interval = _bootstrap_intervals(calibration, segment_ids, config)
    calibration_metrics = _metrics(
        calibration,
        center_offset_frames=center_offset,
        row_offset_slope_frames=row_slope,
    )
    validation_metrics = _metrics(
        validation,
        center_offset_frames=center_offset,
        row_offset_slope_frames=row_slope,
    )
    motion_gate = (
        min(
            calibration_metrics["vertical_motion_p75_px_per_frame"],
            validation_metrics["vertical_motion_p75_px_per_frame"],
        )
        >= config.minimum_vertical_motion_p75_px_per_frame
    )
    bounded_gate = (
        abs(center_offset) <= config.maximum_absolute_center_offset_frames
        and abs(readout_span) <= config.maximum_absolute_readout_span_frames
    )
    interval_width_gate = (
        center_interval[1] - center_interval[0] <= config.maximum_bootstrap_interval_width_frames
        and readout_interval[1] - readout_interval[0]
        <= config.maximum_bootstrap_interval_width_frames
    )
    zero_consistent = (
        abs(center_offset) <= config.zero_offset_tolerance_frames
        and abs(readout_span) <= config.zero_offset_tolerance_frames
        and center_interval[0] <= 0 <= center_interval[1]
        and readout_interval[0] <= 0 <= readout_interval[1]
    )
    nonzero_evidence = not (center_interval[0] <= 0 <= center_interval[1]) or not (
        readout_interval[0] <= 0 <= readout_interval[1]
    )
    validation_improvement_gate = (
        validation_metrics["median_improvement_fraction"]
        >= config.minimum_validation_median_improvement_fraction
    )
    vertical_gate = (
        validation_metrics["maximum_frame_corrected_p95_absolute_vertical_disparity_px"]
        <= config.maximum_validation_p95_vertical_disparity_px
    )
    correction_pass = all(
        (
            motion_gate,
            bounded_gate,
            interval_width_gate,
            nonzero_evidence,
            validation_improvement_gate,
            vertical_gate,
        )
    )
    zero_pass = motion_gate and bounded_gate and interval_width_gate and zero_consistent
    decision = (
        "pass-correction" if correction_pass else "pass-zero-correction" if zero_pass else "fail"
    )
    return {
        "schema_version": STEREO_SYNCHRONIZATION_SCHEMA_VERSION,
        "config": asdict(config),
        "model": (
            "vertical_residual_px = per_segment_quadratic_xy "
            "- (center_offset_frames + row_slope_frames * normalized_y) "
            "* right_vertical_velocity_px_per_frame"
        ),
        "sign_convention": (
            "Positive center offset means the encoded right eye is later than the left eye."
        ),
        "center_offset_frames": center_offset,
        "row_offset_slope_frames": row_slope,
        "readout_top_to_bottom_span_frames": readout_span,
        "center_offset_95_percent_bootstrap_interval_frames": list(center_interval),
        "readout_span_95_percent_bootstrap_interval_frames": list(readout_interval),
        "irls_iterations": iterations,
        "calibration": calibration_metrics,
        "validation": validation_metrics,
        "sample_partition": {
            "calibration_frames": sorted(calibration_keys),
            "validation_frames": sorted(validation_keys),
            "disjoint": True,
        },
        "gates": {
            "motion_support": motion_gate,
            "bounded_model": bounded_gate,
            "bootstrap_interval_width": interval_width_gate,
            "zero_offset_consistent": zero_consistent,
            "nonzero_offset_evidence": nonzero_evidence,
            "validation_median_improvement": validation_improvement_gate,
            "validation_vertical_disparity": vertical_gate,
        },
        "decision": decision,
        "apply_correction": decision == "pass-correction",
    }


__all__ = [
    "STEREO_SYNCHRONIZATION_SCHEMA_VERSION",
    "StereoSynchronizationConfig",
    "StereoSynchronizationFrame",
    "fit_stereo_synchronization",
]
