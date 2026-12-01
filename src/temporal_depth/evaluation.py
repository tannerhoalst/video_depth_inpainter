"""Locked baseline evaluation, confidence calibration, and checkpoint promotion."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader
from tqdm import tqdm

from .correspondence import temporal_log_depth_changes
from .dataset import (
    TemporalTrainingBatch,
    TemporalWindowDataset,
    collate_temporal_windows,
)
from .model import TemporalDepthStabilizer
from .prior import (
    CalibratedTemporalDepthPriorConfig,
    TemporalDepthPrior,
    build_temporal_depth_prior,
    frame_median,
    prior_log_depth_change,
)

EVALUATION_SCHEMA_VERSION = "temporal-depth-evaluation-v10"
CALIBRATION_SCHEMA_VERSION = "temporal-depth-calibration-v3"
PROMOTION_SCHEMA_VERSION = "temporal-depth-promotion-v10"
PRIOR_CALIBRATION_SCHEMA_VERSION = "temporal-depth-prior-calibration-v7"
PRIOR_VALIDATION_SCHEMA_VERSION = "temporal-depth-prior-validation-v7"


_BASELINES = ("raw_depth_pro", "ema", "flow_robust", "temporal_prior", "frame_median")


def relative_error_reduction(baseline: float, candidate: float) -> float | None:
    """Return the fractional decrease. A regression from zero has no finite percentage."""
    if not all(math.isfinite(error) and error >= 0 for error in (baseline, candidate)):
        raise ValueError("Comparison requires finite, nonnegative errors.")
    if baseline == candidate:
        return 0.0
    return (baseline - candidate) / baseline if baseline > 0 else None


def _log_inverse(depth: Tensor, valid: Tensor) -> Tensor:
    safe = torch.where(valid, depth, torch.ones_like(depth))
    return -safe.clamp_min(1e-6).log()


def _raw_prediction(batch: TemporalTrainingBatch, target: int) -> Tensor:
    return batch.model.raw_depth_m[:, target]


def _ema_prediction(batch: TemporalTrainingBatch, target: int) -> Tensor:
    time = batch.model.raw_depth_m.shape[1]
    offsets = torch.arange(time, device=batch.model.raw_depth_m.device) - target
    weights = torch.exp(-offsets.abs().float())
    valid = batch.model.raw_depth_valid
    log_rho = _log_inverse(batch.model.raw_depth_m, valid)
    weighted = valid.to(log_rho.dtype) * weights[None, :, None, None]
    average = (log_rho * weighted).sum(dim=1) / weighted.sum(dim=1).clamp_min(1e-6)
    return torch.exp(-average)


def _robust_flow_prior(
    batch: TemporalTrainingBatch,
    target: int,
    config: CalibratedTemporalDepthPriorConfig,
) -> TemporalDepthPrior:
    return build_temporal_depth_prior(
        raw_depth_m=batch.model.raw_depth_m,
        raw_depth_valid=batch.model.raw_depth_valid,
        flow_target_to_frame=batch.model.flow_target_to_frame,
        correspondence_valid=batch.model.correspondence_valid,
        correspondence_confidence=batch.model.correspondence_confidence,
        context_frame_valid=batch.model.context_frame_valid,
        target_index=target,
        blend_ratio=config.blend_ratio,
        minimum_depth_m=config.minimum_depth_m,
        maximum_depth_m=config.maximum_depth_m,
        minimum_supporting_neighbors=config.minimum_supporting_neighbors,
        maximum_pair_disagreement_log=config.maximum_pair_disagreement_log,
        maximum_log_inverse_depth_correction=(config.maximum_log_inverse_depth_correction),
        boundary_threshold_log=config.boundary_threshold_log,
        boundary_dilation_px=config.boundary_dilation_px,
    )


@dataclass(slots=True)
class _MetricAccumulator:
    minimum_depth_m: float
    maximum_depth_m: float
    absolute_log_error: float = 0
    relative_error: float = 0
    boundary_error: float = 0
    valid_pixels: int = 0
    boundary_pixels: int = 0

    def add(self, prediction: Tensor, target: Tensor, valid: Tensor) -> None:
        canonical = (
            valid
            & torch.isfinite(target)
            & (target >= self.minimum_depth_m)
            & (target <= self.maximum_depth_m)
        )
        prediction_in_range = (
            (prediction >= self.minimum_depth_m) & (prediction <= self.maximum_depth_m)
        )
        if (canonical & ~prediction_in_range).any():
            raise ValueError("Invalid predicted depth on a scored pixel.")
        log_error = (prediction.clamp_min(1e-6).log() - target.clamp_min(1e-6).log()).abs()
        self.absolute_log_error += float(log_error.masked_select(canonical).sum())
        relative = (prediction - target).abs() / target.clamp_min(1e-6)
        self.relative_error += float(relative.masked_select(canonical).sum())
        self.valid_pixels += int(canonical.sum())
        prediction_log_rho = -prediction.clamp_min(1e-6).log()
        target_log_rho = -target.clamp_min(1e-6).log()
        pred_dx = prediction_log_rho[..., 1:] - prediction_log_rho[..., :-1]
        target_dx = target_log_rho[..., 1:] - target_log_rho[..., :-1]
        pred_dy = prediction_log_rho[..., 1:, :] - prediction_log_rho[..., :-1, :]
        target_dy = target_log_rho[..., 1:, :] - target_log_rho[..., :-1, :]
        valid_x = canonical[..., 1:] & canonical[..., :-1]
        valid_y = canonical[..., 1:, :] & canonical[..., :-1, :]
        self.boundary_error += float((pred_dx - target_dx).abs().masked_select(valid_x).sum())
        self.boundary_error += float((pred_dy - target_dy).abs().masked_select(valid_y).sum())
        self.boundary_pixels += int(valid_x.sum() + valid_y.sum())

    def result(self) -> dict[str, float | int]:
        if not self.valid_pixels or not self.boundary_pixels:
            raise ValueError("Depth scoring requires valid pixels and adjacent valid pixel pairs.")
        return {
            "metric_log_mae": self.absolute_log_error / self.valid_pixels,
            "metric_relative_mae": self.relative_error / self.valid_pixels,
            "boundary_gradient_mae": self.boundary_error / self.boundary_pixels,
            "valid_pixels": self.valid_pixels,
            "boundary_pixels": self.boundary_pixels,
        }


@dataclass(frozen=True, slots=True)
class _TemporalRecord:
    # Channels are the prediction(s) followed by ground truth.
    depths_m: Tensor
    valid: Tensor
    flow_to_next: Tensor
    correspondence_to_next: Tensor
    confidence_to_next: Tensor

    @classmethod
    def from_batch(
        cls,
        depths: Sequence[Tensor],
        valid: Tensor,
        batch: TemporalTrainingBatch,
        sample: int,
        target: int,
    ) -> _TemporalRecord:
        following = (sample, target + 1)
        return cls(
            depths_m=torch.stack([depth[sample] for depth in depths]).float().cpu(),
            valid=valid[sample].cpu(),
            flow_to_next=batch.model.flow_target_to_frame[following].float().cpu(),
            correspondence_to_next=batch.model.correspondence_valid[following].cpu(),
            confidence_to_next=batch.model.correspondence_confidence[following].float().cpu(),
        )


class _TemporalScores:
    """Accumulate errors from ordered windows, retaining only the last frame."""

    def __init__(self, count: int, blend_ratios: Sequence[float] | None = None) -> None:
        self._ratios = None if blend_ratios is None else torch.tensor(blend_ratios)[:, None, None]
        self._sums = torch.zeros(count, dtype=torch.float64)
        self._weight = 0.0
        self._next_key: tuple[str, int] | None = None
        self._previous: _TemporalRecord | None = None

    def add_batch(
        self, depths: Sequence[Tensor], valid: Tensor, batch: TemporalTrainingBatch, target: int
    ) -> None:
        for i, sequence_id in enumerate(batch.sequence_ids):
            record = _TemporalRecord.from_batch(depths, valid, batch, i, target)
            self.add(sequence_id, int(batch.target_frame_indices[i]), record)

    def add(self, sequence_id: str, index: int, following: _TemporalRecord) -> None:
        current = self._previous
        adjacent = self._next_key == (sequence_id, index)
        self._previous = following
        self._next_key = (sequence_id, index + 1)
        if current is None or not adjacent:
            return
        changes, valid = temporal_log_depth_changes(
            current.depths_m[None],
            following.depths_m[None],
            current.valid[None],
            following.valid[None],
            current.flow_to_next[None],
            current.correspondence_to_next[None],
        )
        prediction = changes[0, :-1]
        if self._ratios is not None:
            # Interpolation and temporal differencing are both linear in log depth.
            prediction = torch.lerp(prediction[0], prediction[1], self._ratios)
        error = (prediction - changes[0, -1]).abs()
        weight = current.confidence_to_next * valid[0]
        self._sums += (error * weight).sum(dim=(-2, -1), dtype=torch.float64)
        self._weight += weight.sum(dtype=torch.float64).item()

    def result(self) -> list[float]:
        if self._weight == 0:
            raise ValueError("Temporal scoring requires adjacent frames with valid correspondence.")
        return (self._sums / self._weight).tolist()


def _validate_blend_ratios(ratios: Sequence[float]) -> tuple[float, ...]:
    canonical = tuple(float(value) for value in ratios)
    if not canonical:
        raise ValueError("At least one temporal-prior blend ratio is required.")
    if any(not math.isfinite(value) or not 0 <= value <= 1 for value in canonical):
        raise ValueError("Temporal-prior blend ratios must be finite and lie in [0,1].")
    if tuple(sorted(set(canonical))) != canonical:
        raise ValueError("Temporal-prior blend ratios must be unique and increasing.")
    if canonical[0] != 0.0 or canonical[-1] != 1.0:
        raise ValueError("Temporal-prior sweep must include both 0.0 and 1.0.")
    return canonical


@dataclass(frozen=True, slots=True)
class TemporalPriorSelectionConfig:
    blend_ratios: tuple[float, ...] = tuple(index / 20 for index in range(21))
    maximum_metric_log_regression: float = 0.01
    maximum_boundary_regression: float = 0.01
    temporal_selection_relative_tolerance: float = 0.01
    minimum_calibration_temporal_improvement: float = 0.0
    minimum_validation_temporal_improvement: float = 0.05

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "blend_ratios",
            _validate_blend_ratios(self.blend_ratios),
        )
        for name in (
            "maximum_metric_log_regression",
            "maximum_boundary_regression",
            "temporal_selection_relative_tolerance",
            "minimum_calibration_temporal_improvement",
            "minimum_validation_temporal_improvement",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative.")
        if self.temporal_selection_relative_tolerance > 1:
            raise ValueError("temporal_selection_relative_tolerance must not exceed one.")


def _select_temporal_plateau_candidate(
    eligible: Sequence[tuple[float, Mapping[str, Any]]],
    *,
    relative_tolerance: float,
) -> tuple[float, Mapping[str, Any], float, float, float]:
    if not eligible:
        raise ValueError("At least one eligible temporal-prior candidate is required.")
    best_ratio, best = min(
        eligible,
        key=lambda item: (
            float(item[1]["motion_compensated_temporal_gradient_mae"]),
            item[0],
        ),
    )
    best_temporal = float(best["motion_compensated_temporal_gradient_mae"])
    plateau_limit = best_temporal * (1 + relative_tolerance)
    selected_ratio, selected = min(
        (
            (ratio, method)
            for ratio, method in eligible
            if float(method["motion_compensated_temporal_gradient_mae"]) <= plateau_limit
        ),
        key=lambda item: item[0],
    )
    return selected_ratio, selected, best_ratio, best_temporal, plateau_limit


def evaluate_temporal_prior_blends(
    dataset: TemporalWindowDataset,
    ratios: Sequence[float],
    *,
    device: torch.device | str,
    batch_size: int = 1,
    description: str = "Temporal-prior blend matrix",
    show_progress: bool = True,
    progress_position: int = 0,
    leave_progress: bool = True,
) -> dict[str, Any]:
    """Evaluate deterministic raw/flow blends without running the learned model."""

    canonical_ratios = _validate_blend_ratios(ratios)
    device = torch.device(device)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_temporal_windows,
    )
    minimum_depth_m = dataset.config.minimum_depth_m
    maximum_depth_m = dataset.config.maximum_depth_m
    prior_config = CalibratedTemporalDepthPriorConfig(
        window_size=dataset.config.window_size,
        blend_ratio=1.0,
        minimum_depth_m=minimum_depth_m,
        maximum_depth_m=maximum_depth_m,
    )
    accumulators = [_MetricAccumulator(minimum_depth_m, maximum_depth_m) for _ in canonical_ratios]
    scores = _TemporalScores(len(canonical_ratios), canonical_ratios)
    target = dataset.config.window_size // 2
    for raw_batch in tqdm(
        loader,
        total=len(loader),
        desc=description,
        unit="batch",
        dynamic_ncols=True,
        mininterval=0.2,
        disable=not show_progress,
        position=progress_position,
        leave=leave_progress,
    ):
        batch = raw_batch.to(device)
        with torch.inference_mode():
            raw_prediction = _raw_prediction(batch, target)
            robust_prediction = _robust_flow_prior(batch, target, prior_config).depth_m
            raw_log_inverse = -raw_prediction.clamp_min(1e-6).log()
            robust_log_inverse = -robust_prediction.clamp_min(1e-6).log()
        ground_truth = batch.ground_truth_depth_m[:, target]
        valid = batch.ground_truth_valid[:, target] & batch.model.raw_depth_valid[:, target]
        for ratio, accumulator in zip(
            canonical_ratios,
            accumulators,
            strict=True,
        ):
            prediction = torch.exp(-torch.lerp(raw_log_inverse, robust_log_inverse, ratio))
            accumulator.add(prediction.clamp(minimum_depth_m, maximum_depth_m), ground_truth, valid)
        scores.add_batch((raw_prediction, robust_prediction, ground_truth), valid, batch, target)
    temporal = scores.result()
    methods = {}
    for ratio, accumulator, temporal_error in zip(
        canonical_ratios,
        accumulators,
        temporal,
        strict=True,
    ):
        methods[f"{ratio:.4f}"] = {
            "blend_ratio": ratio,
            **accumulator.result(),
            "motion_compensated_temporal_gradient_mae": temporal_error,
        }
    return {
        "sample_count": len(dataset),
        "split": dataset.split,
        "prior_config": asdict(prior_config),
        "methods": methods,
    }


def calibrate_temporal_prior_blend(
    dataset: TemporalWindowDataset,
    *,
    device: torch.device | str,
    config: TemporalPriorSelectionConfig | None = None,
    batch_size: int = 1,
    description: str = "Calibration temporal-prior sweep",
    show_progress: bool = True,
    progress_position: int = 0,
    leave_progress: bool = True,
) -> dict[str, Any]:
    """Select one blend ratio using the calibration split and quality constraints only."""

    if dataset.split != "calibration":
        raise ValueError("Temporal-prior blend selection requires the calibration split.")
    cfg = config or TemporalPriorSelectionConfig()
    matrix = evaluate_temporal_prior_blends(
        dataset,
        cfg.blend_ratios,
        device=device,
        batch_size=batch_size,
        description=description,
        show_progress=show_progress,
        progress_position=progress_position,
        leave_progress=leave_progress,
    )
    methods = matrix["methods"]
    raw = methods["0.0000"]
    eligible: list[tuple[float, Mapping[str, Any]]] = []
    for ratio in cfg.blend_ratios:
        method = methods[f"{ratio:.4f}"]
        metric_regression = float(method["metric_log_mae"]) - float(raw["metric_log_mae"])
        boundary_regression = float(method["boundary_gradient_mae"]) - float(
            raw["boundary_gradient_mae"]
        )
        method["metric_log_regression"] = metric_regression
        method["boundary_regression"] = boundary_regression
        method["eligible"] = (
            metric_regression <= cfg.maximum_metric_log_regression
            and boundary_regression <= cfg.maximum_boundary_regression
        )
        if method["eligible"]:
            eligible.append((ratio, method))
    if not eligible:
        raise RuntimeError("No temporal-prior blend satisfies calibration constraints.")
    (
        selected_ratio,
        selected,
        best_ratio,
        best_temporal,
        plateau_limit,
    ) = _select_temporal_plateau_candidate(
        eligible,
        relative_tolerance=cfg.temporal_selection_relative_tolerance,
    )
    temporal_improvement = relative_error_reduction(
        float(raw["motion_compensated_temporal_gradient_mae"]),
        float(selected["motion_compensated_temporal_gradient_mae"]),
    )
    passed = (
        temporal_improvement is not None
        and temporal_improvement >= cfg.minimum_calibration_temporal_improvement
    )
    return {
        "schema_version": PRIOR_CALIBRATION_SCHEMA_VERSION,
        "selection_split": "calibration",
        "sample_count": matrix["sample_count"],
        "selected_blend_ratio": selected_ratio,
        "decision": "pass" if passed else "reject",
        "measurements": {
            "temporal_improvement_over_raw": temporal_improvement,
            "metric_log_regression": selected["metric_log_regression"],
            "boundary_regression": selected["boundary_regression"],
            "best_temporal_blend_ratio": best_ratio,
            "best_temporal_error": best_temporal,
            "selection_plateau_limit": plateau_limit,
        },
        "selection_strategy": ("smallest-quality-eligible-ratio-within-relative-temporal-plateau"),
        "prior_config": matrix["prior_config"],
        "constraints": asdict(cfg),
        "methods": methods,
    }


def validate_locked_temporal_prior_blend(
    dataset: TemporalWindowDataset,
    calibration: Mapping[str, Any],
    *,
    device: torch.device | str,
    config: TemporalPriorSelectionConfig | None = None,
    batch_size: int = 1,
    description: str = "Locked validation temporal prior",
    show_progress: bool = True,
    progress_position: int = 0,
    leave_progress: bool = True,
) -> dict[str, Any]:
    """Evaluate the calibration-selected ratio exactly once on validation."""

    if dataset.split != "validation":
        raise ValueError("Locked temporal-prior evaluation requires the validation split.")
    if calibration.get("schema_version") != PRIOR_CALIBRATION_SCHEMA_VERSION:
        raise ValueError("Incompatible temporal-prior calibration schema.")
    if calibration.get("decision") != "pass":
        raise ValueError("Cannot validate a rejected temporal-prior calibration.")
    cfg = config or TemporalPriorSelectionConfig()
    ratio = float(calibration["selected_blend_ratio"])
    matrix = evaluate_temporal_prior_blends(
        dataset,
        (0.0, ratio, 1.0) if ratio not in {0.0, 1.0} else (0.0, 1.0),
        device=device,
        batch_size=batch_size,
        description=description,
        show_progress=show_progress,
        progress_position=progress_position,
        leave_progress=leave_progress,
    )
    if calibration.get("prior_config") != matrix["prior_config"]:
        raise ValueError("Temporal-prior calibration algorithm configuration does not match.")
    raw = matrix["methods"]["0.0000"]
    selected = matrix["methods"][f"{ratio:.4f}"]
    metric_regression = float(selected["metric_log_mae"]) - float(raw["metric_log_mae"])
    boundary_regression = float(selected["boundary_gradient_mae"]) - float(
        raw["boundary_gradient_mae"]
    )
    temporal_improvement = relative_error_reduction(
        float(raw["motion_compensated_temporal_gradient_mae"]),
        float(selected["motion_compensated_temporal_gradient_mae"]),
    )
    checks = {
        "temporal_improvement": (
            temporal_improvement is not None
            and temporal_improvement >= cfg.minimum_validation_temporal_improvement
        ),
        "metric_regression": (metric_regression <= cfg.maximum_metric_log_regression),
        "boundary_regression": (boundary_regression <= cfg.maximum_boundary_regression),
    }
    calibration_identity = hashlib.sha256(
        json.dumps(calibration, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return {
        "schema_version": PRIOR_VALIDATION_SCHEMA_VERSION,
        "evaluation_split": "validation",
        "calibration_sha256": calibration_identity,
        "locked_blend_ratio": ratio,
        "decision": "pass" if all(checks.values()) else "reject",
        "checks": checks,
        "measurements": {
            "temporal_improvement_over_raw": temporal_improvement,
            "metric_log_regression": metric_regression,
            "boundary_regression": boundary_regression,
        },
        "prior_config": matrix["prior_config"],
        "constraints": asdict(cfg),
        "methods": matrix["methods"],
    }


class _ConfidenceSample:
    """Retain the pixels with the smallest independent random priorities across the split."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.population = 0
        self._rng = np.random.default_rng(0)
        self._chunks: list[np.ndarray] = []
        self._size = 0
        self._cutoff = 1.0

    def add(self, confidence: Tensor, improved: Tensor) -> None:
        self.population += confidence.numel()
        keys = self._rng.random(confidence.numel())
        keep = keys < self._cutoff
        if keep.any():
            chunk = np.column_stack((keys[keep], confidence.numpy()[keep], improved.numpy()[keep]))
            self._chunks.append(chunk)
            self._size += len(chunk)
        if self._size >= 2 * self.capacity:
            self._compact()

    def _compact(self) -> np.ndarray:
        rows = np.concatenate(self._chunks) if self._chunks else np.empty((0, 3))
        if len(rows) > self.capacity:
            selected = np.argpartition(rows[:, 0], self.capacity - 1)[:self.capacity]
            rows = rows[selected]
            self._cutoff = rows[:, 0].max()
        self._chunks = [rows]
        self._size = len(rows)
        return rows

    def report_rows(self) -> dict[str, list[float]]:
        rows = self._compact()
        rows = rows[rows[:, 0].argsort()]
        return {"confidence": rows[:, 1].tolist(), "improved": rows[:, 2].tolist()}


def evaluate_depth_methods(
    model: TemporalDepthStabilizer,
    dataset: TemporalWindowDataset,
    *,
    device: torch.device | str,
    batch_size: int = 1,
    description: str = "Temporal-depth evaluation",
    show_progress: bool = True,
    progress_position: int = 0,
    leave_progress: bool = True,
    maximum_calibration_samples: int = 262_144,
) -> dict[str, Any]:
    if maximum_calibration_samples < 2:
        raise ValueError("maximum_calibration_samples must be at least two.")
    model = model.to(device).eval()
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_temporal_windows,
    )
    names = (*_BASELINES, "stabilizer")
    accumulators = {
        name: _MetricAccumulator(
            minimum_depth_m=model.config.minimum_depth_m,
            maximum_depth_m=model.config.maximum_depth_m,
        )
        for name in names
    }
    scores = _TemporalScores(len(names))
    sample = _ConfidenceSample(maximum_calibration_samples)
    target = model.config.target_index
    prior_config = CalibratedTemporalDepthPriorConfig(
        window_size=model.config.window_size,
        blend_ratio=1.0,
        minimum_depth_m=model.config.minimum_depth_m,
        maximum_depth_m=model.config.maximum_depth_m,
    )
    for raw_batch in tqdm(
        loader,
        total=len(loader),
        desc=description,
        unit="batch",
        dynamic_ncols=True,
        mininterval=0.2,
        disable=not show_progress,
        position=progress_position,
        leave=leave_progress,
    ):
        batch = raw_batch.to(device)
        with torch.inference_mode():
            output = model(batch.model)
            robust = _robust_flow_prior(batch, target, prior_config)
            raw = _raw_prediction(batch, target)
            offset = frame_median(
                prior_log_depth_change(output.prior_depth_m, raw),
                robust.temporal_support,
            )
            predictions = {
                "raw_depth_pro": _raw_prediction(batch, target),
                "ema": _ema_prediction(batch, target).clamp(
                    model.config.minimum_depth_m, model.config.maximum_depth_m
                ),
                "flow_robust": robust.depth_m,
                "frame_median": torch.where(
                    robust.temporal_support, output.prior_depth_m, raw * offset.exp()
                ).clamp(model.config.minimum_depth_m, model.config.maximum_depth_m),
                "temporal_prior": output.prior_depth_m,
                "stabilizer": output.depth_m,
            }
        ground_truth = batch.ground_truth_depth_m[:, target]
        valid = batch.ground_truth_valid[:, target] & batch.model.raw_depth_valid[:, target]
        if (valid & ~output.valid).any():
            raise ValueError("Stabilizer marked a scored input pixel invalid.")
        reference_error = (
            predictions["temporal_prior"].clamp_min(1e-6).log() - ground_truth.clamp_min(1e-6).log()
        ).abs()
        refined_error = (
            output.depth_m.clamp_min(1e-6).log() - ground_truth.clamp_min(1e-6).log()
        ).abs()
        batch_confidence = output.correction_confidence.masked_select(valid).float().cpu()
        batch_improvement = (refined_error < reference_error).masked_select(valid).float().cpu()
        sample.add(batch_confidence, batch_improvement)
        for method, prediction in predictions.items():
            accumulators[method].add(prediction, ground_truth, valid)
        depth_fields = [predictions[name] for name in names] + [ground_truth]
        scores.add_batch(depth_fields, valid, batch, target)
    methods = {
        name: {
            **accumulators[name].result(),
            "motion_compensated_temporal_gradient_mae": score,
        }
        for name, score in zip(names, scores.result(), strict=True)
    }
    rows = sample.report_rows()
    return {
        "schema_version": EVALUATION_SCHEMA_VERSION,
        "split": dataset.split,
        "sample_count": len(dataset),
        "prior_config": asdict(prior_config),
        "methods": methods,
        "calibration_rows": rows,
        "calibration_sampling": {
            "strategy": "uniform-pixel-priority",
            "seed": 0,
            "population_count": sample.population,
            "sample_count": len(rows["confidence"]),
            "maximum_samples": maximum_calibration_samples,
        },
    }


@dataclass(frozen=True, slots=True)
class ConfidenceCalibration:
    temperature: float
    bias: float
    brier_score: float
    expected_calibration_error: float
    sample_count: int
    schema_version: str = CALIBRATION_SCHEMA_VERSION
    bins: int = 15
    checkpoint_sha256: str | None = None
    manifest_sha256: str | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("Calibration temperature must be finite and positive.")
        if not math.isfinite(self.bias) or self.bins < 1 or self.sample_count < 2:
            raise ValueError("Invalid calibration bias, bin count, or sample count.")


def _calibration_data(confidence: Tensor, improved: Tensor) -> tuple[Tensor, Tensor]:
    confidence = confidence.detach().to(device="cpu", dtype=torch.float32).flatten()
    improved = improved.detach().to(device="cpu", dtype=torch.float32).flatten()
    if confidence.shape != improved.shape or confidence.numel() < 2:
        raise ValueError("Calibration requires at least two paired confidence labels.")
    if not ((confidence >= 0) & (confidence <= 1)).all():
        raise ValueError("Confidence must lie in [0,1].")
    if not ((improved == 0) | (improved == 1)).all():
        raise ValueError("Calibration requires binary improvement labels.")
    return torch.logit(confidence, eps=1e-5), improved


def _reliability(probability: Tensor, improved: Tensor, bins: int) -> tuple[float, float]:
    residual = (probability - improved).double()
    bin_id = (probability * bins).long().clamp_max(bins - 1)
    totals = torch.bincount(bin_id, weights=residual, minlength=bins)
    return float(residual.square().mean()), float(totals.abs().sum() / residual.numel())


def fit_confidence_calibration(
    confidence: Tensor,
    improved: Tensor,
    *,
    bins: int = 15,
) -> ConfidenceCalibration:
    if bins < 1:
        raise ValueError("Calibration requires at least one bin.")
    logits, improved = _calibration_data(confidence, improved)
    log_temperature = torch.zeros((), requires_grad=True)
    bias = torch.zeros((), requires_grad=True)
    optimizer = torch.optim.LBFGS(
        (log_temperature, bias),
        lr=0.25,
        max_iter=50,
        line_search_fn="strong_wolfe",
    )

    def closure() -> Tensor:
        optimizer.zero_grad()
        scaled_logits = logits / log_temperature.exp().clamp_min(1e-3) + bias
        loss = torch.nn.functional.binary_cross_entropy_with_logits(scaled_logits, improved)
        loss.backward()
        return loss

    optimizer.step(closure)
    temperature = log_temperature.detach().exp().clamp_min(1e-3)
    calibrated = torch.sigmoid(logits / temperature + bias.detach())
    brier, ece = _reliability(calibrated, improved, bins)
    return ConfidenceCalibration(
        temperature=float(temperature),
        bias=float(bias.detach()),
        brier_score=brier,
        expected_calibration_error=ece,
        sample_count=improved.numel(),
        bins=bins,
    )


def _report_identity(report: Mapping[str, Any], field: str) -> str | None:
    value = report.get(field)
    return value if isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) else None


def _confidence_rows(report: Mapping[str, Any]) -> tuple[Tensor, Tensor]:
    rows = report.get("calibration_rows")
    if not isinstance(rows, Mapping) or not {"confidence", "improved"} <= rows.keys():
        raise ValueError("Evaluation report is missing paired confidence rows.")
    return torch.as_tensor(rows["confidence"]), torch.as_tensor(rows["improved"])


def fit_evaluation_calibration(report: Mapping[str, Any]) -> ConfidenceCalibration:
    """Fit only on the reserved calibration split and bind the fit to its inputs."""
    if report.get("schema_version") != EVALUATION_SCHEMA_VERSION:
        raise ValueError("Confidence calibration requires a current evaluation report.")
    if report.get("split") != "calibration":
        raise ValueError("Confidence fitting requires the calibration split.")
    checkpoint = _report_identity(report, "checkpoint_sha256")
    manifest = _report_identity(report, "manifest_sha256")
    if checkpoint is None or manifest is None:
        raise ValueError("Calibration requires checkpoint and manifest SHA-256 identities.")
    return replace(
        fit_confidence_calibration(*_confidence_rows(report)),
        checkpoint_sha256=checkpoint,
        manifest_sha256=manifest,
    )


@dataclass(frozen=True, slots=True)
class PromotionThresholds:
    minimum_temporal_improvement: float = 0.05
    maximum_metric_log_regression: float = 0.01
    maximum_boundary_regression: float = 0.01
    maximum_calibration_ece: float = 0.1


def check_checkpoint_promotion(
    evaluation: Mapping[str, Any],
    calibration: ConfidenceCalibration,
    *,
    thresholds: PromotionThresholds | None = None,
    analytic_passed: bool,
    smoke_passed: bool,
) -> dict[str, Any]:
    cfg = thresholds or PromotionThresholds()
    checkpoint_sha256 = _report_identity(evaluation, "checkpoint_sha256")
    manifest_sha256 = _report_identity(evaluation, "manifest_sha256")
    validation_brier = validation_ece = None
    if evaluation.get("split") == "validation" and evaluation.get("calibration_rows") is not None:
        logits, improved = _calibration_data(*_confidence_rows(evaluation))
        probability = torch.sigmoid(logits / calibration.temperature + calibration.bias)
        validation_brier, validation_ece = _reliability(probability, improved, calibration.bins)
    methods = evaluation.get("methods", {})
    temporal = "motion_compensated_temporal_gradient_mae"
    metric = "metric_log_mae"
    boundary = "boundary_gradient_mae"

    def valid_scores(name: str) -> bool:
        scores = methods.get(name)
        if not isinstance(scores, Mapping):
            return False
        values = (scores.get(field) for field in (temporal, metric, boundary))
        return all(isinstance(v, (int, float)) and math.isfinite(v) and v >= 0 for v in values)

    matrix_complete = all(valid_scores(name) for name in (*_BASELINES, "stabilizer"))
    best_baseline_name = temporal_improvement = metric_regression = boundary_regression = None
    if matrix_complete:
        raw, stabilizer = methods["raw_depth_pro"], methods["stabilizer"]
        eligible = [
            name
            for name in _BASELINES
            if methods[name][metric] - raw[metric] <= cfg.maximum_metric_log_regression
            and methods[name][boundary] - raw[boundary] <= cfg.maximum_boundary_regression
        ]
        if eligible:
            best_baseline_name = min(eligible, key=lambda name: methods[name][temporal])
            temporal_improvement = relative_error_reduction(
                methods[best_baseline_name][temporal], stabilizer[temporal]
            )
        metric_regression = stabilizer[metric] - raw[metric]
        boundary_regression = stabilizer[boundary] - raw[boundary]
    checks = {
        "evaluation_schema": evaluation.get("schema_version") == EVALUATION_SCHEMA_VERSION,
        "validation_split": evaluation.get("split") == "validation",
        "calibration_schema": calibration.schema_version == CALIBRATION_SCHEMA_VERSION,
        "checkpoint_identity": checkpoint_sha256 is not None
        and checkpoint_sha256 == calibration.checkpoint_sha256,
        "manifest_identity": manifest_sha256 is not None
        and manifest_sha256 == calibration.manifest_sha256,
        "baseline_matrix": matrix_complete,
        "analytic": analytic_passed,
        "one_batch_resume_smoke": smoke_passed,
        "temporal_improvement": (
            temporal_improvement is not None
            and temporal_improvement > 0
            and temporal_improvement >= cfg.minimum_temporal_improvement
        ),
        "metric_regression": (
            metric_regression is not None and metric_regression <= cfg.maximum_metric_log_regression
        ),
        "boundary_regression": (
            boundary_regression is not None
            and boundary_regression <= cfg.maximum_boundary_regression
        ),
        "confidence_calibration": (
            validation_ece is not None and validation_ece <= cfg.maximum_calibration_ece
        ),
    }
    return {
        "schema_version": PROMOTION_SCHEMA_VERSION,
        "checkpoint_sha256": checkpoint_sha256,
        "decision": "promote" if all(checks.values()) else "reject",
        "checks": checks,
        "measurements": {
            "temporal_improvement": temporal_improvement,
            "metric_log_regression": metric_regression,
            "boundary_regression": boundary_regression,
            "calibration_ece": validation_ece,
            "validation_brier_score": validation_brier,
            "best_temporal_baseline": best_baseline_name,
        },
        "thresholds": asdict(cfg),
    }


def load_calibration(path: Path) -> ConfidenceCalibration:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("schema_version") != CALIBRATION_SCHEMA_VERSION:
        raise ValueError("Incompatible confidence calibration schema.")
    return ConfidenceCalibration(**payload)


__all__ = [
    "CALIBRATION_SCHEMA_VERSION",
    "EVALUATION_SCHEMA_VERSION",
    "PROMOTION_SCHEMA_VERSION",
    "PRIOR_CALIBRATION_SCHEMA_VERSION",
    "PRIOR_VALIDATION_SCHEMA_VERSION",
    "ConfidenceCalibration",
    "PromotionThresholds",
    "TemporalPriorSelectionConfig",
    "calibrate_temporal_prior_blend",
    "check_checkpoint_promotion",
    "evaluate_depth_methods",
    "evaluate_temporal_prior_blends",
    "fit_confidence_calibration",
    "fit_evaluation_calibration",
    "load_calibration",
    "validate_locked_temporal_prior_blend",
]
