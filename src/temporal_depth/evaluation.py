"""Locked baseline evaluation, confidence calibration, and checkpoint promotion."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch import Tensor
from torch.utils.data import DataLoader
from tqdm import tqdm

from .correspondence import sample_with_flow
from .dataset import (
    TemporalTrainingBatch,
    TemporalWindowDataset,
    collate_temporal_windows,
)
from .model import TemporalDepthStabilizer
from .prior import CalibratedTemporalDepthPriorConfig, build_temporal_depth_prior

EVALUATION_SCHEMA_VERSION = "temporal-depth-evaluation-v6"
CALIBRATION_SCHEMA_VERSION = "temporal-depth-calibration-v1"
PROMOTION_SCHEMA_VERSION = "temporal-depth-promotion-v6"
PRIOR_CALIBRATION_SCHEMA_VERSION = "temporal-depth-prior-calibration-v3"
PRIOR_VALIDATION_SCHEMA_VERSION = "temporal-depth-prior-validation-v3"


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


def _robust_flow_prediction(
    batch: TemporalTrainingBatch,
    target: int,
    config: CalibratedTemporalDepthPriorConfig,
) -> Tensor:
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
    ).depth_m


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
            & torch.isfinite(prediction)
            & torch.isfinite(target)
            & (prediction >= self.minimum_depth_m)
            & (prediction <= self.maximum_depth_m)
            & (target >= self.minimum_depth_m)
            & (target <= self.maximum_depth_m)
        )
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
        return {
            "metric_log_mae": self.absolute_log_error / max(self.valid_pixels, 1),
            "metric_relative_mae": self.relative_error / max(self.valid_pixels, 1),
            "boundary_gradient_mae": self.boundary_error / max(self.boundary_pixels, 1),
            "valid_pixels": self.valid_pixels,
            "boundary_pixels": self.boundary_pixels,
        }


@dataclass(frozen=True, slots=True)
class _PredictionRecord:
    prediction: Tensor
    ground_truth: Tensor
    valid: Tensor
    flow_to_next: Tensor
    correspondence_to_next: Tensor


@dataclass(frozen=True, slots=True)
class _BlendPredictionRecord:
    raw_depth: Tensor
    robust_depth: Tensor
    ground_truth: Tensor
    valid: Tensor
    flow_to_next: Tensor
    correspondence_to_next: Tensor


def _temporal_metric(records: Mapping[tuple[str, int], _PredictionRecord]) -> float:
    error_sum = 0.0
    valid_count = 0
    for (sequence_id, frame_index), current in records.items():
        following = records.get((sequence_id, frame_index + 1))
        if following is None:
            continue
        sampled_prediction, in_bounds = sample_with_flow(
            following.prediction[None, None],
            current.flow_to_next[None],
        )
        sampled_gt, gt_in_bounds = sample_with_flow(
            following.ground_truth[None, None],
            current.flow_to_next[None],
        )
        sampled_valid, _ = sample_with_flow(
            following.valid[None, None].float(),
            current.flow_to_next[None],
            mode="nearest",
        )
        valid = (
            current.valid
            & current.correspondence_to_next
            & in_bounds[0]
            & gt_in_bounds[0]
            & sampled_valid[0, 0].bool()
        )
        predicted_change = (
            current.prediction.clamp_min(1e-6).log()
            - sampled_prediction[0, 0].clamp_min(1e-6).log()
        )
        true_change = (
            current.ground_truth.clamp_min(1e-6).log() - sampled_gt[0, 0].clamp_min(1e-6).log()
        )
        error_sum += float((predicted_change - true_change).abs().masked_select(valid).sum())
        valid_count += int(valid.sum())
    return error_sum / max(valid_count, 1)


def _blend_temporal_metrics(
    records: Mapping[tuple[str, int], _BlendPredictionRecord],
    ratios: Sequence[float],
) -> list[float]:
    ratio_tensor = torch.tensor(tuple(ratios), dtype=torch.float32)
    error_sums = torch.zeros_like(ratio_tensor, dtype=torch.float64)
    valid_count = 0
    for (sequence_id, frame_index), current in records.items():
        following = records.get((sequence_id, frame_index + 1))
        if following is None:
            continue
        following_channels = torch.stack(
            (
                following.raw_depth.clamp_min(1e-6).log(),
                following.robust_depth.clamp_min(1e-6).log(),
                following.ground_truth.clamp_min(1e-6).log(),
            ),
            dim=0,
        )
        sampled, in_bounds = sample_with_flow(
            following_channels[None],
            current.flow_to_next[None],
        )
        sampled_valid, _ = sample_with_flow(
            following.valid[None, None].float(),
            current.flow_to_next[None],
            mode="nearest",
        )
        valid = (
            current.valid
            & current.correspondence_to_next
            & in_bounds[0]
            & sampled_valid[0, 0].bool()
        )
        if not valid.any():
            continue
        current_raw = current.raw_depth.clamp_min(1e-6).log()
        current_robust = current.robust_depth.clamp_min(1e-6).log()
        current_gt = current.ground_truth.clamp_min(1e-6).log()
        raw_change = current_raw - sampled[0, 0]
        robust_change = current_robust - sampled[0, 1]
        true_change = current_gt - sampled[0, 2]
        alpha = ratio_tensor.to(raw_change.device)[:, None, None]
        predicted_change = torch.lerp(
            raw_change.unsqueeze(0),
            robust_change.unsqueeze(0),
            alpha,
        )
        errors = (predicted_change - true_change).abs()
        selected = errors[:, valid]
        error_sums += selected.double().sum(dim=1).cpu()
        valid_count += int(valid.sum())
    return (error_sums / max(valid_count, 1)).tolist()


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
    records: dict[tuple[str, int], _BlendPredictionRecord] = {}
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
            robust_prediction = _robust_flow_prediction(batch, target, prior_config)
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
            accumulator.add(prediction, ground_truth, valid)
        for sample_index, sequence_id in enumerate(batch.sequence_ids):
            frame_index = int(batch.target_frame_indices[sample_index])
            records[(sequence_id, frame_index)] = _BlendPredictionRecord(
                raw_depth=raw_prediction[sample_index].float().cpu(),
                robust_depth=robust_prediction[sample_index].float().cpu(),
                ground_truth=ground_truth[sample_index].float().cpu(),
                valid=valid[sample_index].cpu(),
                flow_to_next=batch.model.flow_target_to_frame[
                    sample_index,
                    target + 1,
                ]
                .float()
                .cpu(),
                correspondence_to_next=batch.model.correspondence_valid[
                    sample_index,
                    target + 1,
                ].cpu(),
            )
    temporal = _blend_temporal_metrics(records, canonical_ratios)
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
    temporal_improvement = 1 - float(selected["motion_compensated_temporal_gradient_mae"]) / max(
        float(raw["motion_compensated_temporal_gradient_mae"]), 1e-8
    )
    passed = temporal_improvement >= cfg.minimum_calibration_temporal_improvement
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
    temporal_improvement = 1 - float(selected["motion_compensated_temporal_gradient_mae"]) / max(
        float(raw["motion_compensated_temporal_gradient_mae"]), 1e-8
    )
    checks = {
        "temporal_improvement": (
            temporal_improvement >= cfg.minimum_validation_temporal_improvement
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
    names = (
        "raw_depth_pro",
        "ema",
        "flow_robust",
        "temporal_prior",
        "stabilizer",
    )
    accumulators = {
        name: _MetricAccumulator(
            minimum_depth_m=model.config.minimum_depth_m,
            maximum_depth_m=model.config.maximum_depth_m,
        )
        for name in names
    }
    records: dict[str, dict[tuple[str, int], _PredictionRecord]] = {name: {} for name in names}
    confidence_values = []
    improvement_values = []
    calibration_population = 0
    calibration_quota = math.ceil(maximum_calibration_samples / max(len(loader), 1))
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
            predictions = {
                "raw_depth_pro": _raw_prediction(batch, target),
                "ema": _ema_prediction(batch, target),
                "flow_robust": _robust_flow_prediction(batch, target, prior_config),
                "temporal_prior": output.prior_depth_m,
                "stabilizer": output.depth_m,
            }
        ground_truth = batch.ground_truth_depth_m[:, target]
        valid = batch.ground_truth_valid[:, target] & output.valid
        reference_error = (
            predictions["temporal_prior"].clamp_min(1e-6).log() - ground_truth.clamp_min(1e-6).log()
        ).abs()
        refined_error = (
            output.depth_m.clamp_min(1e-6).log() - ground_truth.clamp_min(1e-6).log()
        ).abs()
        batch_confidence = output.correction_confidence.masked_select(valid).float().cpu()
        batch_improvement = (refined_error < reference_error).masked_select(valid).float().cpu()
        calibration_population += batch_confidence.numel()
        if batch_confidence.numel() > calibration_quota:
            selected = (
                torch.linspace(
                    0,
                    batch_confidence.numel() - 1,
                    calibration_quota,
                    dtype=torch.float64,
                )
                .round()
                .long()
            )
            batch_confidence = batch_confidence[selected]
            batch_improvement = batch_improvement[selected]
        confidence_values.append(batch_confidence)
        improvement_values.append(batch_improvement)
        for method, prediction in predictions.items():
            accumulators[method].add(prediction, ground_truth, valid)
            for sample_index, sequence_id in enumerate(batch.sequence_ids):
                frame_index = int(batch.target_frame_indices[sample_index])
                records[method][(sequence_id, frame_index)] = _PredictionRecord(
                    prediction=prediction[sample_index].float().cpu(),
                    ground_truth=ground_truth[sample_index].float().cpu(),
                    valid=valid[sample_index].cpu(),
                    flow_to_next=batch.model.flow_target_to_frame[
                        sample_index,
                        target + 1,
                    ]
                    .float()
                    .cpu(),
                    correspondence_to_next=batch.model.correspondence_valid[
                        sample_index,
                        target + 1,
                    ].cpu(),
                )
    methods = {}
    for name in names:
        methods[name] = {
            **accumulators[name].result(),
            "motion_compensated_temporal_gradient_mae": _temporal_metric(records[name]),
        }
    confidence = torch.cat(confidence_values) if confidence_values else torch.empty(0)
    improvement = torch.cat(improvement_values) if improvement_values else torch.empty(0)
    confidence = confidence[:maximum_calibration_samples]
    improvement = improvement[:maximum_calibration_samples]
    return {
        "schema_version": EVALUATION_SCHEMA_VERSION,
        "sample_count": len(dataset),
        "prior_config": asdict(prior_config),
        "methods": methods,
        "calibration_rows": {
            "confidence": confidence.tolist(),
            "improved": improvement.tolist(),
        },
        "calibration_sampling": {
            "strategy": "deterministic-even-per-batch",
            "population_count": calibration_population,
            "sample_count": confidence.numel(),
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


def _calibrated_probability(confidence: Tensor, temperature: Tensor, bias: Tensor) -> Tensor:
    logits = torch.logit(confidence.clamp(1e-5, 1 - 1e-5))
    return torch.sigmoid(logits / temperature.clamp_min(1e-3) + bias)


def fit_confidence_calibration(
    confidence: Tensor,
    improved: Tensor,
    *,
    bins: int = 15,
) -> ConfidenceCalibration:
    confidence = confidence.detach().float().flatten()
    improved = improved.detach().float().flatten()
    if confidence.shape != improved.shape or confidence.numel() < 2:
        raise ValueError("Calibration requires at least two paired confidence labels.")
    if torch.any((confidence < 0) | (confidence > 1)):
        raise ValueError("Confidence must lie in [0,1].")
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
        probability = _calibrated_probability(
            confidence,
            log_temperature.exp(),
            bias,
        )
        loss = torch.nn.functional.binary_cross_entropy(probability, improved)
        loss.backward()
        return loss

    optimizer.step(closure)
    temperature = log_temperature.detach().exp()
    calibrated = _calibrated_probability(confidence, temperature, bias.detach())
    brier = float((calibrated - improved).square().mean())
    ece = 0.0
    for index in range(bins):
        low = index / bins
        high = (index + 1) / bins
        selected = (calibrated >= low) & (
            calibrated <= high if index == bins - 1 else calibrated < high
        )
        if selected.any():
            ece += float(selected.float().mean()) * abs(
                float(calibrated[selected].mean() - improved[selected].mean())
            )
    return ConfidenceCalibration(
        temperature=float(temperature),
        bias=float(bias.detach()),
        brier_score=brier,
        expected_calibration_error=ece,
        sample_count=confidence.numel(),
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
    checkpoint_sha256 = str(evaluation.get("checkpoint_sha256", ""))
    checkpoint_identity_valid = len(checkpoint_sha256) == 64 and all(
        character in "0123456789abcdef" for character in checkpoint_sha256
    )
    methods = evaluation["methods"]
    raw = methods["raw_depth_pro"]
    stabilizer = methods["stabilizer"]
    candidate_baseline_names = [
        name
        for name in ("raw_depth_pro", "ema", "flow_robust", "temporal_prior")
        if name in methods
    ]
    baseline_names = [
        name
        for name in candidate_baseline_names
        if (
            float(methods[name]["metric_log_mae"]) - float(raw["metric_log_mae"])
            <= cfg.maximum_metric_log_regression
            and float(methods[name]["boundary_gradient_mae"]) - float(raw["boundary_gradient_mae"])
            <= cfg.maximum_boundary_regression
        )
    ]
    if not baseline_names:
        baseline_names = ["raw_depth_pro"]
    best_baseline_name = min(
        baseline_names,
        key=lambda name: float(methods[name]["motion_compensated_temporal_gradient_mae"]),
    )
    baseline_temporal = float(
        methods[best_baseline_name]["motion_compensated_temporal_gradient_mae"]
    )
    stabilizer_temporal = float(stabilizer["motion_compensated_temporal_gradient_mae"])
    temporal_improvement = 1 - stabilizer_temporal / max(baseline_temporal, 1e-8)
    metric_regression = float(stabilizer["metric_log_mae"]) - float(raw["metric_log_mae"])
    boundary_regression = float(stabilizer["boundary_gradient_mae"]) - float(
        raw["boundary_gradient_mae"]
    )
    checks = {
        "checkpoint_identity": checkpoint_identity_valid,
        "analytic": analytic_passed,
        "one_batch_resume_smoke": smoke_passed,
        "temporal_improvement": temporal_improvement >= cfg.minimum_temporal_improvement,
        "metric_regression": metric_regression <= cfg.maximum_metric_log_regression,
        "boundary_regression": (boundary_regression <= cfg.maximum_boundary_regression),
        "confidence_calibration": (
            calibration.expected_calibration_error <= cfg.maximum_calibration_ece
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
            "calibration_ece": calibration.expected_calibration_error,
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
    "load_calibration",
    "validate_locked_temporal_prior_blend",
]
