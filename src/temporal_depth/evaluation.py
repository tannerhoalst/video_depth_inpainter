"""Locked baseline evaluation, confidence calibration, and checkpoint promotion."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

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

EVALUATION_SCHEMA_VERSION = "temporal-depth-evaluation-v1"
CALIBRATION_SCHEMA_VERSION = "temporal-depth-calibration-v1"
PROMOTION_SCHEMA_VERSION = "temporal-depth-promotion-v1"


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


def _robust_flow_prediction(batch: TemporalTrainingBatch, target: int) -> Tensor:
    raw = batch.model.raw_depth_m
    valid = batch.model.raw_depth_valid
    batch_size, time, height, width = raw.shape
    candidates = []
    valid_candidates = []
    for slot in range(time):
        if slot == target:
            candidates.append(_log_inverse(raw[:, slot], valid[:, slot]))
            valid_candidates.append(valid[:, slot])
            continue
        sampled, in_bounds = sample_with_flow(
            _log_inverse(raw[:, slot], valid[:, slot]).unsqueeze(1),
            batch.model.flow_target_to_frame[:, slot],
        )
        sampled_valid, _ = sample_with_flow(
            valid[:, slot].unsqueeze(1).float(),
            batch.model.flow_target_to_frame[:, slot],
            mode="nearest",
        )
        candidate_valid = (
            batch.model.correspondence_valid[:, slot]
            & in_bounds
            & sampled_valid[:, 0].bool()
        )
        candidates.append(sampled[:, 0])
        valid_candidates.append(candidate_valid)
    values = torch.stack(candidates, dim=1)
    evidence_valid = torch.stack(valid_candidates, dim=1)
    values = torch.where(
        evidence_valid,
        values,
        torch.full_like(values, float("nan")),
    )
    median = torch.nanmedian(values, dim=1).values
    target_log = _log_inverse(raw[:, target], valid[:, target])
    median = torch.where(torch.isfinite(median), median, target_log)
    return torch.exp(-median).reshape(batch_size, height, width)


@dataclass(slots=True)
class _MetricAccumulator:
    absolute_log_error: float = 0
    relative_error: float = 0
    boundary_error: float = 0
    valid_pixels: int = 0
    boundary_pixels: int = 0

    def add(self, prediction: Tensor, target: Tensor, valid: Tensor) -> None:
        canonical = valid & torch.isfinite(prediction) & (prediction > 0)
        log_error = (prediction.clamp_min(1e-6).log() - target.clamp_min(1e-6).log()).abs()
        self.absolute_log_error += float(log_error.masked_select(canonical).sum())
        relative = (prediction - target).abs() / target.clamp_min(1e-6)
        self.relative_error += float(relative.masked_select(canonical).sum())
        self.valid_pixels += int(canonical.sum())
        pred_dx = prediction[..., 1:] - prediction[..., :-1]
        target_dx = target[..., 1:] - target[..., :-1]
        pred_dy = prediction[..., 1:, :] - prediction[..., :-1, :]
        target_dy = target[..., 1:, :] - target[..., :-1, :]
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
            current.ground_truth.clamp_min(1e-6).log()
            - sampled_gt[0, 0].clamp_min(1e-6).log()
        )
        error_sum += float((predicted_change - true_change).abs().masked_select(valid).sum())
        valid_count += int(valid.sum())
    return error_sum / max(valid_count, 1)


def evaluate_depth_methods(
    model: TemporalDepthStabilizer,
    dataset: TemporalWindowDataset,
    *,
    device: torch.device | str,
    batch_size: int = 1,
    description: str = "Temporal-depth evaluation",
    show_progress: bool = True,
) -> dict[str, Any]:
    model = model.to(device).eval()
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_temporal_windows,
    )
    names = ("raw_depth_pro", "ema", "flow_robust", "stabilizer")
    accumulators = {name: _MetricAccumulator() for name in names}
    records: dict[str, dict[tuple[str, int], _PredictionRecord]] = {
        name: {} for name in names
    }
    confidence_values = []
    improvement_values = []
    target = model.config.target_index
    for raw_batch in tqdm(
        loader,
        total=len(loader),
        desc=description,
        unit="batch",
        dynamic_ncols=True,
        mininterval=0.2,
        disable=not show_progress,
    ):
        batch = raw_batch.to(device)
        with torch.inference_mode():
            output = model(batch.model)
            predictions = {
                "raw_depth_pro": _raw_prediction(batch, target),
                "ema": _ema_prediction(batch, target),
                "flow_robust": _robust_flow_prediction(batch, target),
                "stabilizer": output.depth_m,
            }
        ground_truth = batch.ground_truth_depth_m[:, target]
        valid = batch.ground_truth_valid[:, target] & output.valid
        raw_error = (
            predictions["raw_depth_pro"].clamp_min(1e-6).log()
            - ground_truth.clamp_min(1e-6).log()
        ).abs()
        refined_error = (
            output.depth_m.clamp_min(1e-6).log()
            - ground_truth.clamp_min(1e-6).log()
        ).abs()
        confidence_values.append(output.correction_confidence.masked_select(valid).cpu())
        improvement_values.append((refined_error < raw_error).masked_select(valid).float().cpu())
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
                    ].float().cpu(),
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
    return {
        "schema_version": EVALUATION_SCHEMA_VERSION,
        "sample_count": len(dataset),
        "methods": methods,
        "calibration_rows": {
            "confidence": confidence.tolist(),
            "improved": improvement.tolist(),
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
    checkpoint_identity_valid = (
        len(checkpoint_sha256) == 64
        and all(character in "0123456789abcdef" for character in checkpoint_sha256)
    )
    methods = evaluation["methods"]
    raw = methods["raw_depth_pro"]
    stabilizer = methods["stabilizer"]
    baseline_names = [
        name
        for name in ("raw_depth_pro", "ema", "flow_robust")
        if name in methods
    ]
    best_baseline_name = min(
        baseline_names,
        key=lambda name: float(
            methods[name]["motion_compensated_temporal_gradient_mae"]
        ),
    )
    baseline_temporal = float(
        methods[best_baseline_name]["motion_compensated_temporal_gradient_mae"]
    )
    stabilizer_temporal = float(
        stabilizer["motion_compensated_temporal_gradient_mae"]
    )
    temporal_improvement = 1 - stabilizer_temporal / max(baseline_temporal, 1e-8)
    metric_regression = float(stabilizer["metric_log_mae"]) - float(
        raw["metric_log_mae"]
    )
    boundary_regression = float(stabilizer["boundary_gradient_mae"]) - float(
        raw["boundary_gradient_mae"]
    )
    checks = {
        "checkpoint_identity": checkpoint_identity_valid,
        "analytic": analytic_passed,
        "one_batch_resume_smoke": smoke_passed,
        "temporal_improvement": temporal_improvement >= cfg.minimum_temporal_improvement,
        "metric_regression": metric_regression <= cfg.maximum_metric_log_regression,
        "boundary_regression": (
            boundary_regression <= cfg.maximum_boundary_regression
        ),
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
    "ConfidenceCalibration",
    "PromotionThresholds",
    "check_checkpoint_promotion",
    "evaluate_depth_methods",
    "fit_confidence_calibration",
    "load_calibration",
]
