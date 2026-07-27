"""Deterministic analytic overfit and one-batch resume gates."""

from __future__ import annotations

import json
import tempfile
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from tqdm import tqdm

from .losses import (
    TemporalDepthLossConfig,
    motion_compensated_temporal_gradient_loss,
    supervised_stabilizer_losses,
    temporal_improvement_confidence_terms,
    temporal_prior_improvement_terms,
)
from .model import (
    TemporalDepthBatch,
    TemporalDepthOutput,
    TemporalDepthStabilizer,
    TemporalDepthStabilizerConfig,
)
from .training import StabilizerTrainingConfig, train_stabilizer

ANALYTIC_REPORT_SCHEMA_VERSION = "temporal-depth-analytic-overfit-v5"


@dataclass(frozen=True, slots=True)
class AnalyticOverfitConfig:
    model: TemporalDepthStabilizerConfig = TemporalDepthStabilizerConfig(
        channels=(8, 12, 16),
        attention_samples=3,
    )
    steps: int = 500
    learning_rate: float = 2e-3
    batch_size: int = 7
    height: int = 32
    width: int = 48
    flicker_amplitude_log: float = 0.12
    true_motion_m_per_frame: float = 0.025
    minimum_flicker_reduction: float = 0.5
    minimum_prior_temporal_improvement: float = 0.05
    maximum_log_depth_mae: float = 0.03
    seed: int = 7
    device: str = "cuda:0"
    amp_dtype: str = "bfloat16"

    def __post_init__(self) -> None:
        if self.steps < 1 or self.batch_size < 3:
            raise ValueError("steps and batch_size must be positive.")
        if self.height < 32 or self.width < 32:
            raise ValueError("Analytic frames must be at least 32x32.")
        if not 0 < self.minimum_flicker_reduction < 1:
            raise ValueError("minimum_flicker_reduction must lie in (0,1).")
        if not 0 <= self.minimum_prior_temporal_improvement < 1:
            raise ValueError(
                "minimum_prior_temporal_improvement must lie in [0,1)."
            )


def _analytic_batch(config: AnalyticOverfitConfig, device: torch.device) -> tuple[
    TemporalDepthBatch,
    Tensor,
    Tensor,
]:
    torch.manual_seed(config.seed)
    time = config.model.window_size
    target = time // 2
    y, x = torch.meshgrid(
        torch.linspace(0, 1, config.height),
        torch.linspace(0, 1, config.width),
        indexing="ij",
    )
    base = 1.5 + 1.0 * x + 0.2 * y
    thin = (x > 0.46) & (x < 0.52)
    base = torch.where(thin, torch.full_like(base, 0.9), base)
    rgb_windows = []
    raw_windows = []
    gt_windows = []
    for sample in range(config.batch_size):
        rgb_frames = []
        raw_frames = []
        gt_frames = []
        for slot in range(time):
            global_frame = sample + slot - target
            gt = base + config.true_motion_m_per_frame * global_frame
            phase = -1.0 if global_frame % 2 else 1.0
            spatial_noise = phase * config.flicker_amplitude_log * (
                0.75 + 0.25 * torch.sin(6 * torch.pi * x)
            )
            raw = gt * torch.exp(spatial_noise)
            normalized = ((gt - 0.8) / 2.2).clamp(0, 1)
            rgb = torch.stack(
                (
                    normalized,
                    (0.7 * normalized + 0.3 * thin.float()).clamp(0, 1),
                    (1 - normalized).clamp(0, 1),
                )
            )
            rgb_frames.append(rgb)
            raw_frames.append(raw)
            gt_frames.append(gt)
        rgb_windows.append(torch.stack(rgb_frames))
        raw_windows.append(torch.stack(raw_frames))
        gt_windows.append(torch.stack(gt_frames))
    rgb = torch.stack(rgb_windows).to(device)
    raw = torch.stack(raw_windows).to(device)
    ground_truth = torch.stack(gt_windows).to(device)
    valid = torch.ones_like(raw, dtype=torch.bool)
    flow = torch.zeros(
        (config.batch_size, time, 2, config.height, config.width),
        device=device,
    )
    correspondence_valid = torch.ones_like(raw, dtype=torch.bool)
    correspondence_valid[:, target] = False
    return (
        TemporalDepthBatch(
            rgb=rgb,
            raw_depth_m=raw,
            raw_depth_valid=valid,
            flow_target_to_frame=flow,
            correspondence_valid=correspondence_valid,
            correspondence_confidence=torch.ones_like(raw),
            context_frame_valid=torch.ones(
                (config.batch_size, time),
                dtype=torch.bool,
                device=device,
            ),
        ),
        ground_truth,
        valid,
    )


def _slice_output(
    output: TemporalDepthOutput,
    frame_slice: slice,
) -> TemporalDepthOutput:
    return TemporalDepthOutput(
        depth_m=output.depth_m[frame_slice],
        valid=output.valid[frame_slice],
        prior_depth_m=output.prior_depth_m[frame_slice],
        prior_blend_weight=output.prior_blend_weight[frame_slice],
        log_inverse_depth_correction=output.log_inverse_depth_correction[frame_slice],
        learned_log_inverse_depth_residual=(
            output.learned_log_inverse_depth_residual[frame_slice]
        ),
        correction_confidence=output.correction_confidence[frame_slice],
        temporal_support=output.temporal_support[frame_slice],
    )


def load_compatible_analytic_report(
    path: Path,
    config: AnalyticOverfitConfig,
) -> dict[str, Any]:
    """Load a passed analytic gate only when its complete configuration matches."""

    report = json.loads(Path(path).read_text(encoding="utf-8"))
    if report.get("schema_version") != ANALYTIC_REPORT_SCHEMA_VERSION:
        raise ValueError("Reusable analytic report has an incompatible schema.")
    expected_config = json.loads(json.dumps(asdict(config), default=str))
    if report.get("config") != expected_config:
        raise ValueError("Reusable analytic report configuration does not match.")
    if report.get("passed") is not True:
        raise ValueError("Reusable analytic report did not pass.")
    return report


def run_analytic_overfit(
    config: AnalyticOverfitConfig,
    *,
    enforce: bool = True,
    show_progress: bool = True,
    progress_position: int = 0,
    leave_progress: bool = True,
) -> dict[str, Any]:
    device = torch.device(config.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA analytic gate requested without CUDA.")
    batch, ground_truth, ground_truth_valid = _analytic_batch(config, device)
    model = TemporalDepthStabilizer(config.model).to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    target = config.model.target_index
    loss_config = TemporalDepthLossConfig(
        raw_anchor_weight=0.002,
        correction_regularization_weight=0.001,
        correction_bound_weight=0.001,
        maximum_log_inverse_depth_correction=(
            config.model.maximum_log_inverse_depth_correction
        ),
    )
    amp_dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[config.amp_dtype]
    autocast_enabled = device.type == "cuda" and config.amp_dtype != "float32"
    progress = tqdm(
        range(config.steps),
        desc="Analytic flicker overfit",
        unit="step",
        dynamic_ncols=True,
        mininterval=0.2,
        disable=not show_progress,
        position=progress_position,
        leave=leave_progress,
    )
    metric_interval = max(config.steps // 100, 1)
    for step in progress:
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=device.type,
            dtype=amp_dtype,
            enabled=autocast_enabled,
        ):
            output = model(batch)
            losses = supervised_stabilizer_losses(
                output,
                raw_depth_m=batch.raw_depth_m[:, target],
                ground_truth_depth_m=ground_truth[:, target],
                ground_truth_valid=ground_truth_valid[:, target],
                config=loss_config,
            )
            temporal = motion_compensated_temporal_gradient_loss(
                target_depth_m=output.depth_m[:-1],
                neighbor_depth_m=output.depth_m[1:],
                target_ground_truth_m=ground_truth[:-1, target],
                neighbor_ground_truth_m=ground_truth[1:, target],
                flow_target_to_neighbor=batch.flow_target_to_frame[
                    :-1,
                    target + 1,
                ],
                correspondence_valid=batch.correspondence_valid[
                    :-1,
                    target + 1,
                ],
                correspondence_confidence=batch.correspondence_confidence[
                    :-1,
                    target + 1,
                ],
                target_valid=output.valid[:-1],
                neighbor_valid=output.valid[1:],
                target_ground_truth_valid=ground_truth_valid[:-1, target],
                neighbor_ground_truth_valid=ground_truth_valid[1:, target],
            )
            temporal_confidence = temporal_improvement_confidence_terms(
                target_output=_slice_output(output, slice(None, -1)),
                neighbor_output=_slice_output(output, slice(1, None)),
                target_reference_depth_m=output.prior_depth_m[:-1],
                neighbor_reference_depth_m=output.prior_depth_m[1:],
                target_ground_truth_m=ground_truth[:-1, target],
                neighbor_ground_truth_m=ground_truth[1:, target],
                flow_target_to_neighbor=batch.flow_target_to_frame[
                    :-1,
                    target + 1,
                ],
                correspondence_valid=batch.correspondence_valid[
                    :-1,
                    target + 1,
                ],
                correspondence_confidence=batch.correspondence_confidence[
                    :-1,
                    target + 1,
                ],
                target_reference_valid=output.valid[:-1],
                neighbor_reference_valid=output.valid[1:],
                target_ground_truth_valid=ground_truth_valid[:-1, target],
                neighbor_ground_truth_valid=ground_truth_valid[1:, target],
                improvement_temperature=(
                    loss_config.confidence_improvement_temperature
                ),
            )
            prior_improvement = temporal_prior_improvement_terms(
                target_output=_slice_output(output, slice(None, -1)),
                neighbor_output=_slice_output(output, slice(1, None)),
                target_ground_truth_m=ground_truth[:-1, target],
                neighbor_ground_truth_m=ground_truth[1:, target],
                flow_target_to_neighbor=batch.flow_target_to_frame[
                    :-1,
                    target + 1,
                ],
                correspondence_valid=batch.correspondence_valid[
                    :-1,
                    target + 1,
                ],
                correspondence_confidence=batch.correspondence_confidence[
                    :-1,
                    target + 1,
                ],
                target_ground_truth_valid=ground_truth_valid[:-1, target],
                neighbor_ground_truth_valid=ground_truth_valid[1:, target],
                minimum_relative_improvement=0.05,
            )
            losses["total"] = (
                losses["total"]
                + temporal
                + 8 * prior_improvement["temporal_prior_improvement"]
                + loss_config.temporal_confidence_brier_weight
                * temporal_confidence["temporal_confidence_brier"]
            )
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if (step + 1) % metric_interval == 0 or step + 1 == config.steps:
            progress.set_postfix(
                loss=f"{float(losses['total'].detach()):.5f}",
                refresh=False,
            )
    model.eval()
    with torch.inference_mode():
        output = model(batch)
    gt_target = ground_truth[:, target]
    raw_residual = batch.raw_depth_m[:, target].log() - gt_target.log()
    refined_residual = output.depth_m.log() - gt_target.log()
    refined_temporal_objective = motion_compensated_temporal_gradient_loss(
        target_depth_m=output.depth_m[:-1],
        neighbor_depth_m=output.depth_m[1:],
        target_ground_truth_m=ground_truth[:-1, target],
        neighbor_ground_truth_m=ground_truth[1:, target],
        flow_target_to_neighbor=batch.flow_target_to_frame[:-1, target + 1],
        correspondence_valid=batch.correspondence_valid[:-1, target + 1],
        correspondence_confidence=batch.correspondence_confidence[:-1, target + 1],
        target_valid=output.valid[:-1],
        neighbor_valid=output.valid[1:],
        target_ground_truth_valid=ground_truth_valid[:-1, target],
        neighbor_ground_truth_valid=ground_truth_valid[1:, target],
    )
    prior_temporal_objective = motion_compensated_temporal_gradient_loss(
        target_depth_m=output.prior_depth_m[:-1],
        neighbor_depth_m=output.prior_depth_m[1:],
        target_ground_truth_m=ground_truth[:-1, target],
        neighbor_ground_truth_m=ground_truth[1:, target],
        flow_target_to_neighbor=batch.flow_target_to_frame[:-1, target + 1],
        correspondence_valid=batch.correspondence_valid[:-1, target + 1],
        correspondence_confidence=batch.correspondence_confidence[:-1, target + 1],
        target_valid=output.valid[:-1],
        neighbor_valid=output.valid[1:],
        target_ground_truth_valid=ground_truth_valid[:-1, target],
        neighbor_ground_truth_valid=ground_truth_valid[1:, target],
    )
    prior_temporal_improvement = 1 - float(
        refined_temporal_objective
    ) / max(float(prior_temporal_objective), 1e-8)
    raw_flicker = float(raw_residual.std(dim=0).mean())
    refined_flicker = float(refined_residual.std(dim=0).mean())
    log_depth_mae = float(refined_residual.abs().mean())
    flicker_reduction = 1 - refined_flicker / max(raw_flicker, 1e-8)
    passed = (
        flicker_reduction >= config.minimum_flicker_reduction
        and prior_temporal_improvement
        >= config.minimum_prior_temporal_improvement
        and log_depth_mae <= config.maximum_log_depth_mae
    )
    report = {
        "schema_version": ANALYTIC_REPORT_SCHEMA_VERSION,
        "config": asdict(config),
        "raw_flicker": raw_flicker,
        "refined_flicker": refined_flicker,
        "refined_to_refined_temporal_objective": float(
            refined_temporal_objective
        ),
        "prior_temporal_objective": float(prior_temporal_objective),
        "prior_temporal_improvement": prior_temporal_improvement,
        "flicker_reduction": flicker_reduction,
        "log_depth_mae": log_depth_mae,
        "passed": passed,
    }
    if enforce and not passed:
        raise RuntimeError(f"Analytic overfit gate failed: {json.dumps(report, default=str)}")
    return report


def run_one_batch_resume_smoke(
    config: StabilizerTrainingConfig,
    *,
    progress_position: int = 0,
    leave_progress: bool = True,
) -> dict[str, Any]:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="resume-smoke-",
        dir=config.output_dir,
    ) as temporary:
        smoke = replace(
            config,
            output_dir=Path(temporary),
            epochs=max(config.epochs, 2),
            maximum_steps=2,
            checkpoint_every_steps=1,
        )
        smoke_device = torch.device(smoke.device)
        measure_accelerator_memory = (
            smoke_device.type == "cuda" and torch.cuda.is_available()
        )
        device_index = 0
        if measure_accelerator_memory:
            device_index = (
                smoke_device.index
                if smoke_device.index is not None
                else torch.cuda.current_device()
            )
            torch.accelerator.memory.reset_peak_memory_stats(device_index)
        first = train_stabilizer(
            smoke,
            resume=False,
            stop_after_steps=1,
            progress_position=progress_position,
            leave_progress=leave_progress,
        )
        second = train_stabilizer(
            smoke,
            resume=True,
            progress_position=progress_position,
            leave_progress=leave_progress,
        )
        peak_memory = (
            torch.accelerator.memory.max_memory_allocated(device_index)
            if measure_accelerator_memory
            else 0
        )
        if first["global_step"] != 1 or second["global_step"] != 2:
            raise RuntimeError("One-batch resume smoke did not advance exactly one resumed step.")
        return {
            "schema_version": "temporal-depth-one-batch-smoke-v2",
            "first_step": first["global_step"],
            "resumed_step": second["global_step"],
            "peak_memory_bytes": peak_memory,
            "passed": True,
        }


__all__ = [
    "ANALYTIC_REPORT_SCHEMA_VERSION",
    "AnalyticOverfitConfig",
    "load_compatible_analytic_report",
    "run_analytic_overfit",
    "run_one_batch_resume_smoke",
]
