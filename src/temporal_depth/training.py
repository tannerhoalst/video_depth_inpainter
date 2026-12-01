"""Deterministic single-GPU training for the canonical temporal-depth stabilizer."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shutil
import tempfile
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Iterator, Mapping, TypedDict

import numpy as np
import torch
from filelock import FileLock, Timeout
from torch import Tensor
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Sampler
from tqdm import tqdm

from .artifacts import sha256_file
from .checkpoint import load_stabilizer_checkpoint, save_stabilizer_checkpoint
from .dataset import (
    PairedTemporalTrainingBatch,
    TemporalWindowDataset,
    TemporalWindowDatasetConfig,
    collate_paired_temporal_windows,
)
from .evaluation import (
    EVALUATION_SCHEMA_VERSION,
    PRIOR_CALIBRATION_SCHEMA_VERSION,
    evaluate_depth_methods,
    relative_error_reduction,
)
from .losses import (
    TemporalDepthLossConfig,
    cross_window_consistency_loss,
    motion_compensated_temporal_gradient_terms,
    supervised_stabilizer_losses,
    temporal_improvement_confidence_terms,
    temporal_prior_improvement_terms,
)
from .manifest import load_training_manifest_snapshot
from .model import (
    TemporalDepthBatch,
    TemporalDepthStabilizer,
    TemporalDepthStabilizerConfig,
)
from .prior import CalibratedTemporalDepthPriorConfig

TRAINING_CHECKPOINT_SCHEMA_VERSION = "temporal-depth-training-checkpoint-v10"


def _load_temporal_prior_calibration(path: Path) -> Mapping[str, Any]:
    calibration = json.loads(path.read_text(encoding="utf-8"))
    if (
        calibration.get("schema_version") != PRIOR_CALIBRATION_SCHEMA_VERSION
        or calibration.get("decision") != "pass"
    ):
        raise ValueError("Training requires a passed temporal-prior calibration report.")
    return calibration


def _validate_temporal_prior_calibration(
    calibration: Mapping[str, Any],
    model: TemporalDepthStabilizerConfig,
) -> None:
    expected = asdict(
        CalibratedTemporalDepthPriorConfig(
            window_size=model.window_size,
            blend_ratio=1.0,
            minimum_depth_m=model.minimum_depth_m,
            maximum_depth_m=model.maximum_depth_m,
        )
    )
    if calibration.get("prior_config") != expected:
        raise ValueError(
            "Temporal-prior calibration algorithm configuration disagrees with training."
        )


@dataclass(frozen=True, slots=True)
class StabilizerTrainingConfig:
    manifest: Path
    output_dir: Path
    temporal_prior_calibration: Path | None = None
    model: TemporalDepthStabilizerConfig = TemporalDepthStabilizerConfig()
    losses: TemporalDepthLossConfig = TemporalDepthLossConfig()
    epochs: int = 10
    batch_size: int = 2
    gradient_accumulation_steps: int = 1
    learning_rate: float = 2e-4
    weight_decay: float = 1e-4
    warmup_steps: int = 100
    maximum_steps: int | None = None
    checkpoint_every_steps: int = 250
    validation_every_epochs: int = 1
    maximum_validation_metric_regression: float = 0.01
    maximum_validation_boundary_regression: float = 0.01
    crop_height: int | None = 384
    crop_width: int | None = 512
    cross_window_weight: float = 0.1
    temporal_gradient_weight: float = 0.25
    temporal_prior_improvement_weight: float = 8.0
    minimum_temporal_prior_improvement: float = 0.05
    gradient_clip_norm: float = 1.0
    seed: int = 0
    device: str = "cuda:0"
    amp_dtype: str = "bfloat16"
    num_workers: int = 0

    def __post_init__(self) -> None:
        for name in (
            "epochs",
            "batch_size",
            "gradient_accumulation_steps",
            "checkpoint_every_steps",
            "validation_every_epochs",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive.")
        if self.maximum_steps is not None and self.maximum_steps < 1:
            raise ValueError("maximum_steps must be positive when set.")
        for name in (
            "learning_rate",
            "weight_decay",
            "cross_window_weight",
            "temporal_gradient_weight",
            "temporal_prior_improvement_weight",
            "gradient_clip_norm",
            "maximum_validation_metric_regression",
            "maximum_validation_boundary_regression",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative.")
        if not 0 <= self.minimum_temporal_prior_improvement < 1:
            raise ValueError("minimum_temporal_prior_improvement must lie in [0,1).")
        if self.amp_dtype not in {"bfloat16", "float16", "float32"}:
            raise ValueError("amp_dtype must be bfloat16, float16, or float32.")
        if self.num_workers != 0:
            raise ValueError(
                "Exact mid-epoch resume currently requires num_workers=0; "
                "prefetch would advance sampler state."
            )
        if not math.isclose(
            self.losses.maximum_log_inverse_depth_correction,
            self.model.maximum_log_inverse_depth_correction,
            rel_tol=0,
            abs_tol=1e-12,
        ):
            raise ValueError("Loss and model maximum log inverse-depth corrections must match.")

    @classmethod
    def from_mapping(
        cls,
        payload: Mapping[str, Any],
        *,
        base_dir: Path,
    ) -> StabilizerTrainingConfig:
        known = set(cls.__dataclass_fields__)
        unknown = set(payload) - known
        if unknown:
            raise ValueError(f"Unknown training configuration keys: {sorted(unknown)}.")
        values = dict(payload)
        for name in ("manifest", "output_dir"):
            if name not in values:
                raise ValueError(f"Missing training configuration key: {name}.")
            path = Path(str(values[name]))
            values[name] = path if path.is_absolute() else (base_dir / path).resolve()
        calibration_path: Path | None = None
        if values.get("temporal_prior_calibration") is not None:
            raw_path = Path(str(values["temporal_prior_calibration"]))
            calibration_path = (
                raw_path if raw_path.is_absolute() else (base_dir / raw_path).resolve()
            )
            values["temporal_prior_calibration"] = calibration_path
        model_payload = dict(values.get("model", {}))
        if "channels" in model_payload:
            model_payload["channels"] = tuple(model_payload["channels"])
        if calibration_path is not None:
            calibration = _load_temporal_prior_calibration(calibration_path)
            ratio = float(calibration["selected_blend_ratio"])
            configured = model_payload.get("temporal_prior_blend_ratio", ratio)
            if not math.isclose(float(configured), ratio, rel_tol=0, abs_tol=1e-12):
                raise ValueError("Configured temporal-prior ratio disagrees with calibration.")
            model_payload["temporal_prior_blend_ratio"] = ratio
            model = TemporalDepthStabilizerConfig(**model_payload)
            _validate_temporal_prior_calibration(calibration, model)
            values["model"] = model
        elif "model" in values:
            values["model"] = TemporalDepthStabilizerConfig(**model_payload)
        if "losses" in values:
            values["losses"] = TemporalDepthLossConfig(**dict(values["losses"]))
        return cls(**values)


class StatefulShuffleSampler(Sampler[int]):
    """Deterministic random order with an explicit next-index cursor."""

    def __init__(self, length: int, *, seed: int) -> None:
        if length < 1:
            raise ValueError("Sampler length must be positive.")
        self.length = length
        self.seed = seed
        self.epoch = 0
        self.cursor = 0

    def _order(self) -> list[int]:
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        return torch.randperm(self.length, generator=generator).tolist()

    def __iter__(self) -> Iterator[int]:
        order = self._order()
        while self.cursor < self.length:
            index = order[self.cursor]
            self.cursor += 1
            yield index

    def __len__(self) -> int:
        return self.length - self.cursor

    def next_epoch(self) -> None:
        if self.cursor != self.length:
            raise RuntimeError("Cannot advance an incomplete sampler epoch.")
        self.epoch += 1
        self.cursor = 0

    def state_dict(self) -> dict[str, int]:
        return {
            "length": self.length,
            "seed": self.seed,
            "epoch": self.epoch,
            "cursor": self.cursor,
        }

    def load_state_dict(self, payload: Mapping[str, Any]) -> None:
        if int(payload.get("length", -1)) != self.length:
            raise ValueError("Sampler length changed across resume.")
        if int(payload.get("seed", -1)) != self.seed:
            raise ValueError("Sampler seed changed across resume.")
        epoch = int(payload.get("epoch", -1))
        cursor = int(payload.get("cursor", -1))
        if epoch < 0 or not 0 <= cursor <= self.length:
            raise ValueError("Invalid sampler checkpoint state.")
        self.epoch = epoch
        self.cursor = cursor


def _config_sha256(config: StabilizerTrainingConfig, manifest_sha256: str | None = None) -> str:
    payload = asdict(config)
    # Local-only checkpoints predate the opt-in frame head and share its disabled identity.
    if config.model.frame_correction_start == "zero":
        del payload["model"]["frame_correction_start"]
    if not config.model.frame_correction:
        del payload["model"]["frame_correction"]
    payload["training_schema"] = TRAINING_CHECKPOINT_SCHEMA_VERSION
    payload["manifest"] = str(config.manifest.resolve())
    payload["manifest_sha256"] = manifest_sha256 or sha256_file(config.manifest)
    payload["output_dir"] = str(config.output_dir.resolve())
    if config.temporal_prior_calibration is not None:
        payload["temporal_prior_calibration"] = str(config.temporal_prior_calibration.resolve())
        payload["temporal_prior_calibration_sha256"] = sha256_file(
            config.temporal_prior_calibration
        )
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _numpy_rng_state() -> dict[str, Any]:
    state = np.random.get_state(legacy=True)
    if not isinstance(state, tuple):
        raise ValueError("Training checkpoints require the legacy NumPy MT19937 RNG state.")
    name, keys, position, has_gauss, cached_gaussian = state
    return {
        "name": name,
        "keys": torch.from_numpy(keys.copy()),
        "position": position,
        "has_gauss": has_gauss,
        "cached_gaussian": cached_gaussian,
    }


def _restore_numpy_rng_state(payload: Mapping[str, Any]) -> None:
    keys = payload["keys"]
    if not isinstance(keys, Tensor):
        raise ValueError("NumPy RNG keys must be a tensor.")
    np.random.set_state(
        (
            str(payload["name"]),
            keys.cpu().numpy().astype(np.uint32, copy=False),
            int(payload["position"]),
            int(payload["has_gauss"]),
            float(payload["cached_gaussian"]),
        )
    )


def _rng_state() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": _numpy_rng_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def _restore_rng_state(payload: Mapping[str, Any]) -> None:
    random.setstate(payload["python"])
    _restore_numpy_rng_state(payload["numpy"])
    torch.set_rng_state(payload["torch_cpu"])
    cuda_states = payload.get("torch_cuda", [])
    if torch.cuda.is_available() and cuda_states:
        torch.cuda.set_rng_state_all(cuda_states)


def _atomic_torch_save(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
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
            torch.save(dict(payload), handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _atomic_json_save(path: Path, payload: Mapping[str, Any]) -> None:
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
            json.dump(dict(payload), handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


@dataclass
class _RunHistory:
    config_sha256: str
    metrics: dict[str, float] = field(default_factory=dict)
    best_validation: dict[str, Any] = field(default_factory=dict)
    fallback_sha256: str | None = None


def save_training_checkpoint(
    path: Path,
    *,
    config: StabilizerTrainingConfig,
    model: TemporalDepthStabilizer,
    optimizer: torch.optim.Optimizer,
    scheduler: LambdaLR,
    scaler: torch.amp.GradScaler,
    sampler: StatefulShuffleSampler,
    global_step: int,
    history: _RunHistory | None = None,
) -> None:
    if global_step < 0:
        raise ValueError("global_step must be non-negative.")
    _atomic_torch_save(
        path,
        {
            "schema_version": TRAINING_CHECKPOINT_SCHEMA_VERSION,
            "config_sha256": history.config_sha256
            if history is not None
            else _config_sha256(config),
            "model_state": {
                name: tensor.detach().cpu() for name, tensor in model.state_dict().items()
            },
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict(),
            "sampler_state": sampler.state_dict(),
            "global_step": global_step,
            "rng_state": _rng_state(),
            "history": asdict(history) if history is not None else None,
        },
    )


def load_training_checkpoint(
    path: Path,
    *,
    config: StabilizerTrainingConfig,
    model: TemporalDepthStabilizer,
    optimizer: torch.optim.Optimizer,
    scheduler: LambdaLR,
    scaler: torch.amp.GradScaler,
    sampler: StatefulShuffleSampler,
    device: torch.device,
    history: _RunHistory | None = None,
) -> int:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping):
        raise ValueError("Training checkpoint root must be a mapping.")
    if payload.get("schema_version") != TRAINING_CHECKPOINT_SCHEMA_VERSION:
        raise ValueError("Incompatible training checkpoint schema.")
    expected_config = history.config_sha256 if history is not None else _config_sha256(config)
    if payload.get("config_sha256") != expected_config:
        raise ValueError("Training configuration changed across resume.")
    model.load_state_dict(payload["model_state"], strict=True)
    model.to(device)
    optimizer.load_state_dict(payload["optimizer_state"])
    scheduler.load_state_dict(payload["scheduler_state"])
    scaler.load_state_dict(payload["scaler_state"])
    sampler.load_state_dict(payload["sampler_state"])
    _restore_rng_state(payload["rng_state"])
    global_step = int(payload.get("global_step", -1))
    if global_step < 0:
        raise ValueError("Invalid global step in training checkpoint.")
    if history is not None and payload.get("history") is not None:
        saved = _RunHistory(**payload["history"])
        history.metrics = saved.metrics
        history.best_validation = saved.best_validation
        history.fallback_sha256 = saved.fallback_sha256
    return global_step


def _scheduler(optimizer: AdamW, *, warmup_steps: int, total_steps: int) -> LambdaLR:
    def schedule(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return max((step + 1) / warmup_steps, 1e-8)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1 + math.cos(math.pi * min(max(progress, 0), 1)))

    return LambdaLR(optimizer, schedule)


def _alternate_context(batch: TemporalDepthBatch, global_step: int) -> TemporalDepthBatch:
    context = batch.context_frame_valid.clone()
    validity = batch.correspondence_valid.clone()
    target = batch.rgb.shape[1] // 2
    disabled = 0 if global_step % 2 == 0 else batch.rgb.shape[1] - 1
    if disabled == target:
        disabled = 1
    context[:, disabled] = False
    validity[:, disabled] = False
    return replace(
        batch,
        context_frame_valid=context,
        correspondence_valid=validity,
    )


def compute_training_losses(
    model: TemporalDepthStabilizer,
    batch: PairedTemporalTrainingBatch,
    config: StabilizerTrainingConfig,
    *,
    global_step: int,
) -> dict[str, Tensor]:
    first = batch.window(0)
    second = batch.window(1)
    target = model.config.target_index
    encoded = model.encode(batch.rgb, batch.raw_depth_m, batch.raw_depth_valid)
    first_output = model.forward_encoded(
        first.model,
        encoded.time_slice(0, model.config.window_size),
    )
    second_output = model.forward_encoded(
        second.model,
        encoded.time_slice(1, model.config.window_size + 1),
    )
    first_supervised = supervised_stabilizer_losses(
        first_output,
        raw_depth_m=first.model.raw_depth_m[:, target],
        ground_truth_depth_m=first.ground_truth_depth_m[:, target],
        ground_truth_valid=first.ground_truth_valid[:, target],
        config=config.losses,
    )
    second_supervised = supervised_stabilizer_losses(
        second_output,
        raw_depth_m=second.model.raw_depth_m[:, target],
        ground_truth_depth_m=second.ground_truth_depth_m[:, target],
        ground_truth_valid=second.ground_truth_valid[:, target],
        config=config.losses,
    )
    losses = {
        name: (value + second_supervised[name]) / (1 if name.startswith("denominator/") else 2)
        for name, value in first_supervised.items()
    }
    alternate = model.forward_encoded(
        _alternate_context(first.model, global_step),
        encoded.time_slice(0, model.config.window_size),
    )
    # The full window supplies the target when training with a dropped context frame.
    cross = cross_window_consistency_loss(alternate, first_output)
    temporal_terms = motion_compensated_temporal_gradient_terms(
        per_image=True,
        target_depth_m=first_output.depth_m,
        neighbor_depth_m=second_output.depth_m,
        target_ground_truth_m=first.ground_truth_depth_m[:, target],
        neighbor_ground_truth_m=second.ground_truth_depth_m[:, target],
        flow_target_to_neighbor=first.model.flow_target_to_frame[:, target + 1],
        correspondence_valid=first.model.correspondence_valid[:, target + 1],
        correspondence_confidence=first.model.correspondence_confidence[:, target + 1],
        target_valid=first_output.valid,
        neighbor_valid=second_output.valid,
        target_ground_truth_valid=first.ground_truth_valid[:, target],
        neighbor_ground_truth_valid=second.ground_truth_valid[:, target],
    )
    temporal_confidence_terms = temporal_improvement_confidence_terms(
        target_output=first_output,
        neighbor_output=second_output,
        target_reference_depth_m=first_output.prior_depth_m,
        neighbor_reference_depth_m=second_output.prior_depth_m,
        target_ground_truth_m=first.ground_truth_depth_m[:, target],
        neighbor_ground_truth_m=second.ground_truth_depth_m[:, target],
        flow_target_to_neighbor=first.model.flow_target_to_frame[:, target + 1],
        correspondence_valid=first.model.correspondence_valid[:, target + 1],
        correspondence_confidence=first.model.correspondence_confidence[:, target + 1],
        target_reference_valid=first_output.valid,
        neighbor_reference_valid=second_output.valid,
        target_ground_truth_valid=first.ground_truth_valid[:, target],
        neighbor_ground_truth_valid=second.ground_truth_valid[:, target],
        improvement_temperature=(config.losses.confidence_improvement_temperature),
    )
    prior_improvement_terms = temporal_prior_improvement_terms(
        target_output=first_output,
        neighbor_output=second_output,
        target_ground_truth_m=first.ground_truth_depth_m[:, target],
        neighbor_ground_truth_m=second.ground_truth_depth_m[:, target],
        flow_target_to_neighbor=first.model.flow_target_to_frame[:, target + 1],
        correspondence_valid=first.model.correspondence_valid[:, target + 1],
        correspondence_confidence=first.model.correspondence_confidence[
            :,
            target + 1,
        ],
        target_ground_truth_valid=first.ground_truth_valid[:, target],
        neighbor_ground_truth_valid=second.ground_truth_valid[:, target],
        minimum_relative_improvement=(config.minimum_temporal_prior_improvement),
    )
    losses.update(cross)
    losses.update(temporal_terms)
    losses.update(temporal_confidence_terms)
    losses.update(prior_improvement_terms)
    losses["total"] = (
        losses["total"]
        + config.cross_window_weight * cross["cross_window"]
        + config.temporal_gradient_weight * temporal_terms["temporal_gradient"]
        + config.temporal_prior_improvement_weight
        * prior_improvement_terms["temporal_prior_improvement"]
        + config.losses.temporal_confidence_brier_weight
        * temporal_confidence_terms["temporal_confidence_brier"]
    )
    return losses


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _amp_dtype(name: str) -> torch.dtype:
    return {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[name]


class _SelectionMeasurements(TypedDict):
    temporal_error: float
    prior_temporal_error: float
    prior_temporal_improvement: float | None
    metric_regression: float
    boundary_regression: float
    eligible: bool


def _checkpoint_selection_measurements(
    validation: Mapping[str, Any],
    config: StabilizerTrainingConfig,
) -> _SelectionMeasurements:
    raw = validation["methods"]["raw_depth_pro"]
    prior = validation["methods"]["temporal_prior"]
    stabilizer = validation["methods"]["stabilizer"]
    metric_regression = float(stabilizer["metric_log_mae"]) - float(raw["metric_log_mae"])
    boundary_regression = float(stabilizer["boundary_gradient_mae"]) - float(
        raw["boundary_gradient_mae"]
    )
    stabilizer_temporal = float(stabilizer["motion_compensated_temporal_gradient_mae"])
    prior_temporal = float(prior["motion_compensated_temporal_gradient_mae"])
    prior_temporal_improvement = relative_error_reduction(prior_temporal, stabilizer_temporal)
    return {
        "temporal_error": stabilizer_temporal,
        "prior_temporal_error": prior_temporal,
        "prior_temporal_improvement": prior_temporal_improvement,
        "metric_regression": metric_regression,
        "boundary_regression": boundary_regression,
        "eligible": (
            prior_temporal_improvement is not None
            and prior_temporal_improvement > 0
            and prior_temporal_improvement >= config.minimum_temporal_prior_improvement
            and metric_regression <= config.maximum_validation_metric_regression
            and boundary_regression <= config.maximum_validation_boundary_regression
        ),
    }


def _update_metrics(
    names: tuple[str, ...], rows: list[Tensor], fractions: list[float]
) -> dict[str, float]:
    """Report the objective actually differentiated and the total support in this update."""
    columns = zip(*torch.stack(rows).cpu().tolist(), strict=True)
    metrics = {}
    for name, values in zip(names, columns, strict=True):
        if name.startswith("denominator/"):
            metrics[name] = sum(values)
        else:
            metrics[name] = sum(v * f for v, f in zip(values, fractions, strict=True))
    for name in names:
        if name.startswith("empty/"):
            metrics[name] = float(metrics["denominator/" + name.removeprefix("empty/")] == 0)
    return metrics


def _optimizer_step(
    model: TemporalDepthStabilizer,
    optimizer: AdamW,
    scaler: torch.amp.GradScaler,
    config: StabilizerTrainingConfig,
    metrics: dict[str, float],
    smoke_test: bool,
) -> bool:
    """Apply accumulated gradients, returning False if AMP skipped the update."""
    if not math.isfinite(metrics["total"]):
        raise FloatingPointError("Nonfinite training objective before optimizer update.")
    scaler.unscale_(optimizer)
    if config.gradient_clip_norm > 0:
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            config.gradient_clip_norm,
            error_if_nonfinite=not scaler.is_enabled(),
        )
    elif not scaler.is_enabled():
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        torch.nn.utils.get_total_norm(gradients, error_if_nonfinite=True)
    before = (
        {p: p.detach().clone() for p in model.correction_head.parameters()} if smoke_test else {}
    )
    if before:
        gradients = [p.grad for p in before if p.grad is not None]
        metrics["correction_gradient_norm"] = float(torch.nn.utils.get_total_norm(gradients))

    previous_scale = scaler.get_scale() if scaler.is_enabled() else None
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)
    if previous_scale is not None:
        scale = scaler.get_scale()
        if scale < previous_scale:
            if scale == 0:
                raise FloatingPointError("FP16 overflow exhausted the loss scale.")
            return False
    if before:
        correction_norm = metrics["correction_gradient_norm"]
        if not math.isfinite(correction_norm) or correction_norm <= 0:
            raise RuntimeError("Resume smoke found no finite, nonzero correction gradient.")
        if all(torch.equal(p, old) for p, old in before.items()):
            raise RuntimeError("Resume smoke found no correction parameter update.")
    return True


def _copy_checkpoint(source: Path, destination: Path) -> None:
    """Publish a checkpoint copy without exposing partial writes to readers."""
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        shutil.copyfile(source, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _best_weights_path(directory: Path, step: int) -> Path:
    return directory / f"stabilizer_best_step_{step:08d}.pt"


def _restore_best(
    config: StabilizerTrainingConfig, history: _RunHistory, global_step: int, *, legacy: bool
) -> None:
    report = config.output_dir / "validation_best.json"
    alias = config.output_dir / "stabilizer_best_constrained.pt"
    selection = history.best_validation
    if legacy and report.is_file():
        selection = json.loads(report.read_text(encoding="utf-8"))
    if selection.get("evaluation_schema") != EVALUATION_SCHEMA_VERSION:
        selection = {}
    if selection:
        step = selection.get("global_step")
        digest = selection.get("checkpoint_sha256")
        valid = (
            selection.get("config_sha256") == history.config_sha256
            and selection.get("eligible") is True
            and isinstance(step, int)
            and 0 < step <= global_step
        )
        if legacy:
            # Old runs published only an alias and a sidecar, sometimes ahead of the sampler.
            if valid and alias.is_file() and sha256_file(alias) == digest:
                _, metadata = load_stabilizer_checkpoint(alias, expected_sha256=digest)
                valid = metadata.global_step == step and metadata.model_config == config.model
                if valid:
                    _copy_checkpoint(alias, _best_weights_path(config.output_dir, step))
            else:
                valid = False
        if valid:
            weights = _best_weights_path(config.output_dir, step)
            if not weights.is_file() or sha256_file(weights) != digest:
                if not alias.is_file() or sha256_file(alias) != digest:
                    raise ValueError(f"Saved best checkpoint at step {step} is missing or changed.")
                _copy_checkpoint(alias, weights)
            if not alias.is_file() or sha256_file(alias) != digest:
                _copy_checkpoint(weights, alias)
            selection = {**selection, "checkpoint": str(weights)}
        elif legacy:
            selection = {}
        else:
            raise ValueError("Best checkpoint is inconsistent with the saved training state.")
    history.best_validation = selection
    if not selection and alias.is_file():
        # Keep the weights for inspection while withdrawing the obsolete best-model alias.
        alias.replace(config.output_dir / f"stabilizer_unselected_{sha256_file(alias)}.pt")
    if selection or report.exists():
        _atomic_json_save(report, selection)


def _validate_candidate(
    model: TemporalDepthStabilizer,
    validation_dataset: TemporalWindowDataset,
    config: StabilizerTrainingConfig,
    history: _RunHistory,
    *,
    epoch: int,
    global_step: int,
    progress_position: int,
    leave_progress: bool,
) -> dict[str, Any]:
    last_validation = evaluate_depth_methods(
        model,
        validation_dataset,
        device=config.device,
        batch_size=1,
        progress_position=progress_position,
        leave_progress=leave_progress,
    )
    last_validation["epoch"] = epoch
    last_validation["global_step"] = global_step
    _atomic_json_save(
        config.output_dir / "validation_latest.json",
        last_validation,
    )
    selection = _checkpoint_selection_measurements(
        last_validation,
        config,
    )
    current_best = float(history.best_validation.get("temporal_error", float("inf")))
    if selection["eligible"] and selection["temporal_error"] < current_best:
        best_checkpoint = _best_weights_path(config.output_dir, global_step)
        best_sha256 = save_stabilizer_checkpoint(
            best_checkpoint,
            model,
            epoch=epoch,
            global_step=global_step,
        )
        history.best_validation = {
            **selection,
            "evaluation_schema": EVALUATION_SCHEMA_VERSION,
            "config_sha256": history.config_sha256,
            "epoch": epoch,
            "global_step": global_step,
            "checkpoint": str(best_checkpoint),
            "checkpoint_sha256": best_sha256,
        }
    model.train()
    return last_validation


def train_stabilizer(
    config: StabilizerTrainingConfig,
    *,
    resume: bool = True,
    stop_after_steps: int | None = None,
    expected_manifest_sha256: str | None = None,
    smoke_test: bool = False,
    progress_position: int = 0,
    leave_progress: bool = True,
) -> dict[str, Any]:
    """Run a single writer per output directory, including checkpoint recovery."""
    config.output_dir.mkdir(parents=True, exist_ok=True)
    lock = FileLock(config.output_dir / ".training.lock")
    try:
        ownership = lock.acquire(timeout=0)
    except Timeout as exc:
        raise RuntimeError(f"Another trainer is writing to {config.output_dir}.") from exc
    with ownership:
        return _train_stabilizer(
            config,
            resume=resume,
            stop_after_steps=stop_after_steps,
            expected_manifest_sha256=expected_manifest_sha256,
            smoke_test=smoke_test,
            progress_position=progress_position,
            leave_progress=leave_progress,
        )


def _train_stabilizer(
    config: StabilizerTrainingConfig,
    *,
    resume: bool,
    stop_after_steps: int | None,
    expected_manifest_sha256: str | None,
    smoke_test: bool,
    progress_position: int,
    leave_progress: bool,
) -> dict[str, Any]:
    if stop_after_steps is not None and stop_after_steps < 0:
        raise ValueError("stop_after_steps must be non-negative.")
    _seed_everything(config.seed)
    device = torch.device(config.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA training was requested but CUDA is unavailable.")
    manifest, manifest_sha256 = load_training_manifest_snapshot(config.manifest)
    if expected_manifest_sha256 is not None and expected_manifest_sha256 != manifest_sha256:
        raise ValueError("Training manifest changed since pilot calibration.")
    history = _RunHistory(_config_sha256(config, manifest_sha256))
    dataset = TemporalWindowDataset(
        manifest,
        "train",
        TemporalWindowDatasetConfig(
            window_size=config.model.window_size,
            crop_height=config.crop_height,
            crop_width=config.crop_width,
            paired_targets=True,
            minimum_depth_m=config.model.minimum_depth_m,
            maximum_depth_m=config.model.maximum_depth_m,
            crop_mode="random",
            seed=config.seed,
        ),
    )
    sampler = StatefulShuffleSampler(len(dataset), seed=config.seed)
    validation_dataset = (
        TemporalWindowDataset(
            manifest,
            "validation",
            TemporalWindowDatasetConfig(
                window_size=config.model.window_size,
                crop_height=config.crop_height,
                crop_width=config.crop_width,
                minimum_depth_m=config.model.minimum_depth_m,
                maximum_depth_m=config.model.maximum_depth_m,
                crop_mode="center",
                seed=config.seed,
            ),
        )
        if not smoke_test and manifest.entries("validation")
        else None
    )
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        sampler=sampler,
        generator=torch.Generator().manual_seed(config.seed),
        num_workers=config.num_workers,
        collate_fn=collate_paired_temporal_windows,
        pin_memory=device.type == "cuda",
    )
    model = TemporalDepthStabilizer(config.model).to(device).train()
    prior_fallback_path = config.output_dir / "stabilizer_prior_fallback.pt"
    optimizer = AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    batches_per_epoch = math.ceil(len(dataset) / config.batch_size)
    steps_per_epoch = math.ceil(batches_per_epoch / config.gradient_accumulation_steps)
    epoch_steps = steps_per_epoch * config.epochs
    total_steps = min(config.maximum_steps or epoch_steps, epoch_steps)
    run_until = total_steps if stop_after_steps is None else min(stop_after_steps, total_steps)
    scheduler = _scheduler(
        optimizer,
        warmup_steps=config.warmup_steps,
        total_steps=total_steps,
    )
    use_scaler = device.type == "cuda" and config.amp_dtype == "float16"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    checkpoint_path = config.output_dir / "training_latest.pt"
    global_step = 0
    resuming = resume and checkpoint_path.is_file()
    if resuming:
        global_step = load_training_checkpoint(
            checkpoint_path,
            config=config,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            sampler=sampler,
            device=device,
            history=history,
        )
    autocast_dtype = _amp_dtype(config.amp_dtype)
    autocast_enabled = device.type == "cuda" and config.amp_dtype != "float32"
    last_validation: dict[str, Any] = {}
    legacy = resuming and history.fallback_sha256 is None
    # Older checkpoints scheduled decay past the last epoch when the step cap was oversized.
    if legacy and config.maximum_steps is not None and config.maximum_steps > epoch_steps:
        rates = [
            base_lr * schedule(global_step)
            for base_lr, schedule in zip(scheduler.base_lrs, scheduler.lr_lambdas, strict=True)
        ]
        scheduler.load_state_dict({**scheduler.state_dict(), "_last_lr": rates})
        for group, rate in zip(optimizer.param_groups, rates, strict=True):
            group["lr"] = rate
    saved_fallback = history.fallback_sha256
    with torch.random.fork_rng(devices=[]):
        # Reading legacy weights or rebuilding a fallback must preserve the resumed RNG stream.
        _restore_best(config, history, global_step, legacy=legacy)
        if (
            history.fallback_sha256 is None
            or not prior_fallback_path.is_file()
            or sha256_file(prior_fallback_path) != history.fallback_sha256
        ):
            if resuming or config.model.frame_correction_start == "median":
                torch.default_generator.manual_seed(config.seed)
                # A rejected run must fall back to the calibrated prior even when its
                # initial learned candidate already applies a frame-wide median.
                fallback = TemporalDepthStabilizer(
                    replace(config.model, frame_correction_start="zero")
                )
            else:
                fallback = model
            history.fallback_sha256 = save_stabilizer_checkpoint(
                prior_fallback_path, fallback, epoch=0, global_step=0
            )

    published_selection = history.best_validation

    def save_progress() -> None:
        nonlocal published_selection
        save_training_checkpoint(
            checkpoint_path,
            config=config,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            sampler=sampler,
            global_step=global_step,
            history=history,
        )

        if history.best_validation is not published_selection:
            selection = history.best_validation
            _copy_checkpoint(
                Path(selection["checkpoint"]), config.output_dir / "stabilizer_best_constrained.pt"
            )
            _atomic_json_save(config.output_dir / "validation_best.json", selection)
            published_selection = selection

    if not resuming or saved_fallback != history.fallback_sha256:
        save_progress()
    optimizer.zero_grad(set_to_none=True)
    progress = tqdm(
        total=total_steps,
        initial=min(global_step, total_steps),
        desc="Temporal-depth training",
        unit="step",
        dynamic_ncols=True,
        position=progress_position,
        leave=leave_progress,
    )
    try:
        while sampler.epoch < config.epochs and global_step < run_until:
            dataset.set_epoch(sampler.epoch)
            group_start = sampler.cursor
            group_capacity = config.batch_size * config.gradient_accumulation_steps
            rows: list[Tensor] = []
            fractions: list[float] = []
            for raw_batch in loader:
                batch = raw_batch.to(device)
                with torch.autocast(
                    device_type=device.type,
                    dtype=autocast_dtype,
                    enabled=autocast_enabled,
                ):
                    losses = compute_training_losses(
                        model,
                        batch,
                        config,
                        global_step=global_step,
                    )
                    group_size = min(group_capacity, sampler.length - group_start)
                    fraction = batch.rgb.shape[0] / group_size
                    scaled_loss = losses["total"] * fraction
                scaler.scale(scaled_loss).backward()
                if not rows:
                    names = tuple(losses)
                rows.append(torch.stack([losses[name].detach().float() for name in names]))
                fractions.append(fraction)
                epoch_finished = sampler.cursor == sampler.length
                if sampler.cursor - group_start < group_size:
                    continue
                metrics = _update_metrics(names, rows, fractions)
                # A skipped FP16 update must replay every microbatch in the group.
                updated = _optimizer_step(model, optimizer, scaler, config, metrics, smoke_test)
                if not updated:
                    sampler.cursor = group_start
                    break
                group_start = sampler.cursor
                scheduler.step()
                rows.clear()
                fractions.clear()
                global_step += 1
                history.metrics = metrics
                progress.set_postfix(
                    loss=f"{history.metrics['total']:.4f}",
                    coverage=f"{history.metrics['coverage/metric']:.3f}",
                    lr=f"{scheduler.get_last_lr()[0]:.2e}",
                )
                progress.update()
                if not epoch_finished and (
                    global_step % config.checkpoint_every_steps == 0 or global_step >= run_until
                ):
                    save_progress()
                if global_step >= run_until:
                    break
            if sampler.cursor == sampler.length:
                completed_epoch = sampler.epoch
                save_stabilizer_checkpoint(
                    config.output_dir / f"stabilizer_epoch_{completed_epoch:04d}.pt",
                    model,
                    epoch=completed_epoch + 1,
                    global_step=global_step,
                )
                if (
                    validation_dataset is not None
                    and global_step < total_steps
                    and completed_epoch + 1 < config.epochs
                    and (completed_epoch + 1) % config.validation_every_epochs == 0
                ):
                    last_validation = _validate_candidate(
                        model,
                        validation_dataset,
                        config,
                        history,
                        epoch=completed_epoch + 1,
                        global_step=global_step,
                        progress_position=progress_position,
                        leave_progress=leave_progress,
                    )
                sampler.next_epoch()
                save_progress()
    finally:
        progress.close()
    finished = global_step >= total_steps or sampler.epoch >= config.epochs
    if validation_dataset is not None and finished:
        previous_best = history.best_validation
        last_validation = _validate_candidate(
            model,
            validation_dataset,
            config,
            history,
            epoch=sampler.epoch,
            global_step=global_step,
            progress_position=progress_position,
            leave_progress=leave_progress,
        )
        if history.best_validation is not previous_best:
            save_progress()
    best_selection = history.best_validation
    latest_checkpoint = config.output_dir / "stabilizer_latest.pt"
    latest_sha256 = save_stabilizer_checkpoint(
        latest_checkpoint,
        model,
        epoch=sampler.epoch,
        global_step=global_step,
    )
    if best_selection:
        inference_checkpoint = Path(str(best_selection["checkpoint"]))
        inference_sha256 = str(best_selection["checkpoint_sha256"])
        checkpoint_selection = "best-validation-temporal-improvement-over-prior-under-constraints"
    else:
        inference_checkpoint = prior_fallback_path
        inference_sha256 = history.fallback_sha256
        checkpoint_selection = "calibrated-temporal-prior-fallback-no-qualifying-learned-checkpoint"
    return {
        "global_step": global_step,
        "epoch": sampler.epoch,
        "sampler_cursor": sampler.cursor,
        "checkpoint": str(checkpoint_path),
        "inference_checkpoint": str(inference_checkpoint),
        "inference_checkpoint_sha256": inference_sha256,
        "latest_checkpoint": str(latest_checkpoint),
        "latest_checkpoint_sha256": latest_sha256,
        "prior_fallback_checkpoint": str(prior_fallback_path),
        "prior_fallback_checkpoint_sha256": history.fallback_sha256,
        "checkpoint_selection": checkpoint_selection,
        "best_validation": best_selection,
        "metrics": history.metrics,
        "validation": last_validation,
    }


__all__ = [
    "TRAINING_CHECKPOINT_SCHEMA_VERSION",
    "StabilizerTrainingConfig",
    "StatefulShuffleSampler",
    "compute_training_losses",
    "load_training_checkpoint",
    "save_training_checkpoint",
    "train_stabilizer",
]
