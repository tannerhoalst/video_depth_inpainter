"""Deterministic single-GPU training for the canonical temporal-depth stabilizer."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import tempfile
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Iterator, Mapping

import numpy as np
import torch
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
from .evaluation import PRIOR_CALIBRATION_SCHEMA_VERSION
from .losses import (
    TemporalDepthLossConfig,
    cross_window_consistency_loss,
    motion_compensated_temporal_gradient_terms,
    supervised_stabilizer_losses,
    temporal_improvement_confidence_terms,
    temporal_prior_improvement_terms,
)
from .manifest import load_training_manifest
from .model import (
    TemporalDepthBatch,
    TemporalDepthStabilizer,
    TemporalDepthStabilizerConfig,
)

TRAINING_CHECKPOINT_SCHEMA_VERSION = "temporal-depth-training-checkpoint-v5"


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
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative.")
        if not 0 <= self.minimum_temporal_prior_improvement < 1:
            raise ValueError(
                "minimum_temporal_prior_improvement must lie in [0,1)."
            )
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
            raise ValueError(
                "Loss and model maximum log inverse-depth corrections must match."
            )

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
                raw_path
                if raw_path.is_absolute()
                else (base_dir / raw_path).resolve()
            )
            values["temporal_prior_calibration"] = calibration_path
        if "model" in values:
            model_payload = dict(values["model"])
            if "channels" in model_payload:
                model_payload["channels"] = tuple(model_payload["channels"])
            if calibration_path is not None:
                calibration = json.loads(
                    calibration_path.read_text(encoding="utf-8")
                )
                if (
                    calibration.get("schema_version")
                    != PRIOR_CALIBRATION_SCHEMA_VERSION
                    or calibration.get("decision") != "pass"
                ):
                    raise ValueError(
                        "Training requires a passed temporal-prior calibration report."
                    )
                calibrated_ratio = float(calibration["selected_blend_ratio"])
                configured_ratio = model_payload.get("temporal_prior_blend_ratio")
                if (
                    configured_ratio is not None
                    and not math.isclose(
                        float(configured_ratio),
                        calibrated_ratio,
                        rel_tol=0,
                        abs_tol=1e-12,
                    )
                ):
                    raise ValueError(
                        "Configured temporal-prior ratio disagrees with calibration."
                    )
                model_payload["temporal_prior_blend_ratio"] = calibrated_ratio
            values["model"] = TemporalDepthStabilizerConfig(**model_payload)
        elif calibration_path is not None:
            calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
            if (
                calibration.get("schema_version")
                != PRIOR_CALIBRATION_SCHEMA_VERSION
                or calibration.get("decision") != "pass"
            ):
                raise ValueError(
                    "Training requires a passed temporal-prior calibration report."
                )
            values["model"] = TemporalDepthStabilizerConfig(
                temporal_prior_blend_ratio=float(
                    calibration["selected_blend_ratio"]
                )
            )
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


def _config_payload(config: StabilizerTrainingConfig) -> dict[str, Any]:
    payload = asdict(config)
    payload["manifest"] = str(config.manifest.resolve())
    payload["manifest_sha256"] = sha256_file(config.manifest)
    payload["output_dir"] = str(config.output_dir.resolve())
    if config.temporal_prior_calibration is not None:
        payload["temporal_prior_calibration"] = str(
            config.temporal_prior_calibration.resolve()
        )
        payload["temporal_prior_calibration_sha256"] = sha256_file(
            config.temporal_prior_calibration
        )
    return payload


def _config_sha256(config: StabilizerTrainingConfig) -> str:
    encoded = json.dumps(
        _config_payload(config),
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _numpy_rng_state() -> dict[str, Any]:
    name, keys, position, has_gauss, cached_gaussian = np.random.get_state()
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
) -> None:
    if global_step < 0:
        raise ValueError("global_step must be non-negative.")
    _atomic_torch_save(
        path,
        {
            "schema_version": TRAINING_CHECKPOINT_SCHEMA_VERSION,
            "config_sha256": _config_sha256(config),
            "model_state": {
                name: tensor.detach().cpu()
                for name, tensor in model.state_dict().items()
            },
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict(),
            "sampler_state": sampler.state_dict(),
            "global_step": global_step,
            "rng_state": _rng_state(),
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
) -> int:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping):
        raise ValueError("Training checkpoint root must be a mapping.")
    if payload.get("schema_version") != TRAINING_CHECKPOINT_SCHEMA_VERSION:
        raise ValueError("Incompatible training checkpoint schema.")
    if payload.get("config_sha256") != _config_sha256(config):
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
        name: (first_supervised[name] + second_supervised[name]) / 2
        for name in first_supervised
    }
    alternate = model.forward_encoded(
        _alternate_context(first.model, global_step),
        encoded.time_slice(0, model.config.window_size),
    )
    cross = cross_window_consistency_loss(first_output, alternate)
    temporal_terms = motion_compensated_temporal_gradient_terms(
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
        improvement_temperature=(
            config.losses.confidence_improvement_temperature
        ),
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
        minimum_relative_improvement=(
            config.minimum_temporal_prior_improvement
        ),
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


def _checkpoint_selection_measurements(
    validation: Mapping[str, Any],
    config: StabilizerTrainingConfig,
) -> dict[str, float | bool]:
    raw = validation["methods"]["raw_depth_pro"]
    prior = validation["methods"]["temporal_prior"]
    stabilizer = validation["methods"]["stabilizer"]
    metric_regression = float(stabilizer["metric_log_mae"]) - float(
        raw["metric_log_mae"]
    )
    boundary_regression = float(stabilizer["boundary_gradient_mae"]) - float(
        raw["boundary_gradient_mae"]
    )
    stabilizer_temporal = float(
        stabilizer["motion_compensated_temporal_gradient_mae"]
    )
    prior_temporal = float(
        prior["motion_compensated_temporal_gradient_mae"]
    )
    prior_temporal_improvement = 1 - stabilizer_temporal / max(
        prior_temporal,
        1e-8,
    )
    return {
        "temporal_error": stabilizer_temporal,
        "prior_temporal_error": prior_temporal,
        "prior_temporal_improvement": prior_temporal_improvement,
        "metric_regression": metric_regression,
        "boundary_regression": boundary_regression,
        "eligible": (
            prior_temporal_improvement
            >= config.minimum_temporal_prior_improvement
            and
            metric_regression <= config.maximum_validation_metric_regression
            and boundary_regression <= config.maximum_validation_boundary_regression
        ),
    }


def train_stabilizer(
    config: StabilizerTrainingConfig,
    *,
    resume: bool = True,
    stop_after_steps: int | None = None,
    progress_position: int = 0,
    leave_progress: bool = True,
) -> dict[str, Any]:
    _seed_everything(config.seed)
    device = torch.device(config.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA training was requested but CUDA is unavailable.")
    manifest = load_training_manifest(config.manifest)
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
        if manifest.entries("validation")
        else None
    )
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        sampler=sampler,
        num_workers=config.num_workers,
        collate_fn=collate_paired_temporal_windows,
        pin_memory=device.type == "cuda",
    )
    config.output_dir.mkdir(parents=True, exist_ok=True)
    model = TemporalDepthStabilizer(config.model).to(device).train()
    prior_fallback_path = config.output_dir / "stabilizer_prior_fallback.pt"
    if prior_fallback_path.is_file():
        fallback_model, fallback_metadata = load_stabilizer_checkpoint(
            prior_fallback_path,
        )
        if fallback_metadata.model_config != config.model:
            raise ValueError(
                "Existing temporal-prior fallback checkpoint has an incompatible "
                "model configuration."
            )
        prior_fallback_sha256 = fallback_metadata.sha256
        del fallback_model
    else:
        prior_fallback_sha256 = save_stabilizer_checkpoint(
            prior_fallback_path,
            model,
            epoch=0,
            global_step=0,
        )
    optimizer = AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    batches_per_epoch = math.ceil(len(dataset) / config.batch_size)
    steps_per_epoch = math.ceil(
        batches_per_epoch / config.gradient_accumulation_steps
    )
    total_steps = config.maximum_steps or steps_per_epoch * config.epochs
    scheduler = _scheduler(
        optimizer,
        warmup_steps=config.warmup_steps,
        total_steps=total_steps,
    )
    use_scaler = device.type == "cuda" and config.amp_dtype == "float16"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    checkpoint_path = config.output_dir / "training_latest.pt"
    global_step = 0
    if resume and checkpoint_path.is_file():
        global_step = load_training_checkpoint(
            checkpoint_path,
            config=config,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            sampler=sampler,
            device=device,
        )
    autocast_dtype = _amp_dtype(config.amp_dtype)
    autocast_enabled = device.type == "cuda" and config.amp_dtype != "float32"
    last_metrics: dict[str, float] = {}
    last_validation: dict[str, Any] = {}
    best_selection: dict[str, Any] = {}
    best_selection_path = config.output_dir / "validation_best.json"
    if resume and best_selection_path.is_file():
        loaded_selection = json.loads(best_selection_path.read_text(encoding="utf-8"))
        if loaded_selection.get("config_sha256") == _config_sha256(config):
            best_selection = loaded_selection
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
        while sampler.epoch < config.epochs and global_step < total_steps:
            dataset.set_epoch(sampler.epoch)
            accumulated = 0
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
                    scaled_loss = losses["total"] / config.gradient_accumulation_steps
                scaler.scale(scaled_loss).backward()
                accumulated += 1
                epoch_finished = sampler.cursor == sampler.length
                if (
                    accumulated < config.gradient_accumulation_steps
                    and not epoch_finished
                ):
                    continue
                scaler.unscale_(optimizer)
                if accumulated < config.gradient_accumulation_steps:
                    correction = (
                        config.gradient_accumulation_steps / accumulated
                    )
                    for parameter in model.parameters():
                        if parameter.grad is not None:
                            parameter.grad.mul_(correction)
                if config.gradient_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        config.gradient_clip_norm,
                    )
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                accumulated = 0
                global_step += 1
                last_metrics = {
                    name: float(value.detach().float().cpu())
                    for name, value in losses.items()
                }
                progress.set_postfix(
                    loss=f"{last_metrics['total']:.4f}",
                    coverage=f"{last_metrics['coverage/metric']:.3f}",
                    lr=f"{scheduler.get_last_lr()[0]:.2e}",
                )
                progress.update()
                if (
                    global_step % config.checkpoint_every_steps == 0
                    or global_step >= total_steps
                    or (
                        stop_after_steps is not None
                        and global_step >= stop_after_steps
                    )
                ):
                    save_training_checkpoint(
                        checkpoint_path,
                        config=config,
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        scaler=scaler,
                        sampler=sampler,
                        global_step=global_step,
                    )
                if global_step >= total_steps or (
                    stop_after_steps is not None
                    and global_step >= stop_after_steps
                ):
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
                    and (completed_epoch + 1) % config.validation_every_epochs == 0
                ):
                    from .evaluation import evaluate_depth_methods

                    validation_dataset.set_epoch(0)
                    last_validation = evaluate_depth_methods(
                        model,
                        validation_dataset,
                        device=device,
                        batch_size=1,
                        progress_position=progress_position,
                        leave_progress=leave_progress,
                    )
                    last_validation["epoch"] = completed_epoch + 1
                    last_validation["global_step"] = global_step
                    _atomic_json_save(
                        config.output_dir / "validation_latest.json",
                        last_validation,
                    )
                    selection = _checkpoint_selection_measurements(
                        last_validation,
                        config,
                    )
                    current_best = float(
                        best_selection.get("temporal_error", float("inf"))
                    )
                    if bool(selection["eligible"]) and float(
                        selection["temporal_error"]
                    ) < current_best:
                        best_checkpoint = (
                            config.output_dir / "stabilizer_best_constrained.pt"
                        )
                        best_sha256 = save_stabilizer_checkpoint(
                            best_checkpoint,
                            model,
                            epoch=completed_epoch + 1,
                            global_step=global_step,
                        )
                        best_selection = {
                            **selection,
                            "config_sha256": _config_sha256(config),
                            "epoch": completed_epoch + 1,
                            "global_step": global_step,
                            "checkpoint": str(best_checkpoint),
                            "checkpoint_sha256": best_sha256,
                        }
                        _atomic_json_save(best_selection_path, best_selection)
                    model.train()
                sampler.next_epoch()
                save_training_checkpoint(
                    checkpoint_path,
                    config=config,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    sampler=sampler,
                    global_step=global_step,
                )
            if stop_after_steps is not None and global_step >= stop_after_steps:
                break
    finally:
        progress.close()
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
        checkpoint_selection = (
            "best-validation-temporal-improvement-over-prior-under-constraints"
        )
    else:
        inference_checkpoint = prior_fallback_path
        inference_sha256 = prior_fallback_sha256
        checkpoint_selection = (
            "calibrated-temporal-prior-fallback-no-qualifying-learned-checkpoint"
        )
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
        "prior_fallback_checkpoint_sha256": prior_fallback_sha256,
        "checkpoint_selection": checkpoint_selection,
        "best_validation": best_selection,
        "metrics": last_metrics,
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
