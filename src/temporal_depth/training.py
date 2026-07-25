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
from .checkpoint import save_stabilizer_checkpoint
from .dataset import (
    TemporalTrainingBatch,
    TemporalWindowDataset,
    TemporalWindowDatasetConfig,
    collate_temporal_windows,
)
from .losses import (
    TemporalDepthLossConfig,
    cross_window_consistency_loss,
    motion_compensated_temporal_gradient_loss,
    supervised_stabilizer_losses,
)
from .manifest import load_training_manifest
from .model import (
    TemporalDepthBatch,
    TemporalDepthStabilizer,
    TemporalDepthStabilizerConfig,
)

TRAINING_CHECKPOINT_SCHEMA_VERSION = "temporal-depth-training-checkpoint-v1"


@dataclass(frozen=True, slots=True)
class StabilizerTrainingConfig:
    manifest: Path
    output_dir: Path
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
    crop_height: int | None = 384
    crop_width: int | None = 512
    cross_window_weight: float = 0.1
    temporal_gradient_weight: float = 0.25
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
            "gradient_clip_norm",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative.")
        if self.amp_dtype not in {"bfloat16", "float16", "float32"}:
            raise ValueError("amp_dtype must be bfloat16, float16, or float32.")
        if self.num_workers != 0:
            raise ValueError(
                "Exact mid-epoch resume currently requires num_workers=0; "
                "prefetch would advance sampler state."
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
        if "model" in values:
            model_payload = dict(values["model"])
            if "channels" in model_payload:
                model_payload["channels"] = tuple(model_payload["channels"])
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


def _config_payload(config: StabilizerTrainingConfig) -> dict[str, Any]:
    payload = asdict(config)
    payload["manifest"] = str(config.manifest.resolve())
    payload["manifest_sha256"] = sha256_file(config.manifest)
    payload["output_dir"] = str(config.output_dir.resolve())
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
    batch: TemporalTrainingBatch,
    config: StabilizerTrainingConfig,
    *,
    global_step: int,
) -> dict[str, Tensor]:
    output = model(batch.model)
    target = model.config.target_index
    losses = supervised_stabilizer_losses(
        output,
        raw_depth_m=batch.model.raw_depth_m[:, target],
        ground_truth_depth_m=batch.ground_truth_depth_m[:, target],
        ground_truth_valid=batch.ground_truth_valid[:, target],
        config=config.losses,
    )
    alternate = model(_alternate_context(batch.model, global_step))
    cross = cross_window_consistency_loss(output, alternate)
    temporal_terms = []
    temporal_denominator = torch.zeros((), device=output.depth_m.device)
    for neighbor in (target - 1, target + 1):
        temporal_terms.append(
            motion_compensated_temporal_gradient_loss(
                target_depth_m=output.depth_m,
                neighbor_depth_m=batch.model.raw_depth_m[:, neighbor],
                target_ground_truth_m=batch.ground_truth_depth_m[:, target],
                neighbor_ground_truth_m=batch.ground_truth_depth_m[:, neighbor],
                flow_target_to_neighbor=batch.model.flow_target_to_frame[:, neighbor],
                correspondence_valid=batch.model.correspondence_valid[:, neighbor],
                target_valid=output.valid,
                neighbor_valid=batch.model.raw_depth_valid[:, neighbor],
            )
        )
        temporal_denominator += batch.model.correspondence_valid[:, neighbor].sum()
    temporal = torch.stack(temporal_terms).mean()
    losses.update(cross)
    losses["temporal_gradient"] = temporal
    losses["denominator/temporal_gradient"] = temporal_denominator
    losses["coverage/temporal_gradient"] = temporal_denominator / max(
        sum(
            batch.model.correspondence_valid[:, neighbor].numel()
            for neighbor in (target - 1, target + 1)
        ),
        1,
    )
    losses["total"] = (
        losses["total"]
        + config.cross_window_weight * cross["cross_window"]
        + config.temporal_gradient_weight * temporal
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


def train_stabilizer(
    config: StabilizerTrainingConfig,
    *,
    resume: bool = True,
    stop_after_steps: int | None = None,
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
        collate_fn=collate_temporal_windows,
        pin_memory=device.type == "cuda",
    )
    model = TemporalDepthStabilizer(config.model).to(device).train()
    optimizer = AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    batches_per_epoch = math.ceil(len(dataset) / config.batch_size)
    total_steps = config.maximum_steps or math.ceil(
        batches_per_epoch * config.epochs / config.gradient_accumulation_steps
    )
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
    config.output_dir.mkdir(parents=True, exist_ok=True)
    autocast_dtype = _amp_dtype(config.amp_dtype)
    autocast_enabled = device.type == "cuda" and config.amp_dtype != "float32"
    last_metrics: dict[str, float] = {}
    last_validation: dict[str, Any] = {}
    optimizer.zero_grad(set_to_none=True)
    progress = tqdm(
        total=total_steps,
        initial=min(global_step, total_steps),
        desc="Temporal-depth training",
        unit="step",
        dynamic_ncols=True,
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
                    )
                    last_validation["epoch"] = completed_epoch + 1
                    last_validation["global_step"] = global_step
                    _atomic_json_save(
                        config.output_dir / "validation_latest.json",
                        last_validation,
                    )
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
    inference_checkpoint = config.output_dir / "stabilizer_latest.pt"
    inference_sha256 = save_stabilizer_checkpoint(
        inference_checkpoint,
        model,
        epoch=sampler.epoch,
        global_step=global_step,
    )
    return {
        "global_step": global_step,
        "epoch": sampler.epoch,
        "sampler_cursor": sampler.cursor,
        "checkpoint": str(checkpoint_path),
        "inference_checkpoint": str(inference_checkpoint),
        "inference_checkpoint_sha256": inference_sha256,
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
