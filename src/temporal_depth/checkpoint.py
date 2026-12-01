"""Safe, atomic checkpoint I/O for the canonical temporal-depth stabilizer."""

from __future__ import annotations

import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import torch

from .artifacts import sha256_file
from .model import TemporalDepthStabilizer, TemporalDepthStabilizerConfig

STABILIZER_CHECKPOINT_SCHEMA_VERSION = "temporal-depth-stabilizer-checkpoint-v8"
_ZERO_START_SCHEMA = "temporal-depth-stabilizer-checkpoint-v7"
_LOCAL_SCHEMA = "temporal-depth-stabilizer-checkpoint-v6"
_LEGACY_RESIZE_SCHEMA = "temporal-depth-stabilizer-checkpoint-v5"


@dataclass(frozen=True, slots=True)
class StabilizerCheckpointMetadata:
    schema_version: str
    epoch: int
    global_step: int
    model_config: TemporalDepthStabilizerConfig
    sha256: str


def save_stabilizer_checkpoint(
    path: Path,
    model: TemporalDepthStabilizer,
    *,
    epoch: int,
    global_step: int,
) -> str:
    if epoch < 0 or global_step < 0:
        raise ValueError("epoch and global_step must be non-negative.")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": STABILIZER_CHECKPOINT_SCHEMA_VERSION,
        "epoch": epoch,
        "global_step": global_step,
        "model_config": asdict(model.config),
        "model_state": {
            name: tensor.detach().cpu().contiguous() for name, tensor in model.state_dict().items()
        },
    }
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
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return sha256_file(path)


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"Checkpoint field {name!r} must be a mapping.")
    return value


def load_stabilizer_checkpoint(
    path: Path,
    *,
    device: torch.device | str = "cpu",
    expected_sha256: str | None = None,
) -> tuple[TemporalDepthStabilizer, StabilizerCheckpointMetadata]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Temporal-depth checkpoint does not exist: {path}.")
    digest = sha256_file(path)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(
            f"Temporal-depth checkpoint digest mismatch: expected {expected_sha256}, got {digest}."
        )
    payload = _mapping(
        torch.load(path, map_location="cpu", weights_only=True),
        "root",
    )
    schema = payload.get("schema_version")
    legacy_schemas = (_ZERO_START_SCHEMA, _LOCAL_SCHEMA, _LEGACY_RESIZE_SCHEMA)
    if schema not in (STABILIZER_CHECKPOINT_SCHEMA_VERSION, *legacy_schemas):
        raise ValueError(
            f"Incompatible temporal-depth checkpoint schema {schema!r}; "
            f"expected {STABILIZER_CHECKPOINT_SCHEMA_VERSION!r}."
        )
    config_payload = dict(_mapping(payload.get("model_config"), "model_config"))
    if schema == _LEGACY_RESIZE_SCHEMA:
        config_payload["feature_grid"] = "legacy_resize"
    elif "feature_grid" not in config_payload:
        raise ValueError("Stabilizer checkpoint is missing its feature grid.")
    if schema in (_LEGACY_RESIZE_SCHEMA, _LOCAL_SCHEMA):
        config_payload["frame_correction"] = False
    elif not isinstance(config_payload.get("frame_correction"), bool):
        raise ValueError("Stabilizer checkpoint is missing its frame correction mode.")
    if schema in legacy_schemas:
        config_payload["frame_correction_start"] = "zero"
    elif "frame_correction_start" not in config_payload:
        raise ValueError("Stabilizer checkpoint is missing its frame correction initialization.")
    known_config = set(TemporalDepthStabilizerConfig.__dataclass_fields__)
    unknown_config = set(config_payload) - known_config
    if unknown_config:
        raise ValueError(f"Unknown stabilizer configuration keys: {sorted(unknown_config)}.")
    config = TemporalDepthStabilizerConfig(**config_payload)
    model = TemporalDepthStabilizer(config)
    state = _mapping(payload.get("model_state"), "model_state")
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    epoch = payload.get("epoch")
    global_step = payload.get("global_step")
    if not isinstance(epoch, int) or epoch < 0:
        raise ValueError("Checkpoint epoch must be a non-negative integer.")
    if not isinstance(global_step, int) or global_step < 0:
        raise ValueError("Checkpoint global_step must be a non-negative integer.")
    return model, StabilizerCheckpointMetadata(
        schema_version=schema,
        epoch=epoch,
        global_step=global_step,
        model_config=config,
        sha256=digest,
    )


__all__ = [
    "STABILIZER_CHECKPOINT_SCHEMA_VERSION",
    "StabilizerCheckpointMetadata",
    "load_stabilizer_checkpoint",
    "save_stabilizer_checkpoint",
]
