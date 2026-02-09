from __future__ import annotations

import inspect
import pathlib
from pathlib import Path
from typing import Any, Iterable, Mapping, cast

import torch

from .model import MambaRGBDPoseConfig

POSE_CHECKPOINT_SCHEMA_VERSION = "pose_ssm/v1"
POSE_CHECKPOINT_MODULE = "pose_ssm"


def safe_load_checkpoint(path: Path, *, trusted_types: Iterable[type] = ()) -> dict[str, Any]:
    load_kwargs: dict[str, Any] = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        load_kwargs["weights_only"] = False

    safe_types = [*trusted_types, pathlib.PosixPath, pathlib.WindowsPath]
    if hasattr(torch.serialization, "safe_globals"):
        with torch.serialization.safe_globals(safe_types):
            return cast(dict[str, Any], torch.load(path, **load_kwargs))
    return cast(dict[str, Any], torch.load(path, **load_kwargs))


def save_pose_checkpoint(
    path: Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    config: Mapping[str, Any],
    metadata: Mapping[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cfg_payload = dict(config)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": int(epoch),
            # Canonical schema key. Keep model_config alias for legacy compatibility.
            "config": cfg_payload,
            "model_config": cfg_payload,
            "metadata": dict(metadata),
        },
        path,
    )


def validate_pose_checkpoint_metadata(
    checkpoint: Mapping[str, Any],
    *,
    expected_schema: str = POSE_CHECKPOINT_SCHEMA_VERSION,
    expected_module: str = POSE_CHECKPOINT_MODULE,
) -> None:
    metadata = checkpoint.get("metadata")
    if not isinstance(metadata, Mapping):
        raise ValueError("Pose checkpoint missing required metadata mapping.")
    module = metadata.get("module")
    if module != expected_module:
        raise ValueError(
            "Pose checkpoint module mismatch: "
            f"expected {expected_module!r}, got {module!r}."
        )
    schema_version = metadata.get("schema_version")
    if schema_version != expected_schema:
        raise ValueError(
            "Pose checkpoint schema mismatch: "
            f"expected {expected_schema!r}, got {schema_version!r}."
        )


def validate_pose_checkpoint_contract(
    checkpoint: Mapping[str, Any],
    *,
    require_optimizer: bool = False,
) -> None:
    if "model" not in checkpoint:
        raise ValueError("Pose checkpoint missing required key: 'model'.")
    if require_optimizer and "optimizer" not in checkpoint:
        raise ValueError("Pose checkpoint missing required key: 'optimizer'.")
    cfg_obj = checkpoint.get("config", checkpoint.get("model_config"))
    if cfg_obj is None:
        raise ValueError("Pose checkpoint missing required model config ('config').")
    validate_pose_checkpoint_metadata(checkpoint)


def resolve_pose_model_config(checkpoint: Mapping[str, Any]) -> MambaRGBDPoseConfig:
    cfg_obj = checkpoint.get("config", checkpoint.get("model_config"))
    if isinstance(cfg_obj, MambaRGBDPoseConfig):
        return cfg_obj
    if isinstance(cfg_obj, Mapping):
        filtered = {
            k: v for k, v in cfg_obj.items() if k in MambaRGBDPoseConfig.__dataclass_fields__
        }
        return MambaRGBDPoseConfig(**filtered)
    raise ValueError("Pose checkpoint config must be a mapping or MambaRGBDPoseConfig.")


def load_pose_checkpoint(
    path: Path,
    *,
    require_optimizer: bool = False,
) -> dict[str, Any]:
    checkpoint = safe_load_checkpoint(path, trusted_types=[MambaRGBDPoseConfig])
    validate_pose_checkpoint_contract(checkpoint, require_optimizer=require_optimizer)
    return checkpoint


__all__ = [
    "POSE_CHECKPOINT_SCHEMA_VERSION",
    "POSE_CHECKPOINT_MODULE",
    "safe_load_checkpoint",
    "save_pose_checkpoint",
    "validate_pose_checkpoint_metadata",
    "validate_pose_checkpoint_contract",
    "resolve_pose_model_config",
    "load_pose_checkpoint",
]
