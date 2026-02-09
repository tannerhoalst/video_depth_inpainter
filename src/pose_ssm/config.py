from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .losses import PoseLossConfig
from .model import MambaRGBDPoseConfig


@dataclass(frozen=True)
class PoseTrainConfig:
    manifest: Path
    val_manifest: Optional[Path] = None
    save_dir: Path = Path("checkpoints/pose_ssm")
    epochs: int = 20
    lr: float = 2e-4
    weight_decay: float = 1e-4
    batch_size: int = 8
    num_workers: int = 4
    device: str = "cuda"
    precision: str = "bf16"
    short_clip_len: int = 2
    long_clip_len: int = 8
    warmup_epochs: int = 5
    seed: int = 0
    strict_loading: bool = True


@dataclass(frozen=True)
class PoseEvalConfig:
    manifest: Path
    checkpoint: Path
    device: str = "cuda"
    batch_size: int = 16
    num_workers: int = 4
    precision: str = "bf16"


@dataclass(frozen=True)
class PosePrecomputeConfig:
    manifest: Path
    checkpoint: Path
    out_subdir: str = "pred"
    device: str = "cuda"
    batch_size: int = 8
    num_workers: int = 2
    precision: str = "bf16"
    min_depth: float = 1e-4
    occlusion_tol: float = 0.01


@dataclass(frozen=True)
class PoseCheckpointMetadata:
    module: str = "pose_ssm"
    schema_version: str = "pose_ssm/v1"


@dataclass(frozen=True)
class PoseModelConfig:
    model: MambaRGBDPoseConfig = field(default_factory=MambaRGBDPoseConfig)
    losses: PoseLossConfig = field(default_factory=PoseLossConfig)


__all__ = [
    "PoseTrainConfig",
    "PoseEvalConfig",
    "PosePrecomputeConfig",
    "PoseCheckpointMetadata",
    "PoseModelConfig",
]
