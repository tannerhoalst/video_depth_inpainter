from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .pipeline import InpaintConditioning

GEOMETRY_ADAPTER_SCHEMA_VERSION = "m2svid-geometry-adapter-v1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class GeometryAdapterConfig:
    """Architecture contract for the M2SVid geometry-control branch."""

    input_channels: int = 9
    hidden_channels: tuple[int, ...] = (64, 96, 128, 128)
    injection_blocks: tuple[int, ...] = (2, 5, 8, 11)
    injection_channels: tuple[int, ...] = (320, 640, 1280, 1280)
    minimum_depth_m: float = 0.05
    maximum_depth_m: float = 500.0

    def __post_init__(self) -> None:
        stage_count = len(self.hidden_channels)
        if stage_count == 0:
            raise ValueError("Geometry adapter must contain at least one stage.")
        if not (len(self.injection_blocks) == len(self.injection_channels) == stage_count):
            raise ValueError("Geometry adapter stage declarations must have equal lengths.")
        if self.input_channels != 9:
            raise ValueError("The geometry-conditioning contract requires exactly 9 channels.")
        if any(channel <= 0 for channel in (*self.hidden_channels, *self.injection_channels)):
            raise ValueError("Geometry adapter channel counts must be positive.")
        if tuple(sorted(set(self.injection_blocks))) != self.injection_blocks:
            raise ValueError("Geometry adapter injection blocks must be unique and ordered.")
        if not 0 < self.minimum_depth_m < self.maximum_depth_m:
            raise ValueError("Geometry adapter depth limits are invalid.")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "GeometryAdapterConfig":
        values = dict(raw)
        for name in (
            "hidden_channels",
            "injection_blocks",
            "injection_channels",
        ):
            if name in values:
                values[name] = tuple(int(value) for value in values[name])
        return cls(**values)


class _GeometryStage(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, *, downsample: bool) -> None:
        super().__init__()
        stride = 2 if downsample else 1
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1),
            nn.GroupNorm(min(32, out_channels), out_channels),
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.GroupNorm(min(32, out_channels), out_channels),
            nn.SiLU(),
        )

    def forward(self, value: Tensor) -> Tensor:
        return self.net(value)


class M2SVideoGeometryAdapter(nn.Module):
    """ControlNet-style geometry branch with exactly neutral initialization.

    The branch operates on the M2SVid latent grid and emits one residual for the
    final encoder block at each UNet resolution. Only the 1x1 output projections
    are zero initialized, allowing the feature encoder to learn immediately while
    guaranteeing that an untrained adapter cannot perturb the frozen base model.
    """

    def __init__(self, config: GeometryAdapterConfig | None = None) -> None:
        super().__init__()
        self.config = config or GeometryAdapterConfig()
        stages: list[nn.Module] = []
        projections: list[nn.Module] = []
        in_channels = self.config.input_channels
        for index, (hidden, output) in enumerate(
            zip(
                self.config.hidden_channels,
                self.config.injection_channels,
                strict=True,
            )
        ):
            stages.append(_GeometryStage(in_channels, hidden, downsample=index > 0))
            projection = nn.Conv2d(hidden, output, 1)
            nn.init.zeros_(projection.weight)
            nn.init.zeros_(projection.bias)
            projections.append(projection)
            in_channels = hidden
        self.stages = nn.ModuleList(stages)
        self.projections = nn.ModuleList(projections)

    def forward(
        self,
        geometry: Tensor,
        *,
        latent_height: int,
        latent_width: int,
    ) -> dict[int, Tensor]:
        if geometry.ndim != 5:
            raise ValueError("geometry must have shape [B,T,C,H,W].")
        batch, time, channels, height, width = geometry.shape
        if channels != self.config.input_channels:
            raise ValueError(
                f"Expected {self.config.input_channels} geometry channels, got {channels}."
            )
        if latent_height <= 0 or latent_width <= 0:
            raise ValueError("Latent geometry dimensions must be positive.")
        flat = geometry.reshape(batch * time, channels, height, width)
        flat = F.interpolate(
            flat,
            size=(latent_height, latent_width),
            mode="bilinear",
            align_corners=False,
        )
        residuals: dict[int, Tensor] = {}
        feature = flat
        for block, stage, projection in zip(
            self.config.injection_blocks,
            self.stages,
            self.projections,
            strict=True,
        ):
            feature = stage(feature)
            residuals[block] = projection(feature)
        return residuals


def _normalize_log_depth(
    depth: Tensor,
    valid: Tensor,
    *,
    minimum_depth_m: float,
    maximum_depth_m: float,
) -> Tensor:
    log_minimum = math.log(minimum_depth_m)
    log_span = math.log(maximum_depth_m) - log_minimum
    safe = depth.clamp(min=minimum_depth_m, max=maximum_depth_m)
    normalized = 2.0 * (safe.log() - log_minimum) / log_span - 1.0
    return torch.where(valid, normalized, torch.zeros_like(normalized))


def build_geometry_conditioning(
    conditioning: InpaintConditioning,
    config: GeometryAdapterConfig,
) -> Tensor:
    """Encode renderer geometry without overloading M2SVid's RGB or mask channels."""

    depth_valid = conditioning.target_depth_valid.bool()
    bound_valid = conditioning.occluder_bound_valid.bool()
    depth = _normalize_log_depth(
        conditioning.target_depth,
        depth_valid,
        minimum_depth_m=config.minimum_depth_m,
        maximum_depth_m=config.maximum_depth_m,
    )
    lower_bound = _normalize_log_depth(
        conditioning.occluder_depth_lower_bound,
        bound_valid,
        minimum_depth_m=config.minimum_depth_m,
        maximum_depth_m=config.maximum_depth_m,
    )
    dtype = conditioning.left_video.dtype
    return torch.stack(
        (
            depth,
            depth_valid.to(dtype),
            conditioning.renderer_confidence.clamp(0.0, 1.0),
            conditioning.disocclusion.to(dtype),
            conditioning.collision.to(dtype),
            conditioning.edge_uncertainty.to(dtype),
            lower_bound,
            bound_valid.to(dtype),
            conditioning.mask.to(dtype),
        ),
        dim=2,
    ).to(dtype)


def geometry_adapter_checkpoint_payload(
    adapter: M2SVideoGeometryAdapter,
    *,
    base_checkpoint_sha256: str,
) -> dict[str, Any]:
    return {
        "schema_version": GEOMETRY_ADAPTER_SCHEMA_VERSION,
        "base_checkpoint_sha256": base_checkpoint_sha256,
        "config": asdict(adapter.config),
        "state_dict": adapter.state_dict(),
    }


def load_geometry_adapter_checkpoint(
    path: Path,
    *,
    expected_checkpoint_sha256: str,
    base_checkpoint: Path,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[M2SVideoGeometryAdapter, dict[str, str]]:
    actual_checkpoint_sha256 = sha256_file(path)
    if actual_checkpoint_sha256 != expected_checkpoint_sha256:
        raise ValueError(
            "Geometry-adapter checkpoint SHA-256 mismatch: "
            f"expected {expected_checkpoint_sha256}, got {actual_checkpoint_sha256}."
        )
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping):
        raise ValueError("Geometry-adapter checkpoint must contain a mapping.")
    if payload.get("schema_version") != GEOMETRY_ADAPTER_SCHEMA_VERSION:
        raise ValueError("Incompatible geometry-adapter checkpoint schema.")
    expected_base_sha256 = payload.get("base_checkpoint_sha256")
    if not isinstance(expected_base_sha256, str):
        raise ValueError("Geometry-adapter checkpoint has no base-checkpoint identity.")
    actual_base_sha256 = sha256_file(base_checkpoint)
    if actual_base_sha256 != expected_base_sha256:
        raise ValueError(
            "Geometry adapter was trained for a different M2SVid checkpoint: "
            f"expected {expected_base_sha256}, got {actual_base_sha256}."
        )
    raw_config = payload.get("config")
    state_dict = payload.get("state_dict")
    if not isinstance(raw_config, Mapping) or not isinstance(state_dict, Mapping):
        raise ValueError("Geometry-adapter checkpoint is missing config or state_dict.")
    config = GeometryAdapterConfig.from_mapping(raw_config)
    if config != GeometryAdapterConfig():
        raise ValueError("Geometry-adapter checkpoint uses an unsupported architecture.")
    adapter = M2SVideoGeometryAdapter(config)
    adapter.load_state_dict(state_dict, strict=True)
    adapter = adapter.to(device=device, dtype=dtype).eval()
    return adapter, {
        "schema_version": GEOMETRY_ADAPTER_SCHEMA_VERSION,
        "checkpoint_sha256": actual_checkpoint_sha256,
        "base_checkpoint_sha256": actual_base_sha256,
    }


__all__ = [
    "GEOMETRY_ADAPTER_SCHEMA_VERSION",
    "GeometryAdapterConfig",
    "M2SVideoGeometryAdapter",
    "build_geometry_conditioning",
    "geometry_adapter_checkpoint_payload",
    "load_geometry_adapter_checkpoint",
    "sha256_file",
]
