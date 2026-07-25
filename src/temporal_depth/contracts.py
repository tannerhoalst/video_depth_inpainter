"""Typed runtime contracts for temporal depth.

The contracts intentionally keep validity separate from tensor fill values. They validate semantic
invariants at stage boundaries, where an early explicit error is cheaper than a corrupted training
corpus or a subtly incompatible inference cache.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import torch
from torch import Tensor

TEMPORAL_DEPTH_SCHEMA_VERSION = "temporal-depth-v2"


def _require_nonempty(value: str, name: str) -> None:
    if not value or value.strip() != value:
        raise ValueError(f"{name} must be a non-empty, trimmed string.")


def _require_image_tensor(
    value: Tensor,
    *,
    name: str,
    shape: tuple[int, int],
    floating: bool,
) -> None:
    if value.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {tuple(value.shape)}.")
    if floating and not value.is_floating_point():
        raise TypeError(f"{name} must use a floating dtype.")
    if not floating and value.dtype is not torch.bool:
        raise TypeError(f"{name} must use torch.bool.")


@dataclass(frozen=True, slots=True)
class FrameKey:
    """Stable identity and presentation metadata for one decoded frame."""

    sequence_id: str
    shot_id: str
    frame_index: int
    timestamp_s: float
    width: int
    height: int

    def __post_init__(self) -> None:
        _require_nonempty(self.sequence_id, "sequence_id")
        _require_nonempty(self.shot_id, "shot_id")
        if self.frame_index < 0:
            raise ValueError("frame_index must be non-negative.")
        if not isfinite(self.timestamp_s) or self.timestamp_s < 0:
            raise ValueError("timestamp_s must be finite and non-negative.")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("Frame dimensions must be positive.")

    @property
    def image_shape(self) -> tuple[int, int]:
        return self.height, self.width

    def is_same_shot(self, other: FrameKey) -> bool:
        return self.sequence_id == other.sequence_id and self.shot_id == other.shot_id


@dataclass(frozen=True, slots=True)
class ProviderIdentity:
    """Immutable identity for a model plus its effective configuration."""

    name: str
    version: str
    checkpoint_sha256: str
    config_sha256: str

    def __post_init__(self) -> None:
        for name in ("name", "version", "checkpoint_sha256", "config_sha256"):
            _require_nonempty(getattr(self, name), name)
        for name in ("checkpoint_sha256", "config_sha256"):
            digest = getattr(self, name)
            is_lower_hex = all(character in "0123456789abcdef" for character in digest)
            if len(digest) != 64 or not is_lower_hex:
                raise ValueError(f"{name} must be a lowercase SHA-256 digest.")


@dataclass(frozen=True, slots=True)
class DepthFrame:
    """Positive metric optical-axis depth and explicit validity for one frame."""

    frame: FrameKey
    provider: ProviderIdentity
    depth_m: Tensor
    valid: Tensor

    def __post_init__(self) -> None:
        shape = self.frame.image_shape
        _require_image_tensor(self.depth_m, name="depth_m", shape=shape, floating=True)
        _require_image_tensor(self.valid, name="valid", shape=shape, floating=False)
        if not torch.isfinite(self.depth_m).all():
            raise ValueError("depth_m must be finite; use valid to mark unsupported pixels.")
        if torch.any(self.depth_m[self.valid] <= 0):
            raise ValueError("Valid metric depth must be strictly positive.")


@dataclass(frozen=True, slots=True)
class CorrespondenceFrame:
    """Directional bidirectional-flow evidence for one ordered frame pair.

    ``flow_target_to_neighbor`` is defined on the target pixel grid and maps a target coordinate
    ``x`` to ``x + flow_target_to_neighbor(x)`` in the neighbor frame.
    """

    target: FrameKey
    neighbor: FrameKey
    provider: ProviderIdentity
    flow_target_to_neighbor: Tensor
    flow_neighbor_to_target: Tensor
    cycle_error_px: Tensor
    confidence: Tensor
    occlusion_probability: Tensor
    valid: Tensor

    def __post_init__(self) -> None:
        if not self.target.is_same_shot(self.neighbor):
            raise ValueError("Correspondence cannot cross a sequence or shot boundary.")
        if self.target.image_shape != self.neighbor.image_shape:
            raise ValueError("Stored bidirectional flow requires matching frame resolution.")
        height, width = self.target.image_shape
        flow_shape = (2, height, width)
        for name in ("flow_target_to_neighbor", "flow_neighbor_to_target"):
            value = getattr(self, name)
            if value.shape != flow_shape or not value.is_floating_point():
                raise ValueError(f"{name} must be floating with shape {flow_shape}.")
            if not torch.isfinite(value).all():
                raise ValueError(f"{name} must be finite.")
        image_shape = (height, width)
        for name in ("cycle_error_px", "confidence", "occlusion_probability"):
            value = getattr(self, name)
            _require_image_tensor(value, name=name, shape=image_shape, floating=True)
            if not torch.isfinite(value).all():
                raise ValueError(f"{name} must be finite.")
        _require_image_tensor(self.valid, name="valid", shape=image_shape, floating=False)
        if torch.any(self.cycle_error_px < 0):
            raise ValueError("cycle_error_px must be non-negative.")
        for name in ("confidence", "occlusion_probability"):
            value = getattr(self, name)
            if torch.any((value < 0) | (value > 1)):
                raise ValueError(f"{name} must lie in [0,1].")


@dataclass(frozen=True, slots=True)
class StabilizedDepthFrame:
    """Canonical output of temporal depth stabilization for one input frame."""

    frame: FrameKey
    provider: ProviderIdentity
    depth_m: Tensor
    valid: Tensor
    log_inverse_depth_correction: Tensor
    correction_confidence: Tensor
    temporal_support: Tensor

    def __post_init__(self) -> None:
        shape = self.frame.image_shape
        for name in ("depth_m", "log_inverse_depth_correction", "correction_confidence"):
            value = getattr(self, name)
            _require_image_tensor(value, name=name, shape=shape, floating=True)
            if not torch.isfinite(value).all():
                raise ValueError(f"{name} must be finite.")
        _require_image_tensor(self.valid, name="valid", shape=shape, floating=False)
        _require_image_tensor(
            self.temporal_support,
            name="temporal_support",
            shape=shape,
            floating=False,
        )
        if torch.any(self.depth_m[self.valid] <= 0):
            raise ValueError("Valid stabilized metric depth must be strictly positive.")
        if torch.any((self.correction_confidence < 0) | (self.correction_confidence > 1)):
            raise ValueError("correction_confidence must lie in [0,1].")
        if torch.any(self.temporal_support & ~self.valid):
            raise ValueError("Temporal support cannot be valid where stabilized depth is invalid.")
