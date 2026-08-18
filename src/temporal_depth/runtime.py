"""Bounded-memory, feature-cached inference for complete video shots."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Protocol

import torch
from torch import Tensor

from .contracts import FrameKey, ProviderIdentity, StabilizedDepthFrame
from .flow_provider import BidirectionalFlowEvidence, DirectionalFlowEvidence
from .model import EncodedRGBDFeatures, TemporalDepthBatch, TemporalDepthStabilizer
from .prior import CalibratedTemporalDepthPriorConfig, build_temporal_depth_prior

CALIBRATED_PRIOR_RUNTIME_SCHEMA_VERSION = "calibrated-temporal-depth-prior-v2"


@dataclass(frozen=True, slots=True)
class RawRGBDFrame:
    """One decoded RGB frame and its raw per-frame metric depth."""

    frame: FrameKey
    rgb: Tensor
    depth_m: Tensor
    valid: Tensor

    def __post_init__(self) -> None:
        height, width = self.frame.image_shape
        if self.rgb.shape != (3, height, width):
            raise ValueError(f"rgb must have shape {(3, height, width)}.")
        if self.depth_m.shape != (height, width):
            raise ValueError(f"depth_m must have shape {(height, width)}.")
        if self.valid.shape != (height, width) or self.valid.dtype is not torch.bool:
            raise ValueError("valid must be boolean and match depth_m.")
        if not self.rgb.is_floating_point() or not torch.isfinite(self.rgb).all():
            raise ValueError("rgb must be finite and floating.")
        if not self.depth_m.is_floating_point() or not torch.isfinite(self.depth_m).all():
            raise ValueError("depth_m must be finite and floating.")
        if torch.any((self.rgb < 0) | (self.rgb > 1)):
            raise ValueError("rgb must lie in [0,1].")
        if torch.any(self.depth_m[self.valid] <= 0):
            raise ValueError("Valid metric depth must be strictly positive.")


class ShotFrameSource(Protocol):
    """Random-access CPU source containing exactly one hard-cut-free shot."""

    def __len__(self) -> int: ...

    def load(self, index: int) -> RawRGBDFrame: ...


class BidirectionalFlowProvider(Protocol):
    def __call__(
        self,
        target: Tensor,
        neighbor: Tensor,
        *,
        same_shot: bool = True,
    ) -> BidirectionalFlowEvidence: ...


@dataclass(frozen=True, slots=True)
class FullShotRuntimeConfig:
    autocast_dtype: torch.dtype | None = torch.bfloat16
    output_device: str = "cpu"

    def __post_init__(self) -> None:
        if self.autocast_dtype not in {None, torch.float16, torch.bfloat16}:
            raise ValueError("autocast_dtype must be None, float16, or bfloat16.")
        if self.output_device != "cpu":
            raise ValueError("Only CPU output is supported to preserve bounded GPU memory.")


@dataclass(slots=True)
class FullShotRuntimeStats:
    encoded_frames: int = 0
    flow_pairs: int = 0
    maximum_feature_cache_frames: int = 0
    maximum_flow_cache_pairs: int = 0


def _model_device(model: TemporalDepthStabilizer) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


class FullShotTemporalDepthRuntime:
    """Stabilize one complete shot with a bounded sliding feature/flow cache.

    Frames and pairs are cached only while a future target can still use them. Endpoint slots are
    filled with the target tensors but explicitly marked invalid, so no synthetic temporal evidence
    is introduced at shot boundaries.
    """

    def __init__(
        self,
        model: TemporalDepthStabilizer,
        flow_provider: BidirectionalFlowProvider,
        *,
        output_provider: ProviderIdentity,
        config: FullShotRuntimeConfig | None = None,
    ) -> None:
        self.model = model.eval()
        self.flow_provider = flow_provider
        self.output_provider = output_provider
        self.config = config or FullShotRuntimeConfig()
        self.stats = FullShotRuntimeStats()

    def _autocast(self, device: torch.device) -> torch.autocast:
        enabled = device.type == "cuda" and self.config.autocast_dtype is not None
        return torch.autocast(
            device_type=device.type,
            dtype=self.config.autocast_dtype,
            enabled=enabled,
        )

    def stabilize(self, source: ShotFrameSource) -> Iterator[StabilizedDepthFrame]:
        frame_count = len(source)
        if frame_count < 1:
            raise ValueError("A shot must contain at least one frame.")

        self.stats = FullShotRuntimeStats()
        device = _model_device(self.model)
        radius = self.model.config.target_index
        frame_cache: dict[int, RawRGBDFrame] = {}
        feature_cache: dict[int, EncodedRGBDFeatures] = {}
        flow_cache: dict[tuple[int, int], BidirectionalFlowEvidence] = {}
        shot_identity: tuple[str, str] | None = None
        image_shape: tuple[int, int] | None = None

        def load(index: int) -> RawRGBDFrame:
            nonlocal shot_identity, image_shape
            if index not in frame_cache:
                value = source.load(index)
                identity = (value.frame.sequence_id, value.frame.shot_id)
                if shot_identity is None:
                    shot_identity = identity
                    image_shape = value.frame.image_shape
                if identity != shot_identity:
                    raise ValueError("Full-shot runtime input crossed a shot boundary.")
                if value.frame.image_shape != image_shape:
                    raise ValueError("Frame resolution changed within a shot.")
                frame_cache[index] = value
            return frame_cache[index]

        def encode(index: int) -> EncodedRGBDFeatures:
            if index not in feature_cache:
                value = load(index)
                rgb = value.rgb[None, None].to(device)
                depth = value.depth_m[None, None].to(device)
                valid = value.valid[None, None].to(device)
                with torch.inference_mode(), self._autocast(device):
                    feature_cache[index] = self.model.encode(rgb, depth, valid)
                self.stats.encoded_frames += 1
                self.stats.maximum_feature_cache_frames = max(
                    self.stats.maximum_feature_cache_frames,
                    len(feature_cache),
                )
            return feature_cache[index]

        def pair_evidence(first: int, second: int) -> BidirectionalFlowEvidence:
            low, high = sorted((first, second))
            key = (low, high)
            if key not in flow_cache:
                low_frame = load(low)
                high_frame = load(high)
                with torch.inference_mode():
                    flow_cache[key] = self.flow_provider(
                        low_frame.rgb[None].to(device),
                        high_frame.rgb[None].to(device),
                        same_shot=True,
                    )
                self.stats.flow_pairs += 1
                self.stats.maximum_flow_cache_pairs = max(
                    self.stats.maximum_flow_cache_pairs,
                    len(flow_cache),
                )
            return flow_cache[key]

        for target_index in range(frame_count):
            target = load(target_index)
            target_encoded = encode(target_index)
            slot_indices = [target_index + offset for offset in range(-radius, radius + 1)]
            context_valid = [0 <= index < frame_count for index in slot_indices]
            resolved_indices = [
                index if valid else target_index
                for index, valid in zip(slot_indices, context_valid, strict=True)
            ]
            frames = [load(index) for index in resolved_indices]
            encoded = EncodedRGBDFeatures.concatenate(
                [
                    encode(index) if valid else target_encoded
                    for index, valid in zip(resolved_indices, context_valid, strict=True)
                ]
            )

            height, width = target.frame.image_shape
            flow_slots: list[Tensor] = []
            valid_slots: list[Tensor] = []
            confidence_slots: list[Tensor] = []
            for slot_index, valid_context in zip(
                slot_indices,
                context_valid,
                strict=True,
            ):
                if not valid_context or slot_index == target_index:
                    flow_slots.append(torch.zeros((1, 2, height, width), device=device))
                    valid_slots.append(
                        torch.zeros((1, height, width), dtype=torch.bool, device=device)
                    )
                    confidence_slots.append(torch.zeros((1, height, width), device=device))
                    continue
                evidence = pair_evidence(target_index, slot_index)
                directional: DirectionalFlowEvidence
                if target_index < slot_index:
                    directional = evidence.target_to_neighbor
                else:
                    directional = evidence.neighbor_to_target
                flow_slots.append(directional.flow_target_to_neighbor)
                valid_slots.append(directional.valid)
                confidence_slots.append(directional.confidence)

            batch = TemporalDepthBatch(
                rgb=torch.stack([frame.rgb for frame in frames], dim=0)[None].to(device),
                raw_depth_m=torch.stack(
                    [frame.depth_m for frame in frames],
                    dim=0,
                )[None].to(device),
                raw_depth_valid=torch.stack(
                    [frame.valid for frame in frames],
                    dim=0,
                )[None].to(device),
                flow_target_to_frame=torch.stack(flow_slots, dim=1),
                correspondence_valid=torch.stack(valid_slots, dim=1),
                correspondence_confidence=torch.stack(confidence_slots, dim=1),
                context_frame_valid=torch.tensor(
                    context_valid,
                    dtype=torch.bool,
                    device=device,
                )[None],
            )
            with torch.inference_mode(), self._autocast(device):
                output = self.model.forward_encoded(batch, encoded)

            yield StabilizedDepthFrame(
                frame=target.frame,
                provider=self.output_provider,
                depth_m=output.depth_m[0].float().cpu(),
                valid=output.valid[0].cpu(),
                log_inverse_depth_correction=output.log_inverse_depth_correction[0].float().cpu(),
                correction_confidence=output.correction_confidence[0].float().cpu(),
                temporal_support=output.temporal_support[0].cpu(),
            )

            oldest_future_index = target_index + 1 - radius
            for index in list(feature_cache):
                if index < oldest_future_index:
                    del feature_cache[index]
                    del frame_cache[index]
            for pair in list(flow_cache):
                if pair[1] <= target_index:
                    del flow_cache[pair]


class FullShotTemporalDepthPriorRuntime:
    """Apply a calibrated flow-robust prior without running a learned network.

    This is the canonical deployment runtime when the learned refiner does not improve on the
    locked prior. It preserves the same shot-boundary and bounded-memory guarantees as the learned
    runtime while avoiding feature extraction and checkpoint loading entirely.
    """

    def __init__(
        self,
        flow_provider: BidirectionalFlowProvider,
        *,
        output_provider: ProviderIdentity,
        device: torch.device | str,
        prior_config: CalibratedTemporalDepthPriorConfig | None = None,
        config: FullShotRuntimeConfig | None = None,
    ) -> None:
        self.flow_provider = flow_provider
        self.output_provider = output_provider
        self.device = torch.device(device)
        self.prior_config = prior_config or CalibratedTemporalDepthPriorConfig()
        self.config = config or FullShotRuntimeConfig()
        self.stats = FullShotRuntimeStats()

    def stabilize(self, source: ShotFrameSource) -> Iterator[StabilizedDepthFrame]:
        frame_count = len(source)
        if frame_count < 1:
            raise ValueError("A shot must contain at least one frame.")

        self.stats = FullShotRuntimeStats()
        radius = self.prior_config.target_index
        frame_cache: dict[int, RawRGBDFrame] = {}
        flow_cache: dict[tuple[int, int], BidirectionalFlowEvidence] = {}
        shot_identity: tuple[str, str] | None = None
        image_shape: tuple[int, int] | None = None

        def load(index: int) -> RawRGBDFrame:
            nonlocal shot_identity, image_shape
            if index not in frame_cache:
                value = source.load(index)
                identity = (value.frame.sequence_id, value.frame.shot_id)
                if shot_identity is None:
                    shot_identity = identity
                    image_shape = value.frame.image_shape
                if identity != shot_identity:
                    raise ValueError("Full-shot runtime input crossed a shot boundary.")
                if value.frame.image_shape != image_shape:
                    raise ValueError("Frame resolution changed within a shot.")
                frame_cache[index] = value
            return frame_cache[index]

        def pair_evidence(first: int, second: int) -> BidirectionalFlowEvidence:
            low, high = sorted((first, second))
            key = (low, high)
            if key not in flow_cache:
                low_frame = load(low)
                high_frame = load(high)
                with torch.inference_mode():
                    flow_cache[key] = self.flow_provider(
                        low_frame.rgb[None].to(self.device),
                        high_frame.rgb[None].to(self.device),
                        same_shot=True,
                    )
                self.stats.flow_pairs += 1
                self.stats.maximum_flow_cache_pairs = max(
                    self.stats.maximum_flow_cache_pairs,
                    len(flow_cache),
                )
            return flow_cache[key]

        for target_index in range(frame_count):
            target = load(target_index)
            slot_indices = [target_index + offset for offset in range(-radius, radius + 1)]
            context_valid = [0 <= index < frame_count for index in slot_indices]
            resolved_indices = [
                index if valid else target_index
                for index, valid in zip(slot_indices, context_valid, strict=True)
            ]
            frames = [load(index) for index in resolved_indices]

            height, width = target.frame.image_shape
            flow_slots: list[Tensor] = []
            valid_slots: list[Tensor] = []
            confidence_slots: list[Tensor] = []
            for slot_index, valid_context in zip(
                slot_indices,
                context_valid,
                strict=True,
            ):
                if not valid_context or slot_index == target_index:
                    flow_slots.append(torch.zeros((1, 2, height, width), device=self.device))
                    valid_slots.append(
                        torch.zeros(
                            (1, height, width),
                            dtype=torch.bool,
                            device=self.device,
                        )
                    )
                    confidence_slots.append(torch.zeros((1, height, width), device=self.device))
                    continue
                evidence = pair_evidence(target_index, slot_index)
                directional: DirectionalFlowEvidence
                if target_index < slot_index:
                    directional = evidence.target_to_neighbor
                else:
                    directional = evidence.neighbor_to_target
                flow_slots.append(directional.flow_target_to_neighbor)
                valid_slots.append(directional.valid)
                confidence_slots.append(directional.confidence)

            batch = TemporalDepthBatch(
                rgb=torch.stack([frame.rgb for frame in frames], dim=0)[None].to(self.device),
                raw_depth_m=torch.stack(
                    [frame.depth_m for frame in frames],
                    dim=0,
                )[None].to(self.device),
                raw_depth_valid=torch.stack(
                    [frame.valid for frame in frames],
                    dim=0,
                )[None].to(self.device),
                flow_target_to_frame=torch.stack(flow_slots, dim=1),
                correspondence_valid=torch.stack(valid_slots, dim=1),
                correspondence_confidence=torch.stack(confidence_slots, dim=1),
                context_frame_valid=torch.tensor(
                    context_valid,
                    dtype=torch.bool,
                    device=self.device,
                )[None],
            )
            with torch.inference_mode():
                prior = build_temporal_depth_prior(
                    raw_depth_m=batch.raw_depth_m,
                    raw_depth_valid=batch.raw_depth_valid,
                    flow_target_to_frame=batch.flow_target_to_frame,
                    correspondence_valid=batch.correspondence_valid,
                    correspondence_confidence=batch.correspondence_confidence,
                    context_frame_valid=batch.context_frame_valid,
                    target_index=self.prior_config.target_index,
                    blend_ratio=self.prior_config.blend_ratio,
                    minimum_depth_m=self.prior_config.minimum_depth_m,
                    maximum_depth_m=self.prior_config.maximum_depth_m,
                    minimum_supporting_neighbors=(self.prior_config.minimum_supporting_neighbors),
                    maximum_pair_disagreement_log=(self.prior_config.maximum_pair_disagreement_log),
                    maximum_log_inverse_depth_correction=(
                        self.prior_config.maximum_log_inverse_depth_correction
                    ),
                    boundary_threshold_log=self.prior_config.boundary_threshold_log,
                    boundary_dilation_px=self.prior_config.boundary_dilation_px,
                )
                raw_depth = batch.raw_depth_m[:, self.prior_config.target_index]
                raw_log_inverse = -raw_depth.clamp(
                    self.prior_config.minimum_depth_m,
                    self.prior_config.maximum_depth_m,
                ).log()

            yield StabilizedDepthFrame(
                frame=target.frame,
                provider=self.output_provider,
                depth_m=prior.depth_m[0].float().cpu(),
                valid=prior.valid[0].cpu(),
                log_inverse_depth_correction=(prior.log_inverse_depth - raw_log_inverse)[0]
                .float()
                .cpu(),
                correction_confidence=prior.blend_weight[0].float().cpu(),
                temporal_support=prior.temporal_support[0].cpu(),
            )

            oldest_future_index = target_index + 1 - radius
            for index in list(frame_cache):
                if index < oldest_future_index:
                    del frame_cache[index]
            for pair in list(flow_cache):
                if pair[1] <= target_index:
                    del flow_cache[pair]


__all__ = [
    "BidirectionalFlowProvider",
    "CALIBRATED_PRIOR_RUNTIME_SCHEMA_VERSION",
    "FullShotRuntimeConfig",
    "FullShotRuntimeStats",
    "FullShotTemporalDepthPriorRuntime",
    "FullShotTemporalDepthRuntime",
    "RawRGBDFrame",
    "ShotFrameSource",
]
