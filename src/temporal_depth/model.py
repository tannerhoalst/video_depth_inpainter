"""Target-centered RGB-D temporal depth stabilizer."""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .correspondence import resize_flow, sample_with_flow
from .prior import build_temporal_depth_prior


@dataclass(frozen=True, slots=True)
class TemporalDepthStabilizerConfig:
    window_size: int = 5
    channels: tuple[int, int, int] = (32, 48, 64)
    attention_samples: int = 5
    maximum_deform_offset_px: float = 1.5
    maximum_log_inverse_depth_correction: float = 0.35
    temporal_prior_blend_ratio: float = 0.0
    minimum_depth_m: float = 0.05
    maximum_depth_m: float = 500.0

    def __post_init__(self) -> None:
        if self.window_size < 3 or self.window_size % 2 == 0:
            raise ValueError("window_size must be odd and at least three.")
        if len(self.channels) != 3 or any(channel < 8 for channel in self.channels):
            raise ValueError("channels must contain three values of at least eight.")
        if self.attention_samples < 1:
            raise ValueError("attention_samples must be positive.")
        if self.maximum_deform_offset_px < 0:
            raise ValueError("maximum_deform_offset_px must be non-negative.")
        if self.maximum_log_inverse_depth_correction <= 0:
            raise ValueError("maximum_log_inverse_depth_correction must be positive.")
        if not 0 <= self.temporal_prior_blend_ratio <= 1:
            raise ValueError("temporal_prior_blend_ratio must lie in [0,1].")
        if not 0 < self.minimum_depth_m < self.maximum_depth_m:
            raise ValueError("Expected 0 < minimum_depth_m < maximum_depth_m.")

    @property
    def target_index(self) -> int:
        return self.window_size // 2


@dataclass(frozen=True, slots=True)
class TemporalDepthBatch:
    """One target-centered RGB-D window.

    Flow at index ``s`` maps target-frame pixels into frame ``s``. The target-index flow is ignored.
    Invalid endpoint context is represented by false correspondence and context-valid masks.
    """

    rgb: Tensor
    raw_depth_m: Tensor
    raw_depth_valid: Tensor
    flow_target_to_frame: Tensor
    correspondence_valid: Tensor
    correspondence_confidence: Tensor
    context_frame_valid: Tensor

    def validate(self, config: TemporalDepthStabilizerConfig) -> None:
        if self.rgb.ndim != 5 or self.rgb.shape[2] != 3:
            raise ValueError("rgb must have shape [B,T,3,H,W].")
        batch, time, _, height, width = self.rgb.shape
        if time != config.window_size:
            raise ValueError(f"Expected a {config.window_size}-frame window, got {time}.")
        image_shape = (batch, time, height, width)
        if self.raw_depth_m.shape != image_shape:
            raise ValueError("raw_depth_m must have shape [B,T,H,W].")
        if (
            self.raw_depth_valid.shape != image_shape
            or self.raw_depth_valid.dtype is not torch.bool
        ):
            raise ValueError("raw_depth_valid must be boolean with shape [B,T,H,W].")
        if self.flow_target_to_frame.shape != (batch, time, 2, height, width):
            raise ValueError("flow_target_to_frame must have shape [B,T,2,H,W].")
        for name in ("correspondence_valid", "correspondence_confidence"):
            value = getattr(self, name)
            if value.shape != image_shape:
                raise ValueError(f"{name} must have shape [B,T,H,W].")
        if self.correspondence_valid.dtype is not torch.bool:
            raise TypeError("correspondence_valid must use torch.bool.")
        if self.context_frame_valid.shape != (batch, time):
            raise ValueError("context_frame_valid must have shape [B,T].")
        if self.context_frame_valid.dtype is not torch.bool:
            raise TypeError("context_frame_valid must use torch.bool.")
        for name in ("rgb", "raw_depth_m", "flow_target_to_frame", "correspondence_confidence"):
            value = getattr(self, name)
            if not value.is_floating_point() or not torch.isfinite(value).all():
                raise ValueError(f"{name} must be finite and floating.")
        if torch.any((self.rgb < 0) | (self.rgb > 1)):
            raise ValueError("rgb must lie in [0,1].")
        if torch.any(self.raw_depth_m[self.raw_depth_valid] <= 0):
            raise ValueError("Valid raw metric depth must be strictly positive.")
        if torch.any((self.correspondence_confidence < 0) | (self.correspondence_confidence > 1)):
            raise ValueError("correspondence_confidence must lie in [0,1].")
        if not self.context_frame_valid[:, config.target_index].all():
            raise ValueError("The target frame must always be valid.")


@dataclass(frozen=True, slots=True)
class TemporalDepthOutput:
    depth_m: Tensor
    valid: Tensor
    prior_depth_m: Tensor
    prior_blend_weight: Tensor
    log_inverse_depth_correction: Tensor
    learned_log_inverse_depth_residual: Tensor
    correction_confidence: Tensor
    temporal_support: Tensor


@dataclass(frozen=True, slots=True)
class EncodedRGBDFeatures:
    """Reusable per-frame RGB-D features.

    Every tensor keeps explicit batch and time dimensions so independently cached frames can be
    concatenated without re-encoding.
    """

    rgbd_input: Tensor
    quarter: Tensor
    eighth: Tensor
    sixteenth: Tensor

    @property
    def batch_size(self) -> int:
        return self.rgbd_input.shape[0]

    @property
    def time(self) -> int:
        return self.rgbd_input.shape[1]

    def time_slice(self, start: int, stop: int) -> EncodedRGBDFeatures:
        if not 0 <= start < stop <= self.time:
            raise ValueError(
                f"Invalid encoded feature time slice [{start}:{stop}] for {self.time} frames."
            )
        return EncodedRGBDFeatures(
            rgbd_input=self.rgbd_input[:, start:stop],
            quarter=self.quarter[:, start:stop],
            eighth=self.eighth[:, start:stop],
            sixteenth=self.sixteenth[:, start:stop],
        )

    @classmethod
    def concatenate(cls, frames: list[EncodedRGBDFeatures]) -> EncodedRGBDFeatures:
        if not frames:
            raise ValueError("At least one encoded frame is required.")
        batch_size = frames[0].batch_size
        if any(frame.batch_size != batch_size for frame in frames):
            raise ValueError("Encoded feature batches must match.")
        return cls(
            rgbd_input=torch.cat([frame.rgbd_input for frame in frames], dim=1),
            quarter=torch.cat([frame.quarter for frame in frames], dim=1),
            eighth=torch.cat([frame.eighth for frame in frames], dim=1),
            sixteenth=torch.cat([frame.sixteenth for frame in frames], dim=1),
        )


class _ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        groups = min(8, channels)
        while channels % groups:
            groups -= 1
        self.layers = nn.Sequential(
            nn.GroupNorm(groups, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(groups, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, value: Tensor) -> Tensor:
        return value + self.layers(value)


class _RGBDEncoder(nn.Module):
    def __init__(self, channels: tuple[int, int, int]) -> None:
        super().__init__()
        quarter, eighth, sixteenth = channels
        self.half_stage = nn.Sequential(
            nn.Conv2d(7, quarter, 5, stride=2, padding=2),
            _ResidualBlock(quarter),
        )
        self.quarter = nn.Sequential(
            nn.Conv2d(quarter, quarter, 3, stride=2, padding=1),
            _ResidualBlock(quarter),
        )
        self.eighth = nn.Sequential(
            nn.Conv2d(quarter, eighth, 3, stride=2, padding=1),
            _ResidualBlock(eighth),
        )
        self.sixteenth = nn.Sequential(
            nn.Conv2d(eighth, sixteenth, 3, stride=2, padding=1),
            _ResidualBlock(sixteenth),
        )

    def forward(self, value: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        half = self.half_stage(value)
        quarter = self.quarter(half)
        eighth = self.eighth(quarter)
        sixteenth = self.sixteenth(eighth)
        return quarter, eighth, sixteenth


def _base_offsets(samples: int) -> Tensor:
    if samples == 1:
        return torch.zeros((1, 2))
    candidates = torch.tensor(
        (
            (0.0, 0.0),
            (-1.0, 0.0),
            (1.0, 0.0),
            (0.0, -1.0),
            (0.0, 1.0),
            (-1.0, -1.0),
            (1.0, -1.0),
            (-1.0, 1.0),
            (1.0, 1.0),
        )
    )
    if samples <= len(candidates):
        return candidates[:samples]
    repeats = (samples + len(candidates) - 1) // len(candidates)
    return candidates.repeat(repeats, 1)[:samples]


class _FlowGuidedLocalAttention(nn.Module):
    def __init__(self, channels: int, config: TemporalDepthStabilizerConfig) -> None:
        super().__init__()
        self.channels = channels
        self.samples = config.attention_samples
        self.maximum_offset = config.maximum_deform_offset_px
        self.query = nn.Conv2d(channels, channels, 1)
        self.key = nn.Conv2d(channels, channels, 1)
        self.value = nn.Conv2d(channels, channels, 1)
        self.self_value = nn.Conv2d(channels, channels, 1)
        self.offsets = nn.Sequential(
            nn.Conv2d(2 * channels + 1, channels, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(channels, 2 * self.samples, 3, padding=1),
        )
        nn.init.zeros_(self.offsets[-1].weight)
        nn.init.zeros_(self.offsets[-1].bias)
        self.register_buffer("base_offsets", _base_offsets(self.samples), persistent=False)

    def forward(
        self,
        target: Tensor,
        neighbors: Tensor,
        flows: Tensor,
        validity: Tensor,
        confidence: Tensor,
    ) -> tuple[Tensor, Tensor]:
        batch, neighbor_count, channels, height, width = neighbors.shape
        if channels != self.channels:
            raise ValueError("Attention feature channels do not match its configuration.")
        query = self.query(target)
        keys: list[Tensor] = []
        values: list[Tensor] = []
        masks: list[Tensor] = []
        confidences: list[Tensor] = []
        for neighbor_index in range(neighbor_count):
            neighbor = neighbors[:, neighbor_index]
            key = self.key(neighbor)
            value = self.value(neighbor)
            flow = resize_flow(flows[:, neighbor_index], (height, width))
            valid = F.interpolate(
                validity[:, neighbor_index].unsqueeze(1).float(),
                size=(height, width),
                mode="nearest",
            )[:, 0].bool()
            conf = F.interpolate(
                confidence[:, neighbor_index].unsqueeze(1),
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            )[:, 0].clamp(0, 1)
            center_key, center_in_bounds = sample_with_flow(key, flow)
            learned_offsets = (
                torch.tanh(self.offsets(torch.cat((target, center_key, conf.unsqueeze(1)), dim=1)))
                * self.maximum_offset
            )
            learned_offsets = learned_offsets.reshape(
                batch,
                self.samples,
                2,
                height,
                width,
            )
            base = self.base_offsets.to(device=flow.device, dtype=flow.dtype)
            sample_flows = (
                flow.unsqueeze(1) + learned_offsets + base.reshape(1, self.samples, 2, 1, 1)
            )
            flat_flows = sample_flows.reshape(batch * self.samples, 2, height, width)
            repeated_key = (
                key.unsqueeze(1)
                .expand(-1, self.samples, -1, -1, -1)
                .reshape(
                    batch * self.samples,
                    channels,
                    height,
                    width,
                )
            )
            repeated_value = (
                value.unsqueeze(1)
                .expand(
                    -1,
                    self.samples,
                    -1,
                    -1,
                    -1,
                )
                .reshape(batch * self.samples, channels, height, width)
            )
            sampled_key, sample_in_bounds = sample_with_flow(repeated_key, flat_flows)
            sampled_value, _ = sample_with_flow(repeated_value, flat_flows)
            keys.append(sampled_key.reshape(batch, self.samples, channels, height, width))
            values.append(sampled_value.reshape(batch, self.samples, channels, height, width))
            masks.append(
                valid.unsqueeze(1)
                & center_in_bounds.unsqueeze(1)
                & sample_in_bounds.reshape(batch, self.samples, height, width)
            )
            confidences.append(conf.unsqueeze(1).expand(-1, self.samples, -1, -1))

        sampled_keys = torch.cat(keys, dim=1)
        sampled_values = torch.cat(values, dim=1)
        sample_mask = torch.cat(masks, dim=1)
        sample_confidence = torch.cat(confidences, dim=1)
        logits = (query.unsqueeze(1) * sampled_keys).sum(dim=2) / sqrt(self.channels)
        logits = logits + sample_confidence.clamp_min(1e-6).log()
        logits = logits.masked_fill(~sample_mask, -1e4)
        self_logits = torch.zeros(
            (batch, 1, height, width),
            device=target.device,
            dtype=target.dtype,
        )
        weights = torch.softmax(torch.cat((self_logits, logits), dim=1), dim=1)
        self_features = self.self_value(target)
        fused = self_features * weights[:, :1]
        fused = fused + (sampled_values * weights[:, 1:].unsqueeze(2)).sum(dim=1)
        temporal_weight = weights[:, 1:].sum(dim=1)
        return fused, temporal_weight


class TemporalDepthStabilizer(nn.Module):
    """Five-frame, identity-safe RGB-D temporal stabilizer."""

    def __init__(self, config: TemporalDepthStabilizerConfig | None = None) -> None:
        super().__init__()
        self.config = config or TemporalDepthStabilizerConfig()
        quarter, eighth, sixteenth = self.config.channels
        self.encoder = _RGBDEncoder(self.config.channels)
        self.attention_quarter = _FlowGuidedLocalAttention(quarter, self.config)
        self.attention_eighth = _FlowGuidedLocalAttention(eighth, self.config)
        self.attention_sixteenth = _FlowGuidedLocalAttention(sixteenth, self.config)
        self.fuse_sixteenth = nn.Sequential(
            nn.Conv2d(2 * sixteenth, sixteenth, 3, padding=1),
            _ResidualBlock(sixteenth),
        )
        self.fuse_eighth = nn.Sequential(
            nn.Conv2d(sixteenth + 2 * eighth, eighth, 3, padding=1),
            _ResidualBlock(eighth),
        )
        self.fuse_quarter = nn.Sequential(
            nn.Conv2d(eighth + 2 * quarter, quarter, 3, padding=1),
            _ResidualBlock(quarter),
        )
        self.detail = nn.Sequential(
            nn.Conv2d(quarter + 10, quarter, 3, padding=1),
            _ResidualBlock(quarter),
        )
        self.correction_head = nn.Conv2d(quarter, 1, 3, padding=1)
        self.gate_head = nn.Conv2d(quarter, 1, 3, padding=1)
        nn.init.zeros_(self.correction_head.weight)
        nn.init.zeros_(self.correction_head.bias)
        nn.init.zeros_(self.gate_head.weight)
        nn.init.constant_(self.gate_head.bias, -4.0)

    @staticmethod
    def _rgbd_input(rgb: Tensor, depth_m: Tensor, valid: Tensor) -> Tensor:
        safe_depth = torch.where(valid, depth_m, torch.ones_like(depth_m))
        log_inverse = -safe_depth.log()
        log_inverse = torch.where(valid, log_inverse, torch.zeros_like(log_inverse))
        dx = F.pad(log_inverse[..., 1:] - log_inverse[..., :-1], (0, 1, 0, 0))
        dy = F.pad(log_inverse[..., 1:, :] - log_inverse[..., :-1, :], (0, 0, 0, 1))
        return torch.cat(
            (
                rgb.mul(2).sub(1),
                log_inverse.unsqueeze(1),
                dx.unsqueeze(1),
                dy.unsqueeze(1),
                valid.unsqueeze(1).to(rgb.dtype),
            ),
            dim=1,
        )

    def encode(
        self,
        rgb: Tensor,
        depth_m: Tensor,
        valid: Tensor,
    ) -> EncodedRGBDFeatures:
        if rgb.ndim != 5 or rgb.shape[2] != 3:
            raise ValueError("rgb must have shape [B,T,3,H,W].")
        batch_size, time, _, height, width = rgb.shape
        if depth_m.shape != (batch_size, time, height, width):
            raise ValueError("depth_m must have shape [B,T,H,W].")
        if valid.shape != depth_m.shape or valid.dtype is not torch.bool:
            raise ValueError("valid must be boolean and match depth_m.")
        flat_input = self._rgbd_input(
            rgb.reshape(batch_size * time, 3, height, width),
            depth_m.reshape(batch_size * time, height, width),
            valid.reshape(batch_size * time, height, width),
        )
        encoded = self.encoder(flat_input)
        quarter, eighth, sixteenth = [
            level.reshape(batch_size, time, level.shape[1], level.shape[2], level.shape[3])
            for level in encoded
        ]
        return EncodedRGBDFeatures(
            rgbd_input=flat_input.reshape(batch_size, time, 7, height, width),
            quarter=quarter,
            eighth=eighth,
            sixteenth=sixteenth,
        )

    def forward(self, batch: TemporalDepthBatch) -> TemporalDepthOutput:
        batch.validate(self.config)
        encoded = self.encode(batch.rgb, batch.raw_depth_m, batch.raw_depth_valid)
        return self.forward_encoded(batch, encoded)

    def forward_encoded(
        self,
        batch: TemporalDepthBatch,
        encoded: EncodedRGBDFeatures,
    ) -> TemporalDepthOutput:
        batch.validate(self.config)
        batch_size, time, _, height, width = batch.rgb.shape
        if encoded.rgbd_input.shape != (batch_size, time, 7, height, width):
            raise ValueError("Encoded RGB-D input does not match the temporal batch.")
        target_index = self.config.target_index
        features = [encoded.quarter, encoded.eighth, encoded.sixteenth]
        neighbor_indices = [index for index in range(time) if index != target_index]
        flows = batch.flow_target_to_frame[:, neighbor_indices]
        validity = batch.correspondence_valid[:, neighbor_indices]
        validity = validity & batch.context_frame_valid[:, neighbor_indices, None, None]
        neighbor_depth_valid = batch.raw_depth_valid[:, neighbor_indices]
        sampled_neighbor_valid, depth_in_bounds = sample_with_flow(
            neighbor_depth_valid.reshape(
                batch_size * len(neighbor_indices),
                1,
                height,
                width,
            ).float(),
            flows.reshape(
                batch_size * len(neighbor_indices),
                2,
                height,
                width,
            ),
            mode="nearest",
        )
        sampled_neighbor_valid = sampled_neighbor_valid.reshape(
            batch_size,
            len(neighbor_indices),
            height,
            width,
        ).bool()
        depth_in_bounds = depth_in_bounds.reshape(
            batch_size,
            len(neighbor_indices),
            height,
            width,
        )
        validity = (
            validity
            & sampled_neighbor_valid
            & depth_in_bounds
            & batch.raw_depth_valid[:, target_index, None]
        )
        confidence = batch.correspondence_confidence[:, neighbor_indices]
        target_features = [level[:, target_index] for level in features]
        neighbor_features = [level[:, neighbor_indices] for level in features]
        context_quarter, support_quarter = self.attention_quarter(
            target_features[0],
            neighbor_features[0],
            flows,
            validity,
            confidence,
        )
        context_eighth, support_eighth = self.attention_eighth(
            target_features[1],
            neighbor_features[1],
            flows,
            validity,
            confidence,
        )
        context_sixteenth, support_sixteenth = self.attention_sixteenth(
            target_features[2],
            neighbor_features[2],
            flows,
            validity,
            confidence,
        )
        decoded = self.fuse_sixteenth(torch.cat((target_features[2], context_sixteenth), dim=1))
        decoded = F.interpolate(
            decoded,
            size=target_features[1].shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        decoded = self.fuse_eighth(torch.cat((decoded, target_features[1], context_eighth), dim=1))
        decoded = F.interpolate(
            decoded,
            size=target_features[0].shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        decoded = self.fuse_quarter(
            torch.cat((decoded, target_features[0], context_quarter), dim=1)
        )
        decoded = F.interpolate(
            decoded,
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )
        prior = build_temporal_depth_prior(
            raw_depth_m=batch.raw_depth_m,
            raw_depth_valid=batch.raw_depth_valid,
            flow_target_to_frame=batch.flow_target_to_frame,
            correspondence_valid=batch.correspondence_valid,
            correspondence_confidence=batch.correspondence_confidence,
            context_frame_valid=batch.context_frame_valid,
            target_index=target_index,
            blend_ratio=self.config.temporal_prior_blend_ratio,
            minimum_depth_m=self.config.minimum_depth_m,
            maximum_depth_m=self.config.maximum_depth_m,
        )
        target_input = encoded.rgbd_input[:, target_index]
        raw_log_inverse = target_input[:, 3]
        prior_features = torch.stack(
            (
                prior.log_inverse_depth,
                prior.log_inverse_depth - raw_log_inverse,
                prior.blend_weight,
            ),
            dim=1,
        )
        decoded = self.detail(torch.cat((decoded, target_input, prior_features), dim=1))

        support = (
            F.interpolate(
                support_quarter.unsqueeze(1),
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            )[:, 0]
            + F.interpolate(
                support_eighth.unsqueeze(1),
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            )[:, 0]
            + F.interpolate(
                support_sixteenth.unsqueeze(1),
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            )[:, 0]
        ) / 3
        temporal_support = validity.any(dim=1) & (support > 1e-6) & prior.temporal_support
        gate = torch.sigmoid(self.gate_head(decoded)[:, 0])
        gate = gate * support.clamp(0, 1) * temporal_support.to(gate.dtype)
        proposed_correction = self.config.maximum_log_inverse_depth_correction * torch.tanh(
            self.correction_head(decoded)[:, 0]
        )

        raw_depth = batch.raw_depth_m[:, target_index]
        raw_valid = batch.raw_depth_valid[:, target_index]
        gate = gate * raw_valid.to(gate.dtype)
        learned_residual = gate * proposed_correction
        safe_raw_depth = raw_depth.clamp(
            self.config.minimum_depth_m,
            self.config.maximum_depth_m,
        )
        raw_log_inverse = -safe_raw_depth.log()
        log_inverse = prior.log_inverse_depth + learned_residual
        stabilized = torch.exp(-log_inverse).clamp(
            self.config.minimum_depth_m,
            self.config.maximum_depth_m,
        )
        stabilized = torch.where(raw_valid, stabilized, torch.zeros_like(stabilized))
        return TemporalDepthOutput(
            depth_m=stabilized,
            valid=raw_valid,
            prior_depth_m=prior.depth_m,
            prior_blend_weight=prior.blend_weight,
            log_inverse_depth_correction=log_inverse - raw_log_inverse,
            learned_log_inverse_depth_residual=learned_residual,
            correction_confidence=gate,
            temporal_support=temporal_support & raw_valid,
        )


__all__ = [
    "EncodedRGBDFeatures",
    "TemporalDepthBatch",
    "TemporalDepthOutput",
    "TemporalDepthStabilizer",
    "TemporalDepthStabilizerConfig",
]
