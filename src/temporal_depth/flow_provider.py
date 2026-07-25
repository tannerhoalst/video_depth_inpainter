"""Frozen bidirectional RAFT provider for canonical temporal correspondence."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence
from urllib.parse import urlparse

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .correspondence import (
    CorrespondenceValidationConfig,
    forward_backward_cycle_error,
    sample_with_flow,
    validate_bidirectional_correspondence,
)


@dataclass(frozen=True, slots=True)
class FrozenRAFTConfig:
    weights: str = "C_T_SKHT_V2"
    pad_multiple: int = 8
    autocast_dtype: torch.dtype | None = torch.bfloat16
    cycle_confidence_scale_px: float = 1.0
    photometric_confidence_scale: float = 0.1
    validity: CorrespondenceValidationConfig = CorrespondenceValidationConfig()

    def __post_init__(self) -> None:
        if self.pad_multiple < 1:
            raise ValueError("pad_multiple must be positive.")
        if self.autocast_dtype not in {None, torch.float16, torch.bfloat16}:
            raise ValueError("autocast_dtype must be None, float16, or bfloat16.")
        if self.cycle_confidence_scale_px <= 0:
            raise ValueError("cycle_confidence_scale_px must be positive.")
        if self.photometric_confidence_scale <= 0:
            raise ValueError("photometric_confidence_scale must be positive.")


@dataclass(frozen=True, slots=True)
class DirectionalFlowEvidence:
    """Target-grid evidence for one target-to-neighbor direction."""

    flow_target_to_neighbor: Tensor
    flow_neighbor_to_target: Tensor
    cycle_error_px: Tensor
    confidence: Tensor
    occlusion_probability: Tensor
    in_bounds: Tensor
    valid: Tensor


@dataclass(frozen=True, slots=True)
class BidirectionalFlowEvidence:
    target_to_neighbor: DirectionalFlowEvidence
    neighbor_to_target: DirectionalFlowEvidence


class FrozenBidirectionalRAFT(nn.Module):
    """Run both RAFT directions in one batch and derive conservative validity.

    Model weights are loaded lazily. Tests and specialized deployments may inject an estimator
    implementing ``forward(image1, image2) -> Tensor | Sequence[Tensor]``.
    """

    def __init__(
        self,
        config: FrozenRAFTConfig | None = None,
        *,
        estimator: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.config = config or FrozenRAFTConfig()
        self.estimator = estimator
        if self.estimator is not None:
            self._freeze(self.estimator)

    @staticmethod
    def _freeze(model: nn.Module) -> None:
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)

    def _ensure_estimator(self, device: torch.device) -> nn.Module:
        if self.estimator is None:
            from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

            try:
                weights = Raft_Large_Weights[self.config.weights]
            except KeyError as exc:
                choices = ", ".join(Raft_Large_Weights.__members__)
                raise ValueError(
                    f"Unknown RAFT weights {self.config.weights!r}; choose one of {choices}."
                ) from exc
            self.estimator = raft_large(weights=weights, progress=True)
            self._freeze(self.estimator)
        self.estimator.to(device)
        return self.estimator

    def checkpoint_sha256(self, device: torch.device | str) -> str:
        """Materialize and hash the exact torchvision checkpoint used by this provider."""

        if self.estimator is not None:
            raise ValueError(
                "An injected estimator has no discoverable torchvision checkpoint file."
            )
        from torchvision.models.optical_flow import Raft_Large_Weights

        try:
            weights = Raft_Large_Weights[self.config.weights]
        except KeyError as exc:
            raise ValueError(f"Unknown RAFT weights: {self.config.weights!r}.") from exc
        self._ensure_estimator(torch.device(device))
        filename = Path(urlparse(weights.url).path).name
        checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / filename
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Materialized RAFT checkpoint is missing: {checkpoint}.")
        digest = hashlib.sha256()
        with checkpoint.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def config_sha256(self) -> str:
        payload = asdict(self.config)
        payload["autocast_dtype"] = (
            str(self.config.autocast_dtype)
            if self.config.autocast_dtype is not None
            else None
        )
        encoded = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        return hashlib.sha256(encoded).hexdigest()

    @staticmethod
    def _validate_images(target: Tensor, neighbor: Tensor) -> None:
        if target.ndim != 4 or target.shape[1] != 3:
            raise ValueError("target must have shape [B,3,H,W].")
        if neighbor.shape != target.shape:
            raise ValueError("neighbor must have the same shape as target.")
        if not target.is_floating_point() or not neighbor.is_floating_point():
            raise TypeError("RAFT input images must use a floating dtype.")
        if not torch.isfinite(target).all() or not torch.isfinite(neighbor).all():
            raise ValueError("RAFT input images must be finite.")
        if torch.any((target < 0) | (target > 1)) or torch.any(
            (neighbor < 0) | (neighbor > 1)
        ):
            raise ValueError("RAFT input images must lie in [0,1].")

    def _pad(self, value: Tensor) -> tuple[Tensor, tuple[int, int]]:
        height, width = value.shape[-2:]
        pad_height = (-height) % self.config.pad_multiple
        pad_width = (-width) % self.config.pad_multiple
        return F.pad(value, (0, pad_width, 0, pad_height), mode="replicate"), (
            pad_height,
            pad_width,
        )

    @staticmethod
    def _final_flow(output: Tensor | Sequence[Tensor]) -> Tensor:
        flow = output[-1] if isinstance(output, Sequence) else output
        if not isinstance(flow, Tensor) or flow.ndim != 4 or flow.shape[1] != 2:
            raise ValueError("RAFT estimator must return flow shaped [B,2,H,W].")
        return flow

    def _estimate(self, image1: Tensor, image2: Tensor) -> Tensor:
        estimator = self._ensure_estimator(image1.device)
        autocast_enabled = image1.device.type == "cuda" and self.config.autocast_dtype is not None
        with torch.inference_mode(), torch.autocast(
            device_type=image1.device.type,
            dtype=self.config.autocast_dtype,
            enabled=autocast_enabled,
        ):
            output = estimator(image1, image2)
        return self._final_flow(output).float()

    def _directional_evidence(
        self,
        target: Tensor,
        neighbor: Tensor,
        forward: Tensor,
        backward: Tensor,
        *,
        same_shot: bool,
    ) -> DirectionalFlowEvidence:
        cycle_error, in_bounds = forward_backward_cycle_error(forward, backward)
        sampled_neighbor, photometric_in_bounds = sample_with_flow(neighbor, forward)
        photometric_error = (target - sampled_neighbor).abs().mean(dim=1)
        cycle_confidence = torch.exp(
            -cycle_error / self.config.cycle_confidence_scale_px
        )
        photometric_confidence = torch.exp(
            -photometric_error / self.config.photometric_confidence_scale
        )
        confidence = (cycle_confidence * photometric_confidence).clamp(0, 1)
        occlusion_probability = (1 - cycle_confidence).clamp(0, 1)
        in_bounds &= photometric_in_bounds
        confidence = torch.where(in_bounds, confidence, torch.zeros_like(confidence))
        occlusion_probability = torch.where(
            in_bounds,
            occlusion_probability,
            torch.ones_like(occlusion_probability),
        )
        validation = validate_bidirectional_correspondence(
            forward,
            backward,
            confidence,
            occlusion_probability,
            same_shot=same_shot,
            config=self.config.validity,
        )
        valid = validation.valid & in_bounds
        return DirectionalFlowEvidence(
            flow_target_to_neighbor=forward,
            flow_neighbor_to_target=backward,
            cycle_error_px=cycle_error,
            confidence=confidence,
            occlusion_probability=occlusion_probability,
            in_bounds=in_bounds,
            valid=valid,
        )

    def forward(
        self,
        target: Tensor,
        neighbor: Tensor,
        *,
        same_shot: bool = True,
    ) -> BidirectionalFlowEvidence:
        self._validate_images(target, neighbor)
        batch, _, height, width = target.shape
        target_padded, padding = self._pad(target)
        neighbor_padded, _ = self._pad(neighbor)
        image1 = torch.cat((target_padded, neighbor_padded), dim=0).mul(2).sub(1)
        image2 = torch.cat((neighbor_padded, target_padded), dim=0).mul(2).sub(1)
        both = self._estimate(image1.contiguous(), image2.contiguous())
        if both.shape[0] != 2 * batch or both.shape[-2:] != image1.shape[-2:]:
            raise ValueError("RAFT output does not match its padded input batch and resolution.")
        forward, backward = both[:batch], both[batch:]
        pad_height, pad_width = padding
        del pad_height, pad_width
        forward = forward[..., :height, :width]
        backward = backward[..., :height, :width]
        target_float = target.float()
        neighbor_float = neighbor.float()
        return BidirectionalFlowEvidence(
            target_to_neighbor=self._directional_evidence(
                target_float,
                neighbor_float,
                forward,
                backward,
                same_shot=same_shot,
            ),
            neighbor_to_target=self._directional_evidence(
                neighbor_float,
                target_float,
                backward,
                forward,
                same_shot=same_shot,
            ),
        )


__all__ = [
    "BidirectionalFlowEvidence",
    "DirectionalFlowEvidence",
    "FrozenBidirectionalRAFT",
    "FrozenRAFTConfig",
]
