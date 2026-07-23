from __future__ import annotations

from contextlib import nullcontext
from typing import Callable, Protocol, Sequence

import torch
from torch.nn import functional as F

from .artifacts import FlowResult
from .config import FlowConfig


class CorrespondenceProvider(Protocol):
    def estimate(self, source_rgb: torch.Tensor, target_rgb: torch.Tensor) -> FlowResult: ...

    def estimate_batch(
        self,
        pairs: Sequence[tuple[torch.Tensor, torch.Tensor]],
        *,
        progress: Callable[[int, int], None] | None = None,
    ) -> list[FlowResult]: ...


def _as_image_batch(image: torch.Tensor) -> torch.Tensor:
    if image.ndim == 3:
        image = image.unsqueeze(0)
    if image.ndim != 4 or image.shape[0] != 1 or image.shape[1] != 3:
        raise ValueError(f"Expected one RGB image shaped [3,H,W], got {tuple(image.shape)}.")
    if not torch.isfinite(image).all():
        raise ValueError("RGB image contains non-finite values.")
    return image


class TorchvisionRAFTProvider:
    """Torchvision RAFT backend with exact padding and native-pixel flow restoration."""

    def __init__(self, config: FlowConfig) -> None:
        from torchvision.models.optical_flow import (
            Raft_Large_Weights,
            Raft_Small_Weights,
            raft_large,
            raft_small,
        )

        backend = config.backend.lower()
        if backend == "torchvision_raft_large":
            weights_type = Raft_Large_Weights
            builder = raft_large
        elif backend == "torchvision_raft_small":
            weights_type = Raft_Small_Weights
            builder = raft_small
        else:
            raise ValueError(f"Unsupported Torchvision RAFT backend: {config.backend}")

        weights = (
            weights_type.DEFAULT if config.weights == "DEFAULT" else weights_type[config.weights]
        )
        self._model = builder(weights=weights, progress=True).eval().to(config.device)
        self._transforms = weights.transforms()
        self._device = torch.device(config.device)
        self._name = f"{config.backend}:{weights.name}"
        dtype_by_name = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "fp16": torch.float16,
        }
        if config.amp_dtype not in dtype_by_name:
            raise ValueError(f"Unsupported flow amp_dtype: {config.amp_dtype}")
        self._amp_dtype = dtype_by_name[config.amp_dtype]
        self._batch_size = config.batch_size

    @torch.inference_mode()
    def estimate(self, source_rgb: torch.Tensor, target_rgb: torch.Tensor) -> FlowResult:
        return self.estimate_batch([(source_rgb, target_rgb)])[0]

    @torch.inference_mode()
    def estimate_batch(
        self,
        pairs: Sequence[tuple[torch.Tensor, torch.Tensor]],
        *,
        progress: Callable[[int, int], None] | None = None,
    ) -> list[FlowResult]:
        results: list[FlowResult] = []
        total = len(pairs)
        if progress is not None:
            progress(0, total)
        for offset in range(0, len(pairs), self._batch_size):
            chunk = pairs[offset : offset + self._batch_size]
            results.extend(self._estimate_chunk(chunk))
            if progress is not None:
                progress(min(offset + len(chunk), total), total)
        return results

    def _estimate_chunk(
        self, pairs: Sequence[tuple[torch.Tensor, torch.Tensor]]
    ) -> list[FlowResult]:
        if not pairs:
            return []
        source = torch.cat([_as_image_batch(pair[0]) for pair in pairs]).to(
            self._device, dtype=torch.float32
        )
        target = torch.cat([_as_image_batch(pair[1]) for pair in pairs]).to(
            self._device, dtype=torch.float32
        )
        if source.shape != target.shape:
            raise ValueError("Source and target RGB frames must have identical shapes.")
        _, _, height, width = source.shape
        pad_h = (-height) % 8
        pad_w = (-width) % 8
        source = F.pad(source, (0, pad_w, 0, pad_h), mode="replicate")
        target = F.pad(target, (0, pad_w, 0, pad_h), mode="replicate")
        source, target = self._transforms(source, target)
        autocast = (
            torch.autocast(device_type="cuda", dtype=self._amp_dtype)
            if self._device.type == "cuda"
            else nullcontext()
        )
        with autocast:
            flows = self._model(source, target)[-1][:, :, :height, :width]
        outputs: list[FlowResult] = []
        for flow in flows:
            flow = flow.permute(1, 2, 0).contiguous().float()
            valid = torch.isfinite(flow).all(dim=-1)
            flow = torch.where(valid.unsqueeze(-1), flow, torch.zeros_like(flow))
            outputs.append(
                FlowResult(
                    flow=flow,
                    confidence=valid.to(dtype=torch.float32),
                    valid=valid,
                    model_name=self._name,
                    metadata={"padding_bottom": pad_h, "padding_right": pad_w},
                )
            )
        return outputs


class PrecomputedFlowProvider:
    """Deterministic provider for tests and externally generated flow."""

    def __init__(self, result: FlowResult) -> None:
        self.result = result

    def estimate(self, source_rgb: torch.Tensor, target_rgb: torch.Tensor) -> FlowResult:
        del target_rgb
        height, width = source_rgb.shape[-2:]
        if self.result.flow.shape[:2] != (height, width):
            raise ValueError("Precomputed flow resolution does not match input frames.")
        return self.result

    def estimate_batch(
        self,
        pairs: Sequence[tuple[torch.Tensor, torch.Tensor]],
        *,
        progress: Callable[[int, int], None] | None = None,
    ) -> list[FlowResult]:
        total = len(pairs)
        if progress is not None:
            progress(0, total)
        results = []
        for index, (source, target) in enumerate(pairs, start=1):
            results.append(self.estimate(source, target))
            if progress is not None:
                progress(index, total)
        return results


def build_correspondence_provider(config: FlowConfig) -> CorrespondenceProvider:
    if config.backend.startswith("torchvision_raft_"):
        return TorchvisionRAFTProvider(config)
    raise ValueError(f"Unknown correspondence backend: {config.backend}")
