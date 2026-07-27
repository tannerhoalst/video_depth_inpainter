from __future__ import annotations

import importlib
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .pipeline import InpaintConditioning

_BUNDLED_RUNTIME = Path(__file__).resolve().parent / "_vendor" / "m2svid_runtime"
M2SVideoProgressCallback = Callable[[Literal["start", "complete"], int, int, bool], None]


def temporal_window_starts(length: int, window: int, overlap: int) -> list[int]:
    if length <= 0 or window <= 0:
        raise ValueError("length and window must be positive.")
    if not 0 <= overlap < window:
        raise ValueError("overlap must lie in [0, window).")
    if length <= window:
        return [0]
    stride = window - overlap
    starts = list(range(0, length - window + 1, stride))
    final = length - window
    if starts[-1] != final:
        starts.append(final)
    return starts


def blend_temporal_overlap(
    previous_right: Tensor,
    current_right: Tensor,
    previous_edit_mask: Tensor,
    current_edit_mask: Tensor,
) -> Tensor:
    """Blend generated overlap while copying trusted fused pixels exactly."""
    if previous_right.ndim != 5 or current_right.ndim != 5:
        raise ValueError("Overlap videos must have shape [B,T,C,H,W].")
    if previous_right.shape != current_right.shape:
        raise ValueError("Overlap videos must have identical shapes.")
    expected_mask = previous_right.shape[:2] + previous_right.shape[-2:]
    if previous_edit_mask.shape != expected_mask or current_edit_mask.shape != expected_mask:
        raise ValueError("Overlap edit masks must have shape [B,T,H,W].")
    overlap = previous_right.shape[1]
    if overlap <= 0:
        raise ValueError("Overlap videos must contain at least one frame.")
    alpha = torch.linspace(
        1 / (overlap + 1),
        overlap / (overlap + 1),
        overlap,
        device=current_right.device,
        dtype=current_right.dtype,
    ).reshape(1, overlap, 1, 1, 1)
    blended = previous_right * (1 - alpha) + current_right * alpha
    both_editable = previous_edit_mask & current_edit_mask
    previous_is_only_trusted = ~previous_edit_mask & current_edit_mask
    trusted = torch.where(
        previous_is_only_trusted.unsqueeze(2),
        previous_right,
        current_right,
    )
    return torch.where(both_editable.unsqueeze(2), blended, trusted)


@dataclass(frozen=True)
class M2SVideoConfig:
    runtime_root: Path = _BUNDLED_RUNTIME
    model_config: Path = _BUNDLED_RUNTIME / "m2svid.yaml"
    checkpoint: Path = Path("checkpoints/m2svid/m2svid_weights.pt")
    open_clip_checkpoint: Path = Path("checkpoints/m2svid/open_clip_pytorch_model.bin")
    device: str = "cuda:0"
    dtype: torch.dtype = torch.float16
    fps_condition: int = 30
    frames_per_window: int = 25
    temporal_overlap: int = 5
    tile_size: int = 384
    tile_overlap: int = 64
    mask_closing_kernel: int = 11
    mask_dilation_kernel: int = 3
    seed: int = 17

    def __post_init__(self) -> None:
        if self.frames_per_window != 25:
            raise ValueError("Released M2SVid weights require 25-frame padded windows.")
        if not 0 <= self.temporal_overlap < self.frames_per_window:
            raise ValueError("temporal_overlap must lie in [0, frames_per_window).")
        if self.tile_size < 64 or self.tile_size % 64:
            raise ValueError("tile_size must be a positive multiple of 64.")
        if not 0 <= self.tile_overlap < self.tile_size:
            raise ValueError("tile_overlap must lie in [0, tile_size).")
        for name, value in (
            ("mask_closing_kernel", self.mask_closing_kernel),
            ("mask_dilation_kernel", self.mask_dilation_kernel),
        ):
            if value < 1 or value % 2 == 0:
                raise ValueError(f"{name} must be a positive odd integer.")


@contextmanager
def _temporary_import_paths(*paths: Path) -> Iterator[None]:
    values = [str(path.resolve()) for path in paths]
    sys.path[:0] = values
    try:
        yield
    finally:
        for value in values:
            if value in sys.path:
                sys.path.remove(value)


class M2SVideoInpainter(nn.Module):
    """Adapter for the released one-step, mask-aware M2SVid stereo model."""

    def __init__(
        self,
        config: M2SVideoConfig | None = None,
        *,
        eager: bool = False,
        progress_callback: M2SVideoProgressCallback | None = None,
    ) -> None:
        super().__init__()
        self.config = config or M2SVideoConfig()
        self._model: Any | None = None
        self._progress_callback = progress_callback
        if eager:
            self._ensure_model()

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        cfg = self.config
        required = (cfg.runtime_root, cfg.model_config, cfg.checkpoint, cfg.open_clip_checkpoint)
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError("Missing M2SVid runtime assets: " + ", ".join(missing))
        with _temporary_import_paths(cfg.runtime_root):
            try:
                omega_module = importlib.import_module("omegaconf")
                util_module = importlib.import_module("sgm.util")
                importlib.import_module("m2svid.models_for_sgm.m2svid_model")
            except ImportError as exc:
                raise ImportError(
                    "M2SVid runtime dependencies are unavailable; install the pinned "
                    "production inpainter environment before inference."
                ) from exc
            model_config = omega_module.OmegaConf.load(cfg.model_config)
            embedders = model_config.model.params.conditioner_config.params.emb_models
            embedders[0].params.open_clip_embedding_config.params.version = str(
                cfg.open_clip_checkpoint.resolve()
            )
            # Training-only LPIPS construction downloads a VGG checkpoint and retains
            # needless host memory. The one-step sampler never evaluates this loss.
            model_config.model.params.loss_fn_config.params.image_loss_types = ["l1"]
            # Gradient checkpointing only adds dispatch overhead when autograd is disabled.
            model_config.model.params.network_config.params.use_checkpoint = False
            model = util_module.instantiate_from_config(model_config.model).cpu()
            model.init_from_ckpt(str(cfg.checkpoint.resolve()))
        device = torch.device(cfg.device)
        if device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("M2SVid production inference requires CUDA.")
        self._model = model.to(device=device, dtype=cfg.dtype).eval()
        return self._model

    @staticmethod
    def _window_starts(length: int, window: int, overlap: int) -> list[int]:
        return temporal_window_starts(length, window, overlap)

    @staticmethod
    def _axis_starts(length: int, tile: int, overlap: int) -> list[int]:
        if length <= tile:
            return [0]
        stride = tile - overlap
        starts = list(range(0, length - tile + 1, stride))
        if starts[-1] != length - tile:
            starts.append(length - tile)
        return starts

    @staticmethod
    def _blend_weight(
        height: int,
        width: int,
        overlap: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        if overlap <= 0:
            return torch.ones((1, 1, height, width), device=device, dtype=dtype)
        y = torch.ones(height, device=device, dtype=dtype)
        x = torch.ones(width, device=device, dtype=dtype)
        ramp_y = torch.linspace(1e-3, 1.0, min(overlap, height // 2), device=device, dtype=dtype)
        ramp_x = torch.linspace(1e-3, 1.0, min(overlap, width // 2), device=device, dtype=dtype)
        y[: len(ramp_y)] = ramp_y
        y[-len(ramp_y) :] = ramp_y.flip(0)
        x[: len(ramp_x)] = ramp_x
        x[-len(ramp_x) :] = ramp_x.flip(0)
        return (y[:, None] * x[None, :])[None, None]

    def _prepare_masks(self, mask: Tensor) -> tuple[Tensor, Tensor]:
        """Return upstream-compatible RGB-zeroing and model-attention masks."""
        batch, time, height, width = mask.shape
        flat = mask.reshape(batch * time, 1, height, width).float()
        close_kernel = self.config.mask_closing_kernel
        dilated = F.max_pool2d(
            flat,
            close_kernel,
            stride=1,
            padding=close_kernel // 2,
        )
        closed = 1.0 - F.max_pool2d(
            1.0 - dilated,
            close_kernel,
            stride=1,
            padding=close_kernel // 2,
        )
        dilation_kernel = self.config.mask_dilation_kernel
        closed = closed.reshape(batch, time, height, width) > 0.5
        attention = (
            F.max_pool2d(
                closed.reshape(batch * time, 1, height, width).float(),
                dilation_kernel,
                stride=1,
                padding=dilation_kernel // 2,
            ).reshape(batch, time, height, width)
            > 0.5
        )
        return closed, attention

    def _prepare_mask(self, mask: Tensor) -> Tensor:
        """Return the attention mask used by the released M2SVid checkpoint."""
        return self._prepare_masks(mask)[1]

    def _generate_window(self, left: Tensor, warped: Tensor, mask: Tensor, seed: int) -> Tensor:
        model = self._ensure_model()
        batch, time, _, height, width = left.shape
        window = self.config.frames_per_window
        if time > window:
            raise ValueError("A single M2SVid call cannot exceed 25 frames.")
        if time < window:
            pad = window - time
            left = torch.cat((left, left[:, -1:].expand(-1, pad, -1, -1, -1)), dim=1)
            warped = torch.cat((warped, warped[:, -1:].expand(-1, pad, -1, -1, -1)), dim=1)
            mask = torch.cat((mask, mask[:, -1:].expand(-1, pad, -1, -1)), dim=1)
        rgb_zeroing_mask, attention_mask = self._prepare_masks(mask)
        masked_warped = warped.masked_fill(rgb_zeroing_mask.unsqueeze(2), 0.0)
        latent_mask = F.interpolate(
            attention_mask.reshape(batch * window, 1, height, width).float(),
            size=(height // 8, width // 8),
            mode="bilinear",
            align_corners=False,
        ).reshape(batch, window, 1, height // 8, width // 8)
        device = torch.device(self.config.device)
        model_input = {
            "video": (left.permute(0, 2, 1, 3, 4) * 2.0 - 1.0).to(device),
            "video_2nd_view": (left.permute(0, 2, 1, 3, 4) * 2.0 - 1.0).to(device),
            "reprojected_video": (masked_warped.permute(0, 2, 1, 3, 4) * 2.0 - 1.0).to(device),
            "reprojected_mask": (latent_mask.permute(0, 2, 1, 3, 4) * 2.0 - 1.0).to(device),
            "fps_id": torch.full((batch,), self.config.fps_condition, device=device),
            "motion_bucket_id": torch.full((batch,), 127, device=device),
            "caption": [""] * batch,
        }
        devices = [device.index or 0]
        with torch.random.fork_rng(devices=devices), torch.inference_mode():
            torch.manual_seed(seed)
            generated = model.generate(model_input)["generated-video"]
        output = ((generated + 1.0) / 2.0).clamp(0.0, 1.0)
        return output[:, :, :time].permute(0, 2, 1, 3, 4).to(left.device, left.dtype)

    def _generate_spatial_tiles(
        self, left: Tensor, warped: Tensor, mask: Tensor, seed: int
    ) -> Tensor:
        _, _, _, height, width = left.shape
        tile = min(self.config.tile_size, height, width)
        tile = max(64, tile - tile % 64)
        pad_height = max(tile - height, (-height) % 64)
        pad_width = max(tile - width, (-width) % 64)
        padding = (0, pad_width, 0, pad_height)

        def pad_video(value: Tensor) -> Tensor:
            shape = value.shape
            flat = value.reshape(-1, *shape[-3:])
            padded = F.pad(flat, padding, mode="replicate")
            return padded.reshape(*shape[:-2], padded.shape[-2], padded.shape[-1])

        left_pad = pad_video(left)
        warped_pad = pad_video(warped)
        mask_pad = F.pad(mask.float(), padding, mode="replicate") > 0.5
        padded_height, padded_width = left_pad.shape[-2:]
        y_starts = self._axis_starts(padded_height, tile, self.config.tile_overlap)
        x_starts = self._axis_starts(padded_width, tile, self.config.tile_overlap)
        positions = [(top, left_index) for top in y_starts for left_index in x_starts]
        output = torch.zeros_like(left_pad)
        weights = torch.zeros_like(left_pad[:, :, :1])
        blend = self._blend_weight(
            tile,
            tile,
            self.config.tile_overlap,
            device=left.device,
            dtype=left.dtype,
        )
        for tile_index, (top, left_index) in enumerate(positions):
            region = (..., slice(top, top + tile), slice(left_index, left_index + tile))
            tile_mask = mask_pad[region]
            requires_generation = bool(tile_mask.any())
            if self._progress_callback is not None:
                self._progress_callback(
                    "start",
                    tile_index + 1,
                    len(positions),
                    requires_generation,
                )
            if requires_generation:
                generated = self._generate_window(
                    left_pad[region], warped_pad[region], tile_mask, seed + tile_index
                )
            else:
                generated = warped_pad[region]
            output[region] += generated * blend
            weights[region] += blend
            if self._progress_callback is not None:
                self._progress_callback(
                    "complete",
                    tile_index + 1,
                    len(positions),
                    requires_generation,
                )
        return (output / weights.clamp_min(1e-6))[..., :height, :width]

    def spatial_tile_count(self, height: int, width: int) -> int:
        """Return the number of spatial tiles used for one temporal window."""
        if height <= 0 or width <= 0:
            raise ValueError("height and width must be positive.")
        tile = min(self.config.tile_size, height, width)
        tile = max(64, tile - tile % 64)
        padded_height = height + max(tile - height, (-height) % 64)
        padded_width = width + max(tile - width, (-width) % 64)
        return len(
            self._axis_starts(padded_height, tile, self.config.tile_overlap)
        ) * len(self._axis_starts(padded_width, tile, self.config.tile_overlap))

    def forward(self, conditioning: InpaintConditioning) -> Tensor:
        left = conditioning.left_video
        warped = conditioning.warped_right
        mask = conditioning.mask.bool()
        expected_mask_shape = left.shape[:2] + left.shape[-2:]
        if left.ndim != 5 or warped.shape != left.shape or mask.shape != expected_mask_shape:
            raise ValueError("M2SVid conditioning tensors have inconsistent shapes.")
        time = left.shape[1]
        starts = self._window_starts(
            time, self.config.frames_per_window, self.config.temporal_overlap
        )
        accumulated = torch.zeros_like(left)
        weights = torch.zeros_like(left[:, :, :1])
        for index, start in enumerate(starts):
            stop = min(start + self.config.frames_per_window, time)
            generated = self._generate_spatial_tiles(
                left[:, start:stop],
                warped[:, start:stop],
                mask[:, start:stop],
                self.config.seed + index * 1009,
            )
            temporal_weight = torch.ones(
                (1, stop - start, 1, 1, 1), device=left.device, dtype=left.dtype
            )
            overlap = min(self.config.temporal_overlap, (stop - start) // 2)
            if overlap and len(starts) > 1:
                ramp = torch.linspace(1e-3, 1.0, overlap, device=left.device, dtype=left.dtype)
                if index > 0:
                    temporal_weight[:, :overlap, 0, 0, 0] = ramp
                if index + 1 < len(starts):
                    temporal_weight[:, -overlap:, 0, 0, 0] = ramp.flip(0)
            accumulated[:, start:stop] += generated * temporal_weight
            weights[:, start:stop] += temporal_weight
        return accumulated / weights.clamp_min(1e-6)


__all__ = [
    "M2SVideoConfig",
    "M2SVideoInpainter",
    "blend_temporal_overlap",
    "temporal_window_starts",
]
