from __future__ import annotations

import hashlib
import importlib
import math
import sys
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .geometry_adapter import (
    M2SVideoGeometryAdapter,
    build_geometry_conditioning,
    load_geometry_adapter_checkpoint,
)
from .pipeline import InpaintConditioning

_BUNDLED_RUNTIME = Path(__file__).resolve().parent / "_vendor" / "m2svid_runtime"
_TRAINING_ONLY_CHECKPOINT_PREFIXES = ("loss_fn.lpips.",)
M2SVideoProgressCallback = Callable[[Literal["start", "complete"], int, int, bool], None]


def _load_inference_checkpoint(model: nn.Module, checkpoint: Path) -> int:
    """Load released M2SVid weights while rejecting non-LPIPS incompatibilities."""
    if checkpoint.suffix.lower() != ".pt":
        raise ValueError(f"Released M2SVid inference requires a .pt checkpoint: {checkpoint}")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping) or not isinstance(payload.get("module"), Mapping):
        raise ValueError("M2SVid checkpoint must contain a 'module' state dictionary.")

    state_dict: dict[str, Tensor] = {}
    ignored_training_keys: list[str] = []
    for stored_key, value in payload["module"].items():
        if not isinstance(stored_key, str) or not isinstance(value, Tensor):
            raise ValueError("M2SVid checkpoint state entries must map strings to tensors.")
        key = stored_key.removeprefix("module.")
        if key in state_dict:
            raise ValueError(f"Duplicate M2SVid state key after prefix removal: {key}")
        if key.startswith(_TRAINING_ONLY_CHECKPOINT_PREFIXES):
            ignored_training_keys.append(key)
        else:
            state_dict[key] = value

    incompatible = model.load_state_dict(state_dict, strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            "M2SVid inference checkpoint is incompatible: "
            f"missing={incompatible.missing_keys}, unexpected={incompatible.unexpected_keys}"
        )
    print(
        f"Restored M2SVid inference weights from {checkpoint} "
        f"(excluded {len(ignored_training_keys)} training-only LPIPS tensors).",
        flush=True,
    )
    return len(ignored_training_keys)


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
    phase = (
        torch.arange(overlap, device=current_right.device, dtype=current_right.dtype) + 0.5
    ) / overlap
    alpha = (
        torch.sin(phase * (torch.pi / 2))
        .square()
        .reshape(
            1,
            overlap,
            1,
            1,
            1,
        )
    )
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
    geometry_adapter_checkpoint: Path | None = None
    geometry_adapter_checkpoint_sha256: str | None = None
    device: str = "cuda:0"
    dtype: torch.dtype = torch.float16
    fps_condition: float = 30.0
    frames_per_window: int = 25
    temporal_overlap: int = 5
    tile_size: int = 320
    tile_overlap: int = 64
    generate_all_tiles: bool = True
    mask_closing_kernel: int = 11
    mask_dilation_kernel: int = 3
    seed: int = 17

    def __post_init__(self) -> None:
        if not math.isfinite(self.fps_condition) or self.fps_condition <= 0:
            raise ValueError("fps_condition must be finite and positive.")
        if self.frames_per_window != 25:
            raise ValueError("Released M2SVid weights require 25-frame padded windows.")
        if not 0 <= self.temporal_overlap < self.frames_per_window:
            raise ValueError("temporal_overlap must lie in [0, frames_per_window).")
        if self.tile_size < 64 or self.tile_size % 64:
            raise ValueError("tile_size must be a positive multiple of 64.")
        if not 0 <= self.tile_overlap < self.tile_size:
            raise ValueError("tile_overlap must lie in [0, tile_size).")
        if self.tile_overlap % 8:
            raise ValueError("tile_overlap must align to the 8-pixel latent grid.")
        adapter_fields = (
            self.geometry_adapter_checkpoint,
            self.geometry_adapter_checkpoint_sha256,
        )
        if (adapter_fields[0] is None) != (adapter_fields[1] is None):
            raise ValueError("Geometry-adapter checkpoint and SHA-256 must be configured together.")
        digest = self.geometry_adapter_checkpoint_sha256
        if digest is not None and (
            len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise ValueError("Geometry-adapter SHA-256 must be lowercase hexadecimal.")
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
        self.geometry_adapter: M2SVideoGeometryAdapter | None = None
        self.geometry_adapter_metadata: dict[str, str] | None = None
        self._progress_callback = progress_callback
        if eager:
            self._ensure_model()

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        cfg = self.config
        required = [cfg.runtime_root, cfg.model_config, cfg.checkpoint, cfg.open_clip_checkpoint]
        if cfg.geometry_adapter_checkpoint is not None:
            required.append(cfg.geometry_adapter_checkpoint)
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
            _load_inference_checkpoint(model, cfg.checkpoint.resolve())
        device = torch.device(cfg.device)
        if device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("M2SVid production inference requires CUDA.")
        model = model.to(device=device, dtype=cfg.dtype).eval()
        geometry_adapter = None
        geometry_adapter_metadata = None
        if cfg.geometry_adapter_checkpoint is not None:
            if cfg.geometry_adapter_checkpoint_sha256 is None:
                raise RuntimeError("Geometry-adapter identity is unexpectedly absent.")
            (
                geometry_adapter,
                geometry_adapter_metadata,
            ) = load_geometry_adapter_checkpoint(
                cfg.geometry_adapter_checkpoint,
                expected_checkpoint_sha256=cfg.geometry_adapter_checkpoint_sha256,
                base_checkpoint=cfg.checkpoint,
                device=device,
                dtype=cfg.dtype,
            )
        self.geometry_adapter = geometry_adapter
        self.geometry_adapter_metadata = geometry_adapter_metadata
        self._model = model
        return self._model

    @staticmethod
    def _window_starts(length: int, window: int, overlap: int) -> list[int]:
        return temporal_window_starts(length, window, overlap)

    @staticmethod
    def _axis_starts(length: int, tile: int, overlap: int) -> list[int]:
        if length <= tile:
            return [0]
        stride = tile - overlap
        span = length - tile
        segment_count = math.ceil(span / stride)
        return [round(segment * span / segment_count) for segment in range(segment_count + 1)]

    @staticmethod
    def _axis_blend_weight(
        tile: int,
        position: int,
        starts: list[int],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        """Return a flat-core, complementary raised-cosine halo weight."""

        weight = torch.ones(tile, device=device, dtype=dtype)
        if position > 0:
            overlap = starts[position - 1] + tile - starts[position]
            if overlap > 0:
                phase = (torch.arange(overlap, device=device, dtype=dtype) + 0.5) / overlap
                weight[:overlap] = torch.sin(phase * (torch.pi / 2)).square()
        if position + 1 < len(starts):
            overlap = starts[position] + tile - starts[position + 1]
            if overlap > 0:
                phase = (torch.arange(overlap, device=device, dtype=dtype) + 0.5) / overlap
                weight[-overlap:] = torch.cos(phase * (torch.pi / 2)).square()
        return weight

    @classmethod
    def _blend_weight(
        cls,
        tile: int,
        y_position: int,
        x_position: int,
        y_starts: list[int],
        x_starts: list[int],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        y = cls._axis_blend_weight(
            tile,
            y_position,
            y_starts,
            device=device,
            dtype=dtype,
        )
        x = cls._axis_blend_weight(
            tile,
            x_position,
            x_starts,
            device=device,
            dtype=dtype,
        )
        return (y[:, None] * x[None, :])[None, None]

    def _frame_noise_seed(
        self,
        frame_index: int,
        batch_index: int,
        stream: str,
    ) -> int:
        identity = f"{self.config.seed}:{stream}:{batch_index}:{frame_index}".encode()
        digest = hashlib.blake2b(identity, digest_size=8).digest()
        return int.from_bytes(digest, "little") & ((1 << 63) - 1)

    def _initial_noise(
        self,
        frame_indices: Tensor,
        latent_height: int,
        latent_width: int,
        *,
        device: torch.device,
        stream: str = "diffusion",
    ) -> Tensor:
        if frame_indices.ndim != 2:
            raise ValueError("frame_indices must have shape [B,T].")
        noise = torch.empty(
            (*frame_indices.shape, 4, latent_height, latent_width),
            device=device,
            dtype=torch.float32,
        )
        for batch_index in range(frame_indices.shape[0]):
            for time_index in range(frame_indices.shape[1]):
                frame_index = int(frame_indices[batch_index, time_index])
                generator = torch.Generator(device=device)
                generator.manual_seed(self._frame_noise_seed(frame_index, batch_index, stream))
                noise[batch_index, time_index] = torch.randn(
                    (4, latent_height, latent_width),
                    generator=generator,
                    device=device,
                    dtype=torch.float32,
                )
        return noise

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

    def _generate_window(
        self,
        left: Tensor,
        warped: Tensor,
        mask: Tensor,
        initial_noise: Tensor,
        conditioning_noise: Tensor,
        geometry: Tensor | None,
    ) -> Tensor:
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
            initial_noise = torch.cat(
                (
                    initial_noise,
                    initial_noise[:, -1:].expand(-1, pad, -1, -1, -1),
                ),
                dim=1,
            )
            conditioning_noise = torch.cat(
                (
                    conditioning_noise,
                    conditioning_noise[:, -1:].expand(-1, pad, -1, -1, -1),
                ),
                dim=1,
            )
            if geometry is not None:
                geometry = torch.cat(
                    (
                        geometry,
                        geometry[:, -1:].expand(-1, pad, -1, -1, -1),
                    ),
                    dim=1,
                )
        rgb_zeroing_mask, attention_mask = self._prepare_masks(mask)
        masked_warped = warped.masked_fill(rgb_zeroing_mask.unsqueeze(2), 0.0)
        latent_mask = F.interpolate(
            attention_mask.reshape(batch * window, 1, height, width).float(),
            size=(height // 8, width // 8),
            mode="bilinear",
            align_corners=False,
        ).reshape(batch, window, 1, height // 8, width // 8)
        device = torch.device(self.config.device)
        flat_conditioning_noise = conditioning_noise.reshape(
            batch * window,
            4,
            height // 8,
            width // 8,
        )
        full_conditioning_noise = (
            F.interpolate(
                flat_conditioning_noise,
                size=(height, width),
                mode="nearest",
            )
            .reshape(batch, window, 4, height, width)
            .to(dtype=self.config.dtype)
        )
        model_input = {
            "video": (left.permute(0, 2, 1, 3, 4) * 2.0 - 1.0).to(device),
            "video_2nd_view": (left.permute(0, 2, 1, 3, 4) * 2.0 - 1.0).to(device),
            "reprojected_video": (masked_warped.permute(0, 2, 1, 3, 4) * 2.0 - 1.0).to(device),
            "reprojected_mask": (latent_mask.permute(0, 2, 1, 3, 4) * 2.0 - 1.0).to(device),
            "fps_id": torch.full(
                (batch,), self.config.fps_condition, device=device, dtype=torch.float32
            ),
            "motion_bucket_id": torch.full((batch,), 127, device=device),
            "caption": [""] * batch,
            "reprojected_conditioning_noise": full_conditioning_noise[:, :, :3].permute(
                0, 2, 1, 3, 4
            ),
            "second_view_conditioning_noise": full_conditioning_noise[:, :, 1:4].permute(
                0, 2, 1, 3, 4
            ),
        }
        if self.geometry_adapter is not None:
            if geometry is None:
                raise RuntimeError("Geometry conditioning is required by the loaded adapter.")
            model_input["geometry_residuals"] = self.geometry_adapter(
                geometry.to(device=device, dtype=self.config.dtype),
                latent_height=height // 8,
                latent_width=width // 8,
            )
        flattened_noise = initial_noise.reshape(
            batch * window,
            4,
            height // 8,
            width // 8,
        )
        with torch.inference_mode():
            generated = model.generate(
                model_input,
                initial_noise=flattened_noise,
            )["generated-video"]
        output = ((generated + 1.0) / 2.0).clamp(0.0, 1.0)
        return output[:, :, :time].permute(0, 2, 1, 3, 4).to(left.device, left.dtype)

    def _generate_spatial_tiles(
        self,
        left: Tensor,
        warped: Tensor,
        mask: Tensor,
        frame_indices: Tensor,
        geometry: Tensor | None,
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
        geometry_pad = pad_video(geometry) if geometry is not None else None
        padded_height, padded_width = left_pad.shape[-2:]
        initial_noise = self._initial_noise(
            frame_indices,
            padded_height // 8,
            padded_width // 8,
            device=left.device,
        )
        conditioning_noise = self._initial_noise(
            frame_indices,
            padded_height // 8,
            padded_width // 8,
            device=left.device,
            stream="conditioning",
        )
        y_starts = self._axis_starts(padded_height, tile, self.config.tile_overlap)
        x_starts = self._axis_starts(padded_width, tile, self.config.tile_overlap)
        positions = [
            (y_position, x_position, top, left_index)
            for y_position, top in enumerate(y_starts)
            for x_position, left_index in enumerate(x_starts)
        ]
        output = torch.zeros_like(left_pad)
        weights = torch.zeros_like(left_pad[:, :, :1])
        for tile_index, (y_position, x_position, top, left_index) in enumerate(positions):
            region = (..., slice(top, top + tile), slice(left_index, left_index + tile))
            latent_region = (
                ...,
                slice(top // 8, (top + tile) // 8),
                slice(left_index // 8, (left_index + tile) // 8),
            )
            tile_mask = mask_pad[region]
            requires_generation = self.config.generate_all_tiles or bool(tile_mask.any())
            if self._progress_callback is not None:
                self._progress_callback(
                    "start",
                    tile_index + 1,
                    len(positions),
                    requires_generation,
                )
            if requires_generation:
                generated = self._generate_window(
                    left_pad[region],
                    warped_pad[region],
                    tile_mask,
                    initial_noise[latent_region],
                    conditioning_noise[latent_region],
                    geometry_pad[region] if geometry_pad is not None else None,
                )
            else:
                generated = warped_pad[region]
            blend = self._blend_weight(
                tile,
                y_position,
                x_position,
                y_starts,
                x_starts,
                device=left.device,
                dtype=left.dtype,
            )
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
        return len(self._axis_starts(padded_height, tile, self.config.tile_overlap)) * len(
            self._axis_starts(padded_width, tile, self.config.tile_overlap)
        )

    def forward(self, conditioning: InpaintConditioning) -> Tensor:
        if self.config.geometry_adapter_checkpoint is not None and self.geometry_adapter is None:
            self._ensure_model()
        left = conditioning.left_video
        warped = conditioning.warped_right
        mask = conditioning.mask.bool()
        expected_mask_shape = left.shape[:2] + left.shape[-2:]
        if left.ndim != 5 or warped.shape != left.shape or mask.shape != expected_mask_shape:
            raise ValueError("M2SVid conditioning tensors have inconsistent shapes.")
        batch, time = left.shape[:2]
        frame_indices = conditioning.frame_indices
        if frame_indices is None:
            frame_indices = (
                torch.arange(
                    time,
                    device=left.device,
                    dtype=torch.int64,
                )
                .unsqueeze(0)
                .expand(batch, -1)
            )
        elif frame_indices.shape != (batch, time):
            raise ValueError("M2SVid frame_indices must have shape [B,T].")
        geometry = (
            build_geometry_conditioning(conditioning, self.geometry_adapter.config)
            if self.geometry_adapter is not None
            else None
        )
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
                frame_indices[:, start:stop],
                geometry[:, start:stop] if geometry is not None else None,
            )
            temporal_weight = torch.ones(
                (1, stop - start, 1, 1, 1), device=left.device, dtype=left.dtype
            )
            overlap = min(self.config.temporal_overlap, (stop - start) // 2)
            if overlap and len(starts) > 1:
                phase = (
                    torch.arange(overlap, device=left.device, dtype=left.dtype) + 0.5
                ) / overlap
                ramp = torch.sin(phase * (torch.pi / 2)).square()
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
