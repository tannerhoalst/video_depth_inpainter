from __future__ import annotations

from dataclasses import dataclass

import torch
from depth_pro import create_model_and_transforms
from torch import nn


@dataclass
class DepthProLossConfig:
    chunk_size: int = 4
    precision: torch.dtype = torch.bfloat16
    autocast_dtype: torch.dtype = torch.bfloat16
    channels_last: bool = True
    allow_input_grad: bool = False


class DepthProLossProvider(nn.Module):
    def __init__(self, cfg: DepthProLossConfig) -> None:
        super().__init__()
        self.cfg = cfg
        if not torch.cuda.is_available():
            raise RuntimeError("DepthProLossProvider requires CUDA for production execution.")
        model, _ = create_model_and_transforms(
            device=torch.device("cuda"),
            precision=cfg.precision,
            autocast_dtype=cfg.autocast_dtype,
            channels_last=cfg.channels_last,
        )
        model.eval()
        for param in model.parameters():
            param.requires_grad = False
        self.model = model

    def _preprocess(self, frames: torch.Tensor) -> torch.Tensor:
        if frames.dim() != 4:
            raise ValueError("Expected frames shaped (B, 3, H, W).")
        x = frames
        x = torch.clamp(x, 0.0, 1.0)
        x = (x - 0.5) / 0.5
        device = next(self.model.parameters()).device
        x = x.to(device=device, dtype=self.cfg.autocast_dtype)
        if self.cfg.channels_last:
            x = x.to(memory_format=torch.channels_last)
        return x

    def _infer_depth(self, frames: torch.Tensor) -> torch.Tensor:
        height, width = frames.shape[-2:]
        resize = height != self.model.img_size or width != self.model.img_size
        if resize:
            frames = torch.nn.functional.interpolate(
                frames,
                size=(self.model.img_size, self.model.img_size),
                mode="bilinear",
                align_corners=False,
            )
        autocast_dtype = getattr(self.model, "_autocast_dtype", None)
        use_autocast = autocast_dtype is not None and frames.device.type == "cuda"
        autocast_ctx = (
            torch.autocast(device_type="cuda", dtype=autocast_dtype)
            if use_autocast
            else torch.autocast(device_type="cpu", dtype=torch.float32, enabled=False)
        )
        with autocast_ctx:
            inv_depth, fov_deg = self.model(frames)
        if fov_deg is None:
            f_px = torch.tensor(width, device=frames.device, dtype=inv_depth.dtype)
        else:
            f_px = 0.5 * width / torch.tan(0.5 * torch.deg2rad(fov_deg.to(inv_depth.dtype)))
        inv_depth = inv_depth * (width / f_px)
        if resize:
            inv_depth = torch.nn.functional.interpolate(
                inv_depth, size=(height, width), mode="bilinear", align_corners=False
            )
        depth = 1.0 / torch.clamp(inv_depth, min=1e-4, max=1e4)
        return depth.squeeze(1)

    def forward(
        self,
        pred_rgb: torch.Tensor,
        target_depth: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        if pred_rgb.dim() != 5:
            raise ValueError("pred_rgb must be shaped (B, T, 3, H, W).")
        if target_depth.dim() != 4:
            raise ValueError("target_depth must be shaped (B, T, H, W).")
        if mask.dim() != 4:
            raise ValueError("mask must be shaped (B, T, H, W).")

        bsz, time, _, height, width = pred_rgb.shape
        pred_flat = pred_rgb.reshape(bsz * time, 3, height, width)
        tgt_flat = target_depth.reshape(bsz * time, height, width)
        mask_flat = mask.reshape(bsz * time, height, width)

        total = pred_flat.shape[0]
        chunk = max(1, int(self.cfg.chunk_size))
        losses = []
        for start in range(0, total, chunk):
            end = min(total, start + chunk)
            frames = pred_flat[start:end]
            depth_tgt = tgt_flat[start:end]
            mask_t = mask_flat[start:end]

            x = self._preprocess(frames)
            if self.cfg.allow_input_grad:
                pred_depth = self._infer_depth(x)
            else:
                with torch.no_grad():
                    pred_depth = self.model.infer(x)["depth"]
                if pred_depth.dim() == 2:
                    pred_depth = pred_depth.unsqueeze(0)
            pred_depth = pred_depth.to(dtype=depth_tgt.dtype)

            diff = torch.abs(pred_depth - depth_tgt) * mask_t
            denom = torch.clamp(mask_t.sum(), min=1.0)
            losses.append(diff.sum() / denom)

        return torch.stack(losses).mean()


__all__ = ["DepthProLossConfig", "DepthProLossProvider"]
