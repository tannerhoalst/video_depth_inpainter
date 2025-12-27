from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor
from torch.nn import functional as F


@dataclass
class SSMCorruptionConfig:
    enable: bool = True
    scale_jitter_std: float = 0.05
    bias_field_std: float = 0.02
    bias_field_scale: int = 16
    edge_jitter_std: float = 0.02
    edge_jitter_threshold: float = 0.02
    breathing_std: float = 0.02
    breathing_kernel: int = 5


def _grad_mag(x: Tensor) -> Tensor:
    dx = x[..., :, 1:] - x[..., :, :-1]
    dy = x[..., 1:, :] - x[..., :-1, :]
    dx = F.pad(dx, (0, 1, 0, 0))
    dy = F.pad(dy, (0, 0, 0, 1))
    return torch.sqrt(dx * dx + dy * dy + 1e-6)


def apply_corruption(
    rho_seq: Tensor, cfg: SSMCorruptionConfig, generator: Optional[torch.Generator] = None
) -> Tensor:
    if not cfg.enable:
        return rho_seq
    if rho_seq.ndim == 3:
        rho = rho_seq.unsqueeze(0)
    elif rho_seq.ndim == 4:
        rho = rho_seq
    else:
        raise ValueError("rho_seq must be shaped (T,H,W) or (B,T,H,W).")

    bsz, time, height, width = rho.shape
    out = rho.clone()

    if cfg.scale_jitter_std > 0:
        scale = torch.exp(
            torch.randn(bsz, 1, 1, 1, device=rho.device, dtype=rho.dtype, generator=generator)
            * cfg.scale_jitter_std
        )
        out = out * scale

    if cfg.breathing_std > 0 and time > 1:
        noise = torch.randn(bsz, 1, time, device=rho.device, dtype=rho.dtype, generator=generator)
        noise = noise * cfg.breathing_std
        kernel = max(1, int(cfg.breathing_kernel))
        pad = kernel // 2
        noise = F.avg_pool1d(noise, kernel_size=kernel, stride=1, padding=pad)
        scale_t = torch.exp(noise).view(bsz, time, 1, 1)
        out = out * scale_t

    if cfg.bias_field_std > 0:
        grid_h = max(1, int(height // max(1, cfg.bias_field_scale)))
        grid_w = max(1, int(width // max(1, cfg.bias_field_scale)))
        bias = torch.randn(
            bsz, 1, grid_h, grid_w, device=rho.device, dtype=rho.dtype, generator=generator
        )
        bias = bias * cfg.bias_field_std
        bias = F.interpolate(bias, size=(height, width), mode="bilinear", align_corners=False)
        out = out + bias

    if cfg.edge_jitter_std > 0:
        grad = _grad_mag(out)
        mask = (grad > cfg.edge_jitter_threshold).float()
        jitter = torch.randn_like(out, generator=generator) * cfg.edge_jitter_std
        out = out + jitter * mask

    out = torch.clamp(out, min=0.0)
    if rho_seq.ndim == 3:
        return out[0]
    return out


__all__ = ["SSMCorruptionConfig", "apply_corruption"]
