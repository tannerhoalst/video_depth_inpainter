from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class GuidedFilterConfig:
    radius: int = 4
    eps: float = 1e-3
    pad_mode: str = "reflect"


def _box_filter(x: torch.Tensor, radius: int, pad_mode: str) -> torch.Tensor:
    if radius <= 0:
        return x
    k = 2 * radius + 1
    x = F.pad(x, (radius, radius, radius, radius), mode=pad_mode)
    return F.avg_pool2d(x, kernel_size=k, stride=1, padding=0)


class GuidedFilterUpsampler(nn.Module):
    """Edge-aware guided filter upsampling using a low-res guidance image."""

    def __init__(self, cfg: GuidedFilterConfig) -> None:
        super().__init__()
        self.cfg = cfg

    def forward(
        self, delta_low: torch.Tensor, guide_full: torch.Tensor, guide_low: torch.Tensor
    ) -> torch.Tensor:
        if guide_full.shape[2] > 1:
            guide_full = guide_full.mean(dim=2, keepdim=True)
        if guide_low.shape[2] > 1:
            guide_low = guide_low.mean(dim=2, keepdim=True)
        bsz, time, _, height_full, width_full = guide_full.shape
        _, _, _, height_low, width_low = delta_low.shape

        x = delta_low.reshape(bsz * time, 1, height_low, width_low)
        guide = guide_low.reshape(bsz * time, 1, height_low, width_low)

        mean_I = _box_filter(guide, self.cfg.radius, self.cfg.pad_mode)
        mean_p = _box_filter(x, self.cfg.radius, self.cfg.pad_mode)
        mean_Ip = _box_filter(guide * x, self.cfg.radius, self.cfg.pad_mode)
        mean_II = _box_filter(guide * guide, self.cfg.radius, self.cfg.pad_mode)

        cov_Ip = mean_Ip - mean_I * mean_p
        var_I = mean_II - mean_I * mean_I

        a = cov_Ip / (var_I + self.cfg.eps)
        b = mean_p - a * mean_I

        a_up = F.interpolate(
            a, size=(height_full, width_full), mode="bilinear", align_corners=False
        )
        b_up = F.interpolate(
            b, size=(height_full, width_full), mode="bilinear", align_corners=False
        )

        guide_full = guide_full.reshape(bsz * time, 1, height_full, width_full)
        out = a_up * guide_full + b_up
        return out.reshape(bsz, time, 1, height_full, width_full)


class BilinearUpsampler(nn.Module):
    def __init__(self, mode: str = "bilinear") -> None:
        super().__init__()
        self.mode = mode

    def forward(self, delta_low: torch.Tensor, guide_full: torch.Tensor) -> torch.Tensor:
        bsz, time, _, height, width = guide_full.shape
        delta = delta_low.reshape(bsz * time, 1, delta_low.shape[-2], delta_low.shape[-1])
        delta_up = F.interpolate(delta, size=(height, width), mode=self.mode, align_corners=False)
        return delta_up.reshape(bsz, time, 1, height, width)


class ConvexUpsampler(nn.Module):
    """RAFT-style convex upsampling using predicted mixing weights."""

    def __init__(self, up_factor: int) -> None:
        super().__init__()
        if up_factor < 1:
            raise ValueError("up_factor must be >= 1.")
        self.up_factor = up_factor

    def forward(self, delta_low: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        bsz, time, _, height_low, width_low = delta_low.shape
        s = self.up_factor
        expected = s * s * 9
        if mask.shape[2] != expected:
            raise ValueError(f"Expected mask channels {expected}, got {mask.shape[2]}.")

        delta = delta_low.reshape(bsz * time, 1, height_low, width_low)
        mask = mask.reshape(bsz * time, expected, height_low, width_low)
        mask = mask.view(bsz * time, 9, s, s, height_low, width_low)
        mask = torch.softmax(mask, dim=1)

        neighbors = F.unfold(delta, kernel_size=3, padding=1)
        neighbors = neighbors.view(bsz * time, 9, 1, 1, height_low, width_low)
        up = (mask * neighbors).sum(dim=1)
        up = up.permute(0, 3, 1, 4, 2).contiguous()
        up = up.view(bsz * time, height_low * s, width_low * s)
        return up.view(bsz, time, 1, height_low * s, width_low * s)
