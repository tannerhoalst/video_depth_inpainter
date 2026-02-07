"""Appearance augmentations for ConfidenceNet (Phase 8)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import torch
import torch.nn.functional as F


@dataclass
class AppearanceAugmentConfig:
    p_compress: float = 0.35
    p_exposure: float = 0.35
    p_blur: float = 0.2
    p_noise: float = 0.2
    p_sharpen: float = 0.15
    exposure_range: float = 0.25
    gamma_range: float = 0.15
    noise_std: float = 0.02
    blur_sigma_range: Tuple[float, float] = (0.6, 1.5)
    sharpen_amount_range: Tuple[float, float] = (0.1, 0.4)
    compress_scales: Tuple[int, ...] = (2, 4, 8)
    compress_quant_bits: int = 6
    temporal_consistent: bool = True
    exposure_flicker_jitter: float = 0.05
    gamma_flicker_jitter: float = 0.05


class ConfidenceAppearanceAugment:
    """Apply lightweight RGB degradations before feature extraction."""

    def __init__(self, cfg: AppearanceAugmentConfig):
        self.cfg = cfg

    @staticmethod
    def _rand_uniform(low: float, high: float) -> float:
        return float(low + (high - low) * torch.rand(1).item())

    def _gaussian_kernel(
        self, sigma: float, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        radius = max(1, int(math.ceil(2.0 * sigma)))
        size = 2 * radius + 1
        coords = torch.arange(size, device=device, dtype=dtype) - radius
        kernel_1d = torch.exp(-(coords * coords) / (2.0 * sigma * sigma))
        kernel_1d = kernel_1d / kernel_1d.sum()
        kernel_2d = kernel_1d[:, None] * kernel_1d[None, :]
        return kernel_2d

    def _blur(self, x: torch.Tensor, sigma: float) -> torch.Tensor:
        kernel = self._gaussian_kernel(sigma, x.device, x.dtype)
        kernel = kernel.expand(x.shape[0], 1, kernel.shape[0], kernel.shape[1])
        x4d = x.unsqueeze(0)
        return F.conv2d(x4d, kernel, padding=kernel.shape[-1] // 2, groups=x.shape[0]).squeeze(0)

    def _compress(self, x: torch.Tensor, down: int, quant_bits: int) -> torch.Tensor:
        H, W = x.shape[-2], x.shape[-1]
        if down <= 1 or min(H, W) < down * 2:
            return x
        h_small = max(1, H // down)
        w_small = max(1, W // down)
        x4d = x.unsqueeze(0)
        x_small = F.interpolate(x4d, size=(h_small, w_small), mode="bilinear", align_corners=False)
        x_up = F.interpolate(x_small, size=(H, W), mode="nearest").squeeze(0)
        bits = int(quant_bits)
        if bits > 0:
            levels = float(2**bits - 1)
            x_up = torch.round(x_up * levels) / levels
        return x_up

    def _exposure(self, x: torch.Tensor, gain: float, gamma: float) -> torch.Tensor:
        x = torch.clamp(x * gain, 0.0, 1.0)
        return torch.clamp(x**gamma, 0.0, 1.0)

    def _noise(self, x: torch.Tensor, noise_std: float) -> torch.Tensor:
        noise = torch.randn_like(x) * float(noise_std)
        return torch.clamp(x + noise, 0.0, 1.0)

    def _sharpen(self, x: torch.Tensor, sigma: float, amount: float) -> torch.Tensor:
        blurred = self._blur(x, sigma)
        return torch.clamp(x + amount * (x - blurred), 0.0, 1.0)

    def __call__(self, rgb_seq: Sequence[torch.Tensor]) -> List[torch.Tensor]:
        out: List[torch.Tensor] = []
        if not self.cfg.temporal_consistent:
            for rgb in rgb_seq:
                x = rgb
                if torch.rand(1).item() < self.cfg.p_exposure:
                    gain = 1.0 + self._rand_uniform(
                        -self.cfg.exposure_range, self.cfg.exposure_range
                    )
                    gamma = 1.0 + self._rand_uniform(-self.cfg.gamma_range, self.cfg.gamma_range)
                    x = self._exposure(x, gain, gamma)
                if torch.rand(1).item() < self.cfg.p_blur:
                    sigma = self._rand_uniform(*self.cfg.blur_sigma_range)
                    x = self._blur(x, sigma)
                if torch.rand(1).item() < self.cfg.p_noise:
                    x = self._noise(x, self.cfg.noise_std)
                if torch.rand(1).item() < self.cfg.p_sharpen:
                    sigma = self._rand_uniform(*self.cfg.blur_sigma_range)
                    amount = self._rand_uniform(*self.cfg.sharpen_amount_range)
                    x = self._sharpen(x, sigma, amount)
                if torch.rand(1).item() < self.cfg.p_compress:
                    idx = int(torch.randint(0, len(self.cfg.compress_scales), (1,)).item())
                    down = int(self.cfg.compress_scales[idx])
                    x = self._compress(x, down, self.cfg.compress_quant_bits)
                out.append(torch.clamp(x, 0.0, 1.0))
            return out

        do_exposure = torch.rand(1).item() < self.cfg.p_exposure
        do_blur = torch.rand(1).item() < self.cfg.p_blur
        do_noise = torch.rand(1).item() < self.cfg.p_noise
        do_sharpen = torch.rand(1).item() < self.cfg.p_sharpen
        do_compress = torch.rand(1).item() < self.cfg.p_compress

        gain_base = 1.0 + self._rand_uniform(-self.cfg.exposure_range, self.cfg.exposure_range)
        gamma_base = 1.0 + self._rand_uniform(-self.cfg.gamma_range, self.cfg.gamma_range)
        blur_sigma = self._rand_uniform(*self.cfg.blur_sigma_range)
        sharpen_sigma = self._rand_uniform(*self.cfg.blur_sigma_range)
        sharpen_amount = self._rand_uniform(*self.cfg.sharpen_amount_range)
        scale_idx = int(torch.randint(0, len(self.cfg.compress_scales), (1,)).item())
        downscale = int(self.cfg.compress_scales[scale_idx])

        for rgb in rgb_seq:
            x = rgb
            if do_exposure:
                gain = gain_base + self._rand_uniform(
                    -self.cfg.exposure_flicker_jitter, self.cfg.exposure_flicker_jitter
                )
                gamma = gamma_base + self._rand_uniform(
                    -self.cfg.gamma_flicker_jitter, self.cfg.gamma_flicker_jitter
                )
                x = self._exposure(x, gain, gamma)
            if do_blur:
                x = self._blur(x, blur_sigma)
            if do_noise:
                x = self._noise(x, self.cfg.noise_std)
            if do_sharpen:
                x = self._sharpen(x, sharpen_sigma, sharpen_amount)
            if do_compress:
                x = self._compress(x, downscale, self.cfg.compress_quant_bits)
            out.append(torch.clamp(x, 0.0, 1.0))
        return out


__all__ = ["AppearanceAugmentConfig", "ConfidenceAppearanceAugment"]
