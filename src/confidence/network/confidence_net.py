"""Temporal ConfidenceNet (Phase 6, upgraded contract).

Shared encoder-decoder trunk with heads:
- m_mu / m_logvar: metric log-error distribution parameters
- eu_mu_prev / eu_logvar_prev: previous-direction reprojection distribution
- eu_mu_next / eu_logvar_next: next-direction reprojection distribution
- c_covis_sharp_prev / c_covis_sharp_next: directional covisibility probabilities
- b_covis: occlusion-boundary probability

The probability heads also expose their pre-sigmoid logits for numerically stable training.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# ------------------ building blocks ------------------ #


def _make_activation(name: str) -> nn.Module:
    name = name.lower()
    if name == "silu":
        return nn.SiLU(inplace=True)
    if name == "relu":
        return nn.ReLU(inplace=True)
    if name == "leaky_relu":
        return nn.LeakyReLU(0.1, inplace=True)
    if name == "gelu":
        return nn.GELU()
    raise ValueError(f"Unsupported activation: {name}")


def _make_norm(norm: str, num_channels: int) -> nn.Module:
    norm = norm.lower()
    if norm == "bn":
        return nn.BatchNorm2d(num_channels)
    if norm == "gn":
        return nn.GroupNorm(8 if num_channels >= 8 else 1, num_channels)
    if norm == "identity":
        return nn.Identity()
    raise ValueError(f"Unsupported norm: {norm}")


class ConvBlock(nn.Module):
    """Conv-Norm-Act with configurable kernel and dilation."""

    def __init__(
        self, in_ch: int, out_ch: int, k: int = 3, d: int = 1, norm: str = "gn", act: str = "relu"
    ):
        super().__init__()
        pad = d * (k // 2)
        self.conv = nn.Conv2d(in_ch, out_ch, k, padding=pad, dilation=d, bias=False)
        self.norm = _make_norm(norm, out_ch)
        self.act = _make_activation(act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class ResBlock(nn.Module):
    """Two conv blocks with residual skip."""

    def __init__(self, channels: int, d: int = 1, norm: str = "gn", act: str = "relu"):
        super().__init__()
        self.block1 = ConvBlock(channels, channels, k=3, d=d, norm=norm, act=act)
        self.block2 = ConvBlock(channels, channels, k=3, d=d, norm=norm, act=act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block1(x)
        out = self.block2(out)
        return out + x


# ------------------ configuration ------------------ #


@dataclass
class ConfidenceNetConfig:
    in_channels: int = 12
    base_channels: int = 32
    num_levels: int = 3  # encoder depth
    dilations: Tuple[int, ...] = (1, 2, 4)  # context stack in bottleneck
    covis_boundary_channels: int = 16
    norm: str = "gn"  # "bn" | "gn" | "identity"
    act: str = "silu"


# ------------------ main network ------------------ #


class ConfidenceNet(nn.Module):
    def __init__(self, config: ConfidenceNetConfig = ConfidenceNetConfig()):
        super().__init__()
        self.cfg = config
        C = config.base_channels

        # Encoder
        self.enc_stem = ConvBlock(config.in_channels, C, k=3, d=1, norm=config.norm, act=config.act)
        enc_channels = [C]
        enc_blocks = []
        for lvl in range(1, config.num_levels):
            c_in = C * (2 ** (lvl - 1))
            c_out = C * (2**lvl)
            enc_blocks.append(
                nn.Sequential(
                    nn.Conv2d(c_in, c_out, kernel_size=3, stride=2, padding=1, bias=False),
                    _make_norm(config.norm, c_out),
                    _make_activation(config.act),
                )
            )
            enc_channels.append(c_out)
        self.enc_down = nn.ModuleList(enc_blocks)

        # Bottleneck with dilated residual blocks
        bottleneck: Iterable[nn.Module] = []
        bottleneck_ch = C * (2 ** (config.num_levels - 1))
        for d in config.dilations:
            bottleneck.append(ResBlock(bottleneck_ch, d=d, norm=config.norm, act=config.act))
        self.bottleneck = nn.Sequential(*bottleneck)

        # Decoder
        dec_blocks = []
        for lvl in reversed(range(1, config.num_levels)):
            c_in = C * (2**lvl)
            c_skip = C * (2 ** (lvl - 1))
            dec_blocks.append(
                ConvBlock(
                    in_ch=c_in + c_skip,
                    out_ch=c_skip,
                    k=3,
                    d=1,
                    norm=config.norm,
                    act=config.act,
                )
            )
        self.dec_blocks = nn.ModuleList(dec_blocks)
        # Shared prediction feature map.
        head_in = C

        # Metric uncertainty heads.
        self.head_m_mu = nn.Conv2d(head_in, 1, kernel_size=1)
        self.head_m_logvar = nn.Conv2d(head_in, 1, kernel_size=1)

        # Boundary-aware directional covisibility branch.
        self.boundary_feat = ConvBlock(
            head_in,
            config.covis_boundary_channels,
            k=3,
            d=1,
            norm=config.norm,
            act=config.act,
        )
        covis_in = head_in + config.covis_boundary_channels
        self.head_covis_prev = nn.Conv2d(covis_in, 1, kernel_size=1)
        self.head_covis_next = nn.Conv2d(covis_in, 1, kernel_size=1)
        self.head_boundary = nn.Conv2d(config.covis_boundary_channels, 1, kernel_size=1)

        # Reprojection uncertainty heads.
        self.head_eu_mu_prev = nn.Conv2d(head_in, 1, kernel_size=1)
        self.head_eu_logvar_prev = nn.Conv2d(head_in, 1, kernel_size=1)
        self.head_eu_mu_next = nn.Conv2d(head_in, 1, kernel_size=1)
        self.head_eu_logvar_next = nn.Conv2d(head_in, 1, kernel_size=1)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        # Confidence v-heads should start from a stable prior variance:
        # v = log(sigma^2), sigma ~= 0.25 in log-error space.
        logvar_init = 2.0 * math.log(0.25)
        nn.init.zeros_(self.head_eu_logvar_prev.weight)
        nn.init.zeros_(self.head_eu_logvar_next.weight)
        nn.init.zeros_(self.head_m_logvar.weight)
        if self.head_eu_logvar_prev.bias is not None:
            nn.init.constant_(self.head_eu_logvar_prev.bias, logvar_init)
        if self.head_eu_logvar_next.bias is not None:
            nn.init.constant_(self.head_eu_logvar_next.bias, logvar_init)
        if self.head_m_logvar.bias is not None:
            nn.init.constant_(self.head_m_logvar.bias, logvar_init)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        # x: B x Cin x H x W
        skips = []
        x = self.enc_stem(x)
        skips.append(x)
        for down in self.enc_down:
            x = down(x)
            skips.append(x)

        x = self.bottleneck(x)

        # decoder: iterate levels reversed except stem
        for dec_block, level in zip(self.dec_blocks, reversed(range(1, self.cfg.num_levels))):
            skip = skips[level - 1]
            x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
            x = torch.cat([x, skip], dim=1)
            x = dec_block(x)

        # Heads at full resolution.
        m_mu = self.head_m_mu(x)
        m_logvar = self.head_m_logvar(x)
        eu_mu_prev = self.head_eu_mu_prev(x)
        eu_logvar_prev = self.head_eu_logvar_prev(x)
        eu_mu_next = self.head_eu_mu_next(x)
        eu_logvar_next = self.head_eu_logvar_next(x)

        boundary_feat = self.boundary_feat(x)
        b_covis_logits = self.head_boundary(boundary_feat)
        b_covis = torch.sigmoid(b_covis_logits)
        covis_input = torch.cat([x, boundary_feat], dim=1)
        c_covis_sharp_prev_logits = self.head_covis_prev(covis_input)
        c_covis_sharp_next_logits = self.head_covis_next(covis_input)
        c_covis_sharp_prev = torch.sigmoid(c_covis_sharp_prev_logits)
        c_covis_sharp_next = torch.sigmoid(c_covis_sharp_next_logits)
        c_covis_sharp_bi = torch.maximum(c_covis_sharp_prev, c_covis_sharp_next)

        return {
            "m_mu": m_mu,
            "m_logvar": m_logvar,
            "eu_mu_prev": eu_mu_prev,
            "eu_logvar_prev": eu_logvar_prev,
            "eu_mu_next": eu_mu_next,
            "eu_logvar_next": eu_logvar_next,
            "c_covis_sharp_prev_logits": c_covis_sharp_prev_logits,
            "c_covis_sharp_next_logits": c_covis_sharp_next_logits,
            "b_covis_logits": b_covis_logits,
            "c_covis_sharp_prev": c_covis_sharp_prev,
            "c_covis_sharp_next": c_covis_sharp_next,
            "c_covis_sharp_bi": c_covis_sharp_bi,
            "b_covis": b_covis,
        }


__all__ = ["ConfidenceNet", "ConfidenceNetConfig"]
