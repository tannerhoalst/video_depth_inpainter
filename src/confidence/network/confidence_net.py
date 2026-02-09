"""Lightweight multi-head ConfidenceNet (Phase 6).

Shared encoder-decoder trunk with four heads:
 - c_depth   : sigmoid
 - c_covis   : sigmoid
 - b_covis   : sigmoid
 - e_u       : raw log-space output (log(E_u + eps))

The geometry-grounded relative pose branch is implemented by `MambaRGBDPose`.

Architecture: small UNet with dilated residual blocks in the bottleneck.
Defaults follow the recommendations in docs/confidence_todo.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mamba_rgbd_pose import MambaRGBDPose, MambaRGBDPoseConfig

# ------------------ building blocks ------------------ #


def _make_activation(name: str) -> nn.Module:
    name = name.lower()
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
    in_channels: int = 10
    base_channels: int = 32
    num_levels: int = 3  # encoder depth
    num_blocks: int = 2  # residual blocks per stage
    dilations: Tuple[int, ...] = (1, 2, 4)  # applied in bottleneck
    norm: str = "gn"  # "bn" | "gn" | "identity"
    act: str = "relu"
    pose_cfg: MambaRGBDPoseConfig = field(default_factory=MambaRGBDPoseConfig)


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
        # Head layer definitions
        head_in = C
        self.head_depth = nn.Conv2d(head_in, 1, kernel_size=1)
        self.head_covis = nn.Conv2d(head_in, 1, kernel_size=1)
        self.head_boundary = nn.Conv2d(head_in, 1, kernel_size=1)
        self.head_eu = nn.Conv2d(head_in, 1, kernel_size=1)
        self.pose_estimator = MambaRGBDPose(config.pose_cfg)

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

        # heads at full resolution
        c_depth = torch.sigmoid(self.head_depth(x))
        c_covis = torch.sigmoid(self.head_covis(x))
        b_covis = torch.sigmoid(self.head_boundary(x))
        # e_u is log(E_u + eps) in pixel-units; apply exp() downstream to recover E_u.
        e_u = self.head_eu(x)
        return {
            "c_depth": c_depth,
            "c_covis": c_covis,
            "b_covis": b_covis,
            "e_u": e_u,
        }

    def predict_pose(
        self,
        rgb_prev: torch.Tensor,
        invdepth_prev: torch.Tensor,
        rgb_curr: torch.Tensor,
        invdepth_curr: torch.Tensor,
    ) -> torch.Tensor:
        return self.pose_estimator(rgb_prev, invdepth_prev, rgb_curr, invdepth_curr)


__all__ = ["ConfidenceNet", "ConfidenceNetConfig"]
