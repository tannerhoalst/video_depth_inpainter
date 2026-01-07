from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from ssm.model import Patchify, SpatialEncoder, TemporalMambaCore


@dataclass
class VideoMambaAdapterConfig:
    in_channels: int = 7
    spatial_channels: int = 64
    spatial_layers: int = 2
    temporal_embed_dim: int = 128
    temporal_depth: int = 6
    patch_size: int = 2
    ssm_cfg: dict = field(default_factory=lambda: {"d_state": 16, "d_conv": 4, "expand": 2})
    drop_path_rate: float = 0.0
    rms_norm: bool = False
    fused_add_norm: bool = False
    residual_in_fp32: bool = True
    bimamba: bool = True
    out_channels: Optional[int] = None


class VideoMambaEncoder(nn.Module):
    def __init__(self, cfg: VideoMambaAdapterConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.spatial_encoder = SpatialEncoder(
            in_channels=cfg.in_channels,
            out_channels=cfg.spatial_channels,
            layers=cfg.spatial_layers,
        )
        self.patchify = Patchify(
            in_channels=cfg.spatial_channels,
            embed_dim=cfg.temporal_embed_dim,
            patch_size=cfg.patch_size,
        )
        self.temporal_core = TemporalMambaCore(
            embed_dim=cfg.temporal_embed_dim,
            depth=cfg.temporal_depth,
            ssm_cfg=cfg.ssm_cfg,
            drop_path_rate=cfg.drop_path_rate,
            rms_norm=cfg.rms_norm,
            fused_add_norm=cfg.fused_add_norm,
            residual_in_fp32=cfg.residual_in_fp32,
            bimamba=cfg.bimamba,
        )
        out_channels = cfg.out_channels or cfg.spatial_channels
        self.out_proj = (
            nn.Identity()
            if out_channels == cfg.spatial_channels
            else nn.Conv2d(cfg.spatial_channels, out_channels, kernel_size=1)
        )

    def init_state(
        self,
        batch_size: int,
        grid_shape: Tuple[int, int],
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> Sequence[object]:
        grid_h, grid_w = grid_shape
        return self.temporal_core.init_ssm_state(
            batch_size=batch_size * grid_h * grid_w,
            device=device,
            dtype=dtype,
        )

    @staticmethod
    def _apply_gate(x: torch.Tensor) -> torch.Tensor:
        if x.shape[2] < 7:
            return x
        gate = torch.clamp(x[:, :, 6:7], 0.0, 1.0)
        x = x.clone()
        x[:, :, 4:6] = x[:, :, 4:6] * gate
        return x

    def forward(
        self,
        x: torch.Tensor,
        *,
        state: Optional[Sequence[object]] = None,
        return_state: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, Optional[Sequence[object]]]:
        if x.dim() == 4:
            x = x.unsqueeze(1)
        if x.dim() != 5:
            raise ValueError("Expected input shaped (B, T, C, H, W).")
        x = self._apply_gate(x)

        bsz, time, channels, height, width = x.shape
        x = x.reshape(bsz * time, channels, height, width)
        features = self.spatial_encoder(x)
        features = features.reshape(bsz, time, -1, height, width)

        tokens, meta = self.patchify.patchify(features)
        bsz, time, num_tokens, embed_dim = tokens.shape
        tokens = tokens.permute(0, 2, 1, 3).reshape(bsz * num_tokens, time, embed_dim)

        if state is None and return_state:
            grid_shape = self.patchify.grid_size(height, width)
            state = self.init_state(
                batch_size=bsz,
                grid_shape=grid_shape,
                device=tokens.device,
                dtype=tokens.dtype,
            )

        tokens, state = self.temporal_core(tokens, ssm_state=state)
        tokens = tokens.reshape(bsz, num_tokens, time, embed_dim).permute(0, 2, 1, 3)
        features = self.patchify.unpatchify(tokens, meta)

        features = features.reshape(bsz * time, features.shape[2], height, width)
        out = self.out_proj(features)
        out = out.reshape(bsz, time, -1, height, width)
        if return_state:
            return out, state
        return out

    @staticmethod
    def flatten_for_cross_attention(context: torch.Tensor) -> torch.Tensor:
        if context.dim() != 5:
            raise ValueError("Context must be shaped (B, T, C, H, W).")
        bsz, time, channels, height, width = context.shape
        return context.permute(0, 1, 3, 4, 2).reshape(bsz, time * height * width, channels)


__all__ = ["VideoMambaAdapterConfig", "VideoMambaEncoder"]
