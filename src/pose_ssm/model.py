"""RGB-D Mamba pose estimator for relative camera motion."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import torch
import torch.nn as nn
from mamba_ssm import Mamba


@dataclass
class MambaRGBDPoseConfig:
    d_model: int = 128
    d_state: int = 16
    d_conv: int = 4
    expand: int = 2
    invdepth_scale: float = 2.0
    invdepth_max: float = 4.0
    use_coord_channels: bool = True


class MambaRGBDPose(nn.Module):
    """Estimate relative pose from RGB_{t-1}, invdepth_{t-1}, RGB_t, invdepth_t."""

    def __init__(self, cfg: MambaRGBDPoseConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or MambaRGBDPoseConfig()
        cfg = self.cfg
        self._cpu_mamba_supported: bool | None = None
        self._cpu_fallback_warned = False

        in_ch = 8 + (2 if cfg.use_coord_channels else 0)
        self.encoder = nn.Sequential(
            nn.Conv2d(in_ch, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 96),
            nn.SiLU(inplace=True),
            nn.Conv2d(96, cfg.d_model, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8 if cfg.d_model >= 8 else 1, cfg.d_model),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.pose_mamba = Mamba(
            d_model=cfg.d_model,
            d_state=cfg.d_state,
            d_conv=cfg.d_conv,
            expand=cfg.expand,
        )
        self.head = nn.Linear(cfg.d_model, 6)

    @staticmethod
    def _ensure_chw_depth(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4 and x.shape[1] == 1:
            return x
        if x.dim() == 3:
            return x.unsqueeze(1)
        raise ValueError(f"Expected depth as (B,1,H,W) or (B,H,W), got {tuple(x.shape)}.")

    @staticmethod
    def _coord_grid(batch: int, height: int, width: int, device, dtype) -> torch.Tensor:
        ys = torch.linspace(-1.0, 1.0, steps=height, device=device, dtype=dtype)
        xs = torch.linspace(-1.0, 1.0, steps=width, device=device, dtype=dtype)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        grid = torch.stack([xx, yy], dim=0).unsqueeze(0)
        return grid.expand(batch, -1, -1, -1)

    def _apply_pose_mamba(self, seq: torch.Tensor) -> torch.Tensor:
        """Run Mamba when supported; fall back gracefully on non-CUDA kernels."""
        if seq.device.type == "cuda":
            return self.pose_mamba(seq)
        if self._cpu_mamba_supported is False:
            return seq
        try:
            out = self.pose_mamba(seq)
        except RuntimeError as exc:
            msg = str(exc)
            if "x.is_cuda" not in msg:
                raise
            self._cpu_mamba_supported = False
            if not self._cpu_fallback_warned:
                warnings.warn(
                    "pose_ssm Mamba CUDA kernels are unavailable on this device; "
                    "falling back to identity sequence mixer.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self._cpu_fallback_warned = True
            return seq
        self._cpu_mamba_supported = True
        return out

    def forward(
        self,
        rgb_prev: torch.Tensor,
        invdepth_prev: torch.Tensor,
        rgb_curr: torch.Tensor,
        invdepth_curr: torch.Tensor,
    ) -> torch.Tensor:
        if rgb_prev.dim() != 4 or rgb_prev.shape[1] != 3:
            raise ValueError(f"rgb_prev must be (B,3,H,W), got {tuple(rgb_prev.shape)}.")
        if rgb_curr.shape != rgb_prev.shape:
            raise ValueError(
                f"rgb_curr must match rgb_prev shape, got {tuple(rgb_curr.shape)} vs "
                f"{tuple(rgb_prev.shape)}."
            )
        invdepth_prev = self._ensure_chw_depth(invdepth_prev)
        invdepth_curr = self._ensure_chw_depth(invdepth_curr)
        if (
            invdepth_prev.shape[-2:] != rgb_prev.shape[-2:]
            or invdepth_curr.shape[-2:] != rgb_prev.shape[-2:]
        ):
            raise ValueError("RGB and invdepth spatial shapes must match.")

        inv_max = max(float(self.cfg.invdepth_max), 1e-6)
        inv_scale = max(float(self.cfg.invdepth_scale), 1e-6)
        invdepth_prev = torch.clamp(invdepth_prev, min=0.0, max=inv_max) / inv_scale
        invdepth_curr = torch.clamp(invdepth_curr, min=0.0, max=inv_max) / inv_scale

        x = torch.cat([rgb_prev, invdepth_prev, rgb_curr, invdepth_curr], dim=1)
        if self.cfg.use_coord_channels:
            coord = self._coord_grid(
                batch=x.shape[0],
                height=x.shape[-2],
                width=x.shape[-1],
                device=x.device,
                dtype=x.dtype,
            )
            x = torch.cat([x, coord], dim=1)

        feat = self.encoder(x).flatten(1)  # (B, d_model)
        seq = feat.unsqueeze(1)  # (B, 1, d_model)
        seq_out = self._apply_pose_mamba(seq)
        return self.head(seq_out[:, -1, :])  # (B, 6)


__all__ = ["MambaRGBDPose", "MambaRGBDPoseConfig"]
