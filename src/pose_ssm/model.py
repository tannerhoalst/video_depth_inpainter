"""RGB-D Mamba pose estimator for relative camera motion."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from mamba_ssm import Mamba


@dataclass(frozen=True)
class PoseSSMOutput:
    pose_rel: torch.Tensor
    pose_mu: torch.Tensor
    pose_logvar: torch.Tensor

    def pose_sigma(self, *, v_min: float, v_max: float) -> torch.Tensor:
        logvar = torch.clamp(self.pose_logvar, min=float(v_min), max=float(v_max))
        return torch.exp(0.5 * logvar)

    def pose_risk(
        self,
        *,
        t_quantile: float,
        eps_pose: float,
        v_min: float,
        v_max: float,
    ) -> torch.Tensor:
        sigma = self.pose_sigma(v_min=v_min, v_max=v_max)
        risk_log = self.pose_mu + float(t_quantile) * sigma
        return torch.clamp(torch.exp(risk_log) - float(eps_pose), min=0.0)

    def w_pose(
        self,
        *,
        tau_pose: float,
        t_quantile: float,
        eps_pose: float,
        v_min: float,
        v_max: float,
    ) -> torch.Tensor:
        risk = self.pose_risk(
            t_quantile=t_quantile,
            eps_pose=eps_pose,
            v_min=v_min,
            v_max=v_max,
        )
        return torch.exp(-risk / max(float(tau_pose), 1e-8))


@dataclass
class MambaRGBDPoseConfig:
    d_model: int = 128
    d_state: int = 16
    d_conv: int = 4
    expand: int = 2
    # Recommended input normalization: clamp(rho, 0, max_expected) / max_expected.
    invdepth_scale: float = 10.0
    invdepth_max: float = 10.0
    # CoordConv channels are required for rotation-vs-translation disambiguation.
    use_coord_channels: bool = True
    pose_v_min: float = 2.0 * math.log(0.05)
    pose_v_max: float = 2.0 * math.log(2.0)
    pose_eps: float = 1e-2
    pose_tau: float = 0.25
    pose_t_quantile: float = 1.637744

    def __post_init__(self) -> None:
        if not self.use_coord_channels:
            raise ValueError(
                "MambaRGBDPose requires coordinate channels; "
                "use_coord_channels=False is unsupported."
            )
        if float(self.invdepth_scale) <= 0.0:
            raise ValueError("invdepth_scale must be > 0.")
        if float(self.invdepth_max) <= 0.0:
            raise ValueError("invdepth_max must be > 0.")
        if float(self.pose_tau) <= 0.0:
            raise ValueError("pose_tau must be > 0.")
        if float(self.pose_eps) <= 0.0:
            raise ValueError("pose_eps must be > 0.")
        if float(self.pose_v_min) > float(self.pose_v_max):
            raise ValueError("pose_v_min must be <= pose_v_max.")


class MambaRGBDPose(nn.Module):
    """Estimate relative pose from RGB_{t-1}, invdepth_{t-1}, RGB_t, invdepth_t."""

    def __init__(self, cfg: MambaRGBDPoseConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or MambaRGBDPoseConfig()
        cfg = self.cfg

        in_ch = 10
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
        self.pose_head = nn.Linear(cfg.d_model, 6)
        self.uncertainty_head = nn.Linear(cfg.d_model, 2)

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

    @staticmethod
    def _normalize_invdepth(
        invdepth: torch.Tensor,
        *,
        invdepth_max: float,
        invdepth_scale: float,
    ) -> torch.Tensor:
        inv_max = max(float(invdepth_max), 1e-6)
        inv_scale = max(float(invdepth_scale), 1e-6)
        return torch.clamp(invdepth, min=0.0, max=inv_max) / inv_scale

    def forward(
        self,
        rgb_prev: torch.Tensor,
        invdepth_prev: torch.Tensor,
        rgb_curr: torch.Tensor,
        invdepth_curr: torch.Tensor,
    ) -> PoseSSMOutput:
        if rgb_prev.device.type != "cuda":
            raise RuntimeError(
                "MambaRGBDPose requires CUDA execution; got "
                f"device={rgb_prev.device.type!r}. "
                "Set --device cuda and ensure CUDA Mamba kernels are available."
            )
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

        invdepth_prev = self._normalize_invdepth(
            invdepth_prev,
            invdepth_max=self.cfg.invdepth_max,
            invdepth_scale=self.cfg.invdepth_scale,
        )
        invdepth_curr = self._normalize_invdepth(
            invdepth_curr,
            invdepth_max=self.cfg.invdepth_max,
            invdepth_scale=self.cfg.invdepth_scale,
        )

        x = torch.cat([rgb_prev, invdepth_prev, rgb_curr, invdepth_curr], dim=1)
        coord = self._coord_grid(
            batch=x.shape[0],
            height=x.shape[-2],
            width=x.shape[-1],
            device=x.device,
            dtype=x.dtype,
        )
        x = torch.cat([x, coord], dim=1)
        if x.shape[1] != 10:
            raise RuntimeError(f"Expected 10 input channels for MambaRGBDPose, got {x.shape[1]}.")

        feat = self.encoder(x).flatten(1)  # (B, d_model)
        seq = feat.unsqueeze(1)  # (B, 1, d_model)
        seq_out = self.pose_mamba(seq)
        final = seq_out[:, -1, :]
        pose_rel = self.pose_head(final)
        pose_mu_logvar = self.uncertainty_head(final)
        return PoseSSMOutput(
            pose_rel=pose_rel,
            pose_mu=pose_mu_logvar[:, 0],
            pose_logvar=pose_mu_logvar[:, 1],
        )


def pose_weight_from_output(output: PoseSSMOutput, cfg: MambaRGBDPoseConfig) -> torch.Tensor:
    return output.w_pose(
        tau_pose=float(cfg.pose_tau),
        t_quantile=float(cfg.pose_t_quantile),
        eps_pose=float(cfg.pose_eps),
        v_min=float(cfg.pose_v_min),
        v_max=float(cfg.pose_v_max),
    )


__all__ = [
    "MambaRGBDPose",
    "MambaRGBDPoseConfig",
    "PoseSSMOutput",
    "pose_weight_from_output",
]
