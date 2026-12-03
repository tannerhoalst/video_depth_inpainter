"""Five-frame learned reliability weights for same-pixel RGB-D smoothing."""

import math
from pathlib import Path

import torch
from torch import Tensor, nn

RGBD_CHECKPOINT_SCHEMA = "rgbd-window-smoother-v1"
SYMMETRIC_CHECKPOINT_SCHEMA = "rgbd-window-smoother-symmetric-v1"


def same_pixel_depth_average(
    depth_m: Tensor,
    valid: Tensor,
    target: int,
    *,
    decay: float = 1.0,
    neighbor_weights: Tensor | None = None,
) -> Tensor:
    """Exponentially weighted geometric mean across a shot-local window [B,T,H,W]."""
    if not math.isfinite(decay) or decay < 0:
        raise ValueError("Temporal decay must be finite and nonnegative.")
    offsets = torch.arange(depth_m.shape[1], device=depth_m.device) - target
    weights = torch.exp(-decay * offsets.abs().float())
    log_rho = -torch.where(valid, depth_m, 1.0).clamp_min(1e-6).log()
    weighted = valid.to(log_rho.dtype) * weights[None, :, None, None]
    if neighbor_weights is not None:
        if neighbor_weights.shape != valid.shape:
            raise ValueError("Neighbor weights must match the [B,T,H,W] validity mask.")
        weighted = weighted * neighbor_weights
    average = (log_rho * weighted).sum(dim=1) / weighted.sum(dim=1).clamp_min(1e-6)
    return torch.exp(-average)


class RGBDWindowSmoother(nn.Module):
    """Predict center depth from RGB [B,5,3,H,W], depth and validity [B,5,H,W]."""

    window_size = 5
    rgb_bandwidth = 0.12

    def __init__(
        self, *, symmetric_depth_weights: bool = False, mask_missing_delta: bool = True
    ) -> None:
        super().__init__()
        self.symmetric_depth_weights = symmetric_depth_weights
        self.mask_missing_delta = mask_missing_delta
        self.reliability = nn.Sequential(
            nn.Conv2d(9, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 1, 1),
        )
        # Start exactly at the measured RGB-weighted average.
        nn.init.zeros_(self.reliability[-1].weight)
        nn.init.zeros_(self.reliability[-1].bias)

    def forward(
        self, rgb: Tensor, depth_m: Tensor, valid: Tensor, *, learned: bool = True
    ) -> Tensor:
        if depth_m.ndim != 4 or depth_m.shape[1] != self.window_size:
            raise ValueError("Depth must have shape [B,5,H,W].")
        b, t, h, w = depth_m.shape
        if (
            rgb.shape != (b, t, 3, h, w)
            or valid.shape != depth_m.shape
            or valid.dtype != torch.bool
        ):
            raise ValueError("RGB and boolean depth validity must match the depth grid.")
        center = self.window_size // 2
        valid = valid & depth_m.isfinite() & (depth_m > 0)
        center_rgb = rgb[:, center : center + 1].expand_as(rgb)
        rgb_delta = rgb - center_rgb
        logits = -rgb_delta.abs().mean(dim=2) / self.rgb_bandwidth
        if learned:
            log_depth = torch.where(valid, depth_m, 1.0).log()
            center_log = log_depth[:, center : center + 1].expand_as(log_depth)
            depth_delta = log_depth - center_log
            if self.symmetric_depth_weights and self.mask_missing_delta:
                # Missing measurements have no signed offset to reflect.
                depth_delta = torch.where(valid & valid[:, center : center + 1], depth_delta, 0.0)
            features = torch.cat(
                (
                    center_rgb,
                    rgb_delta,
                    center_log.unsqueeze(2),
                    depth_delta.unsqueeze(2),
                    valid.unsqueeze(2),
                ),
                dim=2,
            )
            features = features.flatten(0, 1)
            adjustment = self.reliability(features).tanh()
            if self.symmetric_depth_weights:
                # Reflect only neighbor-minus-center log depth across the entire patch.
                mirrored = features.clone()
                mirrored[:, 7].neg_()
                adjustment = (adjustment + self.reliability(mirrored).tanh()) * 0.5
            logits = logits + 4.0 * adjustment.reshape(b, t, h, w)
        prediction = same_pixel_depth_average(depth_m, valid, center, neighbor_weights=logits.exp())
        return torch.where(valid[:, center], prediction, 0.0)


def load_rgbd_smoother(path: Path, *, device: str = "cpu") -> RGBDWindowSmoother:
    """Load the validation-selected weights for prediction from a five-frame window."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    schema = state.get("identity", {}).get("schema")
    if schema not in (RGBD_CHECKPOINT_SCHEMA, SYMMETRIC_CHECKPOINT_SCHEMA):
        raise ValueError("Expected an RGB-D window smoother checkpoint.")
    model = RGBDWindowSmoother(symmetric_depth_weights=schema == SYMMETRIC_CHECKPOINT_SCHEMA)
    model.load_state_dict(state["selected"])
    return model.to(device).eval()
