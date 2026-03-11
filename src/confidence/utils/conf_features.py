"""ConfidenceNet feature construction (Phase 5 upgraded contract)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def luminance(rgb: torch.Tensor) -> torch.Tensor:
    """RGB CxHxW -> Y in [0,1]."""
    if rgb.dim() != 3 or rgb.shape[0] != 3:
        raise ValueError(f"Expected RGB tensor CxHxW with C=3, got {tuple(rgb.shape)}.")
    r, g, b = rgb[0], rgb[1], rgb[2]
    return 0.299 * r + 0.587 * g + 0.114 * b


def grad_mag(x: torch.Tensor) -> torch.Tensor:
    """Finite-difference gradient magnitude for HxW or CxHxW tensor."""
    if x.dim() == 2:
        x4d = x.unsqueeze(0).unsqueeze(0)
        squeeze_channel = True
    elif x.dim() == 3:
        x4d = x.unsqueeze(0)
        squeeze_channel = False
    else:
        raise ValueError(f"Expected HxW or CxHxW tensor, got {tuple(x.shape)}.")

    dx = x4d[..., :, :, 1:] - x4d[..., :, :, :-1]
    dy = x4d[..., :, 1:, :] - x4d[..., :, :-1, :]
    dx = F.pad(dx, (0, 1, 0, 0))
    dy = F.pad(dy, (0, 0, 0, 1))
    grad = torch.sqrt(dx.pow(2) + dy.pow(2) + 1e-12)
    grad = grad.squeeze(0)
    if squeeze_channel:
        grad = grad.squeeze(0)
    return grad


def local_contrast_normalize(y: torch.Tensor, ksize: int = 5, eps: float = 1e-4) -> torch.Tensor:
    """Local contrast normalization for luminance. y: HxW float in [0,1]."""
    if y.dim() != 2:
        raise ValueError(f"Expected y as HxW, got {tuple(y.shape)}.")
    if ksize < 1:
        raise ValueError(f"ksize must be >= 1, got {ksize}.")
    y4d = y.unsqueeze(0).unsqueeze(0)
    pad_l = (ksize - 1) // 2
    pad_r = (ksize - 1) - pad_l
    y_pad = F.pad(y4d, (pad_l, pad_r, pad_l, pad_r), mode="constant", value=0.0)
    mean = F.avg_pool2d(y_pad, ksize, stride=1)
    mean_sq = F.avg_pool2d(y_pad * y_pad, ksize, stride=1)
    var = torch.clamp(mean_sq - mean * mean, min=0.0)
    std = torch.sqrt(var + eps)
    return ((y4d - mean) / (std + eps)).squeeze(0).squeeze(0)


def normalized_uv_grid(
    height: int,
    width: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create normalized pixel coordinates in [-1, 1]."""
    if height < 1 or width < 1:
        raise ValueError(f"Invalid spatial size {height}x{width}.")
    u = torch.arange(width, device=device, dtype=torch.float32)
    v = torch.arange(height, device=device, dtype=torch.float32)
    uu = u.unsqueeze(0).expand(height, width)
    vv = v.unsqueeze(1).expand(height, width)
    if width > 1:
        u_norm = 2.0 * (uu / float(width - 1)) - 1.0
    else:
        u_norm = torch.zeros_like(uu)
    if height > 1:
        v_norm = 2.0 * (vv / float(height - 1)) - 1.0
    else:
        v_norm = torch.zeros_like(vv)
    return u_norm, v_norm


def build_confidence_feature_stack(
    *,
    inv_t: torch.Tensor,
    g_inv_t: torch.Tensor,
    rgb_t: torch.Tensor,
    rho_resid_prev_filled: torch.Tensor,
    rho_resid_next_filled: torch.Tensor,
    y_resid_prev_filled: torch.Tensor,
    y_resid_next_filled: torch.Tensor,
    valid_prev_mc: torch.Tensor,
    valid_next_mc: torch.Tensor,
    rho_scale: float = 2.0,
    rho_resid_scale: float = 1.0,
) -> torch.Tensor:
    """Return the mandatory 12-channel feature tensor for center frame t."""
    tensors = (
        inv_t,
        g_inv_t,
        rho_resid_prev_filled,
        rho_resid_next_filled,
        y_resid_prev_filled,
        y_resid_next_filled,
        valid_prev_mc,
        valid_next_mc,
    )
    for idx, t in enumerate(tensors):
        if t.dim() != 2:
            raise ValueError(f"Expected feature tensor {idx} to be HxW, got {tuple(t.shape)}.")
    h, w = inv_t.shape
    for idx, t in enumerate(tensors[1:], start=1):
        if t.shape != (h, w):
            raise ValueError(
                f"Feature tensor {idx} shape mismatch: expected {(h, w)}, got {tuple(t.shape)}."
            )

    y_t = luminance(rgb_t)
    g_y_t = grad_mag(y_t)

    rho_norm_t = torch.clamp(inv_t / max(float(rho_scale), 1e-8), 0.0, 1.0)
    rho_resid_scale_safe = max(float(rho_resid_scale), 1e-8)
    rho_resid_prev_norm = torch.clamp(
        torch.nan_to_num(rho_resid_prev_filled, nan=1.0, posinf=1.0, neginf=0.0)
        / rho_resid_scale_safe,
        0.0,
        1.0,
    )
    rho_resid_next_norm = torch.clamp(
        torch.nan_to_num(rho_resid_next_filled, nan=1.0, posinf=1.0, neginf=0.0)
        / rho_resid_scale_safe,
        0.0,
        1.0,
    )
    valid_prev = (valid_prev_mc > 0.5).to(dtype=torch.float32)
    valid_next = (valid_next_mc > 0.5).to(dtype=torch.float32)
    u_norm, v_norm = normalized_uv_grid(h, w, device=inv_t.device)

    features = torch.stack(
        [
            rho_norm_t,
            g_inv_t,
            rho_resid_prev_norm,
            rho_resid_next_norm,
            y_t,
            g_y_t,
            y_resid_prev_filled,
            y_resid_next_filled,
            valid_prev,
            valid_next,
            u_norm,
            v_norm,
        ],
        dim=0,
    )
    return features.to(dtype=torch.float32)


__all__ = [
    "build_confidence_feature_stack",
    "grad_mag",
    "local_contrast_normalize",
    "luminance",
    "normalized_uv_grid",
]
