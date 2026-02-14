"""Feature stack construction for ConfidenceNet (Phase 5).

Given inverse depth and RGB for frames (t-1, t, t+1), produce the 10-channel tensor:
1) rho_norm_t
2) g_rho_t
3) rho_resid_prev_mc (preferred) or normalized abs diff fallback
4) rho_resid_next_mc (preferred) or normalized abs diff fallback
5) Y_t
6) gY_t
7) Y_resid_prev_mc (preferred) or local-norm abs diff fallback
8) Y_resid_next_mc (preferred) or local-norm abs diff fallback
9) g_rho_prev
10) g_rho_next
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def luminance(rgb: torch.Tensor) -> torch.Tensor:
    """RGB CxHxW -> Y in [0,1]."""
    if rgb.dim() != 3 or rgb.shape[0] != 3:
        raise ValueError(f"Expected RGB tensor CxHxW, got {rgb.shape}")
    r, g, b = rgb[0], rgb[1], rgb[2]
    return 0.299 * r + 0.587 * g + 0.114 * b


def grad_mag(x: torch.Tensor) -> torch.Tensor:
    """Finite-difference gradient magnitude for HxW or CxHxW tensor."""
    if x.dim() == 2:
        x4d = x.unsqueeze(0).unsqueeze(0)  # 1x1xHxW
        squeeze_channel = True
    elif x.dim() == 3:
        x4d = x.unsqueeze(0)  # 1xCxHxW
        squeeze_channel = False
    else:
        raise ValueError(f"Expected HxW or CxHxW tensor, got {x.shape}")

    dx = x4d[..., :, :, 1:] - x4d[..., :, :, :-1]
    dy = x4d[..., :, 1:, :] - x4d[..., :, :-1, :]

    dx = F.pad(dx, (0, 1, 0, 0))
    dy = F.pad(dy, (0, 0, 0, 1))

    grad = torch.sqrt(dx.pow(2) + dy.pow(2) + 1e-12)
    grad = grad.squeeze(0)
    if squeeze_channel:
        grad = grad.squeeze(0)
    return grad  # back to CxHxW or HxW


def local_contrast_normalize(y: torch.Tensor, ksize: int = 5, eps: float = 1e-4) -> torch.Tensor:
    """Local contrast normalization for luminance. y: HxW float in [0,1]."""
    ksize = int(ksize)
    if ksize < 1:
        raise ValueError(f"ksize must be >= 1, got {ksize}")
    if y.dim() == 2:
        y = y.unsqueeze(0)
    y4d = y.unsqueeze(0)  # 1x1xHxW

    # Explicit "same" padding keeps HxW for both odd and even kernels.
    pad_left = (ksize - 1) // 2
    pad_right = (ksize - 1) - pad_left
    pad_top = pad_left
    pad_bottom = pad_right
    y_pad = F.pad(y4d, (pad_left, pad_right, pad_top, pad_bottom), mode="constant", value=0.0)

    mean = F.avg_pool2d(y_pad, ksize, stride=1)
    mean_sq = F.avg_pool2d(y_pad * y_pad, ksize, stride=1)
    var = torch.clamp(mean_sq - mean * mean, min=0.0)
    std = torch.sqrt(var + eps)
    y_norm = (y4d - mean) / (std + eps)
    return y_norm.squeeze(0).squeeze(0)


def build_confidence_feature_stack(
    inv_prev: torch.Tensor,
    inv_t: torch.Tensor,
    inv_next: torch.Tensor,
    g_inv_prev: torch.Tensor,
    g_inv_t: torch.Tensor,
    g_inv_next: torch.Tensor,
    rgb_prev: torch.Tensor,
    rgb_t: torch.Tensor,
    rgb_next: torch.Tensor,
    rho_resid_prev_mc: torch.Tensor | None = None,
    rho_resid_next_mc: torch.Tensor | None = None,
    y_resid_prev_mc: torch.Tensor | None = None,
    y_resid_next_mc: torch.Tensor | None = None,
    rho_scale: float = 2.0,
    local_norm_ksize: int = 5,
) -> torch.Tensor:
    """Return feature tensor for center frame t."""
    rho_norm_t = torch.clamp(inv_t / rho_scale, 0.0, 1.0)

    g_rho_t = g_inv_t
    g_rho_prev = g_inv_prev
    g_rho_next = g_inv_next

    eps = 1e-8
    if rho_resid_prev_mc is not None and rho_resid_next_mc is not None:
        rho_diff_prev = torch.clamp(rho_resid_prev_mc, min=0.0)
        rho_diff_next = torch.clamp(rho_resid_next_mc, min=0.0)
    else:
        rho_denom = inv_t.abs() + eps
        rho_diff_prev = (inv_t - inv_prev).abs() / rho_denom
        rho_diff_next = (inv_next - inv_t).abs() / rho_denom

    Y_prev = luminance(rgb_prev)
    Y_t = luminance(rgb_t)
    Y_next = luminance(rgb_next)

    gY_t = grad_mag(Y_t)

    Y_prev_n = local_contrast_normalize(Y_prev, ksize=local_norm_ksize)
    Y_t_n = local_contrast_normalize(Y_t, ksize=local_norm_ksize)
    Y_next_n = local_contrast_normalize(Y_next, ksize=local_norm_ksize)

    if y_resid_prev_mc is not None and y_resid_next_mc is not None:
        Y_diff_prev = torch.clamp(y_resid_prev_mc, min=0.0)
        Y_diff_next = torch.clamp(y_resid_next_mc, min=0.0)
    else:
        Y_diff_prev = (Y_t_n - Y_prev_n).abs()
        Y_diff_next = (Y_next_n - Y_t_n).abs()

    features = torch.stack(
        [
            rho_norm_t,
            g_rho_t,
            rho_diff_prev,
            rho_diff_next,
            Y_t,
            gY_t,
            Y_diff_prev,
            Y_diff_next,
            g_rho_prev,
            g_rho_next,
        ],
        dim=0,
    )
    return features.float()


__all__ = [
    "build_confidence_feature_stack",
    "luminance",
    "grad_mag",
    "local_contrast_normalize",
]
