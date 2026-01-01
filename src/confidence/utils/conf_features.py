"""Feature stack construction for ConfidenceNet (Phase 5).

Given inverse depth and RGB for frames (t-1, t, t+1), produce the 10-channel tensor:
1) rho_norm_t
2) g_rho_t
3) rho_diff_prev (abs, normalized)
4) rho_diff_next (abs, normalized)
5) Y_t
6) gY_t
7) Y_diff_prev
8) Y_diff_next
9) g_rho_prev
10) g_rho_next

Optional CoordConv channels:
11) x_norm ([-1, 1])
12) y_norm ([-1, 1])
13) r_norm (optional)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

_COORD_CACHE = {}


def _coord_channels(
    height: int, width: int, device: torch.device, dtype: torch.dtype, include_r: bool
) -> torch.Tensor:
    key = (height, width, device.type, device.index, dtype, include_r)
    cached = _COORD_CACHE.get(key)
    if cached is not None:
        return cached
    denom_x = max(1, width - 1)
    denom_y = max(1, height - 1)
    xs = torch.arange(width, device=device, dtype=dtype) / float(denom_x)
    ys = torch.arange(height, device=device, dtype=dtype) / float(denom_y)
    x_norm = xs * 2.0 - 1.0
    y_norm = ys * 2.0 - 1.0
    grid_y, grid_x = torch.meshgrid(y_norm, x_norm, indexing="ij")
    coords = [grid_x, grid_y]
    if include_r:
        r_norm = torch.sqrt(grid_x * grid_x + grid_y * grid_y) / (2.0**0.5)
        coords.append(r_norm)
    stacked = torch.stack(coords, dim=0)
    _COORD_CACHE[key] = stacked
    return stacked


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
    if y.dim() == 2:
        y = y.unsqueeze(0)
    y4d = y.unsqueeze(0)  # 1x1xHxW
    pad = ksize // 2
    mean = F.avg_pool2d(y4d, ksize, stride=1, padding=pad)
    mean_sq = F.avg_pool2d(y4d * y4d, ksize, stride=1, padding=pad)
    var = torch.clamp(mean_sq - mean * mean, min=0.0)
    std = torch.sqrt(var + eps)
    y_norm = (y4d - mean) / (std + eps)
    return y_norm.squeeze(0).squeeze(0)


def build_confidence_feature_stack(
    inv_prev: torch.Tensor,
    inv_t: torch.Tensor,
    inv_next: torch.Tensor,
    rgb_prev: torch.Tensor,
    rgb_t: torch.Tensor,
    rgb_next: torch.Tensor,
    rho_scale: float = 2.0,
    local_norm_ksize: int = 5,
    add_coord_channels: bool = False,
    add_coord_r: bool = False,
) -> torch.Tensor:
    """Return feature tensor for center frame t."""
    rho_norm_t = torch.clamp(inv_t / rho_scale, 0.0, 1.0)

    g_rho_t = grad_mag(inv_t)
    g_rho_prev = grad_mag(inv_prev)
    g_rho_next = grad_mag(inv_next)

    eps = 1e-8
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
    if add_coord_channels or add_coord_r:
        coords = _coord_channels(
            height=inv_t.shape[-2],
            width=inv_t.shape[-1],
            device=inv_t.device,
            dtype=inv_t.dtype,
            include_r=add_coord_r,
        )
        features = torch.cat([features, coords], dim=0)
    return features.float()


__all__ = [
    "build_confidence_feature_stack",
    "luminance",
    "grad_mag",
    "local_contrast_normalize",
]
