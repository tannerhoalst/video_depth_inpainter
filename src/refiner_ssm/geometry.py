from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import Tensor


def scale_intrinsics(
    K: Tensor, scale_y: float, scale_x: float, *, align_corners: bool = True
) -> Tensor:
    """Scale intrinsics for resized images.

    When align_corners=False, include the half-pixel shift used by PyTorch's
    bilinear resize to keep grid centers consistent across scales.
    """
    if K.ndim == 2:
        K = K.unsqueeze(0)
    K = K.clone()
    K[:, 0, 0] *= scale_x
    K[:, 1, 1] *= scale_y
    if align_corners:
        K[:, 0, 2] *= scale_x
        K[:, 1, 2] *= scale_y
    else:
        K[:, 0, 2] = (K[:, 0, 2] + 0.5) * scale_x - 0.5
        K[:, 1, 2] = (K[:, 1, 2] + 0.5) * scale_y - 0.5
    return K


def relative_transform(prev_Twc: Tensor, curr_Twc: Tensor) -> Tensor:
    """Compute T_prev_to_curr = inv(curr_Twc) @ prev_Twc."""
    if prev_Twc.ndim == 2:
        prev_Twc = prev_Twc.unsqueeze(0)
    if curr_Twc.ndim == 2:
        curr_Twc = curr_Twc.unsqueeze(0)
    return torch.linalg.inv(curr_Twc) @ prev_Twc


def _ensure_4d(x: Tensor) -> Tensor:
    if x.ndim == 3:
        return x.unsqueeze(1)
    if x.ndim == 4:
        return x
    raise ValueError("Expected tensor shaped (B,H,W) or (B,1,H,W).")


def forward_warp(
    value_prev: Tensor,
    depth_prev: Tensor,
    T_prev_to_curr: Tensor,
    K: Tensor,
    *,
    output_size: Optional[Tuple[int, int]] = None,
    occlusion_tol: float = 0.01,
    min_depth: float = 1e-4,
    transform_inverse_depth: bool = False,
) -> Tuple[Tensor, Tensor]:
    """Forward-warp a value map using depth + pose with a z-buffer.

    Returns:
      value_warp: (B,1,H,W) warped value (zeros where invalid)
      valid_mask: (B,1,H,W) mask of pixels receiving a projected value

    """
    value_prev = _ensure_4d(value_prev)
    depth_prev = _ensure_4d(depth_prev)
    if value_prev.shape != depth_prev.shape:
        raise ValueError("value_prev and depth_prev must have matching shapes.")
    if K.ndim == 2:
        K = K.unsqueeze(0)
    if T_prev_to_curr.ndim == 2:
        T_prev_to_curr = T_prev_to_curr.unsqueeze(0)

    bsz, _, height, width = depth_prev.shape
    out_h, out_w = output_size or (height, width)

    K_source = K
    K_target = K
    if (out_h, out_w) != (height, width):
        scale_y = out_h / float(height)
        scale_x = out_w / float(width)
        K_target = scale_intrinsics(
            K, scale_y=scale_y, scale_x=scale_x, align_corners=False
        )

    device = depth_prev.device
    dtype = depth_prev.dtype

    u = torch.arange(width, device=device, dtype=dtype)
    v = torch.arange(height, device=device, dtype=dtype)
    grid_u, grid_v = torch.meshgrid(u, v, indexing="xy")
    ones = torch.ones_like(grid_u)
    pix = torch.stack([grid_u, grid_v, ones], dim=0)  # 3xHxW
    pix = pix.reshape(3, -1).unsqueeze(0).repeat(bsz, 1, 1)  # Bx3xN

    K_inv = torch.linalg.inv(K_source)
    depth_flat = depth_prev.reshape(bsz, 1, -1)
    valid = torch.isfinite(depth_flat) & (depth_flat > min_depth)
    depth_flat = torch.where(valid, depth_flat, torch.zeros_like(depth_flat))

    xyz_prev = (K_inv @ pix) * depth_flat  # Bx3xN
    R = T_prev_to_curr[:, :3, :3]
    t = T_prev_to_curr[:, :3, 3:4]
    xyz_curr = R @ xyz_prev + t
    z = xyz_curr[:, 2:3, :]

    valid_z = (z > min_depth) & torch.isfinite(z)
    z_safe = z + 1e-8
    x = xyz_curr[:, 0:1, :] / z_safe
    y = xyz_curr[:, 1:2, :] / z_safe

    fx = K_target[:, 0:1, 0:1]
    fy = K_target[:, 1:2, 1:2]
    cx = K_target[:, 0:1, 2:3]
    cy = K_target[:, 1:2, 2:3]

    u_proj = fx * x + cx
    v_proj = fy * y + cy

    u_int = u_proj.round().long()
    v_int = v_proj.round().long()
    in_bounds_int = (u_int >= 0) & (u_int < out_w) & (v_int >= 0) & (v_int < out_h)
    valid_proj = valid & valid_z & in_bounds_int

    idx = (v_int * out_w + u_int).reshape(bsz, -1)
    z_flat = z.reshape(bsz, -1)
    value_flat = value_prev.reshape(bsz, -1)
    if transform_inverse_depth:
        value_input_valid = torch.isfinite(value_flat) & (value_flat > 0)
        value_depth = torch.where(
            value_input_valid,
            1.0 / torch.clamp(value_flat, min=1e-8),
            torch.zeros_like(value_flat),
        )
        xyz_value_source = (K_inv @ pix) * value_depth.unsqueeze(1)
        xyz_value_target = R @ xyz_value_source + t
        value_target_depth = xyz_value_target[:, 2]
        value_valid = (
            value_input_valid
            & torch.isfinite(value_target_depth)
            & (value_target_depth > min_depth)
        )
        value_flat = torch.where(
            value_valid,
            1.0 / torch.clamp(value_target_depth, min=min_depth),
            torch.zeros_like(value_target_depth),
        )
        valid_flat = valid_proj.reshape(bsz, -1) & value_valid
    else:
        valid_flat = valid_proj.reshape(bsz, -1)
    scatter_dtype = value_flat.dtype
    if z_flat.dtype != scatter_dtype:
        z_flat = z_flat.to(scatter_dtype)

    idx = torch.where(valid_flat, idx, torch.zeros_like(idx))
    z_flat = torch.where(valid_flat, z_flat, torch.full_like(z_flat, float("inf")))
    value_flat = torch.where(valid_flat, value_flat, torch.zeros_like(value_flat))

    min_z = torch.full((bsz, out_h * out_w), float("inf"), device=device, dtype=scatter_dtype)
    min_z = min_z.scatter_reduce(1, idx, z_flat, reduce="amin", include_self=True)
    z_min_at_idx = min_z.gather(1, idx)
    keep = valid_flat & (z_flat <= (z_min_at_idx + occlusion_tol))

    value_kept = torch.where(keep, value_flat, torch.zeros_like(value_flat))
    out = torch.zeros((bsz, out_h * out_w), device=device, dtype=scatter_dtype)
    out = out.scatter_reduce(1, idx, value_kept, reduce="amax", include_self=True)

    mask = torch.zeros((bsz, out_h * out_w), device=device, dtype=scatter_dtype)
    mask = mask.scatter_reduce(1, idx, keep.to(scatter_dtype), reduce="amax", include_self=True)

    out = out.reshape(bsz, 1, out_h, out_w)
    mask = mask.reshape(bsz, 1, out_h, out_w)
    return out, mask


def compute_r_warp(
    rho_prev: Tensor,
    rho_curr: Tensor,
    T_prev_to_curr: Tensor,
    K: Tensor,
    *,
    occlusion_tol: float = 0.01,
    min_depth: float = 1e-4,
) -> Tensor:
    """Compute r_warp = |rho_curr - warp(rho_prev -> curr)|."""
    rho_prev = _ensure_4d(rho_prev)
    rho_curr = _ensure_4d(rho_curr)
    depth_prev = torch.zeros_like(rho_prev)
    valid = rho_prev > 0
    depth_prev[valid] = 1.0 / (rho_prev[valid] + 1e-8)
    rho_prev_warp, valid = forward_warp(
        rho_prev,
        depth_prev,
        T_prev_to_curr,
        K,
        occlusion_tol=occlusion_tol,
        min_depth=min_depth,
        transform_inverse_depth=True,
    )
    r_warp = (rho_curr - rho_prev_warp).abs()
    r_warp = torch.where(valid > 0, r_warp, torch.zeros_like(r_warp))
    return r_warp
