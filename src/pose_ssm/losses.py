from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional

import torch
from torch import Tensor
from torch.nn import functional as F

from .geometry import pose_vec_to_matrix_torch


@dataclass(frozen=True)
class PoseLossConfig:
    lambda_trans: float = 1.0
    lambda_rot: float = 2.0
    lambda_warp: float = 2.0
    lambda_feat: float = 0.0
    lambda_photo: float = 0.0
    lambda_pose_nll: float = 1.0
    translation_scale: float = 10.0
    huber_delta: float = 1.0
    min_depth: float = 1e-4
    occlusion_tol: float = 0.01
    tukey_c: float = 4.685
    pose_nu: float = 3.0
    pose_eps: float = 1e-2
    pose_v_min: float = 2.0 * math.log(0.05)
    pose_v_max: float = 2.0 * math.log(2.0)


def _smooth_l1(pred: Tensor, target: Tensor, delta: float) -> Tensor:
    return F.smooth_l1_loss(pred, target, reduction="mean", beta=delta)


def _safe_l1(
    pred: Tensor,
    target: Tensor,
    mask: Optional[Tensor],
) -> Tensor:
    if mask is None:
        return (pred - target).abs().mean()
    denom = mask.sum().clamp_min(1.0)
    return ((pred - target).abs() * mask).sum() / denom


def _masked_median_flat(values: Tensor, mask: Optional[Tensor]) -> Tensor:
    if values.dim() < 2:
        raise ValueError(f"Expected values with batch dimension, got {tuple(values.shape)}.")
    bsz = values.shape[0]
    vals = values.reshape(bsz, -1)
    if mask is None:
        return vals.median(dim=1).values
    m = mask.reshape(bsz, -1) > 0
    out = vals.new_zeros((bsz,))
    for b in range(bsz):
        valid = vals[b][m[b]]
        out[b] = valid.median() if valid.numel() > 0 else vals[b].new_zeros(())
    return out


def _mad_scale(values: Tensor, mask: Optional[Tensor]) -> Tensor:
    med = _masked_median_flat(values, mask).view(-1, 1, 1)
    abs_dev = (values - med).abs()
    mad = _masked_median_flat(abs_dev, mask).view(-1, 1, 1)
    return mad / 0.6745 + 1e-6


def _tukey_biweight(u: Tensor, c: float) -> Tensor:
    c = max(float(c), 1e-6)
    abs_u = u.abs()
    inside = abs_u <= c
    u_over_c_sq = (u / c) ** 2
    core = 1.0 - (1.0 - u_over_c_sq) ** 3
    rho_inside = (c * c / 6.0) * core
    rho_outside = torch.full_like(u, c * c / 6.0)
    return torch.where(inside, rho_inside, rho_outside)


def _masked_mean(values: Tensor, mask: Optional[Tensor]) -> Tensor:
    if mask is None:
        return values.mean()
    denom = mask.sum().clamp_min(1.0)
    return (values * mask).sum() / denom


def _pose_student_t_nll(
    *,
    pose_mu: Tensor,
    pose_logvar: Tensor,
    teacher_error: Tensor,
    v_min: float,
    v_max: float,
    nu: float,
    eps_pose: float,
) -> Tensor:
    if pose_mu.dim() != 1 or pose_logvar.dim() != 1:
        raise ValueError(
            "pose_mu/pose_logvar must be shaped (B,), got "
            f"{tuple(pose_mu.shape)} and {tuple(pose_logvar.shape)}."
        )
    y_pose = torch.log(torch.clamp(teacher_error, min=0.0) + float(eps_pose))
    v_pose = torch.clamp(pose_logvar, min=float(v_min), max=float(v_max))
    nu_val = max(float(nu), 1e-6)
    sq = (y_pose - pose_mu) ** 2
    nll = 0.5 * v_pose + ((nu_val + 1.0) * 0.5) * torch.log1p(
        sq / (nu_val * torch.exp(v_pose))
    )
    return nll.mean()


def _ensure_4d(x: Tensor, *, name: str) -> Tensor:
    if x.dim() == 4:
        return x
    if x.dim() == 3:
        return x.unsqueeze(1)
    raise ValueError(f"{name} must be shaped (B,C,H,W) or (B,H,W); got {tuple(x.shape)}.")


def _photometric_l1(
    *,
    rgb_prev: Tensor,
    rgb_curr: Tensor,
    rho_prev: Tensor,
    rho_curr: Tensor,
    K: Tensor,
    pose_rel: Tensor,
    min_depth: float,
    occlusion_tol: float,
    extra_mask: Optional[Tensor] = None,
) -> Tensor:
    if rgb_prev.shape != rgb_curr.shape or rgb_prev.dim() != 4 or rgb_prev.shape[1] != 3:
        raise ValueError(
            "rgb_prev/rgb_curr must match and be shaped (B,3,H,W); "
            f"got {tuple(rgb_prev.shape)} and {tuple(rgb_curr.shape)}."
        )

    rho_prev = _ensure_4d(rho_prev, name="rho_prev")
    rho_curr = _ensure_4d(rho_curr, name="rho_curr")
    if rho_prev.shape[1] != 1 or rho_curr.shape[1] != 1:
        raise ValueError("rho_prev and rho_curr must each have one channel.")
    if rho_prev.shape[-2:] != rgb_prev.shape[-2:] or rho_curr.shape[-2:] != rgb_prev.shape[-2:]:
        raise ValueError("RGB and invdepth shapes must match for photometric loss.")
    if K.dim() == 2:
        K = K.unsqueeze(0)
    if K.dim() != 3 or K.shape[1:] != (3, 3):
        raise ValueError(f"K must be shaped (B,3,3), got {tuple(K.shape)}.")
    if pose_rel.dim() != 2 or pose_rel.shape[-1] != 6:
        raise ValueError(f"pose_rel must be shaped (B,6), got {tuple(pose_rel.shape)}.")

    bsz, _, height, width = rgb_prev.shape
    if K.shape[0] == 1 and bsz > 1:
        K = K.expand(bsz, -1, -1)
    if K.shape[0] != bsz:
        raise ValueError(f"K batch mismatch: expected {bsz}, got {K.shape[0]}.")

    dtype = rgb_prev.dtype
    device = rgb_prev.device
    K = K.to(device=device, dtype=dtype)
    rho_prev = rho_prev.to(device=device, dtype=dtype)
    rho_curr = rho_curr.to(device=device, dtype=dtype)

    depth_curr = torch.where(
        rho_curr > 0,
        1.0 / torch.clamp(rho_curr, min=1e-8),
        torch.zeros_like(rho_curr),
    )

    ys = torch.arange(height, device=device, dtype=dtype)
    xs = torch.arange(width, device=device, dtype=dtype)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    pix = torch.stack([grid_x, grid_y, torch.ones_like(grid_x)], dim=0).view(1, 3, -1)
    pix = pix.expand(bsz, -1, -1)

    K_inv = torch.linalg.inv(K)
    xyz_curr = (K_inv @ pix) * depth_curr.view(bsz, 1, -1)

    T_prev_to_curr = pose_vec_to_matrix_torch(pose_rel.to(dtype=dtype))
    T_curr_to_prev = torch.linalg.inv(T_prev_to_curr)
    R = T_curr_to_prev[:, :3, :3]
    t = T_curr_to_prev[:, :3, 3:4]
    xyz_prev = R @ xyz_curr + t

    z_prev = xyz_prev[:, 2:3]
    z_safe = torch.clamp(z_prev, min=1e-8)
    x_prev = xyz_prev[:, 0:1] / z_safe
    y_prev = xyz_prev[:, 1:2] / z_safe

    fx = K[:, 0:1, 0:1]
    fy = K[:, 1:2, 1:1 + 1]
    cx = K[:, 0:1, 2:2 + 1]
    cy = K[:, 1:2, 2:2 + 1]
    u_prev = fx * x_prev + cx
    v_prev = fy * y_prev + cy

    denom_x = max(width - 1, 1)
    denom_y = max(height - 1, 1)
    grid = torch.stack(
        [
            (2.0 * u_prev / float(denom_x) - 1.0).view(bsz, height, width),
            (2.0 * v_prev / float(denom_y) - 1.0).view(bsz, height, width),
        ],
        dim=-1,
    )

    rgb_prev_warp = F.grid_sample(
        rgb_prev,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )

    valid = (
        torch.isfinite(depth_curr)
        & (depth_curr > float(min_depth))
        & torch.isfinite(z_prev.view(bsz, 1, height, width))
        & (z_prev.view(bsz, 1, height, width) > float(min_depth))
    )
    valid = (
        valid
        & torch.isfinite(grid[..., 0].unsqueeze(1))
        & torch.isfinite(grid[..., 1].unsqueeze(1))
    )
    valid = valid & (grid[..., 0].unsqueeze(1) >= -1.0) & (grid[..., 0].unsqueeze(1) <= 1.0)
    valid = valid & (grid[..., 1].unsqueeze(1) >= -1.0) & (grid[..., 1].unsqueeze(1) <= 1.0)

    if occlusion_tol > 0.0:
        rho_prev_sampled = F.grid_sample(
            rho_prev,
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )
        rho_prev_from_curr = torch.where(
            z_prev.view(bsz, 1, height, width) > float(min_depth),
            1.0 / torch.clamp(z_prev.view(bsz, 1, height, width), min=1e-8),
            torch.zeros_like(z_prev.view(bsz, 1, height, width)),
        )
        valid = valid & (rho_prev_sampled - rho_prev_from_curr).abs().le(float(occlusion_tol))

    if extra_mask is not None:
        extra_mask = _ensure_4d(extra_mask, name="warp_mask")
        if extra_mask.shape[1] != 1:
            raise ValueError(f"warp_mask must have one channel, got {tuple(extra_mask.shape)}.")
        if extra_mask.shape != valid.shape:
            raise ValueError(
                "warp_mask shape mismatch for photo loss, "
                f"expected {tuple(valid.shape)}, got {tuple(extra_mask.shape)}"
            )
        valid = valid & (extra_mask > 0)

    mask = valid.to(dtype=dtype)
    per_pixel = (rgb_prev_warp - rgb_curr).abs().mean(dim=1, keepdim=True)
    denom = mask.sum().clamp_min(1.0)
    return (per_pixel * mask).sum() / denom


def _backward_warp_prev_to_curr_invdepth(
    *,
    rho_prev: Tensor,
    rho_curr: Tensor,
    K: Tensor,
    pose_rel: Tensor,
    min_depth: float,
    occlusion_tol: float,
) -> tuple[Tensor, Tensor, Tensor]:
    rho_prev = _ensure_4d(rho_prev, name="rho_prev")
    rho_curr = _ensure_4d(rho_curr, name="rho_curr")
    if rho_prev.shape != rho_curr.shape:
        raise ValueError(
            "rho_prev and rho_curr must match, got "
            f"{tuple(rho_prev.shape)} vs {tuple(rho_curr.shape)}."
        )
    if K.dim() == 2:
        K = K.unsqueeze(0)
    if K.dim() != 3 or K.shape[1:] != (3, 3):
        raise ValueError(f"K must be shaped (B,3,3), got {tuple(K.shape)}.")
    if pose_rel.dim() != 2 or pose_rel.shape[-1] != 6:
        raise ValueError(f"pose_rel must be shaped (B,6), got {tuple(pose_rel.shape)}.")

    bsz, _, height, width = rho_curr.shape
    if K.shape[0] == 1 and bsz > 1:
        K = K.expand(bsz, -1, -1)
    if K.shape[0] != bsz:
        raise ValueError(f"K batch mismatch: expected {bsz}, got {K.shape[0]}.")

    dtype = rho_curr.dtype
    device = rho_curr.device
    K = K.to(device=device, dtype=dtype)
    rho_prev = rho_prev.to(device=device, dtype=dtype)
    rho_curr = rho_curr.to(device=device, dtype=dtype)

    depth_curr = torch.where(
        rho_curr > 0,
        1.0 / torch.clamp(rho_curr, min=1e-8),
        torch.zeros_like(rho_curr),
    ).detach()

    ys = torch.arange(height, device=device, dtype=dtype)
    xs = torch.arange(width, device=device, dtype=dtype)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    pix = torch.stack([grid_x, grid_y, torch.ones_like(grid_x)], dim=0).view(1, 3, -1)
    pix = pix.expand(bsz, -1, -1)

    K_inv = torch.linalg.inv(K)
    xyz_curr = (K_inv @ pix) * depth_curr.view(bsz, 1, -1)

    T_prev_to_curr = pose_vec_to_matrix_torch(pose_rel.to(dtype=dtype))
    T_curr_to_prev = torch.linalg.inv(T_prev_to_curr)
    R = T_curr_to_prev[:, :3, :3]
    t = T_curr_to_prev[:, :3, 3:4]
    xyz_prev = R @ xyz_curr + t

    z_prev = xyz_prev[:, 2:3]
    z_safe = torch.clamp(z_prev, min=1e-8)
    x_prev = xyz_prev[:, 0:1] / z_safe
    y_prev = xyz_prev[:, 1:2] / z_safe

    fx = K[:, 0:1, 0:1]
    fy = K[:, 1:2, 1:2]
    cx = K[:, 0:1, 2:3]
    cy = K[:, 1:2, 2:3]
    u_prev = fx * x_prev + cx
    v_prev = fy * y_prev + cy

    denom_x = max(width - 1, 1)
    denom_y = max(height - 1, 1)
    grid = torch.stack(
        [
            (2.0 * u_prev / float(denom_x) - 1.0).view(bsz, height, width),
            (2.0 * v_prev / float(denom_y) - 1.0).view(bsz, height, width),
        ],
        dim=-1,
    )

    rho_prev_warp = F.grid_sample(
        rho_prev,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )

    valid = (
        torch.isfinite(depth_curr)
        & (depth_curr > float(min_depth))
        & torch.isfinite(z_prev.view(bsz, 1, height, width))
        & (z_prev.view(bsz, 1, height, width) > float(min_depth))
    )
    valid = (
        valid
        & torch.isfinite(grid[..., 0].unsqueeze(1))
        & torch.isfinite(grid[..., 1].unsqueeze(1))
    )
    valid = valid & (grid[..., 0].unsqueeze(1) >= -1.0) & (grid[..., 0].unsqueeze(1) <= 1.0)
    valid = valid & (grid[..., 1].unsqueeze(1) >= -1.0) & (grid[..., 1].unsqueeze(1) <= 1.0)

    if occlusion_tol > 0.0:
        rho_prev_from_curr = torch.where(
            z_prev.view(bsz, 1, height, width) > float(min_depth),
            1.0 / torch.clamp(z_prev.view(bsz, 1, height, width), min=1e-8),
            torch.zeros_like(z_prev.view(bsz, 1, height, width)),
        )
        valid = valid & (rho_prev_warp - rho_prev_from_curr).abs().le(float(occlusion_tol))

    return rho_prev_warp[:, 0], valid[:, 0], grid


def compute_pose_losses(
    *,
    pred_pose_rel: Tensor,
    pred_pose_mu: Tensor,
    pred_pose_logvar: Tensor,
    target_pose_rel: Tensor,
    rho_prev: Tensor,
    rho_curr: Tensor,
    K: Tensor,
    warp_teacher: Tensor,
    cfg: PoseLossConfig,
    rgb_prev: Optional[Tensor] = None,
    rgb_curr: Optional[Tensor] = None,
    warp_mask: Optional[Tensor] = None,
) -> Dict[str, Tensor]:
    if pred_pose_rel.shape != target_pose_rel.shape:
        raise ValueError(
            "pred_pose_rel and target_pose_rel must match, "
            f"got {tuple(pred_pose_rel.shape)} vs {tuple(target_pose_rel.shape)}"
        )
    if (
        pred_pose_mu.shape[0] != pred_pose_rel.shape[0]
        or pred_pose_logvar.shape[0] != pred_pose_rel.shape[0]
    ):
        raise ValueError(
            "pose uncertainty heads must match pose batch size, got "
            f"pose_rel={tuple(pred_pose_rel.shape)}, "
            f"pose_mu={tuple(pred_pose_mu.shape)}, "
            f"pose_logvar={tuple(pred_pose_logvar.shape)}."
        )

    trans_scale = max(float(cfg.translation_scale), 1e-6)
    loss_trans = _smooth_l1(
        pred_pose_rel[:, :3] * trans_scale,
        target_pose_rel[:, :3] * trans_scale,
        cfg.huber_delta,
    )
    loss_rot = _smooth_l1(pred_pose_rel[:, 3:], target_pose_rel[:, 3:], cfg.huber_delta)

    r_warp_prev, valid_prev, grid_prev = _backward_warp_prev_to_curr_invdepth(
        rho_prev=rho_prev,
        rho_curr=rho_curr,
        K=K,
        pose_rel=pred_pose_rel,
        min_depth=cfg.min_depth,
        occlusion_tol=cfg.occlusion_tol,
    )
    r_warp_hat = (rho_curr[:, 0] - r_warp_prev).abs()
    warp_teacher_t = warp_teacher
    if warp_teacher_t.dim() == 4 and warp_teacher_t.shape[1] == 1:
        warp_teacher_t = warp_teacher_t[:, 0]
    if warp_teacher_t.shape != r_warp_hat.shape:
        raise ValueError(
            "warp_teacher shape mismatch, "
            f"expected {tuple(r_warp_hat.shape)}, got {tuple(warp_teacher_t.shape)}"
        )
    mask = None
    if warp_mask is not None:
        mask = warp_mask
        if mask.dim() == 4 and mask.shape[1] == 1:
            mask = mask[:, 0]
        if mask.shape != r_warp_hat.shape:
            raise ValueError(
                "warp_mask shape mismatch, "
                f"expected {tuple(r_warp_hat.shape)}, got {tuple(mask.shape)}"
            )
    if mask is not None:
        mask_t = mask.to(dtype=r_warp_hat.dtype) * valid_prev.to(dtype=r_warp_hat.dtype)
    else:
        mask_t = valid_prev.to(dtype=r_warp_hat.dtype)
    warp_residual = torch.log1p(r_warp_hat) - torch.log1p(warp_teacher_t)
    warp_scale = _mad_scale(warp_residual, mask_t)
    warp_u = warp_residual / warp_scale
    loss_warp = _masked_mean(_tukey_biweight(warp_u, cfg.tukey_c), mask_t)
    teacher_pose_error = _masked_median_flat(torch.clamp(warp_teacher_t, min=0.0), mask_t)
    loss_pose_nll = _pose_student_t_nll(
        pose_mu=pred_pose_mu,
        pose_logvar=pred_pose_logvar,
        teacher_error=teacher_pose_error,
        v_min=cfg.pose_v_min,
        v_max=cfg.pose_v_max,
        nu=cfg.pose_nu,
        eps_pose=cfg.pose_eps,
    )

    loss_photo = pred_pose_rel.new_zeros(())
    loss_feat = pred_pose_rel.new_zeros(())
    if cfg.lambda_feat > 0.0:
        if rgb_prev is None or rgb_curr is None:
            raise ValueError("lambda_feat > 0 requires rgb_prev and rgb_curr.")
        luma_prev = (
            0.2126 * rgb_prev[:, 0:1] + 0.7152 * rgb_prev[:, 1:2] + 0.0722 * rgb_prev[:, 2:3]
        )
        luma_curr = (
            0.2126 * rgb_curr[:, 0:1] + 0.7152 * rgb_curr[:, 1:2] + 0.0722 * rgb_curr[:, 2:3]
        )
        luma_prev_warp = F.grid_sample(
            luma_prev,
            grid_prev,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )
        feat_residual = (luma_curr[:, 0] - luma_prev_warp[:, 0]).abs()
        feat_scale = _mad_scale(feat_residual, mask_t)
        feat_u = feat_residual / feat_scale
        loss_feat = _masked_mean(_tukey_biweight(feat_u, cfg.tukey_c), mask_t)
    if cfg.lambda_photo > 0.0:
        if rgb_prev is None or rgb_curr is None:
            raise ValueError("lambda_photo > 0 requires rgb_prev and rgb_curr.")
        loss_photo = _photometric_l1(
            rgb_prev=rgb_prev,
            rgb_curr=rgb_curr,
            rho_prev=rho_prev,
            rho_curr=rho_curr,
            K=K,
            pose_rel=pred_pose_rel,
            min_depth=cfg.min_depth,
            occlusion_tol=cfg.occlusion_tol,
            extra_mask=warp_mask,
        )

    total = (
        cfg.lambda_trans * loss_trans
        + cfg.lambda_rot * loss_rot
        + cfg.lambda_warp * loss_warp
        + cfg.lambda_feat * loss_feat
        + cfg.lambda_photo * loss_photo
        + cfg.lambda_pose_nll * loss_pose_nll
    )
    return {
        "total": total,
        "trans": loss_trans,
        "rot": loss_rot,
        "warp": loss_warp,
        "feat_warp": loss_feat,
        "photo": loss_photo,
        "pose_nll": loss_pose_nll,
    }


__all__ = ["PoseLossConfig", "compute_pose_losses"]
