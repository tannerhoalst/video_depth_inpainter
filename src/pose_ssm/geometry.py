from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import torch
from confidence.utils.runtime_gating import compute_temporal_disagreement
from refiner_ssm.geometry import compute_r_warp, forward_warp
from torch import Tensor


def axis_angle_to_matrix_np(axis_angle: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(axis_angle))
    if theta < 1e-8:
        return np.eye(3, dtype=np.float32)
    axis = axis_angle / theta
    x, y, z = axis.astype(np.float32)
    skew = np.array(
        [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]],
        dtype=np.float32,
    )
    eye3 = np.eye(3, dtype=np.float32)
    return eye3 + np.sin(theta) * skew + (1.0 - np.cos(theta)) * (skew @ skew)


def pose_vec_to_matrix_np(pose_vec: np.ndarray) -> np.ndarray:
    if pose_vec.shape != (6,):
        raise ValueError(f"Expected pose vector shape (6,), got {pose_vec.shape}.")
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = axis_angle_to_matrix_np(pose_vec[3:])
    T[:3, 3] = pose_vec[:3]
    return T


def rotation_matrix_to_axis_angle_np(R: np.ndarray) -> np.ndarray:
    trace = float(np.trace(R))
    cos_theta = np.clip((trace - 1.0) * 0.5, -1.0, 1.0)
    theta = float(np.arccos(cos_theta))
    if theta < 1e-7:
        return np.zeros(3, dtype=np.float32)
    if math.pi - theta < 1e-4:
        diag = np.diagonal(R)
        axis = np.sqrt(np.clip((diag + 1.0) * 0.5, 0.0, None)).astype(np.float32)
        norm = float(np.linalg.norm(axis))
        if norm < 1e-8:
            return np.zeros(3, dtype=np.float32)
        return (axis / norm) * np.float32(theta)
    skew = np.array(
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]],
        dtype=np.float32,
    )
    axis = skew / (2.0 * np.sin(theta))
    return axis.astype(np.float32) * np.float32(theta)


def relative_pose_vector(prev_Twc: np.ndarray, curr_Twc: np.ndarray) -> np.ndarray:
    T_prev_to_curr = np.linalg.inv(curr_Twc) @ prev_Twc
    t = T_prev_to_curr[:3, 3].astype(np.float32)
    aa = rotation_matrix_to_axis_angle_np(T_prev_to_curr[:3, :3])
    return np.concatenate([t, aa], axis=0).astype(np.float32)


def matrix_to_pose_vec_np(T: np.ndarray) -> np.ndarray:
    if T.shape != (4, 4):
        raise ValueError(f"Expected transform shape (4,4), got {T.shape}.")
    t = T[:3, 3].astype(np.float32)
    aa = rotation_matrix_to_axis_angle_np(T[:3, :3])
    return np.concatenate([t, aa], axis=0).astype(np.float32)


def axis_angle_to_matrix_torch(axis_angle: Tensor) -> Tensor:
    if axis_angle.dim() != 2 or axis_angle.shape[-1] != 3:
        raise ValueError(
            "axis_angle must be shaped (B,3), "
            f"got {tuple(axis_angle.shape)}."
        )
    eps = 1e-8
    theta = torch.linalg.norm(axis_angle, dim=-1, keepdim=True)
    axis = axis_angle / theta.clamp_min(eps)
    x = axis[:, 0:1]
    y = axis[:, 1:2]
    z = axis[:, 2:3]

    zeros = torch.zeros_like(x)
    K = torch.cat(
        [
            torch.cat([zeros, -z, y], dim=1).unsqueeze(1),
            torch.cat([z, zeros, -x], dim=1).unsqueeze(1),
            torch.cat([-y, x, zeros], dim=1).unsqueeze(1),
        ],
        dim=1,
    )
    eye = torch.eye(3, device=axis_angle.device, dtype=axis_angle.dtype).unsqueeze(0)
    sin_t = torch.sin(theta).view(-1, 1, 1)
    cos_t = torch.cos(theta).view(-1, 1, 1)
    R = eye + sin_t * K + (1.0 - cos_t) * (K @ K)

    is_small = (theta.view(-1) < 1e-6).view(-1, 1, 1)
    return torch.where(is_small, eye, R)


def pose_vec_to_matrix_torch(pose_vec: Tensor) -> Tensor:
    if pose_vec.dim() != 2 or pose_vec.shape[-1] != 6:
        raise ValueError(
            "pose_vec must be shaped (B,6), "
            f"got {tuple(pose_vec.shape)}."
        )
    bsz = pose_vec.shape[0]
    T = torch.eye(4, device=pose_vec.device, dtype=pose_vec.dtype).unsqueeze(0).repeat(bsz, 1, 1)
    T[:, :3, :3] = axis_angle_to_matrix_torch(pose_vec[:, 3:])
    T[:, :3, 3] = pose_vec[:, :3]
    return T


def compute_r_warp_hat(
    rho_prev: Tensor,
    rho_curr: Tensor,
    pose_rel: Tensor,
    K: Tensor,
    *,
    occlusion_tol: float = 0.01,
    min_depth: float = 1e-4,
) -> Tuple[Tensor, Tensor]:
    T_prev_to_curr = pose_vec_to_matrix_torch(pose_rel)
    r_warp_hat = compute_r_warp(
        rho_prev,
        rho_curr,
        T_prev_to_curr,
        K,
        occlusion_tol=occlusion_tol,
        min_depth=min_depth,
    )
    if r_warp_hat.dim() == 4 and r_warp_hat.shape[1] == 1:
        return r_warp_hat[:, 0], T_prev_to_curr
    if r_warp_hat.dim() == 3:
        return r_warp_hat, T_prev_to_curr
    raise ValueError(f"Unexpected r_warp_hat shape: {tuple(r_warp_hat.shape)}")


def compute_r_warp_hat_with_valid(
    rho_prev: Tensor,
    rho_curr: Tensor,
    pose_rel: Tensor,
    K: Tensor,
    *,
    occlusion_tol: float = 0.01,
    min_depth: float = 1e-4,
) -> Tuple[Tensor, Tensor, Tensor]:
    rho_prev = rho_prev if rho_prev.dim() == 4 else rho_prev.unsqueeze(1)
    rho_curr = rho_curr if rho_curr.dim() == 4 else rho_curr.unsqueeze(1)
    T_prev_to_curr = pose_vec_to_matrix_torch(pose_rel)
    depth_prev = torch.where(
        rho_prev > 0,
        1.0 / torch.clamp(rho_prev, min=1e-8),
        torch.zeros_like(rho_prev),
    )
    rho_prev_warp, valid = forward_warp(
        rho_prev,
        depth_prev,
        T_prev_to_curr,
        K,
        occlusion_tol=occlusion_tol,
        min_depth=min_depth,
    )
    r_warp_hat = (rho_curr - rho_prev_warp).abs()
    r_warp_hat = torch.where(valid > 0, r_warp_hat, torch.zeros_like(r_warp_hat))
    return r_warp_hat[:, 0], valid[:, 0], T_prev_to_curr


def compute_bidirectional_temporal_disagreement(
    *,
    r_prev: Tensor,
    r_next: Tensor,
    valid_prev: Tensor,
    valid_next: Tensor,
    r_max: float,
) -> Tuple[Tensor, Tensor, Tensor]:
    return compute_temporal_disagreement(
        r_prev_raw=r_prev,
        r_next_raw=r_next,
        valid_prev=valid_prev,
        valid_next=valid_next,
        r_max=float(r_max),
    )


__all__ = [
    "axis_angle_to_matrix_np",
    "pose_vec_to_matrix_np",
    "rotation_matrix_to_axis_angle_np",
    "relative_pose_vector",
    "matrix_to_pose_vec_np",
    "axis_angle_to_matrix_torch",
    "pose_vec_to_matrix_torch",
    "compute_r_warp_hat",
    "compute_r_warp_hat_with_valid",
    "compute_bidirectional_temporal_disagreement",
]
