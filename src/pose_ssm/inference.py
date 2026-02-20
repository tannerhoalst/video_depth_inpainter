from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from torch import Tensor

from .geometry import compute_r_warp_hat_with_valid
from .model import MambaRGBDPose, PoseSSMOutput, pose_weight_from_output


@dataclass(frozen=True)
class PoseInferenceOutput:
    pose_rel: Tensor
    pose_mu: Tensor
    pose_logvar: Tensor
    w_pose: Tensor
    r_warp_hat_prev: Tensor
    valid_prev: Tensor


@torch.inference_mode()
def infer_pose_pair(
    model: MambaRGBDPose,
    *,
    rgb_prev: Tensor,
    invdepth_prev: Tensor,
    rgb_curr: Tensor,
    invdepth_curr: Tensor,
    K: Tensor,
    occlusion_tol: float = 0.01,
    min_depth: float = 1e-4,
) -> PoseInferenceOutput:
    pred: PoseSSMOutput = model(rgb_prev, invdepth_prev, rgb_curr, invdepth_curr)
    r_warp_prev, valid_prev, _ = compute_r_warp_hat_with_valid(
        rho_prev=invdepth_prev,
        rho_curr=invdepth_curr,
        pose_rel=pred.pose_rel,
        K=K,
        occlusion_tol=occlusion_tol,
        min_depth=min_depth,
    )
    w_pose_scalar = pose_weight_from_output(pred, model.cfg)
    w_pose = w_pose_scalar.view(-1, 1, 1).expand_as(valid_prev)
    return PoseInferenceOutput(
        pose_rel=pred.pose_rel,
        pose_mu=pred.pose_mu,
        pose_logvar=pred.pose_logvar,
        w_pose=w_pose,
        r_warp_hat_prev=r_warp_prev,
        valid_prev=valid_prev,
    )


def save_pose_artifacts(
    out_dir: Path,
    *,
    prefix: str,
    frame_idx: int,
    pose_rel: Tensor,
    pose_mu: Tensor,
    pose_logvar: Tensor,
    w_pose: Tensor,
    r_warp_hat_prev: Tensor,
    valid_prev: Tensor,
) -> Dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "pose_rel": out_dir / f"{prefix}_pose_rel_{frame_idx:06d}.npy",
        "pose_mu": out_dir / f"{prefix}_pose_mu_{frame_idx:06d}.npy",
        "pose_logvar": out_dir / f"{prefix}_pose_logvar_{frame_idx:06d}.npy",
        "w_pose": out_dir / f"{prefix}_w_pose_{frame_idx:06d}.npy",
        "r_warp_hat_prev": out_dir / f"{prefix}_r_warp_hat_prev_{frame_idx:06d}.npy",
        "warp_valid_prev": out_dir / f"{prefix}_warp_valid_prev_{frame_idx:06d}.npy",
    }
    pose_np = pose_rel.detach().float().cpu().numpy().astype(np.float32)
    if pose_np.ndim == 2 and pose_np.shape[0] == 1:
        pose_np = pose_np[0]
    mu_np = pose_mu.detach().float().cpu().numpy().astype(np.float32)
    if mu_np.ndim == 1 and mu_np.shape[0] == 1:
        mu_np = mu_np[0]
    logvar_np = pose_logvar.detach().float().cpu().numpy().astype(np.float32)
    if logvar_np.ndim == 1 and logvar_np.shape[0] == 1:
        logvar_np = logvar_np[0]
    w_pose_np = w_pose.detach().float().cpu().numpy().astype(np.float32)
    valid_prev_np = valid_prev.detach().float().cpu().numpy().astype(np.float32)
    warp_np = r_warp_hat_prev.detach().float().cpu().numpy().astype(np.float32)
    if w_pose_np.ndim == 3 and w_pose_np.shape[0] == 1:
        w_pose_np = w_pose_np[0]
    if valid_prev_np.ndim == 3 and valid_prev_np.shape[0] == 1:
        valid_prev_np = valid_prev_np[0]
    if warp_np.ndim == 3 and warp_np.shape[0] == 1:
        warp_np = warp_np[0]
    np.save(paths["pose_rel"], pose_np)
    np.save(paths["pose_mu"], mu_np)
    np.save(paths["pose_logvar"], logvar_np)
    np.save(paths["w_pose"], w_pose_np)
    np.save(paths["r_warp_hat_prev"], warp_np)
    np.save(paths["warp_valid_prev"], valid_prev_np)
    return paths


__all__ = ["PoseInferenceOutput", "infer_pose_pair", "save_pose_artifacts"]
