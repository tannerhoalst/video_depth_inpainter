from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from torch import Tensor

from .geometry import compute_r_warp_hat
from .model import MambaRGBDPose


@dataclass(frozen=True)
class PoseInferenceOutput:
    pose_rel: Tensor
    q_pose: Tensor
    r_warp_hat: Tensor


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
    pred = model(rgb_prev, invdepth_prev, rgb_curr, invdepth_curr)
    if isinstance(pred, tuple):
        pose_rel, q_pose = pred
    else:
        pose_rel = pred
        q_pose = torch.ones(
            (pose_rel.shape[0],),
            device=pose_rel.device,
            dtype=pose_rel.dtype,
        )
    r_warp_hat, _ = compute_r_warp_hat(
        rho_prev=invdepth_prev,
        rho_curr=invdepth_curr,
        pose_rel=pose_rel,
        K=K,
        occlusion_tol=occlusion_tol,
        min_depth=min_depth,
    )
    return PoseInferenceOutput(pose_rel=pose_rel, q_pose=q_pose, r_warp_hat=r_warp_hat)


def save_pose_artifacts(
    out_dir: Path,
    *,
    prefix: str,
    frame_idx: int,
    pose_rel: Tensor,
    q_pose: Tensor,
    r_warp_hat: Tensor,
) -> Dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "pose_rel": out_dir / f"{prefix}_pose_rel_{frame_idx:06d}.npy",
        "q_pose": out_dir / f"{prefix}_q_pose_{frame_idx:06d}.npy",
        "r_warp_hat": out_dir / f"{prefix}_r_warp_hat_{frame_idx:06d}.npy",
    }
    pose_np = pose_rel.detach().float().cpu().numpy().astype(np.float32)
    if pose_np.ndim == 2 and pose_np.shape[0] == 1:
        pose_np = pose_np[0]
    q_np = q_pose.detach().float().cpu().numpy().astype(np.float32)
    if q_np.ndim == 1 and q_np.shape[0] == 1:
        q_np = q_np[0]
    warp_np = r_warp_hat.detach().float().cpu().numpy().astype(np.float32)
    if warp_np.ndim == 3 and warp_np.shape[0] == 1:
        warp_np = warp_np[0]
    np.save(paths["pose_rel"], pose_np)
    np.save(paths["q_pose"], q_np)
    np.save(paths["r_warp_hat"], warp_np)
    return paths


__all__ = ["PoseInferenceOutput", "infer_pose_pair", "save_pose_artifacts"]
