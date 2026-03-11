from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from torch import Tensor

from .geometry import (
    backward_warp_invdepth_with_transform,
    compute_bidirectional_temporal_disagreement,
    compute_r_warp_hat_with_valid,
    pose_vec_to_matrix_torch,
)
from .model import MambaRGBDPose, PoseSSMOutput, pose_weight_from_output


@dataclass(frozen=True)
class PoseInferenceOutput:
    pose_rel: Tensor
    pose_mu: Tensor
    pose_logvar: Tensor
    w_pose: Tensor
    r_warp_hat_prev: Tensor
    r_warp_hat_next: Tensor
    r_temporal: Tensor
    r_temporal_max: Tensor
    valid_prev: Tensor
    valid_next: Tensor
    valid_temporal: Tensor


@torch.inference_mode()
def infer_pose_pair(
    model: MambaRGBDPose,
    *,
    rgb_prev: Tensor,
    invdepth_prev: Tensor,
    rgb_curr: Tensor,
    invdepth_curr: Tensor,
    K: Tensor,
    rgb_next: Optional[Tensor] = None,
    invdepth_next: Optional[Tensor] = None,
    occlusion_tol: float = 0.01,
    min_depth: float = 1e-4,
    r_max: float = 1.0,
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

    r_warp_next = torch.zeros_like(r_warp_prev)
    valid_next = torch.zeros_like(valid_prev)
    if rgb_next is not None or invdepth_next is not None:
        if rgb_next is None or invdepth_next is None:
            raise ValueError("rgb_next and invdepth_next must be provided together.")
        pred_curr_to_next = model(rgb_curr, invdepth_curr, rgb_next, invdepth_next)
        T_curr_to_next = pose_vec_to_matrix_torch(pred_curr_to_next.pose_rel)
        T_next_to_curr = torch.linalg.inv(T_curr_to_next)
        rho_next_warp, valid_next_4d = backward_warp_invdepth_with_transform(
            rho_src=invdepth_next,
            rho_tgt=invdepth_curr,
            T_src_to_tgt=T_next_to_curr,
            K=K,
            occlusion_tol=occlusion_tol,
            min_depth=min_depth,
        )
        rho_curr_4d = invdepth_curr if invdepth_curr.dim() == 4 else invdepth_curr.unsqueeze(1)
        r_warp_next_4d = (rho_curr_4d - rho_next_warp).abs()
        r_warp_next_4d = torch.where(
            valid_next_4d > 0,
            r_warp_next_4d,
            torch.zeros_like(r_warp_next_4d),
        )
        r_warp_next = r_warp_next_4d[:, 0]
        valid_next = valid_next_4d[:, 0]

    r_temporal, r_temporal_max, valid_temporal = compute_bidirectional_temporal_disagreement(
        r_prev=r_warp_prev,
        r_next=r_warp_next,
        valid_prev=valid_prev,
        valid_next=valid_next,
        r_max=float(r_max),
    )
    w_pose_scalar = pose_weight_from_output(pred, model.cfg)
    w_pose = w_pose_scalar.view(-1, 1, 1).expand_as(valid_prev)
    return PoseInferenceOutput(
        pose_rel=pred.pose_rel,
        pose_mu=pred.pose_mu,
        pose_logvar=pred.pose_logvar,
        w_pose=w_pose,
        r_warp_hat_prev=r_warp_prev,
        r_warp_hat_next=r_warp_next,
        r_temporal=r_temporal,
        r_temporal_max=r_temporal_max,
        valid_prev=valid_prev,
        valid_next=valid_next,
        valid_temporal=valid_temporal,
    )


def _to_numpy_squeezed(x: Tensor, *, keep_batch_if_gt1: bool = True) -> np.ndarray:
    out = x.detach().float().cpu().numpy().astype(np.float32)
    if keep_batch_if_gt1 and out.shape[0] > 1:
        return out
    if out.shape[0] == 1:
        return out[0]
    return out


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
    r_warp_hat_next: Tensor,
    r_temporal: Tensor,
    r_temporal_max: Tensor,
    valid_prev: Tensor,
    valid_next: Tensor,
    valid_temporal: Tensor,
) -> Dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "pose_rel": out_dir / f"{prefix}_pose_rel_{frame_idx:06d}.npy",
        "pose_mu": out_dir / f"{prefix}_pose_mu_{frame_idx:06d}.npy",
        "pose_logvar": out_dir / f"{prefix}_pose_logvar_{frame_idx:06d}.npy",
        "w_pose": out_dir / f"{prefix}_w_pose_{frame_idx:06d}.npy",
        "r_warp_hat_prev": out_dir / f"{prefix}_r_warp_hat_prev_{frame_idx:06d}.npy",
        "r_warp_hat_next": out_dir / f"{prefix}_r_warp_hat_next_{frame_idx:06d}.npy",
        "r_temporal": out_dir / f"{prefix}_r_temporal_{frame_idx:06d}.npy",
        "r_temporal_max": out_dir / f"{prefix}_r_temporal_max_{frame_idx:06d}.npy",
        "warp_valid_prev": out_dir / f"{prefix}_warp_valid_prev_{frame_idx:06d}.npy",
        "warp_valid_next": out_dir / f"{prefix}_warp_valid_next_{frame_idx:06d}.npy",
        "warp_valid_temporal": out_dir / f"{prefix}_warp_valid_temporal_{frame_idx:06d}.npy",
    }
    np.save(paths["pose_rel"], _to_numpy_squeezed(pose_rel))
    np.save(paths["pose_mu"], _to_numpy_squeezed(pose_mu, keep_batch_if_gt1=False))
    np.save(paths["pose_logvar"], _to_numpy_squeezed(pose_logvar, keep_batch_if_gt1=False))
    np.save(paths["w_pose"], _to_numpy_squeezed(w_pose))
    np.save(paths["r_warp_hat_prev"], _to_numpy_squeezed(r_warp_hat_prev))
    np.save(paths["r_warp_hat_next"], _to_numpy_squeezed(r_warp_hat_next))
    np.save(paths["r_temporal"], _to_numpy_squeezed(r_temporal))
    np.save(paths["r_temporal_max"], _to_numpy_squeezed(r_temporal_max))
    np.save(paths["warp_valid_prev"], _to_numpy_squeezed(valid_prev))
    np.save(paths["warp_valid_next"], _to_numpy_squeezed(valid_next))
    np.save(paths["warp_valid_temporal"], _to_numpy_squeezed(valid_temporal))
    return paths


__all__ = ["PoseInferenceOutput", "infer_pose_pair", "save_pose_artifacts"]
