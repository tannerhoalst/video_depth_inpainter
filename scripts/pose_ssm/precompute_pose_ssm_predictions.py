"""Precompute PoseSSM artifacts for refiner/confidence ingestion."""

from __future__ import annotations

import argparse
import math
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from pose_ssm.checkpoint_io import load_pose_checkpoint, resolve_pose_model_config
from pose_ssm.geometry import (
    backward_warp_invdepth_with_transform,
    compute_bidirectional_temporal_disagreement,
    matrix_to_pose_vec_np,
    pose_vec_to_matrix_np,
)
from pose_ssm.model import MambaRGBDPose, PoseSSMOutput, pose_weight_from_output
from refiner_ssm.pose_scale_alignment import (
    PoseScaleAlignmentConfig,
    align_pose_translation_scale_np,
)
from tqdm import tqdm

from pose_ssm import load_pose_manifest


@dataclass(frozen=True)
class FrameData:
    rgb: torch.Tensor
    invdepth_t: torch.Tensor
    invdepth_np: np.ndarray


def _load_rgb(path: Path, device: torch.device) -> torch.Tensor:
    import PIL.Image

    arr = np.array(PIL.Image.open(path).convert("RGB"), copy=True)
    return torch.from_numpy(arr).permute(2, 0, 1).float().div_(255.0).to(device)


def _load_invdepth(
    depthpro_dir: Path,
    prefix: str,
    idx: int,
    device: torch.device,
) -> tuple[torch.Tensor, np.ndarray]:
    path = depthpro_dir / "invdepth" / f"{prefix}_invdepth_{idx:06d}.npy"
    if not path.exists():
        raise FileNotFoundError(f"Missing invdepth artifact: {path}")
    inv_np = np.load(path).astype(np.float32)
    return torch.from_numpy(inv_np).to(device), inv_np


def _load_frame(seq, rgb_paths: list[Path], frame_idx: int, device: torch.device) -> FrameData:
    rgb_path = rgb_paths[frame_idx]
    rgb = _load_rgb(rgb_path, device)
    inv_t, inv_np = _load_invdepth(seq.depthpro_dir, seq.prefix, frame_idx, device)
    return FrameData(rgb=rgb, invdepth_t=inv_t, invdepth_np=inv_np)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Precompute upgraded PoseSSM artifacts.")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--out-subdir", type=str, default="pred")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--precision", choices=["auto", "fp32", "bf16", "fp16"], default="auto")
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--occlusion-tol", type=float, default=0.01)
    p.add_argument("--min-depth", type=float, default=1e-4)
    p.add_argument("--r-max", type=float, default=1.0)
    p.add_argument("--pose-scale-align", dest="pose_scale_align", action="store_true")
    p.add_argument("--no-pose-scale-align", dest="pose_scale_align", action="store_false")
    p.set_defaults(pose_scale_align=True)
    p.add_argument("--pose-scale-conf-depth-min", type=float, default=0.7)
    p.add_argument("--pose-scale-covis-min", type=float, default=0.7)
    p.add_argument("--pose-scale-static-quantile", type=float, default=0.5)
    p.add_argument("--pose-scale-min-static-pixels", type=int, default=128)
    p.add_argument("--pose-scale-min", type=float, default=0.25)
    p.add_argument("--pose-scale-max", type=float, default=4.0)
    p.add_argument("--pose-scale-search-radius-log", type=float, default=0.7)
    p.add_argument("--pose-scale-num-candidates", type=int, default=9)
    return p.parse_args()


def _resolve_cuda_device(device_arg: str) -> torch.device:
    device = torch.device(device_arg)
    if device.type != "cuda":
        raise SystemExit(
            "PoseSSM precompute requires CUDA for production performance. "
            f"Got --device={device_arg!r}."
        )
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required but not available in this environment.")
    return device


def _load_pose_model(ckpt_path: Path, device: torch.device) -> MambaRGBDPose:
    ckpt = load_pose_checkpoint(ckpt_path, require_optimizer=False)
    cfg = resolve_pose_model_config(ckpt)
    model = MambaRGBDPose(cfg).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    return model


def _resolve_amp_dtype(precision: str, *, device: torch.device) -> Optional[torch.dtype]:
    if precision == "fp32":
        return None
    if precision == "bf16":
        return torch.bfloat16
    if precision == "fp16":
        return torch.float16
    if precision != "auto":
        raise ValueError(f"Unsupported precision: {precision}")
    if device.type != "cuda":
        return None
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def _predict_pair(
    model: MambaRGBDPose,
    src: FrameData,
    tgt: FrameData,
    *,
    amp_dtype: Optional[torch.dtype],
) -> PoseSSMOutput:
    autocast_ctx = (
        torch.autocast(device_type="cuda", dtype=amp_dtype)
        if amp_dtype is not None
        else nullcontext()
    )
    with autocast_ctx:
        return model(
            src.rgb.unsqueeze(0),
            src.invdepth_t.unsqueeze(0).unsqueeze(0),
            tgt.rgb.unsqueeze(0),
            tgt.invdepth_t.unsqueeze(0).unsqueeze(0),
        )


def _pose_scale_cfg(args: argparse.Namespace) -> PoseScaleAlignmentConfig:
    return PoseScaleAlignmentConfig(
        enabled=bool(args.pose_scale_align),
        conf_depth_min=float(args.pose_scale_conf_depth_min),
        covis_min=float(args.pose_scale_covis_min),
        static_quantile=float(args.pose_scale_static_quantile),
        min_static_pixels=int(args.pose_scale_min_static_pixels),
        scale_min=float(args.pose_scale_min),
        scale_max=float(args.pose_scale_max),
        search_radius_log=float(args.pose_scale_search_radius_log),
        num_candidates=int(args.pose_scale_num_candidates),
    )


def _align_transform(
    *,
    rho_src: np.ndarray,
    rho_tgt: np.ndarray,
    T_raw: np.ndarray,
    K: np.ndarray,
    args: argparse.Namespace,
    scale_cfg: PoseScaleAlignmentConfig,
) -> np.ndarray:
    if not bool(args.pose_scale_align):
        return T_raw
    depth_src = np.where(rho_src > 0.0, 1.0 / np.clip(rho_src, 1e-8, None), 0.0).astype(np.float32)
    c_depth = np.ones_like(rho_src, dtype=np.float32)
    c_covis = np.ones_like(rho_src, dtype=np.float32)
    T_aligned, _, _ = align_pose_translation_scale_np(
        rho_prev=rho_src,
        rho_curr=rho_tgt,
        depth_prev=depth_src,
        T_raw=T_raw,
        K=K,
        c_depth=c_depth,
        c_covis_sharp=c_covis,
        cfg=scale_cfg,
        occlusion_tol=float(args.occlusion_tol),
        min_depth=float(args.min_depth),
    )
    return T_aligned.astype(np.float32, copy=False)


def _warp_residual_and_valid(
    *,
    rho_src_t: torch.Tensor,
    rho_tgt_t: torch.Tensor,
    T_src_to_tgt: np.ndarray,
    K_t: torch.Tensor,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray]:
    device = rho_src_t.device
    rho_src = rho_src_t.unsqueeze(0).unsqueeze(0)
    rho_tgt = rho_tgt_t.unsqueeze(0).unsqueeze(0)
    T_t = torch.from_numpy(T_src_to_tgt).to(device=device, dtype=torch.float32).unsqueeze(0)
    rho_warp, valid = backward_warp_invdepth_with_transform(
        rho_src=rho_src,
        rho_tgt=rho_tgt,
        T_src_to_tgt=T_t,
        K=K_t,
        occlusion_tol=float(args.occlusion_tol),
        min_depth=float(args.min_depth),
    )
    residual = (rho_tgt - rho_warp).abs()
    residual = torch.where(valid > 0, residual, torch.zeros_like(residual))
    return (
        residual[0, 0].detach().float().cpu().numpy().astype(np.float32),
        valid[0, 0].detach().float().cpu().numpy().astype(np.float32),
    )


def _combine_temporal(
    r_prev: np.ndarray,
    r_next: np.ndarray,
    valid_prev: np.ndarray,
    valid_next: np.ndarray,
    *,
    r_max: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r_prev_t = torch.from_numpy(r_prev)
    r_next_t = torch.from_numpy(r_next)
    valid_prev_t = torch.from_numpy(valid_prev)
    valid_next_t = torch.from_numpy(valid_next)
    r_min_t, r_max_t, valid_temporal_t = compute_bidirectional_temporal_disagreement(
        r_prev=r_prev_t,
        r_next=r_next_t,
        valid_prev=valid_prev_t,
        valid_next=valid_next_t,
        r_max=float(r_max),
    )
    return (
        r_min_t.detach().cpu().numpy().astype(np.float32),
        r_max_t.detach().cpu().numpy().astype(np.float32),
        valid_temporal_t.detach().cpu().numpy().astype(np.float32),
    )


def _save_artifacts(
    out_dir: Path,
    *,
    prefix: str,
    frame_idx: int,
    pose_rel: np.ndarray,
    pose_mu: np.ndarray,
    pose_logvar: np.ndarray,
    w_pose: np.ndarray,
    r_warp_prev: np.ndarray,
    r_warp_next: np.ndarray,
    r_temporal: np.ndarray,
    r_temporal_max: np.ndarray,
    valid_prev: np.ndarray,
    valid_next: np.ndarray,
    valid_temporal: np.ndarray,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / f"{prefix}_pose_rel_{frame_idx:06d}.npy", pose_rel.astype(np.float32))
    np.save(out_dir / f"{prefix}_pose_mu_{frame_idx:06d}.npy", pose_mu.astype(np.float32))
    np.save(out_dir / f"{prefix}_pose_logvar_{frame_idx:06d}.npy", pose_logvar.astype(np.float32))
    np.save(out_dir / f"{prefix}_w_pose_{frame_idx:06d}.npy", w_pose.astype(np.float32))
    np.save(
        out_dir / f"{prefix}_r_warp_hat_prev_{frame_idx:06d}.npy",
        r_warp_prev.astype(np.float32),
    )
    np.save(
        out_dir / f"{prefix}_r_warp_hat_next_{frame_idx:06d}.npy",
        r_warp_next.astype(np.float32),
    )
    np.save(out_dir / f"{prefix}_r_temporal_{frame_idx:06d}.npy", r_temporal.astype(np.float32))
    np.save(
        out_dir / f"{prefix}_r_temporal_max_{frame_idx:06d}.npy",
        r_temporal_max.astype(np.float32),
    )
    np.save(
        out_dir / f"{prefix}_warp_valid_prev_{frame_idx:06d}.npy",
        valid_prev.astype(np.float32),
    )
    np.save(
        out_dir / f"{prefix}_warp_valid_next_{frame_idx:06d}.npy",
        valid_next.astype(np.float32),
    )
    np.save(
        out_dir / f"{prefix}_warp_valid_temporal_{frame_idx:06d}.npy",
        valid_temporal.astype(np.float32),
    )


def _process_sequence(
    *,
    model: MambaRGBDPose,
    seq,
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
    max_frames: int,
    out_subdir: str,
    args: argparse.Namespace,
) -> None:
    rgb_paths = sorted(
        [p for p in seq.rgb_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
    )
    if not rgb_paths:
        raise ValueError(f"No RGB frames in {seq.rgb_dir}")
    n_frames = len(rgb_paths)
    if max_frames > 0:
        n_frames = min(n_frames, int(max_frames))
    if n_frames == 0:
        return

    K = seq.intrinsics.astype(np.float32, copy=True)
    K_t = torch.from_numpy(K).to(device=device, dtype=torch.float32).unsqueeze(0)
    scale_cfg = _pose_scale_cfg(args)
    out_dir = (seq.confidence_dir or (seq.rgb_dir.parent / "confidence")) / out_subdir

    prev_frame: Optional[FrameData] = None
    curr_frame = _load_frame(seq, rgb_paths, 0, device)
    next_frame = _load_frame(seq, rgb_paths, 1, device) if n_frames > 1 else None

    pair_prev: Optional[PoseSSMOutput] = None
    pair_next: Optional[PoseSSMOutput] = (
        _predict_pair(model, curr_frame, next_frame, amp_dtype=amp_dtype)
        if next_frame is not None
        else None
    )

    for idx in tqdm(range(n_frames), desc=f"Pose precompute {seq.name}", leave=False):
        h, w = curr_frame.invdepth_np.shape
        pose_rel = np.zeros((6,), dtype=np.float32)
        pose_mu = np.array(math.log(max(float(model.cfg.pose_eps), 1e-8)), dtype=np.float32)
        pose_logvar = np.array(float(model.cfg.pose_v_min), dtype=np.float32)
        w_pose = np.ones((h, w), dtype=np.float32)
        r_prev = np.zeros((h, w), dtype=np.float32)
        r_next = np.zeros((h, w), dtype=np.float32)
        valid_prev = np.zeros((h, w), dtype=np.float32)
        valid_next = np.zeros((h, w), dtype=np.float32)

        if pair_prev is not None and prev_frame is not None:
            pose_raw = pair_prev.pose_rel[0].detach().float().cpu().numpy().astype(np.float32)
            T_prev_raw = pose_vec_to_matrix_np(pose_raw)
            T_prev = _align_transform(
                rho_src=prev_frame.invdepth_np,
                rho_tgt=curr_frame.invdepth_np,
                T_raw=T_prev_raw,
                K=K,
                args=args,
                scale_cfg=scale_cfg,
            )
            pose_rel = matrix_to_pose_vec_np(T_prev)
            r_prev, valid_prev = _warp_residual_and_valid(
                rho_src_t=prev_frame.invdepth_t,
                rho_tgt_t=curr_frame.invdepth_t,
                T_src_to_tgt=T_prev,
                K_t=K_t,
                args=args,
            )
            pose_mu = np.array(
                float(pair_prev.pose_mu[0].detach().float().cpu().item()),
                dtype=np.float32,
            )
            pose_logvar = np.array(
                float(pair_prev.pose_logvar[0].detach().float().cpu().item()),
                dtype=np.float32,
            )
            w_pose_scalar = float(
                pose_weight_from_output(pair_prev, model.cfg)[0].detach().cpu().item()
            )
            w_pose = np.full((h, w), w_pose_scalar, dtype=np.float32)

        if pair_next is not None and next_frame is not None:
            pose_curr_to_next = (
                pair_next.pose_rel[0].detach().float().cpu().numpy().astype(np.float32)
            )
            T_curr_to_next = pose_vec_to_matrix_np(pose_curr_to_next)
            T_next_to_curr_raw = np.linalg.inv(T_curr_to_next).astype(np.float32)
            T_next_to_curr = _align_transform(
                rho_src=next_frame.invdepth_np,
                rho_tgt=curr_frame.invdepth_np,
                T_raw=T_next_to_curr_raw,
                K=K,
                args=args,
                scale_cfg=scale_cfg,
            )
            r_next, valid_next = _warp_residual_and_valid(
                rho_src_t=next_frame.invdepth_t,
                rho_tgt_t=curr_frame.invdepth_t,
                T_src_to_tgt=T_next_to_curr,
                K_t=K_t,
                args=args,
            )

        r_temporal, r_temporal_max, valid_temporal = _combine_temporal(
            r_prev,
            r_next,
            valid_prev,
            valid_next,
            r_max=float(args.r_max),
        )
        _save_artifacts(
            out_dir,
            prefix=seq.prefix,
            frame_idx=idx,
            pose_rel=pose_rel,
            pose_mu=pose_mu,
            pose_logvar=pose_logvar,
            w_pose=w_pose,
            r_warp_prev=r_prev,
            r_warp_next=r_next,
            r_temporal=r_temporal,
            r_temporal_max=r_temporal_max,
            valid_prev=valid_prev,
            valid_next=valid_next,
            valid_temporal=valid_temporal,
        )

        if idx + 1 >= n_frames:
            continue
        prev_frame = curr_frame
        curr_frame = next_frame if next_frame is not None else curr_frame
        next_frame = _load_frame(seq, rgb_paths, idx + 2, device) if (idx + 2) < n_frames else None
        pair_prev = pair_next
        pair_next = (
            _predict_pair(model, curr_frame, next_frame, amp_dtype=amp_dtype)
            if next_frame is not None
            else None
        )


def main() -> None:
    args = parse_args()
    device = _resolve_cuda_device(args.device)
    amp_dtype = _resolve_amp_dtype(str(args.precision), device=device)

    sequences = load_pose_manifest(args.manifest)
    if not sequences:
        raise SystemExit("No sequences found in manifest.")

    model = _load_pose_model(args.ckpt, device)
    for seq in tqdm(sequences, desc="Sequences"):
        _process_sequence(
            model=model,
            seq=seq,
            device=device,
            amp_dtype=amp_dtype,
            max_frames=int(args.max_frames),
            out_subdir=str(args.out_subdir),
            args=args,
        )


if __name__ == "__main__":
    main()
