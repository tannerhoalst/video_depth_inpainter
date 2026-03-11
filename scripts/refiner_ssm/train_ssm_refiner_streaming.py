"""Train the SSM refiner with streaming windows and state carry."""

from __future__ import annotations

import argparse
import contextlib
import json
import random
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, cast

import numpy as np
import torch
from pose_ssm.checkpoint_io import load_pose_checkpoint, resolve_pose_model_config
from pose_ssm.geometry import compute_r_warp_hat
from pose_ssm.model import MambaRGBDPose
from refiner_ssm.checkpoint_io import safe_load_checkpoint
from refiner_ssm.confidence_contract import validate_c_final_floor
from refiner_ssm.config_io import load_config
from refiner_ssm.geometry import forward_warp, relative_transform
from refiner_ssm.losses import (
    compute_supervised_losses,
    loss_edge_static,
    loss_flicker_mc,
    loss_temp,
)
from refiner_ssm.manifest import load_manifest_entries, load_train_sequences
from refiner_ssm.streaming_common import (
    compute_scene_cut_boundaries,
    decay_streaming_state,
    next_boundary,
    resolve_interval_frames,
    validate_state_controls,
)
from refiner_ssm.training import (
    _detach_state,
    build_inputs_from_batch,
    compute_c_final_for_gating,
    resolve_conf_covis_sharp_for_gating,
)
from torch.nn import functional as F
from torch.utils.data import ConcatDataset, DataLoader
from tqdm import tqdm

from refiner_ssm import (
    SSMLossConfig,
    SSMRefiner,
    SSMRefinerConfig,
    SSMRuntimeConfig,
    SSMSequence,
    SSMStreamingDataset,
    SSMStreamingDatasetConfig,
)

_MODEL_DEFAULTS = SSMRefinerConfig()
_LOSS_DEFAULTS = SSMLossConfig()
_DEFAULTS = {
    "manifest": None,
    "val_manifest": Path("manifests/refiner_ssm/tartanair_ssm_val.json"),
    "epochs": 12,
    "batch_size": 1,
    "lr": 2e-4,
    "chunk_len": 0,
    "window_overlap": 0,
    "amp": False,
    "amp_dtype": "bf16",
    "save_dir": Path("checkpoints/refiner_ssm"),
    "device": "cuda",
    "no_checkpoint_temporal": False,
    "low_res_factor": _MODEL_DEFAULTS.low_res_factor,
    "rho_log_mean": _MODEL_DEFAULTS.rho_log_mean,
    "rho_log_std": _MODEL_DEFAULTS.rho_log_std,
    "rho_log_eps": _MODEL_DEFAULTS.rho_log_eps,
    "rho_log_stats_from_data": True,
    "c_final_floor": _MODEL_DEFAULTS.c_final_floor,
    "c_final_floor_max_clamp_fraction": 0.5,
    "confidence_subdir": "pred",
    "confidence_prefix": "mono",
    "covis_sharp_beta": 0.5,
    "prefer_precomputed_covis_sharp": False,
    "rho_diff_scale": 0.1,
    "rho_diff_scale_per_second": 1.0,
    "input_fps": 10.0,
    "use_precomputed_ssm": True,
    "r_warp_downsample": "bilinear",
    "r_warp_percentile": 0.9,
    "r_warp_multiscale_pool": "max_pool",
    "pose_scale_align": True,
    "pose_scale_align_on_external": False,
    "pose_scale_conf_depth_min": 0.7,
    "pose_scale_covis_min": 0.7,
    "pose_scale_static_quantile": 0.5,
    "pose_scale_min_static_pixels": 128,
    "pose_scale_min": 0.25,
    "pose_scale_max": 4.0,
    "pose_scale_search_radius_log": 0.7,
    "pose_scale_num_candidates": 9,
    "state_dropout_prob": 0.0,
    "anchor_median_half_window": 5,
    "pose_noise_enable": False,
    "pose_noise_rot_deg": 0.0,
    "pose_noise_trans": 0.0,
    "pose_noise_seed": 0,
    "state_decay": 0.0,
    "state_decay_interval": 0,
    "state_decay_interval_seconds": None,
    "state_reset_interval": 0,
    "state_reset_interval_seconds": None,
    "reference_fps": 10.0,
    "scene_cut_rho_threshold": 0.5,
    "scene_cut_luma_threshold": 0.0,
    "detach_state_between_chunks": False,
    "pose_conditioning_enabled": False,
    "pose_conditioning_dim": _MODEL_DEFAULTS.pose_conditioning_dim,
    "pose_conditioning_hidden": _MODEL_DEFAULTS.pose_conditioning_hidden,
    "pose_conditioning_gain": _MODEL_DEFAULTS.pose_conditioning_gain,
    "bidirectional_enabled": _MODEL_DEFAULTS.bidirectional_enabled,
    "bidirectional_merge_residual": _MODEL_DEFAULTS.bidirectional_merge_residual,
    "stage2b_enable": False,
    "stage2b_teacher_prob": 0.5,
    "stage2b_pose_ckpt": None,
    "seed": 0,
    "lambda_identity": _LOSS_DEFAULTS.lambda_identity,
    "lambda_gt": _LOSS_DEFAULTS.lambda_gt,
    "lambda_temp": _LOSS_DEFAULTS.lambda_temp,
    "lambda_anchor": _LOSS_DEFAULTS.lambda_anchor,
    "lambda_mv": _LOSS_DEFAULTS.lambda_mv,
    "lambda_drift": _LOSS_DEFAULTS.lambda_drift,
    "lambda_smooth": _LOSS_DEFAULTS.lambda_smooth,
    "lambda_dyn_spatial": _LOSS_DEFAULTS.lambda_dyn_spatial,
    "lambda_edge_align": _LOSS_DEFAULTS.lambda_edge_align,
    "lambda_edge_static": _LOSS_DEFAULTS.lambda_edge_static,
    "lambda_flicker": _LOSS_DEFAULTS.lambda_flicker,
    "tau_warp": _LOSS_DEFAULTS.tau_warp,
    "beta": _LOSS_DEFAULTS.beta,
    "gamma": _LOSS_DEFAULTS.gamma,
    "w_max": _LOSS_DEFAULTS.w_max,
    "anchor_tau_m": _LOSS_DEFAULTS.anchor_tau_m,
    "anchor_w_min": _LOSS_DEFAULTS.anchor_w_min,
    "curriculum_enable": True,
    "curriculum_warmup_epochs": 5,
    "curriculum_temporal_epochs": 5,
    "checkpoint_metric": "temporal_stability_mc",
    "checkpoint_max_mae_regression": 0.02,
    "checkpoint_max_edge_boiling_regression": 0.05,
    "checkpoint_max_drift_regression": 0.10,
    "eval_every": 1,
    "resume": False,
    "resume_checkpoint": None,
}

_CKPT_RE = re.compile(r"^ssm_refiner_epoch_(\d{3})\.pt$")
_IN_PROGRESS_RE = re.compile(r"^ssm_refiner_epoch_(\d{3})\.in_progress$")
_QUANTILE_NUMEL_LIMIT = 1 << 24
_SUPPORTED_CHECKPOINT_METRICS = {"temporal_stability_mc"}
_CURRICULUM_PHASE1_END = 5
_CURRICULUM_PHASE2_END = 10


def _merge_strict_defaults(overrides: Dict[str, Any]) -> Dict[str, Any]:
    unknown = sorted(set(overrides) - set(_DEFAULTS))
    if unknown:
        raise SystemExit(f"Unknown config keys: {', '.join(unknown)}")
    merged = dict(_DEFAULTS)
    merged.update(overrides)
    return merged


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the VideoMamba SSM refiner (streaming).")
    p.add_argument("--config", type=Path, required=True, help="YAML/JSON config file.")
    p.add_argument("--seed", type=int, help="Optional seed override (default: 0).")
    args = p.parse_args()
    cfg = _merge_strict_defaults(load_config(args.config))
    if args.seed is not None:
        cfg["seed"] = int(args.seed)
    if cfg.get("seed") is None:
        cfg["seed"] = 0
    if cfg.get("manifest") is not None:
        cfg["manifest"] = Path(cfg["manifest"])
    if cfg.get("val_manifest") is not None:
        cfg["val_manifest"] = Path(cfg["val_manifest"])
    if cfg.get("save_dir") is not None:
        cfg["save_dir"] = Path(cfg["save_dir"])
    if cfg.get("resume_checkpoint") is not None:
        cfg["resume_checkpoint"] = Path(cfg["resume_checkpoint"])
    if cfg.get("stage2b_pose_ckpt") is not None:
        cfg["stage2b_pose_ckpt"] = Path(cfg["stage2b_pose_ckpt"])
    return argparse.Namespace(**cfg)


def _parse_epoch(pattern: re.Pattern[str], name: str) -> Optional[int]:
    match = pattern.match(name)
    if not match:
        return None
    return int(match.group(1))


def _resolve_cuda_device(device_arg: str) -> torch.device:
    device = torch.device(device_arg)
    if device.type != "cuda":
        raise SystemExit(
            "SSM refiner training requires CUDA for production performance. "
            f"Got --device={device_arg!r}."
        )
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required but not available in this environment.")
    return device


def _find_latest_checkpoint(save_dir: Path) -> Optional[Path]:
    if not save_dir.exists():
        return None
    best_epoch = -1
    best_path: Optional[Path] = None
    for path in save_dir.iterdir():
        epoch = _parse_epoch(_CKPT_RE, path.name)
        if epoch is None:
            continue
        if epoch > best_epoch:
            best_epoch = epoch
            best_path = path
    return best_path


def _find_in_progress_marker(save_dir: Path) -> Optional[tuple[int, Path]]:
    if not save_dir.exists():
        return None
    best_epoch = -1
    best_path: Optional[Path] = None
    for path in save_dir.iterdir():
        epoch = _parse_epoch(_IN_PROGRESS_RE, path.name)
        if epoch is None:
            continue
        if epoch > best_epoch:
            best_epoch = epoch
            best_path = path
    if best_path is None:
        return None
    return best_epoch, best_path


def _write_in_progress(save_dir: Path, epoch: int, *, resume_epoch: int) -> Path:
    payload = {
        "epoch": epoch,
        "resume_from_epoch": resume_epoch,
        "started_at": time.time(),
    }
    path = save_dir / f"ssm_refiner_epoch_{epoch:03d}.in_progress"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True))
    return path


def _safe_load_checkpoint(path: Path) -> dict:
    return safe_load_checkpoint(path, trusted_types=[SSMRefinerConfig])


def _restore_checkpoint(
    path: Path,
    *,
    model: SSMRefiner,
    optimizer: torch.optim.Optimizer,
    scaler: Optional[torch.cuda.amp.GradScaler],
) -> dict:
    ckpt = _safe_load_checkpoint(path)
    load_result = model.load_state_dict(ckpt["model"], strict=False)
    if load_result.missing_keys or load_result.unexpected_keys:
        raise RuntimeError(
            "Checkpoint/model mismatch during resume: "
            f"missing={load_result.missing_keys[:8]}, "
            f"unexpected={load_result.unexpected_keys[:8]}"
        )
    if "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scaler is not None and "scaler" in ckpt:
        scaler.load_state_dict(ckpt["scaler"])
    return ckpt


def _load_manifest(path: Path) -> List[Dict[str, Any]]:
    return load_manifest_entries(path)


def _build_sequences_from_manifest(path: Path) -> List[SSMSequence]:
    return load_train_sequences(path)


def _build_sequences(args: argparse.Namespace) -> List[SSMSequence]:
    if not args.manifest:
        raise SystemExit("Provide manifest in the config.")
    return _build_sequences_from_manifest(args.manifest)


def _require_geometry_backed_sequences(sequences: Sequence[SSMSequence], *, stage: str) -> None:
    for seq in sequences:
        if getattr(seq, "K_path", None) is None or getattr(seq, "poses_path", None) is None:
            raise SystemExit(
                f"{stage} requires geometry-backed sequences (K_path + poses_path), "
                f"but sequence '{getattr(seq, 'name', '<unknown>')}' is missing one or both."
            )


def _compute_rho_log_stats(
    sequences: Sequence[SSMSequence],
    *,
    eps: float,
) -> tuple[float, float]:
    total_count = 0
    total_sum = 0.0
    total_sumsq = 0.0
    eps = max(float(eps), 1e-8)
    for seq in sequences:
        inv_dir = seq.depthpro_dir / "invdepth"
        pattern = f"{seq.prefix}_invdepth_*.npy"
        files = sorted(inv_dir.glob(pattern))
        if not files:
            raise FileNotFoundError(f"No invdepth files found for stats: {inv_dir}/{pattern}")
        for path in files:
            arr = np.load(path).astype(np.float32, copy=False)
            valid = np.isfinite(arr) & (arr > 0.0)
            if not np.any(valid):
                continue
            vals = np.log(arr[valid] + eps).astype(np.float64, copy=False)
            total_count += int(vals.size)
            total_sum += float(vals.sum(dtype=np.float64))
            total_sumsq += float(np.square(vals, dtype=np.float64).sum(dtype=np.float64))
    if total_count <= 0:
        raise ValueError(
            "Unable to compute rho log stats: "
            "no valid positive inverse-depth samples."
        )
    mean = total_sum / float(total_count)
    var = max(total_sumsq / float(total_count) - mean * mean, 1e-8)
    return float(mean), float(np.sqrt(var))


def _slice_batch_time(
    batch: Dict[str, torch.Tensor], start: int, end: int
) -> Dict[str, torch.Tensor]:
    time = batch["rho_pro"].shape[1]
    out: Dict[str, torch.Tensor] = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor) and value.dim() >= 2 and value.shape[1] == time:
            out[key] = value[:, start:end]
        else:
            out[key] = value
    return out


def _move_batch_to_device(
    batch: Dict[str, torch.Tensor], device: Optional[torch.device]
) -> Dict[str, torch.Tensor]:
    if device is None:
        return batch
    return {
        key: (value.to(device) if isinstance(value, torch.Tensor) else value)
        for key, value in batch.items()
    }


def _add_batch_dim(sample: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for key, value in sample.items():
        if isinstance(value, torch.Tensor):
            out[key] = value.unsqueeze(0)
        else:
            out[key] = value
    return out


def _extract_sequence_id(seq_value) -> Optional[str]:
    if seq_value is None:
        return None
    if isinstance(seq_value, (list, tuple)):
        return seq_value[0]
    return seq_value


def _extract_is_start(is_start_value) -> bool:
    if is_start_value is None:
        return False
    if isinstance(is_start_value, torch.Tensor):
        if is_start_value.numel() == 0:
            return False
        return bool(is_start_value.view(-1)[0].item())
    if isinstance(is_start_value, (list, tuple)):
        return bool(is_start_value[0])
    return bool(is_start_value)


def _maybe_state_dropout(state, prob: float):
    if prob <= 0.0:
        return state
    if torch.rand(1).item() < prob:
        return None
    return state


def _load_stage2b_pose_model(
    ckpt_path: Path,
    *,
    device: torch.device,
) -> MambaRGBDPose:
    ckpt = load_pose_checkpoint(ckpt_path, require_optimizer=False)
    pose_cfg = resolve_pose_model_config(ckpt)
    pose_model = MambaRGBDPose(pose_cfg).to(device)
    pose_model.load_state_dict(ckpt["model"], strict=True)
    pose_model.eval()
    for param in pose_model.parameters():
        param.requires_grad_(False)
    return pose_model


def _infer_stage2b_pose_branch(
    *,
    pose_model: MambaRGBDPose,
    batch: Dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    rgb = batch.get("rgb")
    rho_pro = batch.get("rho_pro")
    K = batch.get("K")
    if rgb is None or rho_pro is None or K is None:
        raise ValueError("Stage2b online pose branch requires rgb, rho_pro, and K in each batch.")
    if rgb.dim() != 5 or rgb.shape[2] != 3:
        raise ValueError(f"rgb must be shaped (B,T,3,H,W), got {tuple(rgb.shape)}.")
    if rho_pro.dim() == 5 and rho_pro.shape[2] == 1:
        rho_pro = rho_pro[:, :, 0]
    if rho_pro.dim() != 4:
        raise ValueError(f"rho_pro must be shaped (B,T,H,W), got {tuple(rho_pro.shape)}.")
    if K.dim() == 2:
        K = K.unsqueeze(0).expand(rgb.shape[0], -1, -1)
    if K.dim() != 3 or K.shape[1:] != (3, 3):
        raise ValueError(f"K must be shaped (B,3,3), got {tuple(K.shape)}.")

    bsz, time = rgb.shape[:2]
    pose_rel = rho_pro.new_zeros((bsz, time, 6))
    r_warp_hat = rho_pro.new_zeros((bsz, time, rho_pro.shape[-2], rho_pro.shape[-1]))
    if time <= 1:
        return pose_rel, r_warp_hat
    with torch.inference_mode():
        for t in range(1, time):
            pose_step_out = pose_model(
                rgb[:, t - 1],
                rho_pro[:, t - 1].unsqueeze(1),
                rgb[:, t],
                rho_pro[:, t].unsqueeze(1),
            )
            pose_step = pose_step_out.pose_rel
            r_step, _ = compute_r_warp_hat(
                rho_prev=rho_pro[:, t - 1].unsqueeze(1),
                rho_curr=rho_pro[:, t].unsqueeze(1),
                pose_rel=pose_step,
                K=K,
            )
            pose_rel[:, t] = pose_step
            r_warp_hat[:, t] = r_step
    return pose_rel, r_warp_hat


def _make_streaming_cfg(
    args: argparse.Namespace,
    *,
    window_len: int,
    low_res_factor: int,
) -> SSMStreamingDatasetConfig:
    requested_overlap = int(getattr(args, "window_overlap", 0))
    if requested_overlap <= 0 and int(window_len) > 1:
        requested_overlap = max(1, int(round(float(window_len) * 0.25)))
    window_overlap = min(max(0, requested_overlap), max(0, int(window_len) - 1))
    stride = max(1, int(window_len) - window_overlap)
    rho_diff_scale = float(getattr(args, "rho_diff_scale", 0.1))
    rho_diff_scale_per_second = getattr(args, "rho_diff_scale_per_second", None)
    input_fps = getattr(args, "input_fps", None)
    return SSMStreamingDatasetConfig(
        window_len=window_len,
        stride=stride,
        window_overlap=window_overlap,
        include_depth_gt=True,
        confidence_subdir=args.confidence_subdir,
        confidence_prefix=args.confidence_prefix,
        covis_sharp_beta=float(args.covis_sharp_beta),
        prefer_precomputed_covis_sharp=bool(args.prefer_precomputed_covis_sharp),
        rho_diff_scale=rho_diff_scale,
        rho_diff_scale_per_second=(
            None if rho_diff_scale_per_second is None else float(rho_diff_scale_per_second)
        ),
        input_fps=None if input_fps is None else float(input_fps),
        use_precomputed_ssm=args.use_precomputed_ssm,
        strict_refiner_pack=True,
        recompute_f_flicker_with_runtime_covis=False,
        r_warp_lowres_factor=low_res_factor,
        r_warp_downsample=args.r_warp_downsample,
        r_warp_pool_percentile=args.r_warp_percentile,
        r_warp_multiscale_pool=args.r_warp_multiscale_pool,
        use_pose_rel=bool(getattr(args, "pose_conditioning_enabled", False))
        or bool(getattr(args, "stage2b_enable", False)),
        pose_scale_align=bool(getattr(args, "pose_scale_align", True)),
        pose_scale_align_on_external=bool(getattr(args, "pose_scale_align_on_external", False)),
        pose_scale_conf_depth_min=float(getattr(args, "pose_scale_conf_depth_min", 0.7)),
        pose_scale_covis_min=float(getattr(args, "pose_scale_covis_min", 0.7)),
        pose_scale_static_quantile=float(getattr(args, "pose_scale_static_quantile", 0.5)),
        pose_scale_min_static_pixels=int(getattr(args, "pose_scale_min_static_pixels", 128)),
        pose_scale_min=float(getattr(args, "pose_scale_min", 0.25)),
        pose_scale_max=float(getattr(args, "pose_scale_max", 4.0)),
        pose_scale_search_radius_log=float(getattr(args, "pose_scale_search_radius_log", 0.7)),
        pose_scale_num_candidates=int(getattr(args, "pose_scale_num_candidates", 9)),
        anchor_median_half_window=int(getattr(args, "anchor_median_half_window", 5)),
        pose_noise_enable=bool(getattr(args, "pose_noise_enable", False)),
        pose_noise_rot_deg=float(getattr(args, "pose_noise_rot_deg", 0.0)),
        pose_noise_trans=float(getattr(args, "pose_noise_trans", 0.0)),
        pose_noise_seed=int(getattr(args, "pose_noise_seed", 0)),
    )


def _pick_probe_lengths(n_frames: int) -> tuple[int, int]:
    if n_frames <= 1:
        return n_frames, n_frames
    l1 = min(4, n_frames)
    l2 = min(8, n_frames)
    if l2 == l1:
        l1 = max(1, n_frames // 2)
        l2 = n_frames
    return l1, l2


def _probe_peak_memory(
    seq: SSMSequence,
    args: argparse.Namespace,
    *,
    window_len: int,
    model: SSMRefiner,
    optimizer: torch.optim.Optimizer,
    loss_fn,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    scaler: Optional[torch.cuda.amp.GradScaler],
) -> int:
    cfg = _make_streaming_cfg(
        args,
        window_len=window_len,
        low_res_factor=model.config.low_res_factor,
    )
    dataset = SSMStreamingDataset(seq, cfg)
    sample = _add_batch_dim(dataset[0])
    batch = _move_batch_to_device(sample, device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    autocast_ctx = (
        torch.autocast(device_type="cuda", dtype=amp_dtype)
        if use_amp and device.type == "cuda"
        else contextlib.nullcontext()
    )
    with autocast_ctx:
        inputs = build_inputs_from_batch(batch)
        out, _ = model.forward_offline_window(inputs, None)
        rho_final = out.rho_final
        delta_rho_up = out.delta_rho_up
        losses = loss_fn(rho_final=rho_final, delta_rho_up=delta_rho_up, batch=batch)
        total = losses["total"]
    if scaler is not None and use_amp and amp_dtype == torch.float16:
        scaler.scale(total).backward()
    else:
        total.backward()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak = int(torch.cuda.max_memory_allocated(device))
    else:
        peak = 0
    optimizer.zero_grad(set_to_none=True)
    del batch, sample, inputs, out, losses, total
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return peak


def _auto_window_len(
    seq: SSMSequence,
    args: argparse.Namespace,
    *,
    model: SSMRefiner,
    optimizer: torch.optim.Optimizer,
    loss_fn,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    scaler: Optional[torch.cuda.amp.GradScaler],
) -> int:
    base_cfg = _make_streaming_cfg(
        args,
        window_len=1,
        low_res_factor=model.config.low_res_factor,
    )
    base_dataset = SSMStreamingDataset(seq, base_cfg)
    n_frames = base_dataset.n_frames
    if device.type != "cuda":
        raise SystemExit("Streaming auto window sizing requires CUDA.")
    if n_frames <= 1:
        return n_frames

    l1, l2 = _pick_probe_lengths(n_frames)
    peak1 = _probe_peak_memory(
        seq,
        args,
        window_len=l1,
        model=model,
        optimizer=optimizer,
        loss_fn=loss_fn,
        device=device,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
        scaler=scaler,
    )
    if l2 == l1:
        return l1
    peak2 = _probe_peak_memory(
        seq,
        args,
        window_len=l2,
        model=model,
        optimizer=optimizer,
        loss_fn=loss_fn,
        device=device,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
        scaler=scaler,
    )
    if peak2 <= peak1:
        return min(n_frames, max(l2, args.chunk_len if args.chunk_len > 0 else l2))
    slope = (peak2 - peak1) / float(l2 - l1)
    if slope <= 0:
        return min(n_frames, max(l2, args.chunk_len if args.chunk_len > 0 else l2))
    base = peak1 - slope * l1
    free_mem, _ = torch.cuda.mem_get_info(device)
    current_alloc = torch.cuda.memory_allocated(device)
    budget = current_alloc + int(free_mem * 0.9)
    max_len = int((budget - base) / slope)
    if max_len < 1:
        max_len = l1
    return max(1, min(max_len, n_frames))


def _build_c_final(
    conf_depth: torch.Tensor,
    conf_covis_sharp: torch.Tensor,
    *,
    floor: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    c_pre = compute_c_final_for_gating(conf_depth, conf_covis_sharp, floor=0.0)
    floor = validate_c_final_floor(floor)
    if floor == 0.0:
        return c_pre, c_pre
    c_post = torch.clamp(c_pre, min=floor, max=1.0)
    return c_pre, c_post


def _quantiles_linear_safe(flat: torch.Tensor, quantiles: Sequence[float]) -> List[float]:
    if flat.dim() != 1:
        raise ValueError("Expected a 1D tensor for quantile computation.")
    if flat.numel() == 0:
        return [float("nan")] * len(quantiles)

    qs = [float(q) for q in quantiles]
    if any(q < 0.0 or q > 1.0 for q in qs):
        raise ValueError(f"Quantiles must be in [0, 1], got {qs}.")

    if flat.numel() <= _QUANTILE_NUMEL_LIMIT:
        q_tensor = torch.tensor(qs, device=flat.device, dtype=flat.dtype)
        q_vals = torch.quantile(flat, q_tensor)
        return [float(v) for v in q_vals.detach().cpu().tolist()]

    # torch.quantile fails above 2^24 elements; emulate linear interpolation with kthvalue.
    n = flat.numel()
    out: List[float] = []
    for q in qs:
        pos = q * float(n - 1)
        lo = int(pos)
        hi = int(np.ceil(pos))
        lo_val = torch.kthvalue(flat, lo + 1).values
        if hi == lo:
            out.append(float(lo_val.item()))
            continue
        hi_val = torch.kthvalue(flat, hi + 1).values
        weight = pos - float(lo)
        interp = lo_val + (hi_val - lo_val) * weight
        out.append(float(interp.item()))
    return out


def _clone_loss_cfg(cfg: SSMLossConfig) -> SSMLossConfig:
    return SSMLossConfig(**vars(cfg))


def _loss_cfg_for_epoch(
    base_cfg: SSMLossConfig,
    *,
    epoch: int,
    curriculum_enable: bool,
    warmup_epochs: int,
    temporal_epochs: int,
) -> Tuple[SSMLossConfig, str]:
    cfg = _clone_loss_cfg(base_cfg)
    if not curriculum_enable:
        return cfg, "full"

    # Keep these params accepted for config compatibility while using fixed safety phases.
    _ = warmup_epochs, temporal_epochs

    # Strict phased curriculum:
    # - phase 1 (epoch 0..4): identity learning
    # - phase 2 (epoch 5..9): temporal stability
    # - phase 3 (epoch >=10): full refinement
    if epoch < _CURRICULUM_PHASE1_END:
        cfg.lambda_identity = 1.0
        cfg.lambda_gt = 0.0
        cfg.lambda_anchor = 1.0
        cfg.lambda_mv = 0.0
        cfg.lambda_flicker = 0.0
        cfg.lambda_temp = 0.0
        cfg.lambda_drift = 0.0
        cfg.lambda_smooth = 0.0
        cfg.lambda_dyn_spatial = 0.0
        cfg.lambda_edge_align = 0.0
        cfg.lambda_edge_static = 0.0
        return cfg, "phase1_identity"

    if epoch < _CURRICULUM_PHASE2_END:
        # Linear ramp over epochs 5..9 (inclusive) for GT and MV anchor.
        phase_t = (float(epoch) - float(_CURRICULUM_PHASE1_END)) / float(
            max(1, _CURRICULUM_PHASE2_END - _CURRICULUM_PHASE1_END - 1)
        )
        phase_t = float(max(0.0, min(1.0, phase_t)))
        cfg.lambda_identity = 0.0
        cfg.lambda_gt = 0.5 * phase_t
        cfg.lambda_anchor = 1.0
        cfg.lambda_mv = 0.5 * phase_t
        cfg.lambda_flicker = 1.0
        cfg.lambda_temp = 1.0
        cfg.lambda_drift = 0.0
        cfg.lambda_smooth = 0.0
        cfg.lambda_dyn_spatial = 0.0
        cfg.lambda_edge_align = 0.0
        cfg.lambda_edge_static = 0.0
        return cfg, "phase2_temporal_stability"

    cfg.lambda_identity = 0.0
    cfg.lambda_gt = 0.2
    cfg.lambda_anchor = 1.0
    cfg.lambda_mv = 1.0
    cfg.lambda_flicker = 1.0
    cfg.lambda_temp = 1.0
    cfg.lambda_drift = 0.1
    cfg.lambda_smooth = 0.1
    cfg.lambda_dyn_spatial = 0.5
    cfg.lambda_edge_align = 0.0
    cfg.lambda_edge_static = 0.05
    return cfg, "phase3_full_refinement"


def _curriculum_log_line(stage_name: str, cfg: SSMLossConfig, epoch: int) -> str:
    if stage_name == "phase1_identity":
        title = "Phase 1 - Identity Learning (Identity + Anchor-Frame)"
    elif stage_name == "phase2_temporal_stability":
        title = "Phase 2 - Temporal Stability (GT Ramp + Flicker + Temp + Anchor-MV Ramp)"
    elif stage_name == "phase3_full_refinement":
        title = "Phase 3 - Full Refinement"
    else:
        title = "Curriculum Disabled - Using Config Weights"
    return (
        f"[Curriculum] Epoch {epoch}: {title} "
        f"(lambda_identity={cfg.lambda_identity:.3f}, lambda_gt={cfg.lambda_gt:.3f}, "
        f"lambda_anchor={cfg.lambda_anchor:.3f}, lambda_mv={cfg.lambda_mv:.3f}, "
        f"lambda_flicker={cfg.lambda_flicker:.3f}, lambda_temp={cfg.lambda_temp:.3f}, "
        f"lambda_smooth={cfg.lambda_smooth:.3f}, lambda_drift={cfg.lambda_drift:.3f}, "
        f"lambda_edge_static={cfg.lambda_edge_static:.3f}, "
        f"lambda_dyn_spatial={cfg.lambda_dyn_spatial:.3f})"
    )


def _mc_metric_terms(
    *,
    prev_rho: torch.Tensor,
    curr_rho: torch.Tensor,
    prev_depth: torch.Tensor,
    prev_pose: torch.Tensor,
    curr_pose: torch.Tensor,
    K: torch.Tensor,
    mask: Optional[torch.Tensor],
    covis: Optional[torch.Tensor],
) -> Tuple[float, float]:
    T_prev_to_curr = relative_transform(prev_pose, curr_pose)
    warped, _ = forward_warp(
        prev_rho.unsqueeze(1),
        prev_depth.unsqueeze(1),
        T_prev_to_curr,
        K,
    )
    diff = (curr_rho - warped.squeeze(1)).abs()
    w = mask
    if covis is not None:
        w = covis if w is None else w * covis
    if w is None:
        return float(diff.sum().item()), float(diff.numel())
    denom = float(w.sum().item())
    if denom <= 0.0:
        return 0.0, 0.0
    num = float((diff * w).sum().item())
    return num, denom


def _luma_from_rgb_bt(rgb: torch.Tensor) -> torch.Tensor:
    if rgb.dim() != 5 or rgb.shape[2] != 3:
        raise ValueError(f"rgb must be shaped (B,T,3,H,W), got {tuple(rgb.shape)}.")
    rgb_f = rgb.float()
    return 0.2126 * rgb_f[:, :, 0] + 0.7152 * rgb_f[:, :, 1] + 0.0722 * rgb_f[:, :, 2]


def _grad_mag_bt(x: torch.Tensor) -> torch.Tensor:
    dx = x[..., :, 1:] - x[..., :, :-1]
    dy = x[..., 1:, :] - x[..., :-1, :]
    dx = F.pad(dx, (0, 1, 0, 0))
    dy = F.pad(dy, (0, 0, 0, 1))
    return torch.sqrt(dx * dx + dy * dy + 1e-6)


def _edge_boiling_terms(
    g_rho_prev: torch.Tensor,
    g_rho_curr: torch.Tensor,
    g_y_prev: torch.Tensor,
    g_y_curr: torch.Tensor,
) -> Tuple[float, float]:
    m_edge = (g_y_curr > 0.05).to(dtype=g_rho_curr.dtype)
    m_stable = m_edge * (g_y_curr - g_y_prev).abs().lt(0.02).to(dtype=g_rho_curr.dtype)
    denom = float(m_stable.sum().item())
    if denom <= 0.0:
        return 0.0, 0.0
    delta = (g_rho_curr - g_rho_prev).abs()
    num = float((delta * m_stable).sum().item())
    return num, denom


def _guardrail_with_baseline(
    value: Optional[float],
    baseline: Optional[float],
    *,
    max_regression: float,
) -> Tuple[bool, Optional[float]]:
    if value is None or baseline is None:
        return True, None
    limit = float(baseline) * (1.0 + max(0.0, float(max_regression)))
    return float(value) <= limit, limit


def _validate_checkpoint_metric(name: str) -> None:
    if name not in _SUPPORTED_CHECKPOINT_METRICS:
        raise ValueError(
            f"Unsupported checkpoint_metric='{name}'. "
            f"Supported metrics: {sorted(_SUPPORTED_CHECKPOINT_METRICS)}"
        )


def _evaluate_temporal_stability_mc(
    *,
    model: SSMRefiner,
    sequences: Sequence[SSMSequence],
    args: argparse.Namespace,
    device: torch.device,
    window_len: int,
) -> Optional[Dict[str, float]]:
    if not sequences:
        return None
    validate_state_controls(
        state_decay=float(args.state_decay),
        state_decay_interval=int(args.state_decay_interval),
        state_reset_interval=int(args.state_reset_interval),
        scene_cut_rho_threshold=float(args.scene_cut_rho_threshold),
        scene_cut_luma_threshold=float(args.scene_cut_luma_threshold),
    )
    model.eval()
    total_mc_num = 0.0
    total_mc_den = 0.0
    total_mae_num = 0.0
    total_mae_den = 0.0
    total_depthpro_mae_num = 0.0
    total_depthpro_mae_den = 0.0
    total_edge_num = 0.0
    total_edge_den = 0.0
    total_depthpro_edge_num = 0.0
    total_depthpro_edge_den = 0.0
    total_drift_sum = 0.0
    total_drift_sum_sq = 0.0
    total_drift_count = 0.0
    total_depthpro_drift_sum = 0.0
    total_depthpro_drift_sum_sq = 0.0
    total_depthpro_drift_count = 0.0
    runtime_cfg = SSMRuntimeConfig(
        state_decay=float(args.state_decay),
        state_decay_interval=int(args.state_decay_interval),
        state_reset_interval=int(args.state_reset_interval),
        scene_cut_rho_threshold=float(args.scene_cut_rho_threshold),
        scene_cut_luma_threshold=float(args.scene_cut_luma_threshold),
        streaming_chunk_len=0,
    )

    with torch.no_grad():
        for seq in sequences:
            cfg = _make_streaming_cfg(
                args,
                window_len=window_len,
                low_res_factor=model.config.low_res_factor,
            )
            dataset = SSMStreamingDataset(seq, cfg)
            state = None
            prev_rho: Optional[torch.Tensor] = None
            prev_depth: Optional[torch.Tensor] = None
            prev_pose: Optional[torch.Tensor] = None
            prev_g_y: Optional[torch.Tensor] = None
            prev_g_rho_pred: Optional[torch.Tensor] = None
            prev_g_rho_depthpro: Optional[torch.Tensor] = None
            seq_num = 0.0
            seq_den = 0.0
            seq_mae_num = 0.0
            seq_mae_den = 0.0
            seq_depthpro_mae_num = 0.0
            seq_depthpro_mae_den = 0.0

            for idx in range(len(dataset)):
                batch = _add_batch_dim(dataset[idx])
                batch = _move_batch_to_device(batch, device)
                start_idx = int(batch["index_start"].view(-1)[0].item())
                time = int(batch["rho_pro"].shape[1])
                chunk_len = (
                    runtime_cfg.streaming_chunk_len if runtime_cfg.streaming_chunk_len > 0 else time
                )
                scene_cut_boundaries = _scene_cut_boundaries_for_batch(
                    batch,
                    start_idx=start_idx,
                    rho_threshold=float(runtime_cfg.scene_cut_rho_threshold),
                    luma_threshold=float(runtime_cfg.scene_cut_luma_threshold),
                )
                scene_cut_ptr = 0
                chunk_start = 0
                while chunk_start < time:
                    global_start = start_idx + chunk_start
                    global_end = min(start_idx + time, global_start + chunk_len)
                    global_end = next_boundary(
                        global_start,
                        global_end,
                        int(runtime_cfg.state_decay_interval),
                    )
                    global_end = next_boundary(
                        global_start,
                        global_end,
                        int(runtime_cfg.state_reset_interval),
                    )
                    while (
                        scene_cut_ptr < len(scene_cut_boundaries)
                        and scene_cut_boundaries[scene_cut_ptr] <= global_start
                    ):
                        scene_cut_ptr += 1
                    if scene_cut_ptr < len(scene_cut_boundaries):
                        cut_boundary = int(scene_cut_boundaries[scene_cut_ptr])
                        if cut_boundary < global_end:
                            global_end = cut_boundary
                    chunk_end = global_end - start_idx
                    chunk = _slice_batch_time(batch, chunk_start, chunk_end)
                    chunk_start_idx = start_idx + chunk_start
                    inputs = build_inputs_from_batch(chunk)
                    out, state = model.forward_offline_window(
                        inputs,
                        cast(Optional[Sequence[Any]], state),
                    )
                    state = _detach_state(state)

                    rho_pred = out.rho_final
                    if rho_pred.dim() == 5:
                        rho_pred = rho_pred[:, :, 0]
                    rho_pro = chunk["rho_pro"]
                    if rho_pro.dim() == 5:
                        rho_pro = rho_pro[:, :, 0]

                    depth_gt = chunk.get("depth_gt")
                    poses = chunk.get("poses")
                    K = chunk.get("K")
                    if depth_gt is None or poses is None or K is None:
                        raise ValueError(
                            "temporal_stability_mc validation requires depth_gt, poses, and K "
                            f"for every chunk (sequence={seq.name}, start={chunk_start_idx})."
                        )
                    m_covis_prev = chunk.get("m_covis_prev")
                    if m_covis_prev is None:
                        raise ValueError(
                            "temporal_stability_mc validation requires m_covis_prev "
                            f"(sequence={seq.name}, start={chunk_start_idx})."
                        )
                    if depth_gt.dim() == 5:
                        depth_gt = depth_gt[:, :, 0]
                    if K.dim() == 2:
                        K = K.unsqueeze(0).expand(rho_pred.shape[0], -1, -1)

                    mask = chunk.get("m_gt")
                    if mask is not None and mask.dim() == 5:
                        mask = mask[:, :, 0]
                    if m_covis_prev.dim() == 5:
                        m_covis_prev = m_covis_prev[:, :, 0]
                    rho_gt = torch.zeros_like(depth_gt)
                    valid_gt = depth_gt > 0
                    rho_gt[valid_gt] = 1.0 / (depth_gt[valid_gt] + 1e-8)

                    mae_diff = (rho_pred - rho_gt).abs()
                    depthpro_mae_diff = (rho_pro - rho_gt).abs()
                    mask_f = mask.float() if mask is not None else None
                    if mask is None:
                        seq_mae_num += float(mae_diff.sum().item())
                        seq_mae_den += float(mae_diff.numel())
                        seq_depthpro_mae_num += float(depthpro_mae_diff.sum().item())
                        seq_depthpro_mae_den += float(depthpro_mae_diff.numel())
                    else:
                        seq_mae_num += float((mae_diff * mask_f).sum().item())
                        seq_mae_den += float(mask_f.sum().item())
                        seq_depthpro_mae_num += float((depthpro_mae_diff * mask_f).sum().item())
                        seq_depthpro_mae_den += float(mask_f.sum().item())

                    if mask_f is None:
                        means_pred = rho_pred.mean(dim=(-1, -2))
                        means_depthpro = rho_pro.mean(dim=(-1, -2))
                    else:
                        denom = mask_f.sum(dim=(-1, -2)).clamp_min(1.0)
                        means_pred = (rho_pred * mask_f).sum(dim=(-1, -2)) / denom
                        means_depthpro = (rho_pro * mask_f).sum(dim=(-1, -2)) / denom
                    total_drift_sum += float(means_pred.sum().item())
                    total_drift_sum_sq += float((means_pred * means_pred).sum().item())
                    total_drift_count += float(means_pred.numel())
                    total_depthpro_drift_sum += float(means_depthpro.sum().item())
                    total_depthpro_drift_sum_sq += float(
                        (means_depthpro * means_depthpro).sum().item()
                    )
                    total_depthpro_drift_count += float(means_depthpro.numel())

                    rgb = chunk.get("rgb")
                    if rgb is not None:
                        g_y = _grad_mag_bt(_luma_from_rgb_bt(rgb))
                        g_rho_pred = _grad_mag_bt(rho_pred)
                        g_rho_depthpro = _grad_mag_bt(rho_pro)
                        if (
                            prev_g_y is not None
                            and prev_g_rho_pred is not None
                            and prev_g_rho_depthpro is not None
                        ):
                            num_edge, den_edge = _edge_boiling_terms(
                                prev_g_rho_pred,
                                g_rho_pred[:, 0],
                                prev_g_y,
                                g_y[:, 0],
                            )
                            total_edge_num += num_edge
                            total_edge_den += den_edge
                            num_edge_depthpro, den_edge_depthpro = _edge_boiling_terms(
                                prev_g_rho_depthpro,
                                g_rho_depthpro[:, 0],
                                prev_g_y,
                                g_y[:, 0],
                            )
                            total_depthpro_edge_num += num_edge_depthpro
                            total_depthpro_edge_den += den_edge_depthpro
                        for t in range(1, g_rho_pred.shape[1]):
                            num_edge, den_edge = _edge_boiling_terms(
                                g_rho_pred[:, t - 1],
                                g_rho_pred[:, t],
                                g_y[:, t - 1],
                                g_y[:, t],
                            )
                            total_edge_num += num_edge
                            total_edge_den += den_edge
                            num_edge_depthpro, den_edge_depthpro = _edge_boiling_terms(
                                g_rho_depthpro[:, t - 1],
                                g_rho_depthpro[:, t],
                                g_y[:, t - 1],
                                g_y[:, t],
                            )
                            total_depthpro_edge_num += num_edge_depthpro
                            total_depthpro_edge_den += den_edge_depthpro
                        prev_g_y = g_y[:, -1]
                        prev_g_rho_pred = g_rho_pred[:, -1]
                        prev_g_rho_depthpro = g_rho_depthpro[:, -1]
                    else:
                        prev_g_y = None
                        prev_g_rho_pred = None
                        prev_g_rho_depthpro = None

                    if (
                        prev_rho is not None
                        and prev_depth is not None
                        and prev_pose is not None
                    ):
                        mask0 = mask[:, 0] if mask is not None else None
                        covis0 = m_covis_prev[:, 0]
                        num, den = _mc_metric_terms(
                            prev_rho=prev_rho,
                            curr_rho=rho_pred[:, 0],
                            prev_depth=prev_depth,
                            prev_pose=prev_pose,
                            curr_pose=poses[:, 0],
                            K=K,
                            mask=mask0,
                            covis=covis0,
                        )
                        seq_num += num
                        seq_den += den

                    for t in range(1, rho_pred.shape[1]):
                        mask_t = mask[:, t] if mask is not None else None
                        covis_t = m_covis_prev[:, t]
                        num, den = _mc_metric_terms(
                            prev_rho=rho_pred[:, t - 1],
                            curr_rho=rho_pred[:, t],
                            prev_depth=depth_gt[:, t - 1],
                            prev_pose=poses[:, t - 1],
                            curr_pose=poses[:, t],
                            K=K,
                            mask=mask_t,
                            covis=covis_t,
                        )
                        seq_num += num
                        seq_den += den

                    prev_rho = rho_pred[:, -1]
                    prev_depth = depth_gt[:, -1]
                    prev_pose = poses[:, -1]

                    hit_reset = (
                        runtime_cfg.state_reset_interval > 0
                        and global_end % runtime_cfg.state_reset_interval == 0
                    )
                    hit_scene_cut = (
                        scene_cut_ptr < len(scene_cut_boundaries)
                        and global_end == scene_cut_boundaries[scene_cut_ptr]
                    )
                    if hit_reset or hit_scene_cut:
                        state = None
                        prev_rho = None
                        prev_depth = None
                        prev_pose = None
                        prev_g_y = None
                        prev_g_rho_pred = None
                        prev_g_rho_depthpro = None
                        if hit_scene_cut:
                            scene_cut_ptr += 1
                    elif (
                        runtime_cfg.state_decay_interval > 0
                        and global_end % runtime_cfg.state_decay_interval == 0
                    ):
                        decay_streaming_state(state, runtime_cfg.state_decay)
                    chunk_start = chunk_end

            total_mc_num += seq_num
            total_mc_den += seq_den
            total_mae_num += seq_mae_num
            total_mae_den += seq_mae_den
            total_depthpro_mae_num += seq_depthpro_mae_num
            total_depthpro_mae_den += seq_depthpro_mae_den

    if total_mc_den <= 0.0:
        raise ValueError(
            "temporal_stability_mc validation produced no valid measurements. "
            "Check that validation manifests include depth_gt, poses, intrinsics, and m_covis_prev."
        )
    metrics: Dict[str, float] = {
        "temporal_stability_mc": float(total_mc_num / max(total_mc_den, 1e-8))
    }
    if total_mae_den > 0.0:
        metrics["mae_rho"] = float(total_mae_num / max(total_mae_den, 1e-8))
    if total_depthpro_mae_den > 0.0:
        metrics["depthpro_mae_rho"] = float(
            total_depthpro_mae_num / max(total_depthpro_mae_den, 1e-8)
        )
    if "mae_rho" in metrics and "depthpro_mae_rho" in metrics:
        metrics["mae_rho_delta_vs_depthpro"] = (
            float(metrics["mae_rho"]) - float(metrics["depthpro_mae_rho"])
        )
    if total_edge_den > 0.0:
        metrics["edge_boiling"] = float(total_edge_num / max(total_edge_den, 1e-8))
    if total_depthpro_edge_den > 0.0:
        metrics["depthpro_edge_boiling"] = float(
            total_depthpro_edge_num / max(total_depthpro_edge_den, 1e-8)
        )
    if total_drift_count > 1.0:
        var = (total_drift_sum_sq - (total_drift_sum * total_drift_sum) / total_drift_count) / max(
            total_drift_count - 1.0,
            1.0,
        )
        metrics["drift"] = float(var)
    if total_depthpro_drift_count > 1.0:
        var_depthpro = (
            total_depthpro_drift_sum_sq
            - (total_depthpro_drift_sum * total_depthpro_drift_sum) / total_depthpro_drift_count
        ) / max(total_depthpro_drift_count - 1.0, 1.0)
        metrics["depthpro_drift"] = float(var_depthpro)
    return metrics


def _collect_cfinal_stats(
    conf_depth: torch.Tensor,
    conf_covis_sharp: torch.Tensor,
    *,
    floor: float,
) -> Dict[str, float]:
    c_pre, c_post = _build_c_final(conf_depth, conf_covis_sharp, floor=floor)
    flat_pre = c_pre.detach().reshape(-1).float()
    q10, q50, q90 = _quantiles_linear_safe(flat_pre, (0.10, 0.50, 0.90))
    floor_frac = 0.0
    if floor > 0.0:
        floor_frac = float((c_pre < float(floor)).float().mean().item())
    return {
        "c_final_pre_mean": float(flat_pre.mean().item()),
        "c_final_pre_q10": q10,
        "c_final_pre_q50": q50,
        "c_final_pre_q90": q90,
        "c_final_post_mean": float(c_post.detach().mean().item()),
        "c_final_floor_fraction": floor_frac,
    }


def _resolve_c_final_floor(
    conf_depth: torch.Tensor,
    conf_covis_sharp: torch.Tensor,
    *,
    requested_floor: float,
    max_clamp_fraction: float,
) -> Tuple[float, Dict[str, float]]:
    floor = validate_c_final_floor(requested_floor)
    clamp_threshold = float(max_clamp_fraction)
    if clamp_threshold < 0.0 or clamp_threshold > 1.0:
        raise ValueError(
            f"c_final_floor_max_clamp_fraction must be in [0,1], got {clamp_threshold}."
        )
    stats = _collect_cfinal_stats(conf_depth, conf_covis_sharp, floor=floor)
    if floor <= 0.0:
        return 0.0, stats

    floor_frac = float(stats["c_final_floor_fraction"])
    if floor_frac > clamp_threshold:
        raise ValueError(
            "Configured c_final_floor over-clamps preview confidence mass. "
            f"requested={floor:.4f}, "
            f"max_clamp_fraction={clamp_threshold:.2f}, "
            f"observed_floor_fraction={floor_frac:.4f}. "
            "Reduce c_final_floor or increase c_final_floor_max_clamp_fraction explicitly."
        )
    return floor, stats


def _depth_to_rho(depth_gt: torch.Tensor) -> torch.Tensor:
    rho_gt = torch.zeros_like(depth_gt)
    valid = depth_gt > 0
    rho_gt[valid] = 1.0 / (depth_gt[valid] + 1e-8)
    return rho_gt


def _as_bt_hw(x: Optional[torch.Tensor], *, name: str) -> Optional[torch.Tensor]:
    if x is None:
        return None
    if x.dim() == 4:
        return x
    if x.dim() == 5 and x.shape[2] == 1:
        return x[:, :, 0]
    raise ValueError(f"{name} must be shaped (B,T,H,W) or (B,T,1,H,W), got {tuple(x.shape)}.")


def _resolve_batch_luma(batch: Dict[str, torch.Tensor]) -> Optional[torch.Tensor]:
    luma = batch.get("luma")
    if luma is not None:
        return _as_bt_hw(luma, name="luma")
    rgb = batch.get("rgb")
    if rgb is None:
        return None
    if rgb.dim() != 5 or rgb.shape[2] != 3:
        raise ValueError(f"rgb must be shaped (B,T,3,H,W), got {tuple(rgb.shape)}.")
    rgb_f = rgb.float()
    return 0.2126 * rgb_f[:, :, 0] + 0.7152 * rgb_f[:, :, 1] + 0.0722 * rgb_f[:, :, 2]


def _scene_cut_boundaries_for_batch(
    batch: Dict[str, torch.Tensor],
    *,
    start_idx: int,
    rho_threshold: float,
    luma_threshold: float,
) -> List[int]:
    rho_pro = _as_bt_hw(batch.get("rho_pro"), name="rho_pro")
    if rho_pro is None:
        raise ValueError("Batch is missing required rho_pro.")
    luma = _resolve_batch_luma(batch) if luma_threshold > 0.0 else None
    return compute_scene_cut_boundaries(
        rho_pro=rho_pro,
        luma=luma,
        rho_threshold=rho_threshold,
        luma_threshold=luma_threshold,
        base_frame_idx=start_idx,
    )


def _build_streaming_chunk_plan(
    *,
    start_idx: int,
    time: int,
    chunk_len: int,
    runtime_cfg: SSMRuntimeConfig,
    state_decay_interval: int,
    state_reset_interval: int,
    scene_cut_boundaries: Sequence[int],
) -> List[Tuple[int, int, bool, bool, bool]]:
    plan: List[Tuple[int, int, bool, bool, bool]] = []
    scene_cut_ptr = 0
    start = 0
    while start < time:
        global_start = start_idx + start
        global_end = min(start_idx + time, global_start + chunk_len)
        global_end = next_boundary(global_start, global_end, state_decay_interval)
        global_end = next_boundary(global_start, global_end, state_reset_interval)
        while (
            scene_cut_ptr < len(scene_cut_boundaries)
            and scene_cut_boundaries[scene_cut_ptr] <= global_start
        ):
            scene_cut_ptr += 1
        if scene_cut_ptr < len(scene_cut_boundaries):
            cut_boundary = int(scene_cut_boundaries[scene_cut_ptr])
            if cut_boundary < global_end:
                global_end = cut_boundary
        end = global_end - start_idx
        hit_reset = state_reset_interval > 0 and global_end % state_reset_interval == 0
        hit_scene_cut = (
            scene_cut_ptr < len(scene_cut_boundaries)
            and global_end == scene_cut_boundaries[scene_cut_ptr]
        )
        hit_decay = state_decay_interval > 0 and global_end % state_decay_interval == 0
        plan.append((start, end, hit_reset, hit_scene_cut, hit_decay))
        if hit_scene_cut:
            scene_cut_ptr += 1
        start = end
    return plan


def _invalid_transition_indices_for_plan(
    plan: Sequence[Tuple[int, int, bool, bool, bool]],
    *,
    time: int,
) -> List[int]:
    invalid: List[int] = []
    for _, end, hit_reset, hit_scene_cut, _ in plan:
        if end < time and (hit_reset or hit_scene_cut):
            invalid.append(int(end))
    return sorted(set(invalid))


def _plan_ends_with_state_reset(
    plan: Sequence[Tuple[int, int, bool, bool, bool]],
    *,
    time: int,
) -> bool:
    if not plan:
        return False
    _, end, hit_reset, hit_scene_cut, _ = plan[-1]
    return int(end) >= int(time) and bool(hit_reset or hit_scene_cut)


def _build_transition_valid_mask(
    rho_pro: torch.Tensor,
    *,
    invalid_transition_indices: Sequence[int],
) -> Optional[torch.Tensor]:
    if not invalid_transition_indices:
        return None
    rho_bt = _as_bt_hw(rho_pro, name="rho_pro")
    if rho_bt is None:
        return None
    mask = torch.ones_like(rho_bt, dtype=rho_bt.dtype)
    time = int(rho_bt.shape[1])
    for idx in sorted(set(int(i) for i in invalid_transition_indices)):
        if 0 < idx < time:
            mask[:, idx] = 0.0
    return mask


def _build_center_valid_mask(
    rho_pro: torch.Tensor,
    *,
    trim: int,
) -> torch.Tensor:
    rho_bt = _as_bt_hw(rho_pro, name="rho_pro")
    if rho_bt is None:
        raise ValueError("rho_pro is required for center-valid masking.")
    bsz, time, height, width = rho_bt.shape
    mask = torch.ones((bsz, time, height, width), dtype=rho_bt.dtype, device=rho_bt.device)
    trim = max(0, int(trim))
    if trim <= 0 or time <= 1:
        return mask
    if 2 * trim >= time:
        trim = max(0, (time - 1) // 2)
    if trim > 0:
        mask[:, :trim] = 0.0
        mask[:, time - trim :] = 0.0
    return mask


def _pair_from_prev_curr(prev: torch.Tensor, curr: torch.Tensor) -> torch.Tensor:
    return torch.stack([prev, curr], dim=1)


def _pair_with_dummy_prev(curr: torch.Tensor) -> torch.Tensor:
    return _pair_from_prev_curr(torch.zeros_like(curr), curr)


def _rotation_matrix_to_axis_angle_batch(R: torch.Tensor) -> torch.Tensor:
    if R.dim() != 3 or R.shape[1:] != (3, 3):
        raise ValueError(f"Expected rotations shaped (B,3,3), got {tuple(R.shape)}.")
    trace = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]
    cos_theta = ((trace - 1.0) * 0.5).clamp(-1.0, 1.0)
    theta = torch.acos(cos_theta)
    skew = torch.stack(
        [R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]],
        dim=1,
    )
    sin_theta = torch.sin(theta).unsqueeze(1)
    axis = skew / (2.0 * sin_theta + 1e-8)
    aa = axis * theta.unsqueeze(1)
    aa = torch.where(theta.unsqueeze(1) < 1e-6, torch.zeros_like(aa), aa)
    return aa


def _pose_rel_from_poses(poses: torch.Tensor) -> torch.Tensor:
    if poses.dim() == 3:
        poses = poses.unsqueeze(0)
    if poses.dim() != 4 or poses.shape[-2:] != (4, 4):
        raise ValueError(f"poses must be shaped (T,4,4) or (B,T,4,4), got {tuple(poses.shape)}.")
    bsz, time = poses.shape[:2]
    out = poses.new_zeros((bsz, time, 6))
    if time <= 1:
        return out
    for t in range(1, time):
        T_rel = relative_transform(poses[:, t - 1], poses[:, t])
        out[:, t, :3] = T_rel[:, :3, 3]
        out[:, t, 3:] = _rotation_matrix_to_axis_angle_batch(T_rel[:, :3, :3])
    return out


def _shift_prev_map(x: torch.Tensor) -> torch.Tensor:
    prev = torch.zeros_like(x)
    prev[:, 1:] = x[:, :-1]
    return prev


def _resize_bt_hw(x: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
    if x.dim() != 4:
        raise ValueError(f"Expected tensor shaped (B,T,H,W), got {tuple(x.shape)}.")
    if tuple(x.shape[-2:]) == tuple(size):
        return x
    bsz, time, height, width = x.shape
    x_4d = x.reshape(bsz * time, 1, height, width)
    x_4d = F.interpolate(x_4d, size=size, mode="bilinear", align_corners=False)
    return x_4d.reshape(bsz, time, size[0], size[1])


def _min_pool_bt_hw(x: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
    if x.dim() != 4:
        raise ValueError(f"Expected tensor shaped (B,T,H,W), got {tuple(x.shape)}.")
    if tuple(x.shape[-2:]) == tuple(size):
        return x
    bsz, time, height, width = x.shape
    x_4d = x.reshape(bsz * time, 1, height, width)
    x_4d = -F.adaptive_max_pool2d(-x_4d, output_size=size)
    return x_4d.reshape(bsz, time, size[0], size[1])


def _compute_m_dyn_from_raw(
    r_warp_raw: torch.Tensor,
    conf_depth: torch.Tensor,
    conf_covis_sharp: torch.Tensor,
    *,
    tau: float = 1.0,
    k_dyn: float = 8.0,
    q_norm: float = 0.95,
) -> torch.Tensor:
    if (
        r_warp_raw.shape != conf_depth.shape
        or r_warp_raw.shape != conf_covis_sharp.shape
    ):
        raise ValueError(
            "stage2b m_dyn computation requires matching shapes for r_warp_raw/conf_depth/"
            f"conf_covis_sharp; got {tuple(r_warp_raw.shape)}, {tuple(conf_depth.shape)}, "
            f"{tuple(conf_covis_sharp.shape)}."
        )
    q_norm = float(np.clip(q_norm, 0.5, 0.999))
    r = torch.clamp(r_warp_raw, min=0.0)
    flat = r.reshape(r.shape[0], r.shape[1], -1)
    qv = torch.quantile(flat, q_norm, dim=-1, keepdim=True).clamp_min(1e-6)
    r_norm = (flat / qv).reshape_as(r)
    m_dyn = torch.sigmoid(k_dyn * (r_norm - tau))
    return torch.clamp(m_dyn * conf_depth * conf_covis_sharp, 0.0, 1.0)


def _refresh_stage2b_temporal_features(
    batch: Dict[str, torch.Tensor],
    *,
    r_warp_raw: torch.Tensor,
    covis_prev: torch.Tensor,
) -> None:
    if r_warp_raw.shape != covis_prev.shape:
        raise ValueError(
            "stage2b fallback expects r_warp_raw and covis_prev to match, "
            f"got {tuple(r_warp_raw.shape)} vs {tuple(covis_prev.shape)}."
        )
    batch["r_warp_raw"] = r_warp_raw
    batch["r_warp_feat"] = r_warp_raw * covis_prev
    batch["r_temporal"] = r_warp_raw
    batch["r_temporal_max"] = r_warp_raw
    valid_prev = torch.zeros_like(r_warp_raw)
    valid_next = torch.zeros_like(r_warp_raw)
    if r_warp_raw.shape[1] > 1:
        valid_prev[:, 1:] = 1.0
        valid_next[:, :-1] = 1.0
    batch["valid_prev"] = valid_prev
    batch["valid_next"] = valid_next
    support = _as_bt_hw(batch.get("support"), name="support")
    if support is not None:
        valid_temporal = torch.clamp(valid_prev + valid_next, 0.0, 1.0)
        batch["support"] = torch.clamp(support * valid_temporal, 0.0, 1.0)
    conf_depth = _as_bt_hw(batch.get("conf_depth"), name="conf_depth")
    conf_covis_sharp = resolve_conf_covis_sharp_for_gating(batch)
    if conf_depth is not None:
        batch["m_dyn"] = _compute_m_dyn_from_raw(
            r_warp_raw,
            conf_depth,
            conf_covis_sharp,
        )

    target_hw: Optional[Tuple[int, int]] = None
    for key in ("r_warp_raw_low", "r_warp_feat_low"):
        value = batch.get(key)
        if value is None:
            continue
        value_bt = _as_bt_hw(value, name=key)
        if value_bt is None:
            continue
        target_hw = (int(value_bt.shape[-2]), int(value_bt.shape[-1]))
        break
    if target_hw is None:
        batch.pop("r_warp_raw_low", None)
        batch.pop("r_warp_feat_low", None)
        return

    r_warp_raw_low = _resize_bt_hw(r_warp_raw, target_hw)
    covis_prev_low = _min_pool_bt_hw(covis_prev, target_hw)
    batch["r_warp_raw_low"] = r_warp_raw_low
    batch["r_warp_feat_low"] = r_warp_raw_low * covis_prev_low
    if conf_depth is not None:
        conf_depth_low = _resize_bt_hw(conf_depth, target_hw)
        conf_covis_low = _min_pool_bt_hw(conf_covis_sharp, target_hw)
        batch["m_dyn_low"] = _compute_m_dyn_from_raw(
            r_warp_raw_low,
            conf_depth_low,
            conf_covis_low,
        )


def _apply_stage2b_batch_mix(
    batch: Dict[str, torch.Tensor],
    *,
    args: argparse.Namespace,
    pose_model: Optional[MambaRGBDPose] = None,
) -> tuple[Dict[str, torch.Tensor], str]:
    if not bool(args.stage2b_enable):
        return batch, "teacher"
    teacher_prob = float(args.stage2b_teacher_prob)
    use_teacher = torch.rand(1).item() < teacher_prob
    if use_teacher:
        if bool(args.pose_conditioning_enabled):
            poses = batch.get("poses")
            if poses is None:
                raise ValueError("stage2b teacher branch requires poses to synthesize pose_rel.")
            batch["pose_rel"] = _pose_rel_from_poses(poses)
        return batch, "teacher"

    if pose_model is not None:
        pose_rel_pred, r_warp_hat_pred = _infer_stage2b_pose_branch(
            pose_model=pose_model,
            batch=batch,
        )
        batch["pose_rel"] = pose_rel_pred
        r_warp_hat = r_warp_hat_pred
    else:
        r_warp_hat = batch.get("r_warp_hat")
        if r_warp_hat is None:
            raise ValueError(
                "stage2b fallback branch requires r_warp_hat artifacts in confidence/pred, "
                "or stage2b_pose_ckpt for online pose generation."
            )
    if r_warp_hat.dim() == 5 and r_warp_hat.shape[2] == 1:
        r_warp_hat = r_warp_hat[:, :, 0]
    if r_warp_hat.dim() != 4:
        raise ValueError(
            f"stage2b fallback expects r_warp_hat shaped (B,T,H,W), got {tuple(r_warp_hat.shape)}."
        )
    conf_covis = resolve_conf_covis_sharp_for_gating(batch)
    covis_prev = _shift_prev_map(conf_covis)
    _refresh_stage2b_temporal_features(
        batch,
        r_warp_raw=r_warp_hat,
        covis_prev=covis_prev,
    )
    if bool(args.pose_conditioning_enabled) and batch.get("pose_rel") is None:
        raise ValueError(
            "stage2b fallback with pose conditioning requires pose_rel artifacts "
            "in confidence/pred."
        )
    return batch, "fallback"


def _blend_pairwise_loss(
    base_loss: torch.Tensor,
    *,
    base_pairs: int,
    boundary_loss: torch.Tensor,
) -> torch.Tensor:
    base_w = max(int(base_pairs), 0)
    if base_w == 0:
        return boundary_loss
    return (base_loss * float(base_w) + boundary_loss) / float(base_w + 1)


def _recompute_total_loss(losses: Dict[str, torch.Tensor], cfg: SSMLossConfig) -> torch.Tensor:
    if losses:
        zero = next(iter(losses.values())).new_tensor(0.0)
    else:
        zero = torch.tensor(0.0)

    def _term(name: str) -> torch.Tensor:
        value = losses.get(name)
        return value if value is not None else zero

    return (
        cfg.lambda_identity * _term("identity")
        + cfg.lambda_gt * _term("gt")
        + cfg.lambda_flicker * _term("flicker_mc")
        + cfg.lambda_temp * _term("temp")
        + cfg.lambda_anchor * _term("anchor_total")
        + cfg.lambda_drift * _term("drift")
        + cfg.lambda_smooth * _term("smooth")
        + cfg.lambda_dyn_spatial * _term("dyn_spatial")
        + cfg.lambda_edge_align * _term("edge_align")
        + cfg.lambda_edge_static * _term("edge_static")
    )


def _build_temporal_boundary_context(
    *,
    rho_final: torch.Tensor,
    rho_gt: torch.Tensor,
    batch: Dict[str, torch.Tensor],
) -> Optional[Dict[str, torch.Tensor]]:
    if int(rho_final.shape[1]) == 0:
        return None
    depth_gt = _as_bt_hw(batch.get("depth_gt"), name="depth_gt")
    poses = batch.get("poses")
    rgb = batch.get("rgb")
    ctx: Dict[str, torch.Tensor] = {
        "rho_final_last": rho_final[:, -1].detach(),
        "rho_gt_last": rho_gt[:, -1].detach(),
    }
    if depth_gt is not None:
        ctx["depth_gt_last"] = depth_gt[:, -1].detach()
    if poses is not None:
        ctx["pose_last"] = poses[:, -1].detach()
    if rgb is not None:
        if rgb.dim() != 5 or rgb.shape[2] != 3:
            raise ValueError(f"rgb must be shaped (B,T,3,H,W), got {tuple(rgb.shape)}.")
        ctx["rgb_last"] = rgb[:, -1].detach()
    return ctx


def _apply_boundary_temporal_losses(
    *,
    losses: Dict[str, torch.Tensor],
    rho_final: torch.Tensor,
    rho_gt: torch.Tensor,
    batch: Dict[str, torch.Tensor],
    loss_cfg: SSMLossConfig,
    prev_ctx: Optional[Dict[str, torch.Tensor]],
) -> Dict[str, torch.Tensor]:
    if prev_ctx is None or int(rho_final.shape[1]) == 0:
        return losses

    base_pairs = max(int(rho_final.shape[1]) - 1, 0)
    rho_pair = _pair_from_prev_curr(prev_ctx["rho_final_last"], rho_final[:, 0])

    if loss_cfg.lambda_temp > 0:
        if (
            "rho_gt_last" not in prev_ctx
            or "depth_gt_last" not in prev_ctx
            or "pose_last" not in prev_ctx
        ):
            raise ValueError(
                "Boundary L_temp requires prior rho_gt, depth_gt, and pose context."
            )
        depth_gt = _as_bt_hw(batch.get("depth_gt"), name="depth_gt")
        poses = batch.get("poses")
        K = batch.get("K")
        m_covis_prev = _as_bt_hw(batch.get("m_covis_prev"), name="m_covis_prev")
        m_covis_next = _as_bt_hw(batch.get("m_covis_next"), name="m_covis_next")
        m_prev = batch.get("M_prev")
        m_next = batch.get("M_next")
        if depth_gt is None or poses is None or K is None:
            raise ValueError("Boundary L_temp requires depth_gt, poses, and K.")
        if K.dim() == 2:
            K = K.unsqueeze(0).expand(rho_final.shape[0], -1, -1)
        m_gt = _as_bt_hw(batch.get("m_gt"), name="m_gt")
        m_gt_pair = _pair_with_dummy_prev(m_gt[:, 0]) if m_gt is not None else None
        m_prev_pair = None
        m_next_pair = None
        if m_prev is not None:
            m_prev_pair = _pair_from_prev_curr(torch.zeros_like(m_prev[:, 0]), m_prev[:, 0])
        if m_next is not None:
            m_next_pair = _pair_from_prev_curr(m_next[:, 0], torch.zeros_like(m_next[:, 0]))
        temp_boundary = loss_temp(
            rho_final=rho_pair,
            rho_gt=_pair_from_prev_curr(prev_ctx["rho_gt_last"], rho_gt[:, 0]),
            depth_gt=_pair_from_prev_curr(prev_ctx["depth_gt_last"], depth_gt[:, 0]),
            poses=_pair_from_prev_curr(prev_ctx["pose_last"], poses[:, 0]),
            K=K,
            m_covis_prev=(
                _pair_with_dummy_prev(m_covis_prev[:, 0]) if m_covis_prev is not None else None
            ),
            m_covis_next=(
                _pair_with_dummy_prev(m_covis_next[:, 0]) if m_covis_next is not None else None
            ),
            m_prev=m_prev_pair,
            m_next=m_next_pair,
            m_gt=m_gt_pair,
            cfg=loss_cfg,
        )
        losses["temp"] = _blend_pairwise_loss(
            losses["temp"], base_pairs=base_pairs, boundary_loss=temp_boundary
        )

    if loss_cfg.lambda_flicker > 0:
        m_prev = batch.get("M_prev")
        m_next = batch.get("M_next")
        r_temporal = _as_bt_hw(batch.get("r_temporal"), name="r_temporal")
        r_temporal_max = _as_bt_hw(batch.get("r_temporal_max"), name="r_temporal_max")
        support = _as_bt_hw(batch.get("support"), name="support")
        poses = batch.get("poses")
        K = batch.get("K")
        if m_prev is None or m_next is None or r_temporal is None or r_temporal_max is None:
            raise ValueError(
                "Boundary L_flicker_mc requires M_prev, M_next, r_temporal, and r_temporal_max."
            )
        if m_prev.dim() != 5 or m_prev.shape[2] != 3:
            raise ValueError(f"M_prev must be shaped (B,T,3,H,W), got {tuple(m_prev.shape)}.")
        if m_next.dim() != 5 or m_next.shape[2] != 3:
            raise ValueError(f"M_next must be shaped (B,T,3,H,W), got {tuple(m_next.shape)}.")
        poses_pair = None
        K_pair = None
        if poses is not None and K is not None and "pose_last" in prev_ctx:
            poses_pair = _pair_from_prev_curr(prev_ctx["pose_last"], poses[:, 0])
            K_pair = K
            if K_pair.dim() == 2:
                K_pair = K_pair.unsqueeze(0).expand(rho_pair.shape[0], -1, -1)
        b_covis = _as_bt_hw(batch.get("b_covis"), name="b_covis")
        err_u = _as_bt_hw(batch.get("err_u"), name="err_u")
        f_flicker = _as_bt_hw(batch.get("f_flicker"), name="f_flicker")
        m_dyn = _as_bt_hw(batch.get("m_dyn"), name="m_dyn")
        flicker_boundary = loss_flicker_mc(
            rho_final=rho_pair,
            m_prev=_pair_from_prev_curr(torch.zeros_like(m_prev[:, 0]), m_prev[:, 0]),
            m_next=_pair_from_prev_curr(m_next[:, 0], torch.zeros_like(m_next[:, 0]))
            if m_next is not None
            else _pair_from_prev_curr(
                torch.zeros_like(m_prev[:, 0]), torch.zeros_like(m_prev[:, 0])
            ),
            poses=poses_pair,
            K=K_pair,
            f_flicker=_pair_with_dummy_prev(f_flicker[:, 0]) if f_flicker is not None else None,
            r_temporal=_pair_with_dummy_prev(r_temporal[:, 0]),
            r_temporal_max=_pair_with_dummy_prev(r_temporal_max[:, 0]),
            support=_pair_with_dummy_prev(support[:, 0]) if support is not None else None,
            b_covis=_pair_with_dummy_prev(b_covis[:, 0]) if b_covis is not None else None,
            err_u=_pair_with_dummy_prev(err_u[:, 0]) if err_u is not None else None,
            u_scale=batch.get("u_scale"),
            cfg=loss_cfg,
            m_dyn=_pair_with_dummy_prev(m_dyn[:, 0]) if m_dyn is not None else None,
        )
        losses["flicker_mc"] = _blend_pairwise_loss(
            losses["flicker_mc"], base_pairs=base_pairs, boundary_loss=flicker_boundary
        )

    if loss_cfg.lambda_edge_static > 0:
        if "rgb_last" not in prev_ctx:
            raise ValueError("Boundary L_edge_static requires prior rgb context.")
        m_prev = batch.get("M_prev")
        m_next = batch.get("M_next")
        r_temporal = _as_bt_hw(batch.get("r_temporal"), name="r_temporal")
        r_temporal_max = _as_bt_hw(batch.get("r_temporal_max"), name="r_temporal_max")
        support = _as_bt_hw(batch.get("support"), name="support")
        rgb = batch.get("rgb")
        poses = batch.get("poses")
        K = batch.get("K")
        if (
            m_prev is None
            or m_next is None
            or r_temporal is None
            or r_temporal_max is None
            or rgb is None
        ):
            raise ValueError(
                "Boundary L_edge_static requires M_prev, M_next, r_temporal, "
                "r_temporal_max, and rgb."
            )
        if m_prev.dim() != 5 or m_prev.shape[2] != 3:
            raise ValueError(f"M_prev must be shaped (B,T,3,H,W), got {tuple(m_prev.shape)}.")
        if m_next.dim() != 5 or m_next.shape[2] != 3:
            raise ValueError(f"M_next must be shaped (B,T,3,H,W), got {tuple(m_next.shape)}.")
        if rgb.dim() != 5 or rgb.shape[2] != 3:
            raise ValueError(f"rgb must be shaped (B,T,3,H,W), got {tuple(rgb.shape)}.")
        poses_pair = None
        K_pair = None
        if poses is not None and K is not None and "pose_last" in prev_ctx:
            poses_pair = _pair_from_prev_curr(prev_ctx["pose_last"], poses[:, 0])
            K_pair = K
            if K_pair.dim() == 2:
                K_pair = K_pair.unsqueeze(0).expand(rho_pair.shape[0], -1, -1)
        b_covis = _as_bt_hw(batch.get("b_covis"), name="b_covis")
        m_dyn = _as_bt_hw(batch.get("m_dyn"), name="m_dyn")
        edge_boundary = loss_edge_static(
            rho_final=rho_pair,
            rgb=_pair_from_prev_curr(prev_ctx["rgb_last"], rgb[:, 0]),
            m_prev=_pair_from_prev_curr(torch.zeros_like(m_prev[:, 0]), m_prev[:, 0]),
            m_next=_pair_from_prev_curr(m_next[:, 0], torch.zeros_like(m_next[:, 0])),
            poses=poses_pair,
            K=K_pair,
            b_covis=_pair_with_dummy_prev(b_covis[:, 0]) if b_covis is not None else None,
            r_temporal=_pair_with_dummy_prev(r_temporal[:, 0]),
            r_temporal_max=_pair_with_dummy_prev(r_temporal_max[:, 0]),
            support=_pair_with_dummy_prev(support[:, 0]) if support is not None else None,
            cfg=loss_cfg,
            m_dyn=_pair_with_dummy_prev(m_dyn[:, 0]) if m_dyn is not None else None,
        )
        losses["edge_static"] = _blend_pairwise_loss(
            losses["edge_static"], base_pairs=base_pairs, boundary_loss=edge_boundary
        )

    losses["total"] = _recompute_total_loss(losses, loss_cfg)
    return losses


def _forward_streaming_train_chunks(
    *,
    model: SSMRefiner,
    batch: Dict[str, torch.Tensor],
    state,
    start_idx: int,
    chunk_len: int,
    runtime_cfg: SSMRuntimeConfig,
    state_decay: float,
    state_decay_interval: int,
    state_reset_interval: int,
    detach_state_between_chunks: bool,
    autocast_ctx,
    chunk_plan: Optional[Sequence[Tuple[int, int, bool, bool, bool]]] = None,
) -> Tuple[List[torch.Tensor], List[torch.Tensor], Any]:
    rho_chunks: List[torch.Tensor] = []
    delta_chunks: List[torch.Tensor] = []
    time = int(batch["rho_pro"].shape[1])
    if chunk_plan is None:
        scene_cut_boundaries = _scene_cut_boundaries_for_batch(
            batch,
            start_idx=start_idx,
            rho_threshold=float(runtime_cfg.scene_cut_rho_threshold),
            luma_threshold=float(runtime_cfg.scene_cut_luma_threshold),
        )
        chunk_plan = _build_streaming_chunk_plan(
            start_idx=start_idx,
            time=time,
            chunk_len=chunk_len,
            runtime_cfg=runtime_cfg,
            state_decay_interval=state_decay_interval,
            state_reset_interval=state_reset_interval,
            scene_cut_boundaries=scene_cut_boundaries,
        )
    for start, end, hit_reset, hit_scene_cut, hit_decay in chunk_plan:
        chunk = _slice_batch_time(batch, start, end)
        with autocast_ctx:
            inputs = build_inputs_from_batch(chunk)
            out, state = model.forward_offline_window(
                inputs,
                cast(Optional[Sequence[Any]], state),
            )
            rho_chunks.append(out.rho_final)
            delta_chunks.append(out.delta_rho_up)
        should_detach = (
            detach_state_between_chunks or hit_reset or hit_scene_cut or hit_decay
        )
        if should_detach:
            state = _detach_state(state)
        if hit_reset or hit_scene_cut:
            state = None
        elif hit_decay:
            decay_streaming_state(state, state_decay)

    return rho_chunks, delta_chunks, state


def main() -> None:
    args = parse_args()
    reference_fps = getattr(args, "reference_fps", None)
    fps_ref = None if reference_fps is None else float(reference_fps)
    state_decay_seconds = getattr(args, "state_decay_interval_seconds", None)
    state_reset_seconds = getattr(args, "state_reset_interval_seconds", None)
    args.state_decay_interval = resolve_interval_frames(
        interval_frames=int(args.state_decay_interval),
        interval_seconds=state_decay_seconds,
        fps=fps_ref,
        name="state_decay_interval",
    )
    args.state_reset_interval = resolve_interval_frames(
        interval_frames=int(args.state_reset_interval),
        interval_seconds=state_reset_seconds,
        fps=fps_ref,
        name="state_reset_interval",
    )
    _validate_checkpoint_metric(str(args.checkpoint_metric))
    validate_state_controls(
        state_decay=float(args.state_decay),
        state_decay_interval=int(args.state_decay_interval),
        state_reset_interval=int(args.state_reset_interval),
        scene_cut_rho_threshold=float(args.scene_cut_rho_threshold),
        scene_cut_luma_threshold=float(args.scene_cut_luma_threshold),
    )
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = _resolve_cuda_device(args.device)

    sequences = _build_sequences(args)
    val_sequences: List[SSMSequence] = []
    if args.val_manifest is not None:
        val_manifest_path = Path(args.val_manifest)
        if not val_manifest_path.exists():
            raise SystemExit(f"Validation manifest not found: {args.val_manifest}")
        val_sequences = _build_sequences_from_manifest(val_manifest_path)
    _require_geometry_backed_sequences(sequences, stage="SSM training")
    if val_sequences:
        _require_geometry_backed_sequences(val_sequences, stage="SSM validation")

    rho_log_mean = float(args.rho_log_mean)
    rho_log_std = float(args.rho_log_std)
    if bool(args.rho_log_stats_from_data):
        rho_log_mean, rho_log_std = _compute_rho_log_stats(
            sequences,
            eps=float(args.rho_log_eps),
        )
        print(
            "Computed training rho log stats: "
            f"mean={rho_log_mean:.6f}, std={rho_log_std:.6f}"
        )

    model_cfg = SSMRefinerConfig(
        temporal_checkpoint=not args.no_checkpoint_temporal,
        low_res_factor=args.low_res_factor,
        rho_log_mean=rho_log_mean,
        rho_log_std=max(float(rho_log_std), 1e-6),
        rho_log_eps=float(args.rho_log_eps),
        c_final_floor=args.c_final_floor,
        pose_conditioning_enabled=bool(args.pose_conditioning_enabled),
        pose_conditioning_dim=int(args.pose_conditioning_dim),
        pose_conditioning_hidden=int(args.pose_conditioning_hidden),
        pose_conditioning_gain=float(args.pose_conditioning_gain),
        bidirectional_enabled=bool(args.bidirectional_enabled),
        bidirectional_merge_residual=bool(args.bidirectional_merge_residual),
    )
    model = SSMRefiner(model_cfg).to(device)
    stage2b_pose_model: Optional[MambaRGBDPose] = None
    if bool(args.stage2b_enable) and args.stage2b_pose_ckpt is not None:
        stage2b_pose_model = _load_stage2b_pose_model(args.stage2b_pose_ckpt, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    base_loss_cfg = SSMLossConfig(
        lambda_identity=args.lambda_identity,
        lambda_gt=args.lambda_gt,
        lambda_temp=args.lambda_temp,
        lambda_anchor=args.lambda_anchor,
        lambda_mv=args.lambda_mv,
        lambda_drift=args.lambda_drift,
        lambda_smooth=args.lambda_smooth,
        lambda_dyn_spatial=args.lambda_dyn_spatial,
        lambda_edge_align=args.lambda_edge_align,
        lambda_edge_static=args.lambda_edge_static,
        lambda_flicker=args.lambda_flicker,
        tau_warp=args.tau_warp,
        beta=args.beta,
        gamma=args.gamma,
        w_max=args.w_max,
        anchor_tau_m=args.anchor_tau_m,
        anchor_w_min=args.anchor_w_min,
    )
    if bool(args.curriculum_enable):
        phase2_len = _CURRICULUM_PHASE2_END - _CURRICULUM_PHASE1_END
        if (
            int(args.curriculum_warmup_epochs) != _CURRICULUM_PHASE1_END
            or int(args.curriculum_temporal_epochs) != phase2_len
        ):
            print(
                "Curriculum note: using hard-coded phase boundaries "
                f"(warmup={_CURRICULUM_PHASE1_END}, temporal={phase2_len}) and "
                "ignoring curriculum_warmup_epochs/curriculum_temporal_epochs overrides."
            )
    use_amp = args.amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp and amp_dtype == torch.float16)
    autocast_ctx = (
        torch.autocast(device_type="cuda", dtype=amp_dtype) if use_amp else contextlib.nullcontext()
    )
    resume_epoch = 0
    start_epoch = 0
    resume_ckpt: Optional[dict] = None
    resume_ckpt_path: Optional[Path] = None
    in_progress = _find_in_progress_marker(args.save_dir) if args.resume else None
    if args.resume:
        if args.resume_checkpoint is not None:
            resume_ckpt_path = args.resume_checkpoint
        elif in_progress is not None:
            in_progress_epoch, _ = in_progress
            if in_progress_epoch > 1:
                candidate = args.save_dir / f"ssm_refiner_epoch_{in_progress_epoch - 1:03d}.pt"
                if candidate.exists():
                    resume_ckpt_path = candidate
        if resume_ckpt_path is None:
            resume_ckpt_path = _find_latest_checkpoint(args.save_dir)
        if resume_ckpt_path is not None and resume_ckpt_path.exists():
            resume_ckpt = _restore_checkpoint(
                resume_ckpt_path,
                model=model,
                optimizer=optimizer,
                scaler=scaler,
            )
            resume_epoch = int(resume_ckpt.get("epoch", 0))
            rng_state = resume_ckpt.get("rng_state")
            if isinstance(rng_state, dict):
                if rng_state.get("torch") is not None:
                    torch.set_rng_state(rng_state["torch"])
                if torch.cuda.is_available() and rng_state.get("cuda") is not None:
                    torch.cuda.set_rng_state_all(rng_state["cuda"])
                if rng_state.get("numpy") is not None:
                    np.random.set_state(rng_state["numpy"])
                if rng_state.get("python") is not None:
                    random.setstate(rng_state["python"])
            print(f"Resumed from {resume_ckpt_path} (epoch {resume_epoch}).")
        elif args.resume_checkpoint is not None:
            raise SystemExit(f"Resume checkpoint not found: {args.resume_checkpoint}")

    def compute_losses_with_cfg(
        *,
        rho_final,
        delta_rho_up,
        batch,
        loss_cfg: SSMLossConfig,
        prev_ctx: Optional[Dict[str, torch.Tensor]] = None,
        rho_gt: Optional[torch.Tensor] = None,
        transition_valid: Optional[torch.Tensor] = None,
        allow_prev_ctx_boundary: bool = True,
    ):
        conf_depth = batch["conf_depth"]
        conf_covis_sharp = resolve_conf_covis_sharp_for_gating(batch)
        _, c_final = _build_c_final(
            conf_depth,
            conf_covis_sharp,
            floor=float(model_cfg.c_final_floor),
        )
        b_covis = batch.get("b_covis")
        depth_gt = batch["depth_gt"]
        if rho_gt is None:
            rho_gt = _depth_to_rho(depth_gt)
        losses = compute_supervised_losses(
            rho_final=rho_final,
            rho_pro=batch["rho_pro"],
            rho_gt=rho_gt,
            depth_gt=depth_gt,
            delta_rho_up=delta_rho_up,
            rgb=batch["rgb"],
            c_final=c_final,
            cfg=loss_cfg,
            support=batch.get("support"),
            rho_anchor_target=batch.get("rho_pro_median"),
            m_gt=batch.get("m_gt"),
            m_covis_prev=batch.get("m_covis_prev"),
            m_covis_next=batch.get("m_covis_next"),
            m_prev=batch.get("M_prev"),
            m_next=batch.get("M_next"),
            b_covis=b_covis,
            e_m_risk_norm=batch.get("e_m_risk_norm"),
            p_metric_safe=batch.get("p_metric_safe"),
            err_u=batch.get("err_u"),
            u_scale=batch.get("u_scale"),
            f_flicker=batch.get("f_flicker"),
            r_temporal=batch.get("r_temporal"),
            r_temporal_max=batch.get("r_temporal_max"),
            poses=batch.get("poses"),
            K=batch.get("K"),
            transition_valid=transition_valid,
            m_dyn=batch.get("m_dyn"),
        )

        losses = _apply_boundary_temporal_losses(
            losses=losses,
            rho_final=rho_final,
            rho_gt=rho_gt,
            batch=batch,
            loss_cfg=loss_cfg,
            prev_ctx=prev_ctx if allow_prev_ctx_boundary else None,
        )
        return losses

    warmup_loss_cfg, _ = _loss_cfg_for_epoch(
        base_loss_cfg,
        epoch=0,
        curriculum_enable=bool(args.curriculum_enable),
        warmup_epochs=int(args.curriculum_warmup_epochs),
        temporal_epochs=int(args.curriculum_temporal_epochs),
    )
    probe_loss_cfg, _ = _loss_cfg_for_epoch(
        base_loss_cfg,
        epoch=max(0, int(args.epochs) - 1),
        curriculum_enable=bool(args.curriculum_enable),
        warmup_epochs=int(args.curriculum_warmup_epochs),
        temporal_epochs=int(args.curriculum_temporal_epochs),
    )

    window_len = None
    if resume_ckpt is not None:
        window_len = resume_ckpt.get("window_len")
    if window_len is None:
        window_len = _auto_window_len(
            sequences[0],
            args,
            model=model,
            optimizer=optimizer,
            loss_fn=lambda **kwargs: compute_losses_with_cfg(loss_cfg=probe_loss_cfg, **kwargs),
            device=device,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            scaler=scaler,
        )
        print(f"Auto window_len={window_len}")
    else:
        print(f"Using window_len={window_len} from checkpoint.")

    datasets = []
    for seq in sequences:
        cfg = _make_streaming_cfg(
            args,
            window_len=window_len,
            low_res_factor=model_cfg.low_res_factor,
        )
        datasets.append(SSMStreamingDataset(seq, cfg))
    window_overlap = int(datasets[0].streaming_cfg.window_overlap)

    u_scales = {float(ds.u_scale) for ds in datasets}
    if len(u_scales) != 1:
        raise ValueError(f"Inconsistent u_scale values across sequences: {sorted(u_scales)}")

    dataset = datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)
    batch_size = args.batch_size
    if batch_size != 1:
        print("Streaming training expects batch_size=1; overriding to 1.")
        batch_size = 1
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    preview_sample = _add_batch_dim(datasets[0][0])
    requested_floor = float(model_cfg.c_final_floor)
    _, c_stats = _resolve_c_final_floor(
        preview_sample["conf_depth"],
        resolve_conf_covis_sharp_for_gating(preview_sample),
        requested_floor=requested_floor,
        max_clamp_fraction=float(args.c_final_floor_max_clamp_fraction),
    )
    print("Initial c_final stats: " + ", ".join(f"{k}={v:.4f}" for k, v in c_stats.items()))

    args.save_dir.mkdir(parents=True, exist_ok=True)

    if args.resume and resume_epoch > 0:
        if in_progress is not None:
            in_progress_epoch, in_progress_path = in_progress
            if resume_epoch >= in_progress_epoch:
                if resume_ckpt_path is not None:
                    ckpt_mtime = resume_ckpt_path.stat().st_mtime
                    marker_mtime = in_progress_path.stat().st_mtime
                    if ckpt_mtime >= marker_mtime:
                        in_progress_path.unlink(missing_ok=True)
                start_epoch = resume_epoch
            else:
                start_epoch = max(0, in_progress_epoch - 1)
        else:
            start_epoch = resume_epoch
        if start_epoch >= args.epochs:
            print(f"Checkpoint epoch {resume_epoch} >= total epochs {args.epochs}; nothing to do.")
            return
    elif args.resume and in_progress is not None:
        _, in_progress_path = in_progress
        print(f"Found in-progress marker without a checkpoint; removing {in_progress_path}.")
        in_progress_path.unlink(missing_ok=True)

    def train_window_ssm_state(
        batch: Dict[str, torch.Tensor],
        state,
        prev_ctx: Optional[Dict[str, torch.Tensor]],
        loss_cfg: SSMLossConfig,
    ):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        state = _maybe_state_dropout(state, args.state_dropout_prob)
        batch = _move_batch_to_device(batch, device)
        batch, stage2b_branch = _apply_stage2b_batch_mix(
            batch,
            args=args,
            pose_model=stage2b_pose_model,
        )
        center_trim = max(0, window_overlap // 2)
        center_valid = _build_center_valid_mask(batch["rho_pro"], trim=center_trim)
        if "m_gt" in batch and isinstance(batch["m_gt"], torch.Tensor):
            batch["m_gt"] = batch["m_gt"] * center_valid
        transition_valid = center_valid

        with autocast_ctx:
            inputs = build_inputs_from_batch(batch)
            out, state = model.forward_offline_window(
                inputs,
                cast(Optional[Sequence[Any]], state),
            )
            rho_final = out.rho_final
            delta_rho_up = out.delta_rho_up
        rho_gt = _depth_to_rho(batch["depth_gt"])
        with autocast_ctx:
            losses = compute_losses_with_cfg(
                rho_final=rho_final,
                delta_rho_up=delta_rho_up,
                batch=batch,
                loss_cfg=loss_cfg,
                prev_ctx=None,
                rho_gt=rho_gt,
                transition_valid=transition_valid,
                allow_prev_ctx_boundary=False,
            )
            total = losses["total"]
        if scaler is not None and use_amp and amp_dtype == torch.float16:
            scaler.scale(total).backward()
        else:
            total.backward()

        if scaler is not None and use_amp and amp_dtype == torch.float16:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        state = _detach_state(state)
        return {k: v.detach() for k, v in losses.items()}, state, None, stage2b_branch

    def train_window(
        batch: Dict[str, torch.Tensor],
        state,
        prev_ctx: Optional[Dict[str, torch.Tensor]],
        loss_cfg: SSMLossConfig,
    ):
        return train_window_ssm_state(batch, state, prev_ctx, loss_cfg)

    best_metric_name = str(args.checkpoint_metric)
    best_metric_value = float("inf")
    best_metric_epoch = 0
    best_ckpt_path = args.save_dir / f"ssm_refiner_best_{best_metric_name}.pt"
    if args.resume and best_ckpt_path.exists():
        best_ckpt = _safe_load_checkpoint(best_ckpt_path)
        val_metrics = best_ckpt.get("val_metrics", {})
        if isinstance(val_metrics, dict) and best_metric_name in val_metrics:
            best_metric_value = float(val_metrics[best_metric_name])
            best_metric_epoch = int(best_ckpt.get("epoch", 0))
            print(
                f"Loaded best checkpoint metric {best_metric_name}={best_metric_value:.6f} "
                f"(epoch {best_metric_epoch})."
            )

    last_completed_epoch = resume_epoch
    for epoch in range(start_epoch, args.epochs):
        epoch_loss_cfg, stage_name = _loss_cfg_for_epoch(
            base_loss_cfg,
            epoch=epoch,
            curriculum_enable=bool(args.curriculum_enable),
            warmup_epochs=int(args.curriculum_warmup_epochs),
            temporal_epochs=int(args.curriculum_temporal_epochs),
        )
        print(_curriculum_log_line(stage_name, epoch_loss_cfg, epoch))
        in_progress_path = _write_in_progress(
            args.save_dir,
            epoch + 1,
            resume_epoch=last_completed_epoch,
        )
        running: Dict[str, float] = {}
        branch_running: Dict[str, Dict[str, float]] = {"teacher": {}, "fallback": {}}
        branch_count: Dict[str, int] = {"teacher": 0, "fallback": 0}
        state = None
        prev_ctx = None
        last_seq_id = None
        loader_iter = tqdm(
            loader,
            total=len(loader),
            desc=f"Epoch {epoch + 1}/{args.epochs} [{stage_name}]",
        )
        for step, batch in enumerate(loader_iter, start=1):
            seq_id = _extract_sequence_id(batch.get("sequence_id"))
            is_start = _extract_is_start(batch.get("is_start"))
            if last_seq_id is None or seq_id != last_seq_id or is_start:
                state = None
                prev_ctx = None
            last_seq_id = seq_id

            losses, state, prev_ctx, stage2b_branch = train_window(
                batch, state, prev_ctx, epoch_loss_cfg
            )
            for k, v in losses.items():
                scalar = float(v.detach().cpu())
                running[k] = running.get(k, 0.0) + scalar
                branch_map = branch_running.setdefault(stage2b_branch, {})
                branch_map[k] = branch_map.get(k, 0.0) + scalar
            branch_count[stage2b_branch] = branch_count.get(stage2b_branch, 0) + 1
            if step % 5 == 0 or step == len(loader):
                denom = max(1, step)
                summary = {k: v / denom for k, v in running.items()}
                if bool(args.stage2b_enable):
                    t_denom = max(1, branch_count.get("teacher", 0))
                    f_denom = max(1, branch_count.get("fallback", 0))
                    t_total = branch_running.get("teacher", {}).get("total", 0.0) / t_denom
                    f_total = branch_running.get("fallback", {}).get("total", 0.0) / f_denom
                    summary["stage2b_delta_total"] = f_total - t_total
                loader_iter.set_postfix({k: f"{v:.4f}" for k, v in summary.items()})
        denom = max(1, len(loader))
        summary = {k: v / denom for k, v in running.items()}
        if bool(args.stage2b_enable):
            t_denom = max(1, branch_count.get("teacher", 0))
            f_denom = max(1, branch_count.get("fallback", 0))
            t_total = branch_running.get("teacher", {}).get("total", 0.0) / t_denom
            f_total = branch_running.get("fallback", {}).get("total", 0.0) / f_denom
            summary["stage2b_teacher_total"] = t_total
            summary["stage2b_fallback_total"] = f_total
            summary["stage2b_delta_total"] = f_total - t_total
        print(f"Epoch {epoch + 1}/{args.epochs} ({stage_name}): {summary}")

        val_metrics: Dict[str, float] = {}
        should_eval = (
            bool(val_sequences)
            and int(args.eval_every) > 0
            and ((epoch + 1) % int(args.eval_every) == 0)
        )
        if should_eval:
            eval_metrics = _evaluate_temporal_stability_mc(
                model=model,
                sequences=val_sequences,
                args=args,
                device=device,
                window_len=int(window_len),
            )
            if eval_metrics is not None:
                val_metrics.update({k: float(v) for k, v in eval_metrics.items()})
                print(
                    "Validation epoch "
                    f"{epoch + 1}: temporal_stability_mc={val_metrics['temporal_stability_mc']:.6f}"
                    + (
                        f", mae_rho={val_metrics['mae_rho']:.6f}, "
                        f"depthpro_mae_rho={val_metrics['depthpro_mae_rho']:.6f}"
                        if "mae_rho" in val_metrics and "depthpro_mae_rho" in val_metrics
                        else ""
                    )
                    + (
                        f", edge_boiling={val_metrics['edge_boiling']:.6f}, "
                        f"depthpro_edge_boiling={val_metrics['depthpro_edge_boiling']:.6f}"
                        if "edge_boiling" in val_metrics and "depthpro_edge_boiling" in val_metrics
                        else ""
                    )
                    + (
                        f", drift={val_metrics['drift']:.6f}, "
                        f"depthpro_drift={val_metrics['depthpro_drift']:.6f}"
                        if "drift" in val_metrics and "depthpro_drift" in val_metrics
                        else ""
                    )
                )

        ckpt = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "epoch": epoch + 1,
            "config": model_cfg,
            "train_args": vars(args),
            "window_len": int(window_len),
            "loss_stage": stage_name,
            "loss_cfg_epoch": vars(epoch_loss_cfg),
            "val_metrics": val_metrics,
            "rng_state": {
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "numpy": np.random.get_state(),
                "python": random.getstate(),
            },
        }
        epoch_ckpt_path = args.save_dir / f"ssm_refiner_epoch_{epoch + 1:03d}.pt"
        torch.save(ckpt, epoch_ckpt_path)

        metric_val = val_metrics.get(best_metric_name)
        mae_rho_val = val_metrics.get("mae_rho")
        depthpro_mae_rho_val = val_metrics.get("depthpro_mae_rho")
        mae_guardrail_ok, mae_limit = _guardrail_with_baseline(
            mae_rho_val,
            depthpro_mae_rho_val,
            max_regression=float(args.checkpoint_max_mae_regression),
        )
        edge_boiling_val = val_metrics.get("edge_boiling")
        depthpro_edge_boiling_val = val_metrics.get("depthpro_edge_boiling")
        edge_guardrail_ok, edge_limit = _guardrail_with_baseline(
            edge_boiling_val,
            depthpro_edge_boiling_val,
            max_regression=float(args.checkpoint_max_edge_boiling_regression),
        )
        drift_val = val_metrics.get("drift")
        depthpro_drift_val = val_metrics.get("depthpro_drift")
        drift_guardrail_ok, drift_limit = _guardrail_with_baseline(
            drift_val,
            depthpro_drift_val,
            max_regression=float(args.checkpoint_max_drift_regression),
        )
        checkpoint_guardrails_ok = mae_guardrail_ok and edge_guardrail_ok and drift_guardrail_ok
        if (
            metric_val is not None
            and metric_val < best_metric_value
            and checkpoint_guardrails_ok
        ):
            best_metric_value = float(metric_val)
            best_metric_epoch = epoch + 1
            best_payload = dict(ckpt)
            best_payload["best_metric_name"] = best_metric_name
            best_payload["best_metric_value"] = best_metric_value
            best_payload["best_metric_epoch"] = best_metric_epoch
            torch.save(best_payload, best_ckpt_path)
            print(
                f"New best checkpoint at epoch {best_metric_epoch}: "
                f"{best_metric_name}={best_metric_value:.6f} ({best_ckpt_path})"
            )
        elif (
            metric_val is not None
            and metric_val < best_metric_value
            and not checkpoint_guardrails_ok
        ):
            blocked_by: List[str] = []
            if not mae_guardrail_ok:
                blocked_by.append(
                    "MAE "
                    f"(mae_rho={float(mae_rho_val):.6f}, "
                    f"depthpro_mae_rho={float(depthpro_mae_rho_val):.6f}, "
                    f"allowed_max={float(mae_limit):.6f}, "
                    f"checkpoint_max_mae_regression={float(args.checkpoint_max_mae_regression):.4f})"
                )
            if not edge_guardrail_ok:
                blocked_by.append(
                    "edge_boiling "
                    f"(edge_boiling={float(edge_boiling_val):.6f}, "
                    f"depthpro_edge_boiling={float(depthpro_edge_boiling_val):.6f}, "
                    f"allowed_max={float(edge_limit):.6f}, "
                    "checkpoint_max_edge_boiling_regression="
                    f"{float(args.checkpoint_max_edge_boiling_regression):.4f})"
                )
            if not drift_guardrail_ok:
                blocked_by.append(
                    "drift "
                    f"(drift={float(drift_val):.6f}, "
                    f"depthpro_drift={float(depthpro_drift_val):.6f}, "
                    f"allowed_max={float(drift_limit):.6f}, "
                    f"checkpoint_max_drift_regression={float(args.checkpoint_max_drift_regression):.4f})"
                )
            print(
                "Best-checkpoint update skipped by guardrails: "
                + "; ".join(blocked_by)
            )

        in_progress_path.unlink(missing_ok=True)
        last_completed_epoch = epoch + 1

    if best_metric_epoch > 0:
        print(
            f"Best checkpoint by {best_metric_name}: "
            f"epoch={best_metric_epoch}, value={best_metric_value:.6f}"
        )


if __name__ == "__main__":
    main()
