"""Evaluate SSM refiner metrics on a prepared sequence."""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, cast

import numpy as np
import torch
from refiner_ssm.baselines import geometry_aware_robust_filter, temporal_ema
from refiner_ssm.checkpoint_io import safe_load_checkpoint
from refiner_ssm.config_io import load_config
from refiner_ssm.geometry import forward_warp, relative_transform
from refiner_ssm.losses import _grad_mag, _luma_from_rgb
from refiner_ssm.manifest import load_manifest_entries, sequence_from_entry_eval
from refiner_ssm.metrics import (
    compute_metrics,
    per_frame_edge_boiling,
    per_frame_mae_rho,
    per_frame_motion_compensated_stability,
    per_frame_temporal_stability,
)
from refiner_ssm.runtime import SSMRuntimeConfig, refine_sequence
from refiner_ssm.streaming_common import (
    compute_scene_cut_boundaries,
    decay_streaming_state,
    next_boundary,
    resolve_interval_frames,
    validate_state_controls,
)
from refiner_ssm.training import (
    build_inputs_from_batch,
    compute_c_final_for_gating,
    resolve_conf_covis_sharp_for_gating,
)
from tqdm import tqdm

from refiner_ssm import (
    SSMClipDataset,
    SSMClipDatasetConfig,
    SSMInputs,
    SSMRefiner,
    SSMRefinerConfig,
    SSMSequence,
)

_DEFAULTS = {
    "manifest": None,
    "checkpoint": None,
    "device": "cuda",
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
    "pose_scale_align": False,
    "pose_scale_align_on_external": False,
    "pose_scale_conf_depth_min": 0.7,
    "pose_scale_covis_min": 0.7,
    "pose_scale_static_quantile": 0.5,
    "pose_scale_min_static_pixels": 128,
    "pose_scale_min": 0.25,
    "pose_scale_max": 4.0,
    "pose_scale_search_radius_log": 0.7,
    "pose_scale_num_candidates": 9,
    "streaming": False,
    "out": None,
    "out_dir": Path("reports/refiner_ssm"),
    "ema_alpha": 0.9,
    "geometry_filter_neighbor_weight": 1.0,
    "geometry_filter_residual_scale_log": 0.08,
    "streaming_chunk_len": 0,
    "state_decay": 0.0,
    "state_decay_interval": 0,
    "state_decay_interval_seconds": None,
    "state_reset_interval": 0,
    "state_reset_interval_seconds": None,
    "reference_fps": 10.0,
    "scene_cut_rho_threshold": 0.5,
    "scene_cut_luma_threshold": 0.0,
    "c_final_floor": None,
    "offline_enable": True,
    "offline_window_len": 0,
    "offline_window_overlap": 0,
    "offline_blend_mode": "linear",
    "curves_out": None,
    "per_seq_out": None,
    "weight_by": "frames",
}

_CKPT_RE = re.compile(r"^ssm_refiner_epoch_(\d{3})\.pt$")
_TIME_MAJOR_KEYS = {
    "rho_pro",
    "conf_depth",
    "conf_covis_sharp",
    "z_u_risk",
    "support",
    "r_temporal",
    "r_temporal_max",
    "valid_prev",
    "valid_next",
    "m_dyn",
    "b_covis",
    "err_u",
    "f_flicker",
    "w_pose",
    "pose_rel",
    "rgb",
    "depth_gt",
    "m_gt",
    "m_covis_prev",
    "m_covis_next",
    "M_prev",
    "M_next",
    "rho_pro_median",
    "poses",
}


def _merge_strict_defaults(overrides: Dict[str, Any]) -> Dict[str, Any]:
    unknown = sorted(set(overrides) - set(_DEFAULTS))
    if unknown:
        raise SystemExit(f"Unknown config keys: {', '.join(unknown)}")
    merged = dict(_DEFAULTS)
    merged.update(overrides)
    return merged


def _resolve_cuda_device(device_arg: str) -> torch.device:
    device = torch.device(device_arg)
    if device.type != "cuda":
        raise SystemExit(
            "SSM refiner evaluation requires CUDA for production performance. "
            f"Got --device={device_arg!r}."
        )
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required but not available in this environment.")
    return device


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate the SSM refiner on one or more sequences.")
    p.add_argument("--config", type=Path, required=True, help="YAML/JSON config file.")
    args = p.parse_args()
    cfg = _merge_strict_defaults(load_config(args.config))
    if cfg.get("manifest") is not None:
        cfg["manifest"] = Path(cfg["manifest"])
    if cfg.get("checkpoint") is not None:
        cfg["checkpoint"] = Path(cfg["checkpoint"])
    if cfg.get("out") is not None:
        cfg["out"] = Path(cfg["out"])
    if cfg.get("out_dir") is not None:
        cfg["out_dir"] = Path(cfg["out_dir"])
    if cfg.get("curves_out") is not None:
        cfg["curves_out"] = Path(cfg["curves_out"])
    if cfg.get("per_seq_out") is not None:
        cfg["per_seq_out"] = Path(cfg["per_seq_out"])
    return argparse.Namespace(**cfg)


def _parse_epoch_from_name(name: str) -> Optional[int]:
    match = _CKPT_RE.match(name)
    if not match:
        return None
    return int(match.group(1))


def _find_latest_checkpoint(path: Path) -> Optional[Path]:
    if not path.exists():
        return None
    candidates: List[Tuple[int, Path]] = []
    for child in path.iterdir():
        epoch = _parse_epoch_from_name(child.name)
        if epoch is None:
            continue
        candidates.append((epoch, child))
    if candidates:
        return max(candidates, key=lambda item: item[0])[1]
    pt_files = sorted(path.glob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    return pt_files[0] if pt_files else None


def _should_enable_r_warp(seq: SSMSequence, *, use_precomputed_ssm: bool) -> bool:
    has_geometry = seq.K_path is not None and seq.poses_path is not None
    if has_geometry:
        return True
    return bool(use_precomputed_ssm)


def _resolve_checkpoint(path: Path) -> Path:
    if path.is_dir():
        latest = _find_latest_checkpoint(path)
        if latest is None:
            raise SystemExit(f"No checkpoints found in {path}.")
        print(f"Using latest checkpoint {latest}.")
        return latest
    if path.exists():
        return path
    raise SystemExit(f"Checkpoint not found: {path}")


def _safe_load_checkpoint(path: Path) -> Dict[str, Any]:
    return cast(Dict[str, Any], safe_load_checkpoint(path, trusted_types=[SSMRefinerConfig]))


def _model_config_from_checkpoint(
    ckpt: Dict[str, Any],
    *,
    c_final_floor: Optional[float],
) -> SSMRefinerConfig:
    cfg_obj = ckpt.get("config")
    if isinstance(cfg_obj, SSMRefinerConfig):
        model_cfg = replace(cfg_obj)
    elif isinstance(cfg_obj, dict):
        model_cfg = SSMRefinerConfig(**cfg_obj)
    else:
        model_cfg = SSMRefinerConfig()
    if c_final_floor is not None:
        model_cfg.c_final_floor = float(c_final_floor)
    return model_cfg


def _move_inputs_to_device(inputs: SSMInputs, device: torch.device) -> SSMInputs:
    def _move_required(value: torch.Tensor) -> torch.Tensor:
        return value.to(device)

    def _move_optional(value: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if value is None:
            return None
        return value.to(device)

    return SSMInputs(
        rho_pro=_move_required(inputs.rho_pro),
        metric_risk=_move_optional(inputs.metric_risk),
        reprojection_risk_prev=_move_optional(inputs.reprojection_risk_prev),
        reprojection_risk_next=_move_optional(inputs.reprojection_risk_next),
        support_prev=_move_optional(inputs.support_prev),
        support_next=_move_optional(inputs.support_next),
        rigid_residual_prev=_move_optional(inputs.rigid_residual_prev),
        rigid_residual_next=_move_optional(inputs.rigid_residual_next),
        rigid_valid_prev=_move_optional(inputs.rigid_valid_prev),
        rigid_valid_next=_move_optional(inputs.rigid_valid_next),
        flow_confidence=_move_optional(inputs.flow_confidence),
        dynamic_probability=_move_optional(inputs.dynamic_probability),
        inverse_depth_grad=_move_optional(inputs.inverse_depth_grad),
        conf_depth=_move_required(inputs.conf_depth),
        conf_covis_sharp=_move_required(inputs.conf_covis_sharp),
        z_u_risk=_move_optional(inputs.z_u_risk),
        support=_move_optional(inputs.support),
        r_temporal=_move_optional(inputs.r_temporal),
        r_temporal_max=_move_optional(inputs.r_temporal_max),
        valid_prev=_move_optional(inputs.valid_prev),
        valid_next=_move_optional(inputs.valid_next),
        m_dyn=_move_optional(inputs.m_dyn),
        err_u=_move_required(inputs.err_u),
        f_flicker=_move_required(inputs.f_flicker),
        b_covis=_move_optional(inputs.b_covis),
        rgb=_move_optional(inputs.rgb),
        luma=_move_optional(inputs.luma),
        luma_grad=_move_optional(inputs.luma_grad),
        r_warp_feat=_move_optional(inputs.r_warp_feat),
        r_warp_feat_low=_move_optional(inputs.r_warp_feat_low),
        r_warp_raw=_move_optional(inputs.r_warp_raw),
        r_warp_raw_low=_move_optional(inputs.r_warp_raw_low),
        w_pose=_move_optional(inputs.w_pose),
        pose_rel=_move_optional(inputs.pose_rel),
        u_scale=_move_optional(inputs.u_scale),
    )


def _init_streaming_state(model: SSMRefiner, inputs: SSMInputs) -> Sequence[object]:
    rho_pro = inputs.rho_pro
    height, width = rho_pro.shape[-2:]
    factor = max(1, int(model.config.low_res_factor))
    height_low = max(1, int(math.ceil(height / float(factor))))
    width_low = max(1, int(math.ceil(width / float(factor))))
    batch_size = rho_pro.shape[0]
    return model.init_ssm_state(
        batch_size,
        (height_low, width_low),
        device=rho_pro.device,
        dtype=rho_pro.dtype,
    )


def _masked_mean_per_frame(values: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    if mask is None:
        return values.mean(dim=(0, 2, 3))
    mask = mask.to(dtype=values.dtype)
    denom = mask.sum(dim=(0, 2, 3)).clamp_min(1.0)
    return (values * mask).sum(dim=(0, 2, 3)) / denom


def _slice_sample_time(
    sample: Dict[str, torch.Tensor],
    *,
    offset: int,
    total: int,
) -> Dict[str, torch.Tensor]:
    if offset <= 0:
        return sample
    sliced = {}
    for key, value in sample.items():
        if (
            isinstance(value, torch.Tensor)
            and key in _TIME_MAJOR_KEYS
            and value.dim() >= 1
            and value.shape[0] == total
        ):
            sliced[key] = value[offset:]
        else:
            sliced[key] = value
    return sliced


def _truncate_batch_time(
    sample: Dict[str, torch.Tensor],
    *,
    length: int,
    total: int,
) -> Dict[str, torch.Tensor]:
    if length >= total:
        return sample
    truncated: Dict[str, torch.Tensor] = {}
    for key, value in sample.items():
        if (
            isinstance(value, torch.Tensor)
            and key in _TIME_MAJOR_KEYS
            and value.dim() >= 2
            and value.shape[1] == total
        ):
            truncated[key] = value[:, :length]
        else:
            truncated[key] = value
    return truncated


def _batch_luma_for_scene_cut(batch: Dict[str, torch.Tensor]) -> Optional[torch.Tensor]:
    luma = batch.get("luma")
    if isinstance(luma, torch.Tensor):
        if luma.dim() == 5:
            if luma.shape[2] != 1:
                raise ValueError(
                    f"luma must have one channel when 5D, got shape {tuple(luma.shape)}."
                )
            return luma[:, :, 0]
        if luma.dim() == 4:
            return luma
        raise ValueError(f"luma must be shaped (B,T,H,W) or (B,T,1,H,W), got {tuple(luma.shape)}.")
    rgb = batch.get("rgb")
    if not isinstance(rgb, torch.Tensor):
        return None
    if rgb.dim() != 5 or rgb.shape[2] != 3:
        raise ValueError(f"rgb must be shaped (B,T,3,H,W), got {tuple(rgb.shape)}.")
    rgb_f = rgb.float()
    return 0.2126 * rgb_f[:, :, 0] + 0.7152 * rgb_f[:, :, 1] + 0.0722 * rgb_f[:, :, 2]


def _compute_c_final_for_gating(
    batch: Dict[str, torch.Tensor],
    *,
    floor: float,
) -> torch.Tensor:
    return compute_c_final_for_gating(
        batch["conf_depth"],
        resolve_conf_covis_sharp_for_gating(batch),
        floor=floor,
    )


def _load_chunk(
    dataset: SSMClipDataset,
    *,
    start: int,
    end: int,
) -> Dict[str, torch.Tensor]:
    ids = list(range(start, end))
    if not ids:
        raise ValueError("Chunk is empty.")
    context_offset = 1 if start > 0 else 0
    ids_ctx = [start - 1] + ids if context_offset else ids

    rho_pro = []
    conf_depth = []
    conf_covis_sharp = []
    b_covis = []
    err_u = []
    e_m_risk_norm = []
    p_metric_safe = []
    z_u_risk = []
    support = []
    r_temporal = []
    r_temporal_max = []
    valid_prev = []
    valid_next = []
    r_warp_hat = []
    pose_rel = []
    w_pose = []
    rgb = []
    depth_gt = []
    m_gt = []
    m_covis_prev = []
    m_covis_next = []
    m_prev = []
    m_next = []
    m_dyn = []
    f_flicker = []
    rho_pro_median = []

    for frame_idx in ids_ctx:
        rho_pro.append(dataset._load_invdepth(frame_idx))
        (
            conf_depth_i,
            conf_covis_sharp_i,
                b_covis_i,
                err_u_i,
                e_m_risk_norm_i,
                p_metric_safe_i,
                z_u_risk_i,
                support_i,
            r_temporal_i,
            r_temporal_max_i,
            valid_prev_i,
            valid_next_i,
            r_warp_hat_i,
            pose_rel_i,
            w_pose_i,
        ) = dataset._load_confidence_bundle(frame_idx)
        conf_depth.append(conf_depth_i)
        conf_covis_sharp.append(conf_covis_sharp_i)
        b_covis.append(b_covis_i)
        err_u.append(err_u_i)
        e_m_risk_norm.append(e_m_risk_norm_i)
        p_metric_safe.append(p_metric_safe_i)
        z_u_risk.append(z_u_risk_i)
        support.append(support_i)
        r_temporal.append(r_temporal_i)
        r_temporal_max.append(r_temporal_max_i)
        valid_prev.append(valid_prev_i)
        valid_next.append(valid_next_i)
        r_warp_hat.append(r_warp_hat_i)
        pose_rel.append(pose_rel_i)
        w_pose.append(w_pose_i)

        if dataset.cfg.include_rgb:
            rgb.append(dataset._load_rgb(frame_idx))

        if dataset.cfg.include_depth_gt and dataset.seq.depth_gt_dir is not None:
            depth_gt.append(dataset._load_depth_gt(frame_idx))
            m_gt.append(dataset._load_m_gt(frame_idx, depth_gt[-1].shape[-2:]))

        if dataset.cfg.include_masks:
            m_covis_prev.append(dataset._load_m_covis_prev(frame_idx, rho_pro[-1].shape[-2:]))
            m_covis_next.append(dataset._load_m_covis_next(frame_idx, rho_pro[-1].shape[-2:]))
            m_prev.append(dataset._load_m_prev(frame_idx, rho_pro[-1].shape[-2:]))
            m_next.append(dataset._load_m_next(frame_idx, rho_pro[-1].shape[-2:]))

        m_dyn.append(dataset._load_ssm("m_dyn", frame_idx))
        if dataset.cfg.compute_f_flicker:
            f_flicker.append(dataset._load_ssm("f_flicker", frame_idx))
        rho_pro_median.append(dataset._load_ssm("rho_pro_median", frame_idx))

    rho_pro_t = torch.stack(rho_pro, dim=0)
    conf_depth_t = torch.stack(conf_depth, dim=0)
    conf_covis_sharp_t = torch.stack(conf_covis_sharp, dim=0)
    b_covis_t = torch.stack(b_covis, dim=0)
    err_u_t = torch.stack(err_u, dim=0)
    e_m_risk_norm_t = dataset._stack_optional_maps(
        ids_ctx,
        e_m_risk_norm,
        name="e_m_risk_norm",
    )
    p_metric_safe_t = dataset._stack_optional_maps(
        ids_ctx,
        p_metric_safe,
        name="p_metric_safe",
    )

    f_flicker_t = dataset._resolve_f_flicker(ids_ctx, rho_pro_t, conf_covis_sharp_t, f_flicker)
    m_dyn_t = dataset._resolve_m_dyn(
        ids_ctx,
        rho_pro_t,
        conf_depth_t,
        conf_covis_sharp_t,
        m_dyn,
    )
    z_u_risk_t = dataset._resolve_z_u_risk(ids_ctx, err_u_t, z_u_risk)
    valid_prev_t, valid_next_t = dataset._resolve_temporal_validity(
        ids_ctx,
        valid_prev,
        valid_next,
    )
    w_pose_t_complete: Optional[torch.Tensor] = None
    if all(v is not None for v in w_pose):
        w_pose_t_complete = torch.stack([cast(torch.Tensor, v) for v in w_pose], dim=0)
    support_t = dataset._resolve_support(
        ids_ctx,
        conf_depth_t,
        conf_covis_sharp_t,
        valid_prev_t,
        valid_next_t,
        support,
        w_pose=w_pose_t_complete,
    )
    r_temporal_t, r_temporal_max_t = dataset._resolve_temporal_disagreement(
        ids_ctx,
        r_temporal,
        r_temporal_max,
        valid_prev_t,
        valid_next_t,
    )
    rho_pro_median_t = dataset._resolve_rho_anchor_target(ids_ctx, rho_pro_t, rho_pro_median)

    sample: Dict[str, torch.Tensor] = {
        "rho_pro": rho_pro_t,
        "conf_depth": conf_depth_t,
        "conf_covis_sharp": conf_covis_sharp_t,
        "b_covis": b_covis_t,
        "err_u": err_u_t,
        "z_u_risk": z_u_risk_t,
        "support": support_t,
        "r_temporal": r_temporal_t,
        "r_temporal_max": r_temporal_max_t,
        "valid_prev": valid_prev_t,
        "valid_next": valid_next_t,
        "f_flicker": f_flicker_t,
        "m_dyn": m_dyn_t,
        "index_start": torch.tensor(start, dtype=torch.int32),
    }
    if rho_pro_median_t is not None:
        sample["rho_pro_median"] = rho_pro_median_t
    if e_m_risk_norm_t is not None:
        sample["e_m_risk_norm"] = e_m_risk_norm_t
    if p_metric_safe_t is not None:
        sample["p_metric_safe"] = p_metric_safe_t
    if any(v is not None for v in pose_rel):
        if any(v is None for v in pose_rel):
            raise FileNotFoundError("Incomplete pose_rel coverage for eval chunk.")
        sample["pose_rel"] = torch.stack([cast(torch.Tensor, v) for v in pose_rel], dim=0)
    if any(v is not None for v in w_pose):
        if any(v is None for v in w_pose):
            raise FileNotFoundError("Incomplete w_pose coverage for eval chunk.")
        sample["w_pose"] = torch.stack([cast(torch.Tensor, v) for v in w_pose], dim=0)
    if dataset.u_scale is not None:
        sample["u_scale"] = torch.tensor(dataset.u_scale, dtype=torch.float32)

    if dataset.cfg.include_rgb:
        sample["rgb"] = torch.stack(rgb, dim=0)
    if dataset.cfg.include_depth_gt and depth_gt:
        sample["depth_gt"] = torch.stack(depth_gt, dim=0)
        sample["m_gt"] = torch.stack(m_gt, dim=0)
    if dataset.cfg.include_masks and m_covis_prev:
        sample["m_covis_prev"] = torch.stack(m_covis_prev, dim=0)
    if dataset.cfg.include_masks and m_covis_next:
        sample["m_covis_next"] = torch.stack(m_covis_next, dim=0)
    if dataset.cfg.include_masks and m_prev:
        sample["M_prev"] = torch.stack(m_prev, dim=0)
    if dataset.cfg.include_masks and m_next:
        sample["M_next"] = torch.stack(m_next, dim=0)

    if dataset.K is not None:
        sample["K"] = torch.from_numpy(dataset.K.copy()).float()
    if dataset.poses is not None:
        sample["poses"] = torch.from_numpy(dataset.poses[ids_ctx]).float()

    sample = _slice_sample_time(sample, offset=context_offset, total=len(ids_ctx))
    return sample


def _ema_chunk(
    rho: torch.Tensor,
    alpha: float,
    prev: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    if rho.dim() == 5:
        rho = rho[:, :, 0]
    out = torch.zeros_like(rho)
    for t in range(rho.shape[1]):
        if prev is None:
            prev = rho[:, t]
        else:
            prev = alpha * prev + (1.0 - alpha) * rho[:, t]
        out[:, t] = prev
    return out, prev


class _StreamingMetrics:
    def __init__(self, *, track_curves: bool) -> None:
        self.track_curves = track_curves
        self.mae_sum = 0.0
        self.mae_denom = 0.0
        self.temp_sum = 0.0
        self.temp_denom = 0.0
        self.mc_sum = 0.0
        self.mc_denom = 0.0
        self.edge_sum = 0.0
        self.edge_denom = 0.0
        self.hole_sum = 0.0
        self.disocc_sum = 0.0
        self.pair_count = 0
        self.drift_sum: Optional[torch.Tensor] = None
        self.drift_sum_sq: Optional[torch.Tensor] = None
        self.drift_count = 0
        self.prev_rho: Optional[torch.Tensor] = None
        self.prev_g_rho: Optional[torch.Tensor] = None
        self.prev_depth_pred: Optional[torch.Tensor] = None
        self.has_rho_gt = False
        self.has_rgb = False
        self.has_motion = False
        self.has_warp = False
        self.curves: Dict[str, List[torch.Tensor]] = {}

    def _append_curve(self, name: str, values: torch.Tensor) -> None:
        if not self.track_curves:
            return
        self.curves.setdefault(name, []).append(values.detach().cpu())

    def _weighted_mean(self, values: torch.Tensor, weight: Optional[torch.Tensor]) -> torch.Tensor:
        if weight is None:
            return values.mean()
        denom = weight.sum().clamp_min(1.0)
        return (values * weight).sum() / denom

    def reset_temporal_context(self) -> None:
        self.prev_rho = None
        self.prev_g_rho = None
        self.prev_depth_pred = None

    def update(
        self,
        rho_pred: torch.Tensor,
        *,
        rho_gt: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        rgb: Optional[torch.Tensor] = None,
        g_y: Optional[torch.Tensor] = None,
        prev_g_y: Optional[torch.Tensor] = None,
        poses: Optional[torch.Tensor] = None,
        K: Optional[torch.Tensor] = None,
        depth_ref: Optional[torch.Tensor] = None,
        m_covis_prev: Optional[torch.Tensor] = None,
        prev_pose: Optional[torch.Tensor] = None,
        prev_depth_ref: Optional[torch.Tensor] = None,
    ) -> None:
        if rho_pred.dim() == 5:
            rho_pred = rho_pred[:, :, 0]
        if rho_gt is not None and rho_gt.dim() == 5:
            rho_gt = rho_gt[:, :, 0]
        if mask is not None and mask.dim() == 5:
            mask = mask[:, :, 0]
        if m_covis_prev is not None and m_covis_prev.dim() == 5:
            m_covis_prev = m_covis_prev[:, :, 0]

        if rho_gt is not None:
            self.has_rho_gt = True
            diff = (rho_pred - rho_gt).abs()
            if mask is None:
                self.mae_sum += float(diff.sum())
                self.mae_denom += float(diff.numel())
            else:
                self.mae_sum += float((diff * mask).sum())
                self.mae_denom += float(mask.sum())
            self._append_curve("mae_rho", _masked_mean_per_frame(diff, mask))

        if mask is None:
            denom = rho_pred.shape[-1] * rho_pred.shape[-2]
            means = rho_pred.sum(dim=(-1, -2)) / float(denom)
        else:
            mask_f = mask.to(dtype=rho_pred.dtype)
            denom = mask_f.sum(dim=(-1, -2)).clamp_min(1.0)
            means = (rho_pred * mask_f).sum(dim=(-1, -2)) / denom
        sum_means = means.sum(dim=1)
        sum_means_sq = (means * means).sum(dim=1)
        if self.drift_sum is None or self.drift_sum_sq is None:
            self.drift_sum = sum_means
            self.drift_sum_sq = sum_means_sq
        else:
            self.drift_sum = self.drift_sum + sum_means
            self.drift_sum_sq = self.drift_sum_sq + sum_means_sq
        self.drift_count += rho_pred.shape[1]

        curve_temp = []
        if self.prev_rho is None:
            if self.track_curves:
                curve_temp.append(rho_pred.new_tensor(0.0))
        else:
            diff0 = (rho_pred[:, 0] - self.prev_rho).abs()
            m0 = mask[:, 0] if mask is not None else None
            if m0 is None:
                self.temp_sum += float(diff0.sum())
                self.temp_denom += float(diff0.numel())
            else:
                self.temp_sum += float((diff0 * m0).sum())
                self.temp_denom += float(m0.sum())
            if self.track_curves:
                curve_temp.append(self._weighted_mean(diff0, m0))
        if rho_pred.shape[1] > 1:
            diff = (rho_pred[:, 1:] - rho_pred[:, :-1]).abs()
            m = mask[:, 1:] if mask is not None else None
            if m is None:
                self.temp_sum += float(diff.sum())
                self.temp_denom += float(diff.numel())
            else:
                self.temp_sum += float((diff * m).sum())
                self.temp_denom += float(m.sum())
            if self.track_curves:
                curve_temp.append(_masked_mean_per_frame(diff, m))
        if self.track_curves:
            if len(curve_temp) == 1:
                curve_vals = curve_temp[0].reshape(1)
            else:
                curve_vals = torch.cat([curve_temp[0].reshape(1), curve_temp[1]], dim=0)
            self._append_curve("temporal_stability", curve_vals)

        if poses is not None and K is not None and depth_ref is not None:
            self.has_motion = True

            def _mc_step(
                prev_rho: torch.Tensor,
                curr_rho: torch.Tensor,
                prev_depth: torch.Tensor,
                prev_pose_step: torch.Tensor,
                curr_pose_step: torch.Tensor,
                mask_step: Optional[torch.Tensor],
                covis_step: Optional[torch.Tensor],
            ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                T_prev_to_curr = relative_transform(prev_pose_step, curr_pose_step)
                warped, _ = forward_warp(
                    prev_rho.unsqueeze(1),
                    prev_depth.unsqueeze(1),
                    T_prev_to_curr,
                    K,
                )
                diff = (curr_rho - warped.squeeze(1)).abs()
                w = mask_step
                if covis_step is not None:
                    w = covis_step if w is None else w * covis_step
                if w is None:
                    return diff.sum(), diff.new_tensor(float(diff.numel())), diff.mean()
                denom = w.sum()
                if float(denom.item()) <= 0.0:
                    zero = diff.new_tensor(0.0)
                    return zero, zero, zero
                return (diff * w).sum(), denom, (diff * w).sum() / denom

            mc_curve = []
            if self.prev_rho is None or prev_pose is None or prev_depth_ref is None:
                if self.track_curves:
                    mc_curve.append(rho_pred.new_tensor(0.0))
            else:
                mask0 = mask[:, 0] if mask is not None else None
                covis0 = m_covis_prev[:, 0] if m_covis_prev is not None else None
                sum0, denom0, mean0 = _mc_step(
                    self.prev_rho,
                    rho_pred[:, 0],
                    prev_depth_ref,
                    prev_pose,
                    poses[:, 0],
                    mask0,
                    covis0,
                )
                self.mc_sum += float(sum0)
                self.mc_denom += float(denom0)
                if self.track_curves:
                    mc_curve.append(mean0)
            for t in range(1, rho_pred.shape[1]):
                mask_t = mask[:, t] if mask is not None else None
                covis_t = m_covis_prev[:, t] if m_covis_prev is not None else None
                sum_t, denom_t, mean_t = _mc_step(
                    rho_pred[:, t - 1],
                    rho_pred[:, t],
                    depth_ref[:, t - 1],
                    poses[:, t - 1],
                    poses[:, t],
                    mask_t,
                    covis_t,
                )
                self.mc_sum += float(sum_t)
                self.mc_denom += float(denom_t)
                if self.track_curves:
                    mc_curve.append(mean_t)
            if self.track_curves:
                self._append_curve("temporal_stability_mc", torch.stack(mc_curve, dim=0))

        if rgb is not None:
            self.has_rgb = True
            if g_y is None:
                g_y = _grad_mag(_luma_from_rgb(rgb))
            g_rho = _grad_mag(rho_pred)

            edge_curve = []
            if self.prev_g_rho is None or prev_g_y is None:
                if self.track_curves:
                    edge_curve.append(rho_pred.new_tensor(0.0))
            else:
                m_edge = (g_y[:, 0] > 0.05).float()
                m_stable = m_edge * (g_y[:, 0] - prev_g_y).abs().lt(0.02).float()
                delta = (g_rho[:, 0] - self.prev_g_rho).abs()
                self.edge_sum += float((delta * m_stable).sum())
                self.edge_denom += float(m_stable.sum())
                if self.track_curves:
                    edge_curve.append(self._weighted_mean(delta, m_stable))

            if g_y.shape[1] > 1:
                m_edge = (g_y[:, 1:] > 0.05).float()
                m_stable = m_edge * (g_y[:, 1:] - g_y[:, :-1]).abs().lt(0.02).float()
                delta = (g_rho[:, 1:] - g_rho[:, :-1]).abs()
                self.edge_sum += float((delta * m_stable).sum())
                self.edge_denom += float(m_stable.sum())
                if self.track_curves:
                    edge_curve.append(_masked_mean_per_frame(delta, m_stable))

            if self.track_curves:
                if len(edge_curve) == 1:
                    edge_vals = edge_curve[0].reshape(1)
                else:
                    edge_vals = torch.cat([edge_curve[0].reshape(1), edge_curve[1]], dim=0)
                self._append_curve("edge_boiling", edge_vals)

            self.prev_g_rho = g_rho[:, -1]

        if poses is not None and K is not None:
            self.has_warp = True
            depth_pred = torch.zeros_like(rho_pred)
            valid = rho_pred > 0
            depth_pred[valid] = 1.0 / (rho_pred[valid] + 1e-8)

            def _warp_step(
                prev_depth: torch.Tensor,
                curr_depth: torch.Tensor,
                prev_pose_step: torch.Tensor,
                curr_pose_step: torch.Tensor,
            ) -> Tuple[torch.Tensor, torch.Tensor]:
                T_prev_to_curr = relative_transform(prev_pose_step, curr_pose_step)
                ones = torch.ones_like(prev_depth).unsqueeze(1)
                _, mask = forward_warp(
                    ones,
                    prev_depth.unsqueeze(1),
                    T_prev_to_curr,
                    K,
                )
                curr_valid = (curr_depth.unsqueeze(1) > 1e-4).float()
                holes = (1.0 - mask) * curr_valid
                hole_ratio = holes.mean()
                denom = curr_valid.sum().clamp_min(1.0)
                disocc = holes.sum() / denom
                return hole_ratio, disocc

            if prev_pose is not None:
                prev_depth_pred = self.prev_depth_pred
                if prev_depth_pred is None and self.prev_rho is not None:
                    prev_depth_pred = torch.zeros_like(self.prev_rho)
                    valid_prev = self.prev_rho > 0
                    prev_depth_pred[valid_prev] = 1.0 / (self.prev_rho[valid_prev] + 1e-8)
                if prev_depth_pred is not None:
                    hole_ratio, disocc = _warp_step(
                        prev_depth_pred,
                        depth_pred[:, 0],
                        prev_pose,
                        poses[:, 0],
                    )
                    self.hole_sum += float(hole_ratio)
                    self.disocc_sum += float(disocc)
                    self.pair_count += 1

            for t in range(1, rho_pred.shape[1]):
                hole_ratio, disocc = _warp_step(
                    depth_pred[:, t - 1],
                    depth_pred[:, t],
                    poses[:, t - 1],
                    poses[:, t],
                )
                self.hole_sum += float(hole_ratio)
                self.disocc_sum += float(disocc)
                self.pair_count += 1

            self.prev_depth_pred = depth_pred[:, -1]

        self.prev_rho = rho_pred[:, -1]

    def finalize(self) -> Dict[str, float]:
        metrics: Dict[str, float] = {}
        if self.has_rho_gt:
            metrics["mae_rho"] = self.mae_sum / max(self.mae_denom, 1.0)
        metrics["temporal_stability"] = self.temp_sum / max(self.temp_denom, 1.0)
        if self.has_motion and self.mc_denom > 0.0:
            metrics["temporal_stability_mc"] = self.mc_sum / self.mc_denom
        if self.drift_sum is None or self.drift_sum_sq is None or self.drift_count < 2:
            metrics["drift"] = 0.0
        else:
            n = float(self.drift_count)
            var = (self.drift_sum_sq - (self.drift_sum * self.drift_sum) / n) / max(n - 1.0, 1.0)
            metrics["drift"] = float(var.mean())
        if self.has_rgb:
            metrics["edge_boiling"] = self.edge_sum / max(self.edge_denom, 1.0)
        if self.has_warp:
            metrics["warp_hole_ratio"] = self.hole_sum / max(self.pair_count, 1)
            metrics["disocclusion_ratio"] = self.disocc_sum / max(self.pair_count, 1)
        return metrics

    def finalize_curves(self, prefix: str) -> Dict[str, np.ndarray]:
        if not self.track_curves:
            return {}
        out: Dict[str, np.ndarray] = {}
        for name, segments in self.curves.items():
            if segments:
                out[f"{prefix}_{name}"] = torch.cat(segments, dim=0).cpu().numpy()
        return out


def _metrics_to_floats(metrics: dict) -> dict:
    return {k: float(v) for k, v in metrics.items()}


def _collect_curves(
    name: str,
    rho_pred: torch.Tensor,
    *,
    rho_gt: torch.Tensor | None,
    mask: torch.Tensor | None,
    rgb: torch.Tensor | None,
    poses: torch.Tensor | None,
    K: torch.Tensor | None,
    depth_ref: torch.Tensor | None,
    m_covis_prev: torch.Tensor | None,
) -> Dict[str, torch.Tensor]:
    curves: Dict[str, torch.Tensor] = {}
    if rho_gt is not None:
        curves[f"{name}_mae_rho"] = per_frame_mae_rho(rho_pred, rho_gt, mask)
    curves[f"{name}_temporal_stability"] = per_frame_temporal_stability(rho_pred, mask)
    if poses is not None and K is not None and depth_ref is not None:
        curves[f"{name}_temporal_stability_mc"] = per_frame_motion_compensated_stability(
            rho_pred,
            depth_ref,
            poses,
            K,
            mask=mask,
            m_covis_prev=m_covis_prev,
        )
    if rgb is not None:
        curves[f"{name}_edge_boiling"] = per_frame_edge_boiling(rho_pred, rgb)
    return curves


def _load_manifest(path: Path) -> List[Dict[str, Any]]:
    return load_manifest_entries(path)


def _sequence_from_entry(entry: Dict[str, Any]) -> SSMSequence:
    return sequence_from_entry_eval(entry)


def _require_seq_path(seq: SSMSequence, field: str) -> Path:
    path = getattr(seq, field)
    if path is None:
        raise SystemExit(f"Manifest sequence '{seq.name}' is missing required field '{field}'.")
    if not path.exists():
        raise SystemExit(
            f"Manifest sequence '{seq.name}' has non-existent '{field}': {path}"
        )
    return path


def _validate_eval_sequence_contract(seq: SSMSequence, *, use_precomputed_ssm: bool) -> None:
    for field in ("depth_gt_dir", "geometry_dir", "K_path", "poses_path"):
        _require_seq_path(seq, field)
    if use_precomputed_ssm:
        _require_seq_path(seq, "ssm_dir")


def _evaluate_sequence_streaming(
    seq: SSMSequence,
    args: argparse.Namespace,
    device: torch.device,
    model: SSMRefiner,
    model_cfg: SSMRefinerConfig,
    *,
    micro_desc: str,
) -> Tuple[Dict[str, Any], int]:
    _validate_eval_sequence_contract(seq, use_precomputed_ssm=bool(args.use_precomputed_ssm))
    compute_r_warp = _should_enable_r_warp(seq, use_precomputed_ssm=bool(args.use_precomputed_ssm))

    rho_diff_scale = float(getattr(args, "rho_diff_scale", 0.1))
    rho_diff_scale_per_second = getattr(args, "rho_diff_scale_per_second", None)
    input_fps = getattr(args, "input_fps", None)
    cfg = SSMClipDatasetConfig(
        clip_len=1_000_000,
        stride=1,
        random_start=False,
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
        strict_refiner_pack=bool(args.use_precomputed_ssm),
        recompute_f_flicker_with_runtime_covis=not bool(args.use_precomputed_ssm),
        include_depth_gt=True,
        include_masks=True,
        compute_r_warp=compute_r_warp,
        r_warp_lowres_factor=model_cfg.low_res_factor,
        r_warp_downsample=args.r_warp_downsample,
        r_warp_pool_percentile=args.r_warp_percentile,
        r_warp_multiscale_pool=args.r_warp_multiscale_pool,
        use_pose_rel=bool(model_cfg.pose_conditioning_enabled),
        pose_scale_align=bool(getattr(args, "pose_scale_align", False)),
        pose_scale_align_on_external=bool(getattr(args, "pose_scale_align_on_external", False)),
        pose_scale_conf_depth_min=float(getattr(args, "pose_scale_conf_depth_min", 0.7)),
        pose_scale_covis_min=float(getattr(args, "pose_scale_covis_min", 0.7)),
        pose_scale_static_quantile=float(getattr(args, "pose_scale_static_quantile", 0.5)),
        pose_scale_min_static_pixels=int(getattr(args, "pose_scale_min_static_pixels", 128)),
        pose_scale_min=float(getattr(args, "pose_scale_min", 0.25)),
        pose_scale_max=float(getattr(args, "pose_scale_max", 4.0)),
        pose_scale_search_radius_log=float(getattr(args, "pose_scale_search_radius_log", 0.7)),
        pose_scale_num_candidates=int(getattr(args, "pose_scale_num_candidates", 9)),
    )
    dataset = SSMClipDataset(seq, cfg)
    runtime_cfg = SSMRuntimeConfig(
        state_decay=args.state_decay,
        state_decay_interval=args.state_decay_interval,
        state_reset_interval=args.state_reset_interval,
        scene_cut_rho_threshold=args.scene_cut_rho_threshold,
        scene_cut_luma_threshold=args.scene_cut_luma_threshold,
        streaming_chunk_len=args.streaming_chunk_len,
        offline_enable=bool(getattr(args, "offline_enable", False)),
        offline_window_len=int(getattr(args, "offline_window_len", 0)),
        offline_window_overlap=int(getattr(args, "offline_window_overlap", 0)),
        offline_blend_mode=str(getattr(args, "offline_blend_mode", "linear")),
    )

    chunk_len = (
        runtime_cfg.streaming_chunk_len if runtime_cfg.streaming_chunk_len > 0 else dataset.n_frames
    )
    track_curves = args.curves_out is not None
    refined_metrics = _StreamingMetrics(track_curves=track_curves)
    depthpro_metrics = _StreamingMetrics(track_curves=track_curves)
    ema_metrics = (
        _StreamingMetrics(track_curves=track_curves) if 0.0 < args.ema_alpha < 1.0 else None
    )
    ema_prev = None

    prev_pose = None
    prev_depth_ref = None
    prev_g_y = None
    state: Optional[Sequence[object]] = None
    frame_idx = 0

    model.eval()
    with tqdm(
        total=dataset.n_frames,
        desc=f"{micro_desc} [frames]",
        position=1,
        leave=False,
        unit="fr",
        dynamic_ncols=True,
    ) as micro_pbar:
        with torch.no_grad():
            while frame_idx < dataset.n_frames:
                start_idx = frame_idx
                end_idx = min(frame_idx + chunk_len, dataset.n_frames)
                end_idx = next_boundary(frame_idx, end_idx, runtime_cfg.state_decay_interval)
                end_idx = next_boundary(frame_idx, end_idx, runtime_cfg.state_reset_interval)

                batch = _load_chunk(dataset, start=frame_idx, end=end_idx)
                batch = {
                    k: (v.unsqueeze(0) if isinstance(v, torch.Tensor) else v)
                    for k, v in batch.items()
                }
                chunk_hit_scene_cut = False
                loaded_len = int(batch["rho_pro"].shape[1])
                if (
                    runtime_cfg.scene_cut_rho_threshold > 0.0
                    or runtime_cfg.scene_cut_luma_threshold > 0.0
                ):
                    luma = _batch_luma_for_scene_cut(batch)
                    cut_boundaries = compute_scene_cut_boundaries(
                        rho_pro=batch["rho_pro"],
                        luma=luma,
                        rho_threshold=float(runtime_cfg.scene_cut_rho_threshold),
                        luma_threshold=float(runtime_cfg.scene_cut_luma_threshold),
                        base_frame_idx=frame_idx,
                    )
                    cut_boundary = next(
                        (
                            int(boundary)
                            for boundary in cut_boundaries
                            if frame_idx < int(boundary) <= end_idx
                        ),
                        None,
                    )
                    if cut_boundary is not None:
                        chunk_hit_scene_cut = True
                        if cut_boundary < end_idx:
                            cut_len = int(cut_boundary - frame_idx)
                            batch = _truncate_batch_time(batch, length=cut_len, total=loaded_len)
                            end_idx = cut_boundary

                inputs = build_inputs_from_batch(batch)
                inputs_gpu = _move_inputs_to_device(inputs, device)
                if state is None:
                    state = _init_streaming_state(model, inputs_gpu)

                out, state = model.forward_streaming(inputs_gpu, state)
                rho_chunk = out.rho_final.detach().cpu()

                chunk_rho_pro = batch["rho_pro"]
                if chunk_rho_pro.dim() == 5:
                    chunk_rho_pro = chunk_rho_pro[:, :, 0]

                depth_gt = batch.get("depth_gt")
                rho_gt = None
                if depth_gt is not None:
                    rho_gt = torch.zeros_like(depth_gt)
                    valid = depth_gt > 0
                    rho_gt[valid] = 1.0 / (depth_gt[valid] + 1e-8)

                mask = batch.get("m_gt")
                rgb = batch.get("rgb")
                poses = batch.get("poses")
                K = batch.get("K")
                m_covis_prev = batch.get("m_covis_prev")
                g_y = _grad_mag(_luma_from_rgb(rgb)) if rgb is not None else None

                refined_metrics.update(
                    rho_chunk,
                    rho_gt=rho_gt,
                    mask=mask,
                    rgb=rgb,
                    g_y=g_y,
                    prev_g_y=prev_g_y,
                    poses=poses,
                    K=K,
                    depth_ref=depth_gt,
                    m_covis_prev=m_covis_prev,
                    prev_pose=prev_pose,
                    prev_depth_ref=prev_depth_ref,
                )
                depthpro_metrics.update(
                    chunk_rho_pro,
                    rho_gt=rho_gt,
                    mask=mask,
                    rgb=rgb,
                    g_y=g_y,
                    prev_g_y=prev_g_y,
                    poses=poses,
                    K=K,
                    depth_ref=depth_gt,
                    m_covis_prev=m_covis_prev,
                    prev_pose=prev_pose,
                    prev_depth_ref=prev_depth_ref,
                )
                if ema_metrics is not None:
                    rho_ema, ema_prev = _ema_chunk(chunk_rho_pro, args.ema_alpha, ema_prev)
                    ema_metrics.update(
                        rho_ema,
                        rho_gt=rho_gt,
                        mask=mask,
                        rgb=rgb,
                        g_y=g_y,
                        prev_g_y=prev_g_y,
                        poses=poses,
                        K=K,
                        depth_ref=depth_gt,
                        m_covis_prev=m_covis_prev,
                        prev_pose=prev_pose,
                        prev_depth_ref=prev_depth_ref,
                    )

                prev_pose = poses[:, -1] if poses is not None else None
                prev_depth_ref = depth_gt[:, -1] if depth_gt is not None else None
                prev_g_y = g_y[:, -1] if g_y is not None else None

                frame_idx = end_idx
                micro_pbar.update(frame_idx - start_idx)
                hit_reset = (
                    runtime_cfg.state_reset_interval > 0
                    and frame_idx % runtime_cfg.state_reset_interval == 0
                )
                hit_scene_cut = chunk_hit_scene_cut
                if hit_reset or hit_scene_cut:
                    state = _init_streaming_state(model, inputs_gpu)
                    prev_pose = None
                    prev_depth_ref = None
                    prev_g_y = None
                    refined_metrics.reset_temporal_context()
                    depthpro_metrics.reset_temporal_context()
                    if ema_metrics is not None:
                        ema_metrics.reset_temporal_context()
                        ema_prev = None
                elif (
                    runtime_cfg.state_decay_interval > 0
                    and frame_idx % runtime_cfg.state_decay_interval == 0
                ):
                    decay_streaming_state(state, runtime_cfg.state_decay)

    metrics_refined = refined_metrics.finalize()
    metrics_depthpro = depthpro_metrics.finalize()
    metrics_ema = ema_metrics.finalize() if ema_metrics is not None else None

    refined_out = _metrics_to_floats(metrics_refined)
    payload: Dict[str, Any] = {
        "sequence": seq.name,
        "metrics": {
            "refined": refined_out,
            "depthpro": _metrics_to_floats(metrics_depthpro),
        },
        "improvement_over_depthpro": {
            key: _metrics_to_floats(metrics_depthpro)[key] - refined_out[key]
            for key in refined_out
            if key in _metrics_to_floats(metrics_depthpro)
        },
        "frames": int(dataset.n_frames),
    }
    if metrics_ema is not None:
        payload["metrics"]["ema_rho_pro"] = _metrics_to_floats(metrics_ema)

    if args.curves_out:
        curves: Dict[str, np.ndarray | torch.Tensor] = {"frame_index": np.arange(dataset.n_frames)}
        curves.update(refined_metrics.finalize_curves("refined"))
        curves.update(depthpro_metrics.finalize_curves("depthpro"))
        if ema_metrics is not None:
            curves.update(ema_metrics.finalize_curves("ema"))
        curves_out: Dict[str, np.ndarray] = {
            k: (v.detach().cpu().numpy() if torch.is_tensor(v) else np.asarray(v))
            for k, v in curves.items()
        }
        args.curves_out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.curves_out, **cast(Dict[str, Any], curves_out))
        print(f"Wrote per-frame curves to {args.curves_out}")

    return payload, int(dataset.n_frames)


def _evaluate_sequence(
    seq: SSMSequence,
    args: argparse.Namespace,
    device: torch.device,
    model: SSMRefiner,
    model_cfg: SSMRefinerConfig,
    *,
    seq_idx: int,
    seq_total: int,
) -> Tuple[Dict[str, Any], int]:
    micro_desc = f"Seq {seq_idx}/{seq_total}: {seq.name}"
    if args.streaming:
        return _evaluate_sequence_streaming(
            seq,
            args,
            device,
            model,
            model_cfg,
            micro_desc=micro_desc,
        )

    _validate_eval_sequence_contract(seq, use_precomputed_ssm=bool(args.use_precomputed_ssm))
    compute_r_warp = _should_enable_r_warp(seq, use_precomputed_ssm=bool(args.use_precomputed_ssm))

    rho_diff_scale = float(getattr(args, "rho_diff_scale", 0.1))
    rho_diff_scale_per_second = getattr(args, "rho_diff_scale_per_second", None)
    input_fps = getattr(args, "input_fps", None)
    cfg = SSMClipDatasetConfig(
        clip_len=1_000_000,
        stride=1,
        random_start=False,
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
        strict_refiner_pack=bool(args.use_precomputed_ssm),
        recompute_f_flicker_with_runtime_covis=not bool(args.use_precomputed_ssm),
        include_depth_gt=True,
        include_masks=True,
        compute_r_warp=compute_r_warp,
        r_warp_lowres_factor=model_cfg.low_res_factor,
        r_warp_downsample=args.r_warp_downsample,
        r_warp_pool_percentile=args.r_warp_percentile,
        r_warp_multiscale_pool=args.r_warp_multiscale_pool,
        use_pose_rel=bool(model_cfg.pose_conditioning_enabled),
        pose_scale_align=bool(getattr(args, "pose_scale_align", False)),
        pose_scale_align_on_external=bool(getattr(args, "pose_scale_align_on_external", False)),
        pose_scale_conf_depth_min=float(getattr(args, "pose_scale_conf_depth_min", 0.7)),
        pose_scale_covis_min=float(getattr(args, "pose_scale_covis_min", 0.7)),
        pose_scale_static_quantile=float(getattr(args, "pose_scale_static_quantile", 0.5)),
        pose_scale_min_static_pixels=int(getattr(args, "pose_scale_min_static_pixels", 128)),
        pose_scale_min=float(getattr(args, "pose_scale_min", 0.25)),
        pose_scale_max=float(getattr(args, "pose_scale_max", 4.0)),
        pose_scale_search_radius_log=float(getattr(args, "pose_scale_search_radius_log", 0.7)),
        pose_scale_num_candidates=int(getattr(args, "pose_scale_num_candidates", 9)),
    )
    dataset = SSMClipDataset(seq, cfg)
    micro_steps = 5 + int(args.curves_out is not None)
    micro_pbar = tqdm(
        total=micro_steps,
        desc=f"{micro_desc} [steps]",
        position=1,
        leave=False,
        unit="step",
        dynamic_ncols=True,
    )
    batch: Dict[str, Any] = {}
    try:
        batch = dataset[0]
        micro_pbar.update(1)
        if not batch:
            raise RuntimeError(f"Empty clip for sequence {seq.name}")
        batch = {
            k: (v.unsqueeze(0) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()
        }
        runtime_cfg = SSMRuntimeConfig(
            state_decay=args.state_decay,
            state_decay_interval=args.state_decay_interval,
            state_reset_interval=args.state_reset_interval,
            scene_cut_rho_threshold=args.scene_cut_rho_threshold,
            scene_cut_luma_threshold=args.scene_cut_luma_threshold,
            streaming_chunk_len=args.streaming_chunk_len,
            offline_enable=bool(getattr(args, "offline_enable", False)),
            offline_window_len=int(getattr(args, "offline_window_len", 0)),
            offline_window_overlap=int(getattr(args, "offline_window_overlap", 0)),
            offline_blend_mode=str(getattr(args, "offline_blend_mode", "linear")),
        )
        batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        inputs = build_inputs_from_batch(batch)
        micro_pbar.update(1)
        rho_final, _ = refine_sequence(model, inputs, runtime_cfg)
        micro_pbar.update(1)

        depth_gt = batch.get("depth_gt")
        rho_gt = None
        if depth_gt is not None:
            rho_gt = torch.zeros_like(depth_gt)
            valid = depth_gt > 0
            rho_gt[valid] = 1.0 / (depth_gt[valid] + 1e-8)

        metrics_refined = compute_metrics(
            rho_pred=rho_final,
            rho_gt=rho_gt,
            mask=batch.get("m_gt"),
            rgb=batch.get("rgb"),
            poses=batch.get("poses"),
            K=batch.get("K"),
            depth_ref=depth_gt,
            m_covis_prev=batch.get("m_covis_prev"),
        )

        rho_pro = batch["rho_pro"]
        if rho_pro.dim() == 5:
            rho_pro = rho_pro[:, :, 0]
        metrics_depthpro = compute_metrics(
            rho_pred=rho_pro,
            rho_gt=rho_gt,
            mask=batch.get("m_gt"),
            rgb=batch.get("rgb"),
            poses=batch.get("poses"),
            K=batch.get("K"),
            depth_ref=depth_gt,
            m_covis_prev=batch.get("m_covis_prev"),
        )

        metrics_ema = None
        rho_ema = None
        if 0.0 < args.ema_alpha < 1.0:
            rho_ema = temporal_ema(rho_pro, args.ema_alpha)
            metrics_ema = compute_metrics(
                rho_pred=rho_ema,
                rho_gt=rho_gt,
                mask=batch.get("m_gt"),
                rgb=batch.get("rgb"),
                poses=batch.get("poses"),
                K=batch.get("K"),
                depth_ref=depth_gt,
                m_covis_prev=batch.get("m_covis_prev"),
            )
        poses = batch.get("poses")
        K = batch.get("K")
        if poses is None or K is None:
            raise ValueError("Locked geometry-aware baseline requires poses and K.")
        rho_geometry = geometry_aware_robust_filter(
            rho_pro,
            poses,
            K,
            support_prev=batch.get("support_prev", batch.get("m_covis_prev")),
            support_next=batch.get("support_next", batch.get("m_covis_next")),
            neighbor_weight=float(args.geometry_filter_neighbor_weight),
            residual_scale_log=float(args.geometry_filter_residual_scale_log),
        )
        metrics_geometry = compute_metrics(
            rho_pred=rho_geometry,
            rho_gt=rho_gt,
            mask=batch.get("m_gt"),
            rgb=batch.get("rgb"),
            poses=poses,
            K=K,
            depth_ref=depth_gt,
            m_covis_prev=batch.get("m_covis_prev"),
        )
        micro_pbar.update(1)

        refined_out = _metrics_to_floats(metrics_refined)
        payload: Dict[str, Any] = {
            "sequence": seq.name,
            "metrics": {
                "refiner_ssm": refined_out,
                "raw_depth_pro": _metrics_to_floats(metrics_depthpro),
                "geometry_aware_robust": _metrics_to_floats(metrics_geometry),
            },
            "improvement_over_depthpro": {
                key: _metrics_to_floats(metrics_depthpro)[key] - refined_out[key]
                for key in refined_out
                if key in _metrics_to_floats(metrics_depthpro)
            },
            "frames": int(dataset.n_frames),
        }
        if metrics_ema is not None:
            payload["metrics"]["simple_ema"] = _metrics_to_floats(metrics_ema)
        micro_pbar.update(1)

        if args.curves_out:
            curves: Dict[str, np.ndarray | torch.Tensor] = {
                "frame_index": np.arange(rho_final.shape[1])
            }
            curves.update(
                _collect_curves(
                    "refined",
                    rho_final,
                    rho_gt=rho_gt,
                    mask=batch.get("m_gt"),
                    rgb=batch.get("rgb"),
                    poses=batch.get("poses"),
                    K=batch.get("K"),
                    depth_ref=depth_gt,
                    m_covis_prev=batch.get("m_covis_prev"),
                )
            )
            curves.update(
                _collect_curves(
                    "depthpro",
                    rho_pro,
                    rho_gt=rho_gt,
                    mask=batch.get("m_gt"),
                    rgb=batch.get("rgb"),
                    poses=batch.get("poses"),
                    K=batch.get("K"),
                    depth_ref=depth_gt,
                    m_covis_prev=batch.get("m_covis_prev"),
                )
            )
            if rho_ema is not None:
                curves.update(
                    _collect_curves(
                        "ema",
                        rho_ema,
                        rho_gt=rho_gt,
                        mask=batch.get("m_gt"),
                        rgb=batch.get("rgb"),
                        poses=batch.get("poses"),
                        K=batch.get("K"),
                        depth_ref=depth_gt,
                        m_covis_prev=batch.get("m_covis_prev"),
                    )
                )
            curves.update(
                _collect_curves(
                    "geometry_aware_robust",
                    rho_geometry,
                    rho_gt=rho_gt,
                    mask=batch.get("m_gt"),
                    rgb=batch.get("rgb"),
                    poses=poses,
                    K=K,
                    depth_ref=depth_gt,
                    m_covis_prev=batch.get("m_covis_prev"),
                )
            )
            curves_out: Dict[str, np.ndarray] = {
                k: (v.detach().cpu().numpy() if torch.is_tensor(v) else np.asarray(v))
                for k, v in curves.items()
            }
            args.curves_out.parent.mkdir(parents=True, exist_ok=True)
            np.savez(args.curves_out, **cast(Dict[str, Any], curves_out))
            print(f"Wrote per-frame curves to {args.curves_out}")
            micro_pbar.update(1)

        return payload, int(dataset.n_frames)
    finally:
        micro_pbar.close()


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
    validate_state_controls(
        state_decay=float(args.state_decay),
        state_decay_interval=int(args.state_decay_interval),
        state_reset_interval=int(args.state_reset_interval),
        scene_cut_rho_threshold=float(args.scene_cut_rho_threshold),
        scene_cut_luma_threshold=float(args.scene_cut_luma_threshold),
    )
    if args.checkpoint is None:
        raise SystemExit("Provide --checkpoint (or set checkpoint in --config).")
    args.checkpoint = _resolve_checkpoint(args.checkpoint)
    if args.manifest is None:
        raise SystemExit("Provide --manifest (or set manifest in --config).")
    if args.curves_out:
        preview = _load_manifest(args.manifest)
        if len(preview) != 1:
            raise SystemExit("--curves-out requires a manifest with exactly one sequence.")

    device = _resolve_cuda_device(args.device)
    ckpt = _safe_load_checkpoint(args.checkpoint)
    model_cfg = _model_config_from_checkpoint(
        ckpt,
        c_final_floor=(None if args.c_final_floor is None else float(args.c_final_floor)),
    )
    model = SSMRefiner(model_cfg).to(device)
    load_result = model.load_state_dict(ckpt["model"], strict=False)
    if load_result.missing_keys or load_result.unexpected_keys:
        raise RuntimeError(
            "Checkpoint/model parameter mismatch after config restore: "
            f"missing={load_result.missing_keys[:8]}, "
            f"unexpected={load_result.unexpected_keys[:8]}"
        )
    model.eval()

    sequences: List[Tuple[SSMSequence, Optional[str]]] = []
    for entry in _load_manifest(args.manifest):
        sequences.append((_sequence_from_entry(entry), entry.get("dataset")))

    per_seq: List[Dict[str, Any]] = []
    weights: List[float] = []
    with tqdm(
        list(enumerate(sequences, start=1)),
        total=len(sequences),
        desc="Evaluating sequences",
        position=0,
        dynamic_ncols=True,
    ) as macro_pbar:
        for seq_idx, (seq, dataset) in macro_pbar:
            macro_pbar.set_postfix_str(seq.name)
            payload, frames = _evaluate_sequence(
                seq,
                args,
                device,
                model,
                model_cfg,
                seq_idx=seq_idx,
                seq_total=len(sequences),
            )
            if dataset:
                payload["dataset"] = dataset
            per_seq.append(payload)
            weights.append(float(frames) if args.weight_by == "frames" else 1.0)

    summary: Dict[str, Dict[str, float]] = {}
    if per_seq:
        keys = set()
        for item in per_seq:
            keys.update(item["metrics"].keys())
        for group in keys:
            metrics_list = []
            for item in per_seq:
                if group in item["metrics"]:
                    metrics_list.append(item["metrics"][group])
                else:
                    metrics_list.append(None)
            group_summary: Dict[str, float] = {}
            metric_keys = set()
            for metrics in metrics_list:
                if isinstance(metrics, dict):
                    metric_keys.update(metrics.keys())
            for key in metric_keys:
                accum = 0.0
                denom = 0.0
                for metrics, weight in zip(metrics_list, weights):
                    if not isinstance(metrics, dict) or key not in metrics:
                        continue
                    accum += float(metrics[key]) * weight
                    denom += weight
                if denom > 0:
                    group_summary[key] = accum / denom
            if group_summary:
                summary[group] = group_summary

    out_path = args.out or (args.out_dir / "metrics.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "checkpoint": str(args.checkpoint),
        "manifest": str(args.manifest) if args.manifest else None,
        "use_precomputed_ssm": bool(args.use_precomputed_ssm),
        "confidence_subdir": str(args.confidence_subdir),
        "covis_sharp_beta": float(args.covis_sharp_beta),
        "prefer_precomputed_covis_sharp": bool(args.prefer_precomputed_covis_sharp),
        "streaming": bool(args.streaming),
        "device": str(device),
        "runtime": {
            "state_decay": args.state_decay,
            "state_decay_interval": args.state_decay_interval,
            "state_decay_interval_seconds": getattr(args, "state_decay_interval_seconds", None),
            "state_reset_interval": args.state_reset_interval,
            "state_reset_interval_seconds": getattr(args, "state_reset_interval_seconds", None),
            "reference_fps": getattr(args, "reference_fps", None),
            "scene_cut_rho_threshold": args.scene_cut_rho_threshold,
            "scene_cut_luma_threshold": args.scene_cut_luma_threshold,
            "streaming_chunk_len": args.streaming_chunk_len,
            "offline_enable": bool(getattr(args, "offline_enable", False)),
            "offline_window_len": int(getattr(args, "offline_window_len", 0)),
            "offline_window_overlap": int(getattr(args, "offline_window_overlap", 0)),
            "offline_blend_mode": str(getattr(args, "offline_blend_mode", "linear")),
        },
        "model": {
            "c_final_floor": float(model_cfg.c_final_floor),
        },
        "baselines": {
            "ema_alpha": args.ema_alpha,
            "geometry_filter_neighbor_weight": args.geometry_filter_neighbor_weight,
            "geometry_filter_residual_scale_log": args.geometry_filter_residual_scale_log,
        },
        "metric_contract": {
            "stereo_baseline_m": 0.065,
            "depth_boundary_log_gradient_threshold": 0.05,
            "depth_boundary_tolerance_px": 1,
        },
        "summary": summary,
    }
    if args.manifest:
        payload["sequences"] = per_seq
    else:
        payload["sequence"] = per_seq[0]["sequence"] if per_seq else None
        payload["metrics"] = per_seq[0]["metrics"] if per_seq else None
        payload["improvement_over_depthpro"] = (
            per_seq[0].get("improvement_over_depthpro") if per_seq else None
        )

    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True))
    print(f"Wrote metrics to {out_path}")
    if args.per_seq_out:
        args.per_seq_out.parent.mkdir(parents=True, exist_ok=True)
        args.per_seq_out.write_text(json.dumps(per_seq, indent=2, sort_keys=True))
        print(f"Wrote per-sequence metrics to {args.per_seq_out}")


if __name__ == "__main__":
    main()
