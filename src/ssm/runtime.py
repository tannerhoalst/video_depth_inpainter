from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional, Sequence, Tuple

import torch
from torch import Tensor

from .model import SSMInputs
from .streaming_common import (
    apply_keyframe_anchoring,
    compute_scene_cut_boundaries,
    decay_streaming_state,
    next_boundary,
    validate_state_controls,
)


@dataclass
class SSMRuntimeConfig:
    keyframe_interval: int = 120
    keyframe_weight: float = 0.8
    use_keyframe_weight_floor: bool = False
    state_reset_on_keyframe: bool = False
    state_decay: float = 0.05
    state_decay_interval: int = 256
    state_reset_interval: int = 0
    scene_cut_rho_threshold: float = 0.0
    scene_cut_luma_threshold: float = 0.0
    streaming_chunk_len: int = 0


def refine_sequence(
    model: Any,
    inputs: SSMInputs,
    cfg: SSMRuntimeConfig,
    *,
    c_final: Optional[Tensor] = None,
    ssm_state: Optional[Sequence[Any]] = None,
    start_frame_idx: int = 0,
) -> Tuple[Tensor, Optional[Sequence[Any]]]:
    return refine_sequence_streaming(
        model,
        inputs,
        cfg,
        c_final=c_final,
        ssm_state=ssm_state,
        start_frame_idx=start_frame_idx,
    )


def _low_res_shape(model: Any, inputs: SSMInputs) -> Tuple[int, int]:
    rho_pro = inputs.rho_pro
    height, width = rho_pro.shape[-2:]
    height_low = max(1, math.ceil(height / model.config.low_res_factor))
    width_low = max(1, math.ceil(width / model.config.low_res_factor))
    return height_low, width_low


def _init_streaming_state(
    model: Any,
    inputs: SSMInputs,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> Sequence[Any]:
    low_res_shape = _low_res_shape(model, inputs)
    batch_size = inputs.rho_pro.shape[0]
    return model.init_ssm_state(batch_size, low_res_shape, device=device, dtype=dtype)


def _flatten_temporal_input(name: str, x: Tensor) -> Tensor:
    if x.dim() == 5:
        if x.shape[2] != 1:
            raise ValueError(
                f"{name} must have exactly one channel when 5D, got shape {tuple(x.shape)}."
            )
        return x[:, :, 0]
    if x.dim() != 4:
        raise ValueError(f"{name} must be shaped (B,T,H,W) or (B,T,1,H,W); got {tuple(x.shape)}.")
    return x


def _validate_time_axis(name: str, x: Tensor, expected_time: int) -> None:
    if x.shape[1] != expected_time:
        raise ValueError(
            f"{name} time dimension mismatch: expected {expected_time}, got {x.shape[1]}."
        )


def _resolve_conf_covis_sharp_for_gating(inputs: SSMInputs) -> Tensor:
    return _flatten_temporal_input("conf_covis_sharp", inputs.conf_covis_sharp)


def _compute_c_final_from_inputs(model: Any, inputs: SSMInputs, time: int) -> Tensor:
    conf_depth = _flatten_temporal_input("conf_depth", inputs.conf_depth)
    conf_covis_sharp = _resolve_conf_covis_sharp_for_gating(inputs)
    _validate_time_axis("conf_depth", conf_depth, time)
    _validate_time_axis("conf_covis_sharp", conf_covis_sharp, time)
    c_final = torch.clamp(conf_depth * conf_covis_sharp, 0.0, 1.0)
    if model.config.c_final_floor > 0.0:
        c_floor = max(0.0, min(1.0, float(model.config.c_final_floor)))
        c_final = torch.clamp(c_final, min=c_floor, max=1.0)
    return c_final


def _resolve_luma_for_scene_cut(inputs: SSMInputs) -> Optional[Tensor]:
    if inputs.luma is not None:
        return _flatten_temporal_input("luma", inputs.luma)
    if inputs.rgb is None:
        return None
    rgb = inputs.rgb
    if rgb.dim() != 5 or rgb.shape[2] != 3:
        raise ValueError("rgb must be shaped (B,T,3,H,W) when computing scene-cut luma deltas.")
    rgb = rgb.to(dtype=torch.float32)
    luma = 0.2989 * rgb[:, :, 0] + 0.5870 * rgb[:, :, 1] + 0.1140 * rgb[:, :, 2]
    return luma


def refine_sequence_streaming(
    model: Any,
    inputs: SSMInputs,
    cfg: SSMRuntimeConfig,
    *,
    c_final: Optional[Tensor] = None,
    ssm_state: Optional[Sequence[Any]] = None,
    start_frame_idx: int = 0,
) -> Tuple[Tensor, Optional[Sequence[Any]]]:
    validate_state_controls(
        state_decay=cfg.state_decay,
        state_decay_interval=cfg.state_decay_interval,
        state_reset_interval=cfg.state_reset_interval,
        keyframe_interval=cfg.keyframe_interval,
        scene_cut_rho_threshold=cfg.scene_cut_rho_threshold,
        scene_cut_luma_threshold=cfg.scene_cut_luma_threshold,
    )
    was_training = model.training
    model.eval()
    try:
        rho_pro = _flatten_temporal_input("rho_pro", inputs.rho_pro)
        time = rho_pro.shape[1]
        if ssm_state is None:
            ssm_state = _init_streaming_state(
                model,
                inputs,
                device=rho_pro.device,
                dtype=rho_pro.dtype,
            )
        if time == 0:
            return rho_pro[:, :0], ssm_state

        c_final_expected = _compute_c_final_from_inputs(model, inputs, time)
        if c_final is None:
            c_final = c_final_expected
        else:
            c_final = _flatten_temporal_input("c_final", c_final)
            _validate_time_axis("c_final", c_final, time)
            c_final = torch.clamp(c_final, 0.0, 1.0)
            max_abs = float((c_final - c_final_expected).abs().max().item())
            if max_abs > 1e-5:
                raise ValueError(
                    "Provided c_final does not match conf_depth*conf_covis_sharp "
                    f"after runtime clamps (max_abs_diff={max_abs:.3e})."
                )
            c_final = c_final_expected

        outputs = []
        chunk_len = cfg.streaming_chunk_len if cfg.streaming_chunk_len > 0 else time
        base_frame_idx = int(start_frame_idx)
        luma_for_cut = _resolve_luma_for_scene_cut(inputs)
        if luma_for_cut is not None:
            luma_for_cut = luma_for_cut.to(device=rho_pro.device, dtype=rho_pro.dtype)
            _validate_time_axis("luma", luma_for_cut, time)
        scene_cut_boundaries = compute_scene_cut_boundaries(
            rho_pro=rho_pro,
            luma=luma_for_cut,
            rho_threshold=float(cfg.scene_cut_rho_threshold),
            luma_threshold=float(cfg.scene_cut_luma_threshold),
            base_frame_idx=base_frame_idx,
        )
        scene_cut_ptr = 0
        with torch.no_grad():
            cursor = 0
            while cursor < time:
                global_start = base_frame_idx + cursor
                global_end = min(base_frame_idx + time, global_start + chunk_len)
                global_end = next_boundary(global_start, global_end, cfg.state_decay_interval)
                global_end = next_boundary(global_start, global_end, cfg.state_reset_interval)
                global_end = next_boundary(global_start, global_end, cfg.keyframe_interval)
                while (
                    scene_cut_ptr < len(scene_cut_boundaries)
                    and scene_cut_boundaries[scene_cut_ptr] <= global_start
                ):
                    scene_cut_ptr += 1
                if scene_cut_ptr < len(scene_cut_boundaries):
                    cut_boundary = scene_cut_boundaries[scene_cut_ptr]
                    if cut_boundary < global_end:
                        global_end = cut_boundary
                end_idx = global_end - base_frame_idx
                chunk_inputs = inputs.slice_time(cursor, end_idx)
                out, ssm_state = model.forward_streaming(chunk_inputs, ssm_state)
                rho_chunk = out.rho_final
                if cfg.keyframe_interval > 0:
                    c_chunk = c_final[:, cursor:end_idx]
                    rho_chunk = apply_keyframe_anchoring(
                        rho_pred=rho_chunk,
                        rho_ref=rho_pro[:, cursor:end_idx],
                        c_final=c_chunk,
                        chunk_start_idx=global_start,
                        keyframe_interval=cfg.keyframe_interval,
                        keyframe_weight=cfg.keyframe_weight,
                        use_keyframe_weight_floor=cfg.use_keyframe_weight_floor,
                    )
                outputs.append(rho_chunk)
                hit_reset = (
                    cfg.state_reset_interval > 0
                    and global_end % cfg.state_reset_interval == 0
                )
                hit_scene_cut = (
                    scene_cut_ptr < len(scene_cut_boundaries)
                    and global_end == scene_cut_boundaries[scene_cut_ptr]
                )
                hit_keyframe = (
                    cfg.state_reset_on_keyframe
                    and cfg.keyframe_interval > 0
                    and global_end % cfg.keyframe_interval == 0
                )
                if hit_reset or hit_keyframe or hit_scene_cut:
                    ssm_state = _init_streaming_state(
                        model, inputs, device=rho_pro.device, dtype=rho_pro.dtype
                    )
                    if hit_scene_cut:
                        scene_cut_ptr += 1
                elif (
                    cfg.state_decay_interval > 0
                    and cfg.state_decay > 0.0
                    and global_end % cfg.state_decay_interval == 0
                ):
                    decay_streaming_state(ssm_state, cfg.state_decay)
                cursor = end_idx
        return torch.cat(outputs, dim=1), ssm_state
    finally:
        if was_training:
            model.train()


__all__ = ["SSMRuntimeConfig", "refine_sequence", "refine_sequence_streaming"]
