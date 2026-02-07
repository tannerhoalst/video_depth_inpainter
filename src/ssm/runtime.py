from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Optional, Sequence, Tuple

import torch
from torch import Tensor

from .model import SSMInputs, SSMRefiner


@dataclass
class SSMRuntimeConfig:
    keyframe_interval: int = 120
    keyframe_weight: float = 0.8
    use_keyframe_weight_floor: bool = False
    state_decay: float = 0.05
    state_decay_interval: int = 256
    state_reset_interval: int = 0
    streaming_chunk_len: int = 0


def _keyframe_mix_weight(
    cfg: SSMRuntimeConfig,
    rho_ref: Tensor,
    c_value: Optional[Tensor],
) -> Tensor:
    base = max(0.0, min(1.0, float(cfg.keyframe_weight)))
    if c_value is None:
        return torch.full_like(rho_ref, base)
    c = c_value.clamp(0.0, 1.0)
    if cfg.use_keyframe_weight_floor:
        w = base + (1.0 - base) * c
    else:
        w = base * c
    return w


def refine_sequence(
    model: SSMRefiner,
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


def _low_res_shape(model: SSMRefiner, inputs: SSMInputs) -> Tuple[int, int]:
    rho_pro = inputs.rho_pro
    height, width = rho_pro.shape[-2:]
    height_low = max(1, math.ceil(height / model.config.low_res_factor))
    width_low = max(1, math.ceil(width / model.config.low_res_factor))
    return height_low, width_low


def _init_streaming_state(
    model: SSMRefiner,
    inputs: SSMInputs,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> Sequence[Any]:
    low_res_shape = _low_res_shape(model, inputs)
    batch_size = inputs.rho_pro.shape[0]
    return model.init_ssm_state(batch_size, low_res_shape, device=device, dtype=dtype)


def _apply_state_decay(value: object, factor: float) -> None:
    if isinstance(value, torch.Tensor):
        value.mul_(factor)
    elif isinstance(value, dict):
        for v in value.values():
            _apply_state_decay(v, factor)
    elif isinstance(value, (list, tuple)):
        for v in value:
            _apply_state_decay(v, factor)


def _decay_streaming_state(state: Optional[Sequence[Any]], decay: float) -> None:
    if decay <= 0.0:
        return
    if state is None:
        return
    _apply_state_decay(state, 1.0 - decay)


def _next_boundary(start: int, end: int, interval: int) -> int:
    if interval <= 0:
        return end
    next_idx = ((start // interval) + 1) * interval
    return min(end, next_idx)


def refine_sequence_streaming(
    model: SSMRefiner,
    inputs: SSMInputs,
    cfg: SSMRuntimeConfig,
    *,
    c_final: Optional[Tensor] = None,
    ssm_state: Optional[Sequence[Any]] = None,
    start_frame_idx: int = 0,
) -> Tuple[Tensor, Optional[Sequence[Any]]]:
    if cfg.keyframe_interval < 0:
        raise ValueError("keyframe_interval must be >= 0.")
    if cfg.state_decay_interval < 0:
        raise ValueError("state_decay_interval must be >= 0.")
    if cfg.state_reset_interval < 0:
        raise ValueError("state_reset_interval must be >= 0.")
    if not (0.0 <= cfg.state_decay <= 1.0):
        raise ValueError("state_decay must be in [0, 1].")
    was_training = model.training
    model.eval()
    rho_pro = inputs.rho_pro
    if rho_pro.dim() == 5:
        rho_pro = rho_pro[:, :, 0]
    if c_final is None:
        conf_depth = inputs.conf_depth
        conf_covis = inputs.conf_covis
        if conf_depth.dim() == 5:
            conf_depth = conf_depth[:, :, 0]
        if conf_covis.dim() == 5:
            conf_covis = conf_covis[:, :, 0]
        c_final = conf_depth * conf_covis
    elif c_final.dim() == 5:
        c_final = c_final[:, :, 0]
    c_final = torch.clamp(c_final, 0.0, 1.0)
    if model.config.c_final_floor > 0.0:
        c_floor = max(0.0, min(1.0, float(model.config.c_final_floor)))
        c_final = torch.clamp(c_final, min=c_floor, max=1.0)

    time = rho_pro.shape[1]
    if ssm_state is None:
        ssm_state = _init_streaming_state(
            model, inputs, device=rho_pro.device, dtype=rho_pro.dtype
        )

    try:
        outputs = []
        chunk_len = cfg.streaming_chunk_len if cfg.streaming_chunk_len > 0 else time
        cursor = 0
        global_frame_idx = int(start_frame_idx)
        with torch.no_grad():
            while cursor < time:
                global_start = global_frame_idx
                global_end = min(global_start + chunk_len, int(start_frame_idx) + time)
                global_end = _next_boundary(global_start, global_end, cfg.state_decay_interval)
                global_end = _next_boundary(global_start, global_end, cfg.state_reset_interval)
                end_idx = global_end - int(start_frame_idx)
                chunk_inputs = inputs.slice_time(cursor, end_idx)
                out, ssm_state = model.forward_streaming(chunk_inputs, ssm_state)
                rho_chunk = out.rho_final
                if cfg.keyframe_interval > 0:
                    first_k = (
                        (global_start + cfg.keyframe_interval - 1) // cfg.keyframe_interval
                    ) * cfg.keyframe_interval
                    for k in range(first_k, global_end, cfg.keyframe_interval):
                        rel = k - global_start
                        k_local = k - int(start_frame_idx)
                        c_value = c_final[:, k_local] if c_final is not None else None
                        w = _keyframe_mix_weight(cfg, rho_chunk[:, rel], c_value)
                        rho_chunk[:, rel] = rho_chunk[:, rel] * (1.0 - w) + rho_pro[:, k_local] * w
                outputs.append(rho_chunk)
                cursor = end_idx
                global_frame_idx = int(start_frame_idx) + cursor
                if cfg.state_reset_interval > 0 and global_frame_idx % cfg.state_reset_interval == 0:
                    ssm_state = _init_streaming_state(
                        model, inputs, device=rho_pro.device, dtype=rho_pro.dtype
                    )
                elif (
                    cfg.state_decay_interval > 0
                    and cfg.state_decay > 0.0
                    and global_frame_idx % cfg.state_decay_interval == 0
                ):
                    _decay_streaming_state(ssm_state, cfg.state_decay)
        return torch.cat(outputs, dim=1), ssm_state
    finally:
        if was_training:
            model.train()


__all__ = ["SSMRuntimeConfig", "refine_sequence", "refine_sequence_streaming"]
