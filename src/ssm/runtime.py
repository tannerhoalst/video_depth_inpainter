from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Optional, Sequence, Tuple

import torch
from torch import Tensor

from .model import SSMInputs, SSMRefiner
from .streaming_common import (
    decay_streaming_state,
    iter_time_segments,
    keyframe_mix_weight,
    validate_state_controls,
)


@dataclass
class SSMRuntimeConfig:
    keyframe_interval: int = 120
    keyframe_weight: float = 0.8
    use_keyframe_weight_floor: bool = False
    state_decay: float = 0.05
    state_decay_interval: int = 256
    state_reset_interval: int = 0
    streaming_chunk_len: int = 0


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


def refine_sequence_streaming(
    model: SSMRefiner,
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
    )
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
        base_frame_idx = int(start_frame_idx)
        with torch.no_grad():
            for cursor, end_idx, global_end in iter_time_segments(
                start_idx=base_frame_idx,
                time=time,
                chunk_len=chunk_len,
                state_decay_interval=cfg.state_decay_interval,
                state_reset_interval=cfg.state_reset_interval,
            ):
                global_start = base_frame_idx + cursor
                chunk_inputs = inputs.slice_time(cursor, end_idx)
                out, ssm_state = model.forward_streaming(chunk_inputs, ssm_state)
                rho_chunk = out.rho_final
                if cfg.keyframe_interval > 0:
                    first_k = (
                        (global_start + cfg.keyframe_interval - 1) // cfg.keyframe_interval
                    ) * cfg.keyframe_interval
                    for k in range(first_k, global_end, cfg.keyframe_interval):
                        rel = k - global_start
                        k_local = k - base_frame_idx
                        c_value = c_final[:, k_local] if c_final is not None else None
                        w = keyframe_mix_weight(
                            keyframe_weight=cfg.keyframe_weight,
                            use_keyframe_weight_floor=cfg.use_keyframe_weight_floor,
                            rho_ref=rho_chunk[:, rel],
                            c_value=c_value,
                        )
                        rho_chunk[:, rel] = rho_chunk[:, rel] * (1.0 - w) + rho_pro[:, k_local] * w
                outputs.append(rho_chunk)
                if cfg.state_reset_interval > 0 and global_end % cfg.state_reset_interval == 0:
                    ssm_state = _init_streaming_state(
                        model, inputs, device=rho_pro.device, dtype=rho_pro.dtype
                    )
                elif (
                    cfg.state_decay_interval > 0
                    and cfg.state_decay > 0.0
                    and global_end % cfg.state_decay_interval == 0
                ):
                    decay_streaming_state(ssm_state, cfg.state_decay)
        return torch.cat(outputs, dim=1), ssm_state
    finally:
        if was_training:
            model.train()


__all__ = ["SSMRuntimeConfig", "refine_sequence", "refine_sequence_streaming"]
