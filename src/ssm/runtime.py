from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional, Sequence, Tuple

import torch
from torch import Tensor

from .model import SSMInputs, SSMRefiner
from .streaming_common import (
    apply_keyframe_anchoring,
    decay_streaming_state,
    iter_time_segments,
    validate_state_controls,
)


@dataclass
class SSMRuntimeConfig:
    keyframe_interval: int = 120
    keyframe_weight: float = 0.8
    use_keyframe_weight_floor: bool = False
    state_reset_on_keyframe: bool = True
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


def _flatten_temporal_input(x: Tensor) -> Tensor:
    if x.dim() == 5:
        return x[:, :, 0]
    return x


def _validate_time_axis(name: str, x: Tensor, expected_time: int) -> None:
    if x.shape[1] != expected_time:
        raise ValueError(
            f"{name} time dimension mismatch: expected {expected_time}, got {x.shape[1]}."
        )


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
    try:
        rho_pro = _flatten_temporal_input(inputs.rho_pro)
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

        if c_final is None:
            conf_depth = _flatten_temporal_input(inputs.conf_depth)
            conf_covis = _flatten_temporal_input(inputs.conf_covis)
            _validate_time_axis("conf_depth", conf_depth, time)
            _validate_time_axis("conf_covis", conf_covis, time)
            c_final = conf_depth * conf_covis
        else:
            c_final = _flatten_temporal_input(c_final)
            _validate_time_axis("c_final", c_final, time)
        c_final = torch.clamp(c_final, 0.0, 1.0)
        if model.config.c_final_floor > 0.0:
            c_floor = max(0.0, min(1.0, float(model.config.c_final_floor)))
            c_final = torch.clamp(c_final, min=c_floor, max=1.0)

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
                keyframe_interval=cfg.keyframe_interval,
            ):
                global_start = base_frame_idx + cursor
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
                hit_keyframe = (
                    cfg.state_reset_on_keyframe
                    and cfg.keyframe_interval > 0
                    and global_end % cfg.keyframe_interval == 0
                )
                if hit_reset or hit_keyframe:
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
