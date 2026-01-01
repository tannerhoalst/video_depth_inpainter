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
    state_decay: float = 0.0
    state_decay_interval: int = 0
    state_reset_interval: int = 0
    streaming_chunk_len: int = 0


def refine_sequence(
    model: SSMRefiner,
    inputs: SSMInputs,
    cfg: SSMRuntimeConfig,
    *,
    c_final: Optional[Tensor] = None,
    ssm_state: Optional[Sequence[Any]] = None,
) -> Tuple[Tensor, Optional[Sequence[Any]]]:
    model.eval()
    with torch.no_grad():
        if ssm_state is not None:
            out, state = model(inputs, ssm_state=ssm_state, return_state=True)
        else:
            out = model(inputs)
            state = None

    rho_final = out.rho_final
    rho_pro = inputs.rho_pro
    if rho_pro.dim() == 5:
        rho_pro = rho_pro[:, :, 0]

    if cfg.keyframe_interval > 0:
        for k in range(0, rho_final.shape[1], cfg.keyframe_interval):
            if c_final is not None:
                w = c_final[:, k].clamp(0.0, 1.0)
            else:
                w = torch.full_like(rho_final[:, k], cfg.keyframe_weight)
            rho_final[:, k] = rho_final[:, k] * (1.0 - w) + rho_pro[:, k] * w

    return rho_final, state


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
) -> Tuple[Tensor, Optional[Sequence[Any]]]:
    model.eval()
    rho_pro = inputs.rho_pro
    if rho_pro.dim() == 5:
        rho_pro = rho_pro[:, :, 0]
    if c_final is not None and c_final.dim() == 5:
        c_final = c_final[:, :, 0]

    time = rho_pro.shape[1]
    if ssm_state is None:
        ssm_state = _init_streaming_state(
            model, inputs, device=rho_pro.device, dtype=rho_pro.dtype
        )

    outputs = []
    chunk_len = cfg.streaming_chunk_len if cfg.streaming_chunk_len > 0 else time
    frame_idx = 0
    with torch.no_grad():
        while frame_idx < time:
            end_idx = min(frame_idx + chunk_len, time)
            end_idx = _next_boundary(frame_idx, end_idx, cfg.state_decay_interval)
            end_idx = _next_boundary(frame_idx, end_idx, cfg.state_reset_interval)
            chunk_inputs = inputs.slice_time(frame_idx, end_idx)
            out, ssm_state = model.forward_streaming(chunk_inputs, ssm_state)
            rho_chunk = out.rho_final
            if cfg.keyframe_interval > 0:
                first_k = ((frame_idx + cfg.keyframe_interval - 1) // cfg.keyframe_interval) * cfg.keyframe_interval
                for k in range(first_k, end_idx, cfg.keyframe_interval):
                    rel = k - frame_idx
                    if c_final is not None:
                        w = c_final[:, k].clamp(0.0, 1.0)
                    else:
                        w = torch.full_like(rho_chunk[:, rel], cfg.keyframe_weight)
                    rho_chunk[:, rel] = rho_chunk[:, rel] * (1.0 - w) + rho_pro[:, k] * w
            outputs.append(rho_chunk)
            frame_idx = end_idx
            if cfg.state_reset_interval > 0 and frame_idx % cfg.state_reset_interval == 0:
                ssm_state = _init_streaming_state(
                    model, inputs, device=rho_pro.device, dtype=rho_pro.dtype
                )
            elif cfg.state_decay_interval > 0 and frame_idx % cfg.state_decay_interval == 0:
                _decay_streaming_state(ssm_state, cfg.state_decay)

    return torch.cat(outputs, dim=1), ssm_state


__all__ = ["SSMRuntimeConfig", "refine_sequence", "refine_sequence_streaming"]
