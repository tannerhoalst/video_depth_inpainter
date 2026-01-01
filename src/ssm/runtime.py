from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Sequence, Tuple

import torch
from torch import Tensor

from .model import SSMInputs, SSMRefiner

try:  # pragma: no cover - optional dependency via VideoMamba
    from mamba_ssm.utils.generation import InferenceParams
except ImportError as exc:  # pragma: no cover - handled at runtime
    InferenceParams = None
    _INFERENCE_ERROR = exc
else:
    _INFERENCE_ERROR = None


@dataclass
class SSMRuntimeConfig:
    keyframe_interval: int = 120
    keyframe_weight: float = 0.8
    state_decay: float = 0.0
    state_decay_interval: int = 0
    state_reset_interval: int = 0


def refine_sequence(
    model: SSMRefiner,
    inputs: SSMInputs,
    cfg: SSMRuntimeConfig,
    *,
    c_final: Optional[Tensor] = None,
    ssm_state: Optional[Sequence[Tensor]] = None,
) -> Tuple[Tensor, Optional[Sequence[Tensor]]]:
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


def _init_inference_params(model: SSMRefiner, inputs: SSMInputs, max_seqlen: int) -> "InferenceParams":
    if InferenceParams is None:
        raise ImportError("mamba_ssm is required for streaming inference.") from _INFERENCE_ERROR
    rho_pro = inputs.rho_pro
    height, width = rho_pro.shape[-2:]
    height_low = max(1, math.ceil(height / model.config.low_res_factor))
    width_low = max(1, math.ceil(width / model.config.low_res_factor))
    grid_h, grid_w = model.patchify.grid_size(height_low, width_low)
    batch_size = rho_pro.shape[0] * grid_h * grid_w
    return InferenceParams(max_seqlen=max_seqlen, max_batch_size=batch_size)


def init_inference_params(
    model: SSMRefiner, inputs: SSMInputs, max_seqlen: Optional[int] = None
) -> "InferenceParams":
    if max_seqlen is None:
        max_seqlen = inputs.rho_pro.shape[1]
    return _init_inference_params(model, inputs, max_seqlen=max_seqlen)


def _apply_state_decay(value: object, factor: float) -> None:
    if isinstance(value, torch.Tensor):
        value.mul_(factor)
    elif isinstance(value, dict):
        for v in value.values():
            _apply_state_decay(v, factor)
    elif isinstance(value, (list, tuple)):
        for v in value:
            _apply_state_decay(v, factor)


def _decay_inference_params(inference_params: "InferenceParams", decay: float) -> None:
    if decay <= 0.0:
        return
    factor = 1.0 - decay
    try:
        values = vars(inference_params).values()
    except TypeError:
        values = []
        for name in dir(inference_params):
            if name.startswith("_"):
                continue
            value = getattr(inference_params, name, None)
            if callable(value):
                continue
            values.append(value)
    for value in values:
        _apply_state_decay(value, factor)


def refine_sequence_streaming(
    model: SSMRefiner,
    inputs: SSMInputs,
    cfg: SSMRuntimeConfig,
    *,
    c_final: Optional[Tensor] = None,
    inference_params: Optional["InferenceParams"] = None,
) -> Tuple[Tensor, Optional["InferenceParams"]]:
    if InferenceParams is None:
        raise ImportError("mamba_ssm is required for streaming inference.") from _INFERENCE_ERROR
    model.eval()
    rho_pro = inputs.rho_pro
    if rho_pro.dim() == 5:
        rho_pro = rho_pro[:, :, 0]
    if c_final is not None and c_final.dim() == 5:
        c_final = c_final[:, :, 0]

    time = rho_pro.shape[1]
    if inference_params is None:
        inference_params = _init_inference_params(model, inputs, max_seqlen=time)

    outputs = []
    with torch.no_grad():
        for t in range(time):
            frame_inputs = inputs.slice_time(t, t + 1)
            out = model(frame_inputs, inference_params=inference_params)
            rho_frame = out.rho_final
            if cfg.keyframe_interval > 0 and (t % cfg.keyframe_interval == 0):
                if c_final is not None:
                    w = c_final[:, t].clamp(0.0, 1.0)
                else:
                    w = torch.full_like(rho_frame[:, 0], cfg.keyframe_weight)
                rho_frame[:, 0] = rho_frame[:, 0] * (1.0 - w) + rho_pro[:, t] * w
            outputs.append(rho_frame)
            inference_params.seqlen_offset += 1
            if cfg.state_reset_interval > 0 and (t + 1) % cfg.state_reset_interval == 0:
                inference_params = _init_inference_params(model, inputs, max_seqlen=time)
            elif cfg.state_decay_interval > 0 and (t + 1) % cfg.state_decay_interval == 0:
                _decay_inference_params(inference_params, cfg.state_decay)

    return torch.cat(outputs, dim=1), inference_params


__all__ = ["SSMRuntimeConfig", "init_inference_params", "refine_sequence", "refine_sequence_streaming"]
