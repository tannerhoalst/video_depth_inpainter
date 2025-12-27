from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Sequence, Tuple

import torch
from torch import Tensor

from .model import SSMInputs, SSMRefiner


@dataclass
class SSMRuntimeConfig:
    chunk_size: int = 32
    overlap: int = 8
    keyframe_interval: int = 120
    keyframe_weight: float = 0.8
    state_decay_interval: int = 256
    state_decay: float = 0.05


def _blend_overlap(prev: Tensor, curr: Tensor, overlap: int) -> Tensor:
    if overlap <= 0:
        return torch.cat([prev, curr], dim=1)
    if prev.shape[1] < overlap or curr.shape[1] < overlap:
        return torch.cat([prev, curr], dim=1)
    ramp = torch.linspace(0.0, 1.0, overlap, device=prev.device, dtype=prev.dtype).view(1, overlap, 1, 1)
    blended = prev[:, -overlap:] * (1.0 - ramp) + curr[:, :overlap] * ramp
    return torch.cat([prev[:, :-overlap], blended, curr[:, overlap:]], dim=1)


def _decay_state(state: Optional[Sequence[Tensor]], decay: float) -> Optional[Sequence[Tensor]]:
    if state is None or decay <= 0:
        return state
    out = []
    for s in state:
        out.append(s * (1.0 - decay))
    return out


def refine_sequence(
    model: SSMRefiner,
    inputs: SSMInputs,
    cfg: SSMRuntimeConfig,
    *,
    c_final: Optional[Tensor] = None,
    reset_frames: Optional[Iterable[int]] = None,
    ssm_state: Optional[Sequence[Tensor]] = None,
) -> Tuple[Tensor, Optional[Sequence[Tensor]]]:
    model.eval()
    time = inputs.rho_pro.shape[1]
    step = max(1, cfg.chunk_size - cfg.overlap)
    reset_set = set(reset_frames or [])
    outputs = None
    state = ssm_state
    frame_cursor = 0

    with torch.no_grad():
        for start in range(0, time, step):
            end = min(start + cfg.chunk_size, time)
            if start in reset_set:
                state = None

            chunk_inputs = inputs.slice_time(start, end)
            out, state = model(chunk_inputs, ssm_state=state, return_state=True)
            rho_chunk = out.rho_final
            if outputs is None:
                outputs = rho_chunk
            else:
                outputs = _blend_overlap(outputs, rho_chunk, cfg.overlap)

            frame_cursor = end
            if cfg.state_decay_interval > 0 and frame_cursor % cfg.state_decay_interval == 0:
                state = _decay_state(state, cfg.state_decay)

    if outputs is None:
        raise RuntimeError("No outputs produced for sequence.")

    rho_pro = inputs.rho_pro
    if rho_pro.dim() == 5:
        rho_pro = rho_pro[:, :, 0]

    if cfg.keyframe_interval > 0:
        for k in range(0, outputs.shape[1], cfg.keyframe_interval):
            if c_final is not None:
                w = c_final[:, k].clamp(0.0, 1.0)
            else:
                w = torch.full_like(outputs[:, k], cfg.keyframe_weight)
            outputs[:, k] = outputs[:, k] * (1.0 - w) + rho_pro[:, k] * w

    return outputs, state


__all__ = ["SSMRuntimeConfig", "refine_sequence"]
