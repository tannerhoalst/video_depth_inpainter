from __future__ import annotations

from typing import Any, Iterator, Optional, Sequence

import torch
from torch import Tensor


def keyframe_mix_weight(
    *,
    keyframe_weight: float,
    use_keyframe_weight_floor: bool,
    rho_ref: Tensor,
    c_value: Optional[Tensor],
) -> Tensor:
    base = max(0.0, min(1.0, float(keyframe_weight)))
    if c_value is None:
        return torch.full_like(rho_ref, base)
    c = c_value.clamp(0.0, 1.0)
    if use_keyframe_weight_floor:
        return base + (1.0 - base) * c
    return base * c


def apply_state_decay(value: object, factor: float) -> None:
    if isinstance(value, torch.Tensor):
        value.mul_(factor)
    elif isinstance(value, dict):
        for item in value.values():
            apply_state_decay(item, factor)
    elif isinstance(value, (list, tuple)):
        for item in value:
            apply_state_decay(item, factor)


def decay_streaming_state(state: Optional[Sequence[Any]], decay: float) -> None:
    if decay <= 0.0 or state is None:
        return
    apply_state_decay(state, 1.0 - decay)


def validate_state_controls(
    *,
    state_decay: float,
    state_decay_interval: int,
    state_reset_interval: int,
    keyframe_interval: Optional[int] = None,
) -> None:
    if not (0.0 <= float(state_decay) <= 1.0):
        raise ValueError(f"state_decay must be in [0, 1], got {state_decay}.")
    if int(state_decay_interval) < 0:
        raise ValueError(f"state_decay_interval must be >= 0, got {state_decay_interval}.")
    if int(state_reset_interval) < 0:
        raise ValueError(f"state_reset_interval must be >= 0, got {state_reset_interval}.")
    if keyframe_interval is not None and int(keyframe_interval) < 0:
        raise ValueError(f"keyframe_interval must be >= 0, got {keyframe_interval}.")


def next_boundary(start: int, end: int, interval: int) -> int:
    if interval <= 0:
        return end
    next_idx = ((start // interval) + 1) * interval
    return min(end, next_idx)


def iter_time_segments(
    *,
    start_idx: int,
    time: int,
    chunk_len: int,
    state_decay_interval: int,
    state_reset_interval: int,
) -> Iterator[tuple[int, int, int]]:
    cursor = 0
    base_chunk = max(1, int(chunk_len))
    while cursor < time:
        end = min(cursor + base_chunk, time)
        global_start = start_idx + cursor
        global_end = start_idx + end
        global_end = next_boundary(global_start, global_end, state_decay_interval)
        global_end = next_boundary(global_start, global_end, state_reset_interval)
        end = global_end - start_idx
        yield cursor, end, global_end
        cursor = end


__all__ = [
    "apply_state_decay",
    "decay_streaming_state",
    "iter_time_segments",
    "keyframe_mix_weight",
    "next_boundary",
    "validate_state_controls",
]
