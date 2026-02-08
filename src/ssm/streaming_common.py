from __future__ import annotations

from typing import Any, Iterator, List, Optional, Sequence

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


def apply_keyframe_anchoring(
    *,
    rho_pred: Tensor,
    rho_ref: Tensor,
    c_final: Optional[Tensor],
    chunk_start_idx: int,
    keyframe_interval: int,
    keyframe_weight: float,
    use_keyframe_weight_floor: bool,
) -> Tensor:
    if keyframe_interval <= 0 or rho_pred.shape[1] == 0:
        return rho_pred
    if rho_pred.shape != rho_ref.shape:
        raise ValueError(
            "rho_pred and rho_ref must have matching shapes for keyframe anchoring; "
            f"got {tuple(rho_pred.shape)} vs {tuple(rho_ref.shape)}."
        )
    if c_final is not None and c_final.shape != rho_pred.shape:
        raise ValueError(
            "c_final must match rho_pred shape for keyframe anchoring; "
            f"got {tuple(c_final.shape)} vs {tuple(rho_pred.shape)}."
        )

    chunk_end_idx = chunk_start_idx + int(rho_pred.shape[1])
    first_k = ((chunk_start_idx + keyframe_interval - 1) // keyframe_interval) * keyframe_interval
    if first_k >= chunk_end_idx:
        return rho_pred

    blend = torch.zeros_like(rho_pred)
    for k in range(first_k, chunk_end_idx, keyframe_interval):
        rel = k - chunk_start_idx
        c_value = c_final[:, rel] if c_final is not None else None
        w = keyframe_mix_weight(
            keyframe_weight=keyframe_weight,
            use_keyframe_weight_floor=use_keyframe_weight_floor,
            rho_ref=rho_pred[:, rel],
            c_value=c_value,
        )
        blend[:, rel] = w
    return rho_pred * (1.0 - blend) + rho_ref * blend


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


def _flatten_time_map(name: str, value: Tensor) -> Tensor:
    if value.dim() == 4:
        return value
    if value.dim() == 5:
        if value.shape[2] != 1:
            raise ValueError(
                f"{name} must have exactly one channel when 5D, got shape {tuple(value.shape)}."
            )
        return value[:, :, 0]
    raise ValueError(f"{name} must be shaped (B,T,H,W) or (B,T,1,H,W), got {tuple(value.shape)}.")


def compute_scene_cut_boundaries(
    *,
    rho_pro: Tensor,
    luma: Optional[Tensor],
    rho_threshold: float,
    luma_threshold: float,
    base_frame_idx: int = 0,
) -> List[int]:
    rho = _flatten_time_map("rho_pro", rho_pro)
    time = int(rho.shape[1])
    if time < 2:
        return []
    rho_threshold = float(rho_threshold)
    luma_threshold = float(luma_threshold)
    if rho_threshold < 0.0:
        raise ValueError(f"scene_cut_rho_threshold must be >= 0, got {rho_threshold}.")
    if luma_threshold < 0.0:
        raise ValueError(f"scene_cut_luma_threshold must be >= 0, got {luma_threshold}.")
    if rho_threshold <= 0.0 and luma_threshold <= 0.0:
        return []

    cut_mask = torch.zeros((time - 1,), dtype=torch.bool, device=rho.device)
    if rho_threshold > 0.0:
        rho_delta = (rho[:, 1:] - rho[:, :-1]).abs().mean(dim=(0, 2, 3))
        cut_mask |= rho_delta > rho_threshold

    if luma_threshold > 0.0:
        if luma is None:
            raise ValueError(
                "scene_cut_luma_threshold > 0 requires luma or rgb-derived luma, "
                "but no luma map was provided."
            )
        y = _flatten_time_map("luma", luma).to(device=rho.device, dtype=rho.dtype)
        if y.shape[1] != time:
            raise ValueError(
                f"luma time dimension mismatch: expected {time}, got {int(y.shape[1])}."
            )
        luma_delta = (y[:, 1:] - y[:, :-1]).abs().mean(dim=(0, 2, 3))
        cut_mask |= luma_delta > luma_threshold

    if not bool(cut_mask.any()):
        return []
    cut_steps = (torch.nonzero(cut_mask, as_tuple=False).flatten() + 1).tolist()
    return [int(base_frame_idx) + int(step) for step in cut_steps]


def validate_state_controls(
    *,
    state_decay: float,
    state_decay_interval: int,
    state_reset_interval: int,
    keyframe_interval: Optional[int] = None,
    scene_cut_rho_threshold: Optional[float] = None,
    scene_cut_luma_threshold: Optional[float] = None,
) -> None:
    if not (0.0 <= float(state_decay) <= 1.0):
        raise ValueError(f"state_decay must be in [0, 1], got {state_decay}.")
    if int(state_decay_interval) < 0:
        raise ValueError(f"state_decay_interval must be >= 0, got {state_decay_interval}.")
    if int(state_reset_interval) < 0:
        raise ValueError(f"state_reset_interval must be >= 0, got {state_reset_interval}.")
    if keyframe_interval is not None and int(keyframe_interval) < 0:
        raise ValueError(f"keyframe_interval must be >= 0, got {keyframe_interval}.")
    if scene_cut_rho_threshold is not None and float(scene_cut_rho_threshold) < 0.0:
        raise ValueError(
            f"scene_cut_rho_threshold must be >= 0, got {scene_cut_rho_threshold}."
        )
    if scene_cut_luma_threshold is not None and float(scene_cut_luma_threshold) < 0.0:
        raise ValueError(
            f"scene_cut_luma_threshold must be >= 0, got {scene_cut_luma_threshold}."
        )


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
    keyframe_interval: int = 0,
) -> Iterator[tuple[int, int, int]]:
    cursor = 0
    base_chunk = max(1, int(chunk_len))
    while cursor < time:
        end = min(cursor + base_chunk, time)
        global_start = start_idx + cursor
        global_end = start_idx + end
        global_end = next_boundary(global_start, global_end, state_decay_interval)
        global_end = next_boundary(global_start, global_end, state_reset_interval)
        global_end = next_boundary(global_start, global_end, keyframe_interval)
        end = global_end - start_idx
        yield cursor, end, global_end
        cursor = end


__all__ = [
    "apply_keyframe_anchoring",
    "apply_state_decay",
    "compute_scene_cut_boundaries",
    "decay_streaming_state",
    "iter_time_segments",
    "keyframe_mix_weight",
    "next_boundary",
    "validate_state_controls",
]
