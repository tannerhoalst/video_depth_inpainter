from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Optional, Sequence, Tuple

import torch
from torch import Tensor

from .confidence_contract import compute_c_final, require_prob_map
from .model import SSMInputs
from .streaming_common import (
    compute_scene_cut_boundaries,
    decay_streaming_state,
    next_boundary,
    resolve_interval_frames,
    validate_state_controls,
)


@dataclass
class SSMRuntimeConfig:
    state_decay: float = 0.05
    state_decay_interval: int = 256
    state_decay_interval_seconds: Optional[float] = None
    state_reset_interval: int = 0
    state_reset_interval_seconds: Optional[float] = None
    scene_cut_rho_threshold: float = 0.5
    scene_cut_luma_threshold: float = 0.0
    streaming_chunk_len: int = 0
    reference_fps: Optional[float] = None
    offline_enable: bool = False
    offline_window_len: int = 0
    offline_window_overlap: int = 0
    offline_blend_mode: str = "linear"  # "linear" | "raised_cosine"


def refine_sequence(
    model: Any,
    inputs: SSMInputs,
    cfg: SSMRuntimeConfig,
    *,
    c_final: Optional[Tensor] = None,
    ssm_state: Optional[Sequence[Any]] = None,
    start_frame_idx: int = 0,
) -> Tuple[Tensor, Optional[Sequence[Any]]]:
    if bool(cfg.offline_enable) or int(cfg.offline_window_overlap) > 0:
        return refine_sequence_offline(
            model,
            inputs,
            cfg,
            c_final=c_final,
            ssm_state=ssm_state,
            start_frame_idx=start_frame_idx,
        )
    return refine_sequence_streaming(
        model,
        inputs,
        cfg,
        c_final=c_final,
        ssm_state=ssm_state,
        start_frame_idx=start_frame_idx,
    )


def _window_starts(time: int, window_len: int, overlap: int) -> list[int]:
    if time <= 0:
        return []
    starts: list[int] = []
    stride = max(1, window_len - overlap)
    cursor = 0
    while cursor < time:
        starts.append(cursor)
        if cursor + window_len >= time:
            break
        cursor += stride
        if cursor + window_len > time:
            cursor = max(0, time - window_len)
            if starts and starts[-1] == cursor:
                break
    return starts


def _window_weights(
    length: int,
    overlap: int,
    *,
    is_first: bool,
    is_last: bool,
    mode: str,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    w = torch.ones((length,), device=device, dtype=dtype)
    if overlap <= 0 or length <= 1:
        return w
    n = min(overlap, length)
    mode_key = mode.strip().lower()
    if mode_key == "raised_cosine":
        ramp = torch.linspace(0.0, 1.0, steps=n, device=device, dtype=dtype)
        ramp_up = 0.5 - 0.5 * torch.cos(torch.pi * ramp)
        ramp_down = torch.flip(ramp_up, dims=[0])
    elif mode_key == "linear":
        ramp_up = torch.linspace(0.0, 1.0, steps=n, device=device, dtype=dtype)
        ramp_down = torch.linspace(1.0, 0.0, steps=n, device=device, dtype=dtype)
    else:
        raise ValueError(f"Unsupported offline_blend_mode={mode!r}.")
    if not is_first:
        w[:n] = torch.minimum(w[:n], ramp_up)
    if not is_last:
        w[-n:] = torch.minimum(w[-n:], ramp_down)
    return w


def refine_sequence_offline(
    model: Any,
    inputs: SSMInputs,
    cfg: SSMRuntimeConfig,
    *,
    c_final: Optional[Tensor] = None,
    ssm_state: Optional[Sequence[Any]] = None,
    start_frame_idx: int = 0,
) -> Tuple[Tensor, Optional[Sequence[Any]]]:
    state_decay_interval = resolve_interval_frames(
        interval_frames=int(cfg.state_decay_interval),
        interval_seconds=cfg.state_decay_interval_seconds,
        fps=cfg.reference_fps,
        name="state_decay_interval",
    )
    state_reset_interval = resolve_interval_frames(
        interval_frames=int(cfg.state_reset_interval),
        interval_seconds=cfg.state_reset_interval_seconds,
        fps=cfg.reference_fps,
        name="state_reset_interval",
    )
    validate_state_controls(
        state_decay=cfg.state_decay,
        state_decay_interval=state_decay_interval,
        state_reset_interval=state_reset_interval,
        scene_cut_rho_threshold=cfg.scene_cut_rho_threshold,
        scene_cut_luma_threshold=cfg.scene_cut_luma_threshold,
    )
    was_training = model.training
    model.eval()
    try:
        rho_pro = _flatten_temporal_input("rho_pro", inputs.rho_pro)
        time = rho_pro.shape[1]
        if time == 0:
            if ssm_state is None:
                ssm_state = _init_streaming_state(
                    model,
                    inputs,
                    device=rho_pro.device,
                    dtype=rho_pro.dtype,
                )
            return rho_pro[:, :0], ssm_state

        if c_final is None and inputs.c_final is not None:
            c_final = inputs.c_final
        if c_final is None:
            c_final = _compute_c_final_from_inputs(model, inputs, time)
        else:
            c_final = _flatten_temporal_input("c_final", c_final)
            _validate_time_axis("c_final", c_final, time)
            require_prob_map("c_final", c_final)
        inputs_for_model = replace(inputs, c_final=c_final)

        if ssm_state is None:
            ssm_state = _init_streaming_state(
                model,
                inputs,
                device=rho_pro.device,
                dtype=rho_pro.dtype,
            )

        window_len = int(cfg.offline_window_len)
        if window_len <= 0:
            window_len = int(cfg.streaming_chunk_len) if int(cfg.streaming_chunk_len) > 0 else time
        window_len = max(1, min(window_len, time))
        overlap = max(0, int(cfg.offline_window_overlap))
        if overlap >= window_len:
            raise ValueError(
                "offline_window_overlap must be < offline_window_len, "
                f"got overlap={overlap}, window_len={window_len}."
            )
        starts = _window_starts(time, window_len, overlap)
        if not starts:
            return rho_pro[:, :0], ssm_state

        acc = torch.zeros_like(rho_pro)
        weight_sum = torch.zeros_like(rho_pro)
        with torch.no_grad():
            for i, start in enumerate(starts):
                end = min(time, start + window_len)
                chunk_inputs = inputs_for_model.slice_time(start, end)
                if hasattr(model, "forward_offline_window"):
                    out, ssm_state = model.forward_offline_window(chunk_inputs, ssm_state)
                else:
                    out, ssm_state = model.forward_streaming(chunk_inputs, ssm_state)
                rho_chunk = out.rho_final
                w = _window_weights(
                    end - start,
                    overlap,
                    is_first=(i == 0),
                    is_last=(i == len(starts) - 1),
                    mode=str(cfg.offline_blend_mode),
                    device=rho_chunk.device,
                    dtype=rho_chunk.dtype,
                ).view(1, -1, 1, 1)
                acc[:, start:end] = acc[:, start:end] + rho_chunk * w
                weight_sum[:, start:end] = weight_sum[:, start:end] + w

                global_end = int(start_frame_idx) + end
                if state_reset_interval > 0 and global_end % state_reset_interval == 0:
                    ssm_state = _init_streaming_state(
                        model,
                        inputs,
                        device=rho_pro.device,
                        dtype=rho_pro.dtype,
                    )
                elif (
                    state_decay_interval > 0
                    and cfg.state_decay > 0.0
                    and global_end % state_decay_interval == 0
                ):
                    decay_streaming_state(ssm_state, cfg.state_decay)
        rho_out = acc / torch.clamp(weight_sum, min=1e-8)
        return rho_out, ssm_state
    finally:
        if was_training:
            model.train()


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
    return compute_c_final(
        conf_depth,
        conf_covis_sharp,
        floor=float(model.config.c_final_floor),
    )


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
    state_decay_interval = resolve_interval_frames(
        interval_frames=int(cfg.state_decay_interval),
        interval_seconds=cfg.state_decay_interval_seconds,
        fps=cfg.reference_fps,
        name="state_decay_interval",
    )
    state_reset_interval = resolve_interval_frames(
        interval_frames=int(cfg.state_reset_interval),
        interval_seconds=cfg.state_reset_interval_seconds,
        fps=cfg.reference_fps,
        name="state_reset_interval",
    )
    validate_state_controls(
        state_decay=cfg.state_decay,
        state_decay_interval=state_decay_interval,
        state_reset_interval=state_reset_interval,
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

        if c_final is None and inputs.c_final is not None:
            c_final = inputs.c_final
        if c_final is None:
            c_final = _compute_c_final_from_inputs(model, inputs, time)
        else:
            c_final = _flatten_temporal_input("c_final", c_final)
            _validate_time_axis("c_final", c_final, time)
            require_prob_map("c_final", c_final)
        inputs_for_model = replace(inputs, c_final=c_final)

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
                global_end = next_boundary(global_start, global_end, state_decay_interval)
                global_end = next_boundary(global_start, global_end, state_reset_interval)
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
                chunk_inputs = inputs_for_model.slice_time(cursor, end_idx)
                out, ssm_state = model.forward_streaming(chunk_inputs, ssm_state)
                rho_chunk = out.rho_final
                outputs.append(rho_chunk)
                hit_reset = (
                    state_reset_interval > 0
                    and global_end % state_reset_interval == 0
                )
                hit_scene_cut = (
                    scene_cut_ptr < len(scene_cut_boundaries)
                    and global_end == scene_cut_boundaries[scene_cut_ptr]
                )
                if hit_reset or hit_scene_cut:
                    ssm_state = _init_streaming_state(
                        model, inputs, device=rho_pro.device, dtype=rho_pro.dtype
                    )
                    if hit_scene_cut:
                        scene_cut_ptr += 1
                elif (
                    state_decay_interval > 0
                    and cfg.state_decay > 0.0
                    and global_end % state_decay_interval == 0
                ):
                    decay_streaming_state(ssm_state, cfg.state_decay)
                cursor = end_idx
        return torch.cat(outputs, dim=1), ssm_state
    finally:
        if was_training:
            model.train()


__all__ = [
    "SSMRuntimeConfig",
    "refine_sequence",
    "refine_sequence_offline",
    "refine_sequence_streaming",
]
