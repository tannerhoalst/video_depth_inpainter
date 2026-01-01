from __future__ import annotations

from typing import Dict, Optional
import contextlib

import torch
from torch import Tensor

from .model import SSMInputs, SSMRefiner


def build_inputs_from_batch(batch: Dict[str, Tensor]) -> SSMInputs:
    return SSMInputs(
        rho_pro=batch["rho_pro"],
        conf_depth=batch["conf_depth"],
        conf_covis=batch["conf_covis"],
        err_u=batch["err_u"],
        f_flicker=batch["f_flicker"],
        rgb=batch.get("rgb"),
        r_warp=batch.get("r_warp"),
        r_warp_low=batch.get("r_warp_low"),
        u_scale=batch.get("u_scale"),
    )


def run_full(model: SSMRefiner, inputs: SSMInputs) -> Tensor:
    out = model(inputs)
    return out.rho_final


def _slice_batch_time(batch: Dict[str, Tensor], start: int, end: int) -> Dict[str, Tensor]:
    time = batch["rho_pro"].shape[1]
    out: Dict[str, Tensor] = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor) and value.dim() >= 2 and value.shape[1] == time:
            out[key] = value[:, start:end]
        else:
            out[key] = value
    return out


def _move_batch_to_device(
    batch: Dict[str, Tensor], device: Optional[torch.device]
) -> Dict[str, Tensor]:
    if device is None:
        return batch
    return {
        key: (value.to(device) if isinstance(value, torch.Tensor) else value)
        for key, value in batch.items()
    }


def _detach_state(state):
    if state is None:
        return None
    if isinstance(state, torch.Tensor):
        return state.detach()
    if isinstance(state, dict):
        return {key: _detach_state(value) for key, value in state.items()}
    if isinstance(state, list):
        return [_detach_state(value) for value in state]
    if isinstance(state, tuple):
        return tuple(_detach_state(value) for value in state)
    return state


def train_step(
    model: SSMRefiner,
    batch: Dict[str, Tensor],
    loss_fn,
    optimizer: torch.optim.Optimizer,
    *,
    chunk_len: Optional[int] = None,
    device: Optional[torch.device] = None,
    use_amp: bool = False,
    amp_dtype: Optional[torch.dtype] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
) -> Dict[str, Tensor]:
    model.train()
    use_amp = use_amp and device is not None and device.type == "cuda"
    if amp_dtype is None:
        amp_dtype = torch.float16
    autocast_ctx = (
        torch.autocast(device_type="cuda", dtype=amp_dtype)
        if use_amp
        else contextlib.nullcontext()
    )
    if not chunk_len or chunk_len <= 0:
        batch = _move_batch_to_device(batch, device)
        with autocast_ctx:
            inputs = build_inputs_from_batch(batch)

            out = model(inputs)
            rho_final = out.rho_final
            delta_rho_up = out.delta_rho_up

            losses = loss_fn(
                rho_final=rho_final,
                delta_rho_up=delta_rho_up,
                batch=batch,
            )

            total = losses["total"]
        optimizer.zero_grad(set_to_none=True)
        if scaler is not None and use_amp and amp_dtype == torch.float16:
            scaler.scale(total).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            total.backward()
            optimizer.step()
        return losses

    time = batch["rho_pro"].shape[1]
    optimizer.zero_grad(set_to_none=True)
    state = None
    total_losses: Dict[str, Tensor] = {}
    for start in range(0, time, chunk_len):
        end = min(time, start + chunk_len)
        weight = float(end - start) / max(1, time)
        chunk = _slice_batch_time(batch, start, end)
        chunk = _move_batch_to_device(chunk, device)

        with autocast_ctx:
            inputs = build_inputs_from_batch(chunk)
            out, state = model(inputs, ssm_state=state, return_state=True)
            rho_final = out.rho_final
            delta_rho_up = out.delta_rho_up

            losses = loss_fn(
                rho_final=rho_final,
                delta_rho_up=delta_rho_up,
                batch=chunk,
            )

            total = losses["total"] * weight
        if scaler is not None and use_amp and amp_dtype == torch.float16:
            scaler.scale(total).backward()
        else:
            total.backward()

        state = _detach_state(state)
        for key, value in losses.items():
            if key in total_losses:
                total_losses[key] = total_losses[key] + value.detach() * weight
            else:
                total_losses[key] = value.detach() * weight

    if scaler is not None and use_amp and amp_dtype == torch.float16:
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()
    return total_losses


def eval_step(
    model: SSMRefiner,
    batch: Dict[str, Tensor],
    loss_fn,
) -> Dict[str, Tensor]:
    model.eval()
    inputs = build_inputs_from_batch(batch)
    with torch.no_grad():
        out = model(inputs)
        rho_final = out.rho_final
        delta_rho_up = out.delta_rho_up
        losses = loss_fn(
            rho_final=rho_final,
            delta_rho_up=delta_rho_up,
            batch=batch,
        )
    return losses


__all__ = [
    "build_inputs_from_batch",
    "run_full",
    "train_step",
    "eval_step",
]
