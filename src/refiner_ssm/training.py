from __future__ import annotations

import contextlib
from typing import Any, Dict, Optional, Protocol, Sequence, Tuple, cast

import torch
from torch import Tensor

from .confidence_contract import compute_c_final, require_prob_map
from .model import SSMInputs, SSMRefiner


class GradScalerLike(Protocol):
    def scale(self, outputs: Tensor) -> Tensor: ...

    def unscale_(self, optimizer: torch.optim.Optimizer) -> None: ...

    def step(self, optimizer: torch.optim.Optimizer) -> None: ...

    def update(self) -> None: ...


def resolve_conf_covis_sharp_for_gating(batch: Dict[str, Tensor]) -> Tensor:
    covis_sharp = batch.get("conf_covis_sharp")
    if isinstance(covis_sharp, torch.Tensor):
        covis = covis_sharp[:, :, 0] if covis_sharp.dim() == 5 else covis_sharp
        require_prob_map("conf_covis_sharp", covis)
        return covis_sharp
    raise KeyError("Batch is missing 'conf_covis_sharp' required for SSM.")


def compute_c_final_for_gating(
    conf_depth: Tensor,
    conf_covis_sharp: Tensor,
    *,
    floor: float,
) -> Tensor:
    return compute_c_final(conf_depth, conf_covis_sharp, floor=floor)


def build_inputs_from_batch(batch: Dict[str, Tensor]) -> SSMInputs:
    conf_depth = batch.get("conf_depth")
    if isinstance(conf_depth, torch.Tensor):
        require_prob_map("conf_depth", conf_depth[:, :, 0] if conf_depth.dim() == 5 else conf_depth)
    conf_covis_sharp = batch.get("conf_covis_sharp")
    if isinstance(conf_covis_sharp, torch.Tensor):
        covis = conf_covis_sharp[:, :, 0] if conf_covis_sharp.dim() == 5 else conf_covis_sharp
        require_prob_map("conf_covis_sharp", covis)
    return SSMInputs(
        rho_pro=batch["rho_pro"],
        metric_risk=batch.get("metric_risk"),
        reprojection_risk_prev=batch.get("reprojection_risk_prev"),
        reprojection_risk_next=batch.get("reprojection_risk_next"),
        support_prev=batch.get("support_prev"),
        support_next=batch.get("support_next"),
        rigid_residual_prev=batch.get("rigid_residual_prev"),
        rigid_residual_next=batch.get("rigid_residual_next"),
        rigid_valid_prev=batch.get("rigid_valid_prev"),
        rigid_valid_next=batch.get("rigid_valid_next"),
        flow_confidence=batch.get("flow_confidence"),
        dynamic_probability=batch.get("dynamic_probability"),
        inverse_depth_grad=batch.get("inverse_depth_grad"),
        f_flicker=batch["f_flicker"],
        conf_depth=conf_depth,
        conf_covis_sharp=conf_covis_sharp,
        z_u_risk=batch.get("z_u_risk"),
        support=batch.get("support"),
        r_temporal=batch.get("r_temporal"),
        r_temporal_max=batch.get("r_temporal_max"),
        valid_prev=batch.get("valid_prev"),
        valid_next=batch.get("valid_next"),
        m_dyn=batch.get("m_dyn"),
        c_final=batch.get("c_final"),
        err_u=batch.get("err_u"),
        b_covis=batch.get("b_covis"),
        rgb=batch.get("rgb"),
        r_warp_feat=batch.get("r_warp_feat"),
        r_warp_feat_low=batch.get("r_warp_feat_low"),
        r_warp_raw=batch.get("r_warp_raw"),
        r_warp_raw_low=batch.get("r_warp_raw_low"),
        w_pose=batch.get("w_pose"),
        pose_rel=batch.get("pose_rel"),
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


def _is_start_flag(value: object) -> bool:
    if value is None:
        return False
    if isinstance(value, torch.Tensor):
        if value.numel() == 0:
            return False
        return bool(value.view(-1)[0].item())
    if isinstance(value, (list, tuple)):
        return bool(value[0])
    return bool(value)


def train_step(
    model: SSMRefiner,
    batch: Dict[str, Tensor],
    loss_fn,
    optimizer: torch.optim.Optimizer,
    previous_state: Optional[Sequence[Any]] = None,
    *,
    chunk_len: Optional[int] = None,
    device: Optional[torch.device] = None,
    use_amp: bool = False,
    amp_dtype: Optional[torch.dtype] = None,
    scaler: Optional[GradScalerLike] = None,
    clip_grad_norm: Optional[float] = 1.0,
    detach_state_between_chunks: bool = False,
) -> Tuple[Dict[str, Tensor], Optional[Sequence[Any]]]:
    model.train()
    if previous_state is not None and _is_start_flag(batch.get("is_start")):
        previous_state = None
    use_amp = use_amp and device is not None and device.type == "cuda"
    if amp_dtype is None:
        amp_dtype = torch.float16
    autocast_ctx = (
        torch.autocast(device_type="cuda", dtype=amp_dtype) if use_amp else contextlib.nullcontext()
    )
    use_scaler = scaler is not None and use_amp and amp_dtype == torch.float16

    def _step_optimizer(loss: Tensor) -> None:
        if use_scaler and scaler is not None:
            scaler.scale(loss).backward()
            if clip_grad_norm is not None and clip_grad_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            return
        loss.backward()
        if clip_grad_norm is not None and clip_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_grad_norm)
        optimizer.step()

    if not chunk_len or chunk_len <= 0:
        batch = _move_batch_to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        with autocast_ctx:
            inputs = build_inputs_from_batch(batch)
            out, state = model(inputs, ssm_state=previous_state, return_state=True)
            rho_final = out.rho_final
            delta_rho_up = out.delta_rho_up
            losses = loss_fn(
                rho_final=rho_final,
                delta_rho_up=delta_rho_up,
                batch=batch,
            )
            total = losses["total"]
        _step_optimizer(total)
        return losses, cast(Optional[Sequence[Any]], _detach_state(state))

    time = batch["rho_pro"].shape[1]
    state = previous_state
    total_losses: Dict[str, Tensor] = {}
    total_weighted_loss: Optional[Tensor] = None
    optimizer.zero_grad(set_to_none=True)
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

            total = losses["total"]
            weighted = total * weight
            if total_weighted_loss is None:
                total_weighted_loss = weighted
            else:
                total_weighted_loss = total_weighted_loss + weighted

        if detach_state_between_chunks:
            state = cast(Optional[Sequence[Any]], _detach_state(state))
        for key, value in losses.items():
            if key in total_losses:
                total_losses[key] = total_losses[key] + value.detach() * weight
            else:
                total_losses[key] = value.detach() * weight

    if total_weighted_loss is not None:
        _step_optimizer(total_weighted_loss)
    return total_losses, cast(Optional[Sequence[Any]], _detach_state(state))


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
    "compute_c_final_for_gating",
    "build_inputs_from_batch",
    "run_full",
    "train_step",
    "eval_step",
]
