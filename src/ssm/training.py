from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor, nn

from .model import SSMInputs, SSMRefiner


@dataclass
class SSMTrainingConfig:
    chunk_size: int = 16
    overlap: int = 8
    detach_state: bool = True
    device: Optional[torch.device] = None


def build_inputs_from_batch(batch: Dict[str, Tensor]) -> SSMInputs:
    return SSMInputs(
        rho_pro=batch["rho_pro"],
        conf_depth=batch["conf_depth"],
        conf_covis=batch["conf_covis"],
        err_u=batch["err_u"],
        f_flicker=batch["f_flicker"],
        rgb=batch.get("rgb"),
        r_warp=batch.get("r_warp"),
    )


def _detach_state(state: Optional[Sequence[Tensor]]) -> Optional[Sequence[Tensor]]:
    if state is None:
        return None
    return [s.detach() for s in state]


def _blend_overlap(
    prev: Tensor, curr: Tensor, overlap: int
) -> Tuple[Tensor, Optional[Tuple[Tensor, Tensor]]]:
    if overlap <= 0:
        return torch.cat([prev, curr], dim=1), None
    if prev.shape[1] < overlap or curr.shape[1] < overlap:
        return torch.cat([prev, curr], dim=1), None
    ramp = torch.linspace(0.0, 1.0, overlap, device=prev.device, dtype=prev.dtype)
    ramp = ramp.view(1, overlap, 1, 1)
    a = prev[:, -overlap:]
    b = curr[:, :overlap]
    blended = a * (1.0 - ramp) + b * ramp
    stitched = torch.cat([prev[:, :-overlap], blended, curr[:, overlap:]], dim=1)
    return stitched, (a, b)


def run_chunked(
    model: SSMRefiner,
    inputs: SSMInputs,
    cfg: SSMTrainingConfig,
) -> Tuple[Tensor, Tensor, List[Tuple[Tensor, Tensor, Tuple[int, int]]]]:
    time = inputs.rho_pro.shape[1]
    outputs = None
    deltas = None
    overlap_pairs: List[Tuple[Tensor, Tensor, Tuple[int, int]]] = []
    state = None

    step = max(1, cfg.chunk_size - cfg.overlap)
    for start in range(0, time, step):
        end = min(start + cfg.chunk_size, time)
        chunk_inputs = inputs.slice_time(start, end)
        out, state = model(chunk_inputs, ssm_state=state, return_state=True)
        rho = out.rho_final
        delta = out.delta_rho_guided
        if outputs is None:
            outputs = rho
            deltas = delta
        else:
            outputs, pair = _blend_overlap(outputs, rho, cfg.overlap)
            deltas, _ = _blend_overlap(deltas, delta, cfg.overlap)
            if pair is not None:
                overlap_pairs.append((pair[0], pair[1], (start, start + cfg.overlap)))
        if cfg.detach_state:
            state = _detach_state(state)
    if outputs is None or deltas is None:
        raise RuntimeError("No outputs produced for chunked inference.")
    return outputs, deltas, overlap_pairs


def run_full(model: SSMRefiner, inputs: SSMInputs) -> Tensor:
    out = model(inputs)
    return out.rho_final


def train_step(
    model: SSMRefiner,
    batch: Dict[str, Tensor],
    loss_fn,
    optimizer: torch.optim.Optimizer,
    cfg: SSMTrainingConfig,
    *,
    use_chunked: bool = False,
) -> Dict[str, Tensor]:
    model.train()
    inputs = build_inputs_from_batch(batch)

    overlap_pairs = []
    if use_chunked:
        rho_final, delta_rho_guided, overlap_pairs = run_chunked(model, inputs, cfg)
    else:
        out = model(inputs)
        rho_final = out.rho_final
        delta_rho_guided = out.delta_rho_guided

    losses = loss_fn(
        rho_final=rho_final,
        delta_rho_guided=delta_rho_guided,
        batch=batch,
        overlap_pairs=overlap_pairs,
    )

    total = losses["total"]
    optimizer.zero_grad(set_to_none=True)
    total.backward()
    optimizer.step()
    return losses


def eval_step(
    model: SSMRefiner,
    batch: Dict[str, Tensor],
    loss_fn,
    cfg: Optional[SSMTrainingConfig] = None,
    *,
    use_chunked: bool = False,
) -> Dict[str, Tensor]:
    model.eval()
    inputs = build_inputs_from_batch(batch)
    with torch.no_grad():
        overlap_pairs = []
        if use_chunked and cfg is not None:
            rho_final, delta_rho_guided, overlap_pairs = run_chunked(model, inputs, cfg)
        else:
            out = model(inputs)
            rho_final = out.rho_final
            delta_rho_guided = out.delta_rho_guided
        losses = loss_fn(
            rho_final=rho_final,
            delta_rho_guided=delta_rho_guided,
            batch=batch,
            overlap_pairs=overlap_pairs,
        )
    return losses


__all__ = ["SSMTrainingConfig", "build_inputs_from_batch", "run_chunked", "run_full"]
