from __future__ import annotations

from typing import Dict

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
    )


def run_full(model: SSMRefiner, inputs: SSMInputs) -> Tensor:
    out = model(inputs)
    return out.rho_final


def train_step(
    model: SSMRefiner,
    batch: Dict[str, Tensor],
    loss_fn,
    optimizer: torch.optim.Optimizer,
) -> Dict[str, Tensor]:
    model.train()
    inputs = build_inputs_from_batch(batch)

    out = model(inputs)
    rho_final = out.rho_final
    delta_rho_guided = out.delta_rho_guided

    losses = loss_fn(
        rho_final=rho_final,
        delta_rho_guided=delta_rho_guided,
        batch=batch,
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
) -> Dict[str, Tensor]:
    model.eval()
    inputs = build_inputs_from_batch(batch)
    with torch.no_grad():
        out = model(inputs)
        rho_final = out.rho_final
        delta_rho_guided = out.delta_rho_guided
        losses = loss_fn(
            rho_final=rho_final,
            delta_rho_guided=delta_rho_guided,
            batch=batch,
        )
    return losses


__all__ = [
    "build_inputs_from_batch",
    "run_full",
    "train_step",
    "eval_step",
]
