from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import torch
from torch import Tensor

from .model import SSMInputs, SSMRefiner


@dataclass
class SSMRuntimeConfig:
    keyframe_interval: int = 120
    keyframe_weight: float = 0.8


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


__all__ = ["SSMRuntimeConfig", "refine_sequence"]
