from __future__ import annotations

from typing import Dict

import torch

from .model import SSMInputs, SSMRefiner


@torch.no_grad()
def check_streaming_determinism(
    model: SSMRefiner, inputs: SSMInputs, chunk_size: int
) -> Dict[str, float]:
    model.eval()
    full_out = model(inputs)
    full_rho = full_out.rho_final

    state = None
    chunks = []
    for start in range(0, full_rho.shape[1], chunk_size):
        chunk_inputs = inputs.slice_time(start, min(start + chunk_size, full_rho.shape[1]))
        chunk_out, state = model(chunk_inputs, ssm_state=state, return_state=True)
        chunks.append(chunk_out.rho_final)

    chunked_rho = torch.cat(chunks, dim=1)
    diff = (full_rho - chunked_rho).abs()
    return {"max_abs": diff.max().item(), "mean_abs": diff.mean().item()}
