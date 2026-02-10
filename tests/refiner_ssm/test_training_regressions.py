from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from refiner_ssm.training import train_step


class _TinyStateModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.0))

    def forward(self, inputs, ssm_state=None, return_state=False, inference_params=None):
        del inference_params
        rho = inputs.rho_pro
        if ssm_state is None:
            state = torch.zeros((rho.shape[0], 1, 1, 1), dtype=rho.dtype, device=rho.device)
        else:
            state = ssm_state
        outs = []
        next_state = state
        for t in range(rho.shape[1]):
            next_state = next_state + self.scale * rho[:, t : t + 1, :1, :1]
            outs.append(rho[:, t : t + 1] + next_state)
        rho_out = torch.cat(outs, dim=1)
        out = SimpleNamespace(
            rho_final=rho_out,
            delta_rho_up=torch.zeros_like(rho_out).unsqueeze(2),
        )
        if return_state:
            return out, next_state
        return out


class _CountingSGD(torch.optim.SGD):
    def __init__(self, params, lr: float) -> None:
        super().__init__(params, lr=lr)
        self.step_calls = 0

    def step(self, closure=None):
        self.step_calls += 1
        return super().step(closure=closure)


def _batch() -> dict[str, torch.Tensor]:
    rho = torch.arange(16, dtype=torch.float32).view(1, 4, 2, 2)
    half = torch.full_like(rho, 0.5)
    zeros = torch.zeros_like(rho)
    return {
        "rho_pro": rho,
        "conf_depth": half,
        "conf_covis_sharp": half,
        "err_u": zeros,
        "f_flicker": zeros,
    }


def _loss_fn(*, rho_final, delta_rho_up, batch):
    del delta_rho_up, batch
    return {"total": rho_final.mean()}


def _loss_tail_only(*, rho_final, delta_rho_up, batch):
    del delta_rho_up, batch
    return {"total": rho_final[:, 2:].mean()}


def _run_scale_after_update(
    *,
    chunk_len: int,
    detach_state_between_chunks: bool,
    batch: dict[str, torch.Tensor] | None = None,
    loss_fn=_loss_fn,
) -> tuple[float, int]:
    model = _TinyStateModel()
    optimizer = _CountingSGD(model.parameters(), lr=1e-3)
    train_step(
        model,
        _batch() if batch is None else batch,
        loss_fn,
        optimizer,
        chunk_len=chunk_len,
        detach_state_between_chunks=detach_state_between_chunks,
    )
    return float(model.scale.detach().item()), optimizer.step_calls


def test_train_step_chunked_connected_matches_full_update() -> None:
    full_scale, _ = _run_scale_after_update(chunk_len=0, detach_state_between_chunks=False)
    chunk_scale, _ = _run_scale_after_update(chunk_len=2, detach_state_between_chunks=False)
    assert chunk_scale == pytest.approx(full_scale, rel=1e-6, abs=1e-6)


def test_train_step_chunked_detached_changes_update() -> None:
    boundary_batch = _batch()
    boundary_batch["rho_pro"] = torch.tensor(
        [[[[2.0]], [[2.0]], [[0.0]], [[0.0]]]],
        dtype=torch.float32,
    ).expand(1, 4, 2, 2)
    full_scale, _ = _run_scale_after_update(
        chunk_len=0,
        detach_state_between_chunks=False,
        batch=boundary_batch,
        loss_fn=_loss_tail_only,
    )
    detached_scale, _ = _run_scale_after_update(
        chunk_len=2,
        detach_state_between_chunks=True,
        batch=boundary_batch,
        loss_fn=_loss_tail_only,
    )
    assert detached_scale != pytest.approx(full_scale, rel=1e-4, abs=1e-4)


def test_train_step_chunked_uses_single_optimizer_step() -> None:
    _, step_calls = _run_scale_after_update(chunk_len=2, detach_state_between_chunks=False)
    assert step_calls == 1
