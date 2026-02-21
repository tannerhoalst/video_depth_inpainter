from __future__ import annotations

import math

import torch
from confidence.utils.runtime_gating import (
    compute_p_safe,
    compute_temporal_disagreement,
    masked_max,
    masked_min,
)


def test_compute_p_safe_uses_student_t_nu3_cdf() -> None:
    mu = torch.tensor([[0.0, 0.2], [-0.4, 0.8]], dtype=torch.float32)
    sigma = torch.tensor([[0.5, 0.7], [0.9, 1.1]], dtype=torch.float32)
    delta_u_tol = 1.5
    eps_u = 1e-2

    z = (math.log(delta_u_tol + eps_u) - mu) / sigma.clamp_min(1e-6)
    sqrt3 = math.sqrt(3.0)
    expected = 0.5 + (torch.atan(z / sqrt3) + (z * sqrt3) / (z.square() + 3.0)) / math.pi
    expected = torch.clamp(expected, 0.0, 1.0)

    got = compute_p_safe(
        mu,
        sigma,
        delta_u_tol=delta_u_tol,
        eps_u=eps_u,
        nu=3.0,
    )
    assert torch.allclose(got, expected, atol=1e-6, rtol=1e-6)


def test_masked_reductions_are_finite_and_respect_directional_validity() -> None:
    a = torch.tensor([[1.0, 9.0, 3.0, 7.0]], dtype=torch.float32)
    b = torch.tensor([[2.0, 4.0, 5.0, 6.0]], dtype=torch.float32)
    valid_a = torch.tensor([[1.0, 0.0, 1.0, 0.0]], dtype=torch.float32)
    valid_b = torch.tensor([[0.0, 1.0, 1.0, 0.0]], dtype=torch.float32)

    out_min = masked_min(a, b, valid_a, valid_b, fill=0.0)
    out_max = masked_max(a, b, valid_a, valid_b, fill=0.0)

    assert torch.isfinite(out_min).all()
    assert torch.isfinite(out_max).all()
    assert torch.allclose(out_min, torch.tensor([[1.0, 4.0, 3.0, 0.0]]))
    assert torch.allclose(out_max, torch.tensor([[1.0, 4.0, 5.0, 0.0]]))


def test_temporal_disagreement_zeros_out_invalid_pixels() -> None:
    r_prev = torch.tensor([[0.4, 0.8, 0.2]], dtype=torch.float32)
    r_next = torch.tensor([[0.3, 0.1, 0.9]], dtype=torch.float32)
    valid_prev = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)
    valid_next = torch.tensor([[1.0, 0.0, 1.0]], dtype=torch.float32)

    r_temporal, r_temporal_max, valid_temporal = compute_temporal_disagreement(
        r_prev,
        r_next,
        valid_prev,
        valid_next,
        r_max=0.5,
    )

    assert torch.allclose(valid_temporal, torch.tensor([[1.0, 0.0, 1.0]]))
    assert torch.allclose(r_temporal, torch.tensor([[0.3, 0.0, 0.5]]))
    assert torch.allclose(r_temporal_max, torch.tensor([[0.4, 0.0, 0.5]]))
