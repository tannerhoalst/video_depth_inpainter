"""Runtime gating helpers for upgraded confidence outputs."""

from __future__ import annotations

import math
from typing import Tuple

import torch


def clamp_logvar_to_sigma(
    logvar: torch.Tensor,
    *,
    v_min: float,
    v_max: float,
) -> torch.Tensor:
    return torch.exp(0.5 * torch.clamp(logvar, min=float(v_min), max=float(v_max)))


def compute_c_covis_sharp(c_covis: torch.Tensor) -> torch.Tensor:
    """Directional covisibility heads are already boundary-aware in the upgraded recipe."""
    return torch.clamp(c_covis, 0.0, 1.0)


def compute_c_covis_sharp_bidirectional(
    c_covis_prev: torch.Tensor,
    c_covis_next: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    c_prev = compute_c_covis_sharp(c_covis_prev)
    c_next = compute_c_covis_sharp(c_covis_next)
    return c_prev, c_next, torch.maximum(c_prev, c_next)


def masked_min(
    a: torch.Tensor,
    b: torch.Tensor,
    valid_a: torch.Tensor,
    valid_b: torch.Tensor,
    *,
    fill: float = 0.0,
) -> torch.Tensor:
    valid_a_b = valid_a > 0.5
    valid_b_b = valid_b > 0.5
    both = valid_a_b & valid_b_b
    only_a = valid_a_b & (~valid_b_b)
    only_b = valid_b_b & (~valid_a_b)

    out = torch.full_like(a, float(fill))
    out = torch.where(both, torch.minimum(a, b), out)
    out = torch.where(only_a, a, out)
    out = torch.where(only_b, b, out)
    return out


def masked_max(
    a: torch.Tensor,
    b: torch.Tensor,
    valid_a: torch.Tensor,
    valid_b: torch.Tensor,
    *,
    fill: float = 0.0,
) -> torch.Tensor:
    valid_a_b = valid_a > 0.5
    valid_b_b = valid_b > 0.5
    both = valid_a_b & valid_b_b
    only_a = valid_a_b & (~valid_b_b)
    only_b = valid_b_b & (~valid_a_b)

    out = torch.full_like(a, float(fill))
    out = torch.where(both, torch.maximum(a, b), out)
    out = torch.where(only_a, a, out)
    out = torch.where(only_b, b, out)
    return out


def compute_temporal_disagreement(
    r_prev_raw: torch.Tensor,
    r_next_raw: torch.Tensor,
    valid_prev: torch.Tensor,
    valid_next: torch.Tensor,
    *,
    r_max: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r_prev_clean = torch.nan_to_num(r_prev_raw, nan=float(r_max), posinf=float(r_max), neginf=0.0)
    r_next_clean = torch.nan_to_num(r_next_raw, nan=float(r_max), posinf=float(r_max), neginf=0.0)
    r_prev_clip = torch.clamp(r_prev_clean, min=0.0, max=float(r_max))
    r_next_clip = torch.clamp(r_next_clean, min=0.0, max=float(r_max))
    valid_prev_clean = torch.nan_to_num(valid_prev, nan=0.0, posinf=1.0, neginf=0.0)
    valid_next_clean = torch.nan_to_num(valid_next, nan=0.0, posinf=1.0, neginf=0.0)
    valid_temporal = ((valid_prev_clean > 0.5) | (valid_next_clean > 0.5)).to(
        dtype=r_prev_raw.dtype
    )
    r_temporal = masked_min(
        r_prev_clip,
        r_next_clip,
        valid_prev_clean,
        valid_next_clean,
        fill=0.0,
    )
    r_temporal_max = masked_max(
        r_prev_clip,
        r_next_clip,
        valid_prev_clean,
        valid_next_clean,
        fill=0.0,
    )
    return r_temporal, r_temporal_max, valid_temporal


def _normal_cdf(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


def _student_t_cdf_nu3(x: torch.Tensor) -> torch.Tensor:
    """Exact Student-t CDF for nu=3."""
    sqrt3 = math.sqrt(3.0)
    x_sq = x * x
    return 0.5 + (
        torch.atan(x / sqrt3) + (x * sqrt3) / (x_sq + 3.0)
    ) / math.pi


def _student_t_cdf(x: torch.Tensor, *, nu: float) -> torch.Tensor:
    nu_val = float(nu)
    if not math.isfinite(nu_val) or nu_val <= 0.0:
        raise ValueError(f"nu must be finite and > 0, got {nu}.")
    if abs(nu_val - 3.0) < 1e-6:
        return _student_t_cdf_nu3(x)
    if abs(nu_val - 1.0) < 1e-6:
        # Cauchy CDF.
        return 0.5 + torch.atan(x) / math.pi
    if nu_val >= 1e6:
        return _normal_cdf(x)
    if not hasattr(torch.special, "betainc"):
        raise RuntimeError(
            "torch.special.betainc is required for generic Student-t CDF evaluation."
        )

    # F_t(x; nu) = 1 - 0.5 * I_{nu/(nu+x^2)}(nu/2, 1/2) for x >= 0, mirrored for x < 0.
    nu_t = torch.tensor(nu_val, dtype=x.dtype, device=x.device)
    t = nu_t / (nu_t + x.square())
    ibeta = torch.special.betainc(0.5 * nu_t, torch.tensor(0.5, dtype=x.dtype, device=x.device), t)
    return torch.where(x >= 0, 1.0 - 0.5 * ibeta, 0.5 * ibeta)


def compute_p_safe(
    mu_u: torch.Tensor,
    sigma_u: torch.Tensor,
    *,
    delta_u_tol: float,
    eps_u: float,
    nu: float = 3.0,
) -> torch.Tensor:
    z = (math.log(float(delta_u_tol) + float(eps_u)) - mu_u) / torch.clamp(sigma_u, min=1e-6)
    return torch.clamp(_student_t_cdf(z, nu=nu), 0.0, 1.0)


def compute_directional_support(
    rigid_valid: torch.Tensor,
    c_covis_directional: torch.Tensor,
    p_safe: torch.Tensor,
    geometry_reliability: torch.Tensor,
    static_probability: torch.Tensor,
) -> torch.Tensor:
    support = (
        rigid_valid
        * c_covis_directional
        * p_safe
        * geometry_reliability
        * static_probability
    )
    return torch.clamp(support, 0.0, 1.0)


def compute_bidirectional_support(
    support_prev: torch.Tensor,
    support_next: torch.Tensor,
) -> torch.Tensor:
    if support_prev.shape != support_next.shape:
        raise ValueError("Directional supports must have matching shapes.")
    return torch.maximum(support_prev, support_next)


def compute_risk_median(mu: torch.Tensor, eps: float) -> torch.Tensor:
    return torch.clamp(torch.exp(mu) - float(eps), min=0.0)


def compute_risk_quantile(
    mu: torch.Tensor,
    sigma: torch.Tensor,
    *,
    t_quantile: float,
    eps: float,
) -> torch.Tensor:
    log_risk = mu + float(t_quantile) * sigma
    return torch.clamp(torch.exp(log_risk) - float(eps), min=0.0)


__all__ = [
    "clamp_logvar_to_sigma",
    "compute_c_covis_sharp",
    "compute_c_covis_sharp_bidirectional",
    "compute_p_safe",
    "compute_risk_median",
    "compute_risk_quantile",
    "compute_bidirectional_support",
    "compute_directional_support",
    "compute_temporal_disagreement",
    "masked_max",
    "masked_min",
]
