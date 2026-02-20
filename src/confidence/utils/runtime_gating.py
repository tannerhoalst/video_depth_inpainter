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


def compute_c_final(
    c_depth_like: torch.Tensor,
    c_covis_sharp: torch.Tensor,
) -> torch.Tensor:
    """Legacy refiner gate helper; in upgraded confidence, c_depth_like is typically p_safe."""
    return torch.clamp(c_depth_like, 0.0, 1.0) * torch.clamp(c_covis_sharp, 0.0, 1.0)


def masked_min(
    a: torch.Tensor,
    b: torch.Tensor,
    valid_a: torch.Tensor,
    valid_b: torch.Tensor,
    *,
    fill: float = 0.0,
) -> torch.Tensor:
    inf = torch.full_like(a, float("inf"))
    a_eff = torch.where(valid_a > 0.5, a, inf)
    b_eff = torch.where(valid_b > 0.5, b, inf)
    out = torch.minimum(a_eff, b_eff)
    valid = (valid_a > 0.5) | (valid_b > 0.5)
    return torch.where(valid, out, torch.full_like(out, float(fill)))


def masked_max(
    a: torch.Tensor,
    b: torch.Tensor,
    valid_a: torch.Tensor,
    valid_b: torch.Tensor,
    *,
    fill: float = 0.0,
) -> torch.Tensor:
    ninf = torch.full_like(a, float("-inf"))
    a_eff = torch.where(valid_a > 0.5, a, ninf)
    b_eff = torch.where(valid_b > 0.5, b, ninf)
    out = torch.maximum(a_eff, b_eff)
    valid = (valid_a > 0.5) | (valid_b > 0.5)
    return torch.where(valid, out, torch.full_like(out, float(fill)))


def compute_temporal_disagreement(
    r_prev_raw: torch.Tensor,
    r_next_raw: torch.Tensor,
    valid_prev: torch.Tensor,
    valid_next: torch.Tensor,
    *,
    r_max: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r_prev_clip = torch.clamp(r_prev_raw, min=0.0, max=float(r_max))
    r_next_clip = torch.clamp(r_next_raw, min=0.0, max=float(r_max))
    valid_temporal = ((valid_prev > 0.5) | (valid_next > 0.5)).to(dtype=r_prev_raw.dtype)
    r_temporal = masked_min(r_prev_clip, r_next_clip, valid_prev, valid_next, fill=0.0)
    r_temporal_max = masked_max(r_prev_clip, r_next_clip, valid_prev, valid_next, fill=0.0)
    return r_temporal, r_temporal_max, valid_temporal


def _normal_cdf(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


def compute_p_safe(
    mu_u: torch.Tensor,
    sigma_u: torch.Tensor,
    *,
    delta_u_tol: float,
    eps_u: float,
) -> torch.Tensor:
    z = (math.log(float(delta_u_tol) + float(eps_u)) - mu_u) / torch.clamp(sigma_u, min=1e-6)
    # Default fast approximation; calibration absorbs residual mismatch.
    return torch.clamp(_normal_cdf(z), 0.0, 1.0)


def compute_support(
    valid_temporal: torch.Tensor,
    c_covis_sharp_bi: torch.Tensor,
    p_safe: torch.Tensor,
    w_pose: torch.Tensor,
) -> torch.Tensor:
    support = valid_temporal * c_covis_sharp_bi * p_safe * w_pose
    return torch.clamp(support, 0.0, 1.0)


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
    "compute_c_final",
    "compute_p_safe",
    "compute_risk_median",
    "compute_risk_quantile",
    "compute_support",
    "compute_temporal_disagreement",
    "masked_max",
    "masked_min",
]
