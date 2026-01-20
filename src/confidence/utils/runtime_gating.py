"""Runtime gating helpers for ConfidenceNet outputs."""

from __future__ import annotations

import torch


def compute_c_covis_sharp(
    c_covis: torch.Tensor,
    b_covis: torch.Tensor,
    beta: float = 0.5,
) -> torch.Tensor:
    """Sharpen covisibility by subtracting a boundary probability band."""
    return torch.clamp(c_covis - float(beta) * b_covis, 0.0, 1.0)


def compute_c_final(
    c_depth: torch.Tensor,
    c_covis: torch.Tensor,
    b_covis: torch.Tensor | None = None,
    beta: float = 0.5,
) -> torch.Tensor:
    """Compute final warp confidence c_final = c_depth * c_covis_sharp."""
    if b_covis is None:
        raise ValueError("b_covis is required to compute c_covis_sharp.")
    c_use = compute_c_covis_sharp(c_covis, b_covis, beta)
    return c_depth * c_use


__all__ = ["compute_c_covis_sharp", "compute_c_final"]
