"""Runtime gating helpers for ConfidenceNet outputs."""

from __future__ import annotations

import torch


def compute_c_final(c_depth: torch.Tensor, c_stereo: torch.Tensor, c_covis: torch.Tensor) -> torch.Tensor:
    """Compute final warp confidence c_final = c_depth * c_stereo * c_covis."""
    return c_depth * c_stereo * c_covis


__all__ = ["compute_c_final"]
