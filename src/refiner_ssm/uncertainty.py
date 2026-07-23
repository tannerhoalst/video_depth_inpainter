from __future__ import annotations

import torch
from torch import Tensor

from .confidence_contract import compute_c_final, flatten_bt_hw, require_prob_map


def refined_depth_confidence(
    conf_depth: Tensor,
    conf_covis_sharp: Tensor,
) -> Tensor:
    """Attach calibrated upstream confidence to a refined inverse-depth sequence.

    The current Refiner has no calibrated uncertainty head. Its deployable confidence is
    therefore the strict conjunction of ConfidenceNet metric safety and sharp temporal
    covisibility, without the training-only confidence floor.
    """
    confidence = compute_c_final(conf_depth, conf_covis_sharp, floor=0.0)
    confidence = flatten_bt_hw("refined_depth_confidence", confidence)
    require_prob_map("refined_depth_confidence", confidence)
    return torch.nan_to_num(confidence, nan=0.0, posinf=0.0, neginf=0.0)


def refined_depth_uncertainty(
    conf_depth: Tensor,
    conf_covis_sharp: Tensor,
) -> Tensor:
    """Return uncertainty in [0, 1], where one means untrusted refined depth."""
    return 1.0 - refined_depth_confidence(conf_depth, conf_covis_sharp)


__all__ = ["refined_depth_confidence", "refined_depth_uncertainty"]
