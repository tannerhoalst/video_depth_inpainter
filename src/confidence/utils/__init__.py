"""Utility functions for ConfidenceNet data processing."""

from .conf_features import (
    build_confidence_feature_stack,
    luminance,
    grad_mag,
    local_contrast_normalize,
)
from .appearance_augment import AppearanceAugmentConfig, ConfidenceAppearanceAugment
from .conf_metrics import ause, brier_score, ece_soft, sparsification_curve
from .conf_calibration import (
    apply_calibration,
    apply_temperature_probs,
    fit_linear_scale,
    fit_temperature,
    logits_from_probs,
)
from .runtime_gating import compute_c_covis_sharp, compute_c_final

__all__ = [
    "build_confidence_feature_stack",
    "luminance",
    "grad_mag",
    "local_contrast_normalize",
    "AppearanceAugmentConfig",
    "ConfidenceAppearanceAugment",
    "ause",
    "brier_score",
    "ece_soft",
    "sparsification_curve",
    "apply_calibration",
    "apply_temperature_probs",
    "fit_linear_scale",
    "fit_temperature",
    "logits_from_probs",
    "compute_c_covis_sharp",
    "compute_c_final",
]
