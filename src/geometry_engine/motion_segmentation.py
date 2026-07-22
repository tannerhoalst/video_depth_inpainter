from __future__ import annotations

import numpy as np

from .config import MotionConfig


def static_dynamic_probabilities(
    reprojection_error: np.ndarray,
    flow_confidence: np.ndarray,
    valid: np.ndarray,
    config: MotionConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate calibrated-form motion posteriors from rigid residual evidence."""
    error = np.asarray(reprojection_error, dtype=np.float64)
    confidence = np.asarray(flow_confidence, dtype=np.float64)
    mask = np.asarray(valid, dtype=bool)
    if error.shape != confidence.shape or error.shape != mask.shape:
        raise ValueError("Motion inputs must have identical shapes.")

    sigma = config.static_sigma_px / np.sqrt(np.clip(confidence, 0.05, 1.0))
    static_likelihood = np.exp(-0.5 * (error / sigma) ** 2) / sigma
    dynamic_scale = max(float(np.quantile(error[mask], 0.95)) if mask.any() else 10.0, 5.0)
    dynamic_likelihood = np.full_like(error, 1.0 / dynamic_scale)
    numerator = config.static_prior * static_likelihood
    denominator = numerator + (1.0 - config.static_prior) * dynamic_likelihood
    static = numerator / np.maximum(denominator, 1e-12)
    static = np.clip(static, config.probability_floor, 1.0 - config.probability_floor)
    static = np.where(mask, static, 0.0).astype(np.float32)
    dynamic = np.where(mask, 1.0 - static, 0.0).astype(np.float32)
    return static, dynamic
