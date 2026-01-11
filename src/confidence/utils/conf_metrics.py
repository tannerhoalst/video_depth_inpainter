"""Metrics for confidence evaluation (AUSE, sparsification, calibration)."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))


def _flatten_with_mask(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    mask = mask.astype(bool)
    if mask.shape != x.shape:
        raise ValueError(f"Mask shape {mask.shape} does not match {x.shape}")
    return x[mask].reshape(-1)


def sparsification_curve(
    errors: np.ndarray,
    uncertainty: np.ndarray,
    mask: np.ndarray,
    num_points: int = 50,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (fractions_removed, mean_error_remaining)."""
    err = _flatten_with_mask(errors, mask)
    unc = _flatten_with_mask(uncertainty, mask)
    n = err.size
    if n == 0:
        return np.array([]), np.array([])
    order = np.argsort(unc)[::-1]  # remove most uncertain first
    err_sorted = err[order]
    cum = np.cumsum(err_sorted)
    total = cum[-1]
    fracs = np.linspace(0.0, 1.0, num_points)
    curve = np.zeros_like(fracs)
    for i, frac in enumerate(fracs):
        k = int(round(frac * n))
        if k <= 0:
            curve[i] = total / n
        elif k >= n:
            curve[i] = 0.0
        else:
            remain_sum = total - cum[k - 1]
            curve[i] = remain_sum / float(n - k)
    return fracs, curve


def ause(
    errors: np.ndarray,
    uncertainty: np.ndarray,
    mask: np.ndarray,
    num_points: int = 50,
) -> float:
    fracs, curve = sparsification_curve(errors, uncertainty, mask, num_points=num_points)
    if fracs.size == 0:
        return float("nan")
    _, oracle = sparsification_curve(errors, errors, mask, num_points=num_points)
    return _trapz(curve - oracle, fracs)


def ece_soft(
    preds: np.ndarray,
    targets: np.ndarray,
    mask: np.ndarray,
    num_bins: int = 15,
) -> Tuple[float, List[Dict[str, float]]]:
    pred = _flatten_with_mask(preds, mask)
    tgt = _flatten_with_mask(targets, mask)
    n = pred.size
    if n == 0:
        return float("nan"), []
    bins = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    stats: List[Dict[str, float]] = []
    for i in range(num_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == num_bins - 1:
            sel = (pred >= lo) & (pred <= hi)
        else:
            sel = (pred >= lo) & (pred < hi)
        cnt = int(sel.sum())
        if cnt == 0:
            stats.append({"bin": i, "count": 0, "pred_mean": 0.0, "target_mean": 0.0})
            continue
        pred_mean = float(pred[sel].mean())
        tgt_mean = float(tgt[sel].mean())
        ece += abs(pred_mean - tgt_mean) * (cnt / n)
        stats.append({"bin": i, "count": cnt, "pred_mean": pred_mean, "target_mean": tgt_mean})
    return float(ece), stats


def brier_score(preds: np.ndarray, targets: np.ndarray, mask: np.ndarray) -> float:
    pred = _flatten_with_mask(preds, mask)
    tgt = _flatten_with_mask(targets, mask)
    if pred.size == 0:
        return float("nan")
    return float(np.mean((pred - tgt) ** 2))


__all__ = ["sparsification_curve", "ause", "ece_soft", "brier_score"]
