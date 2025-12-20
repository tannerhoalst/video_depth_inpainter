"""Calibration helpers for ConfidenceNet outputs."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def logits_from_probs(p: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    p = torch.clamp(p, eps, 1.0 - eps)
    return torch.log(p) - torch.log1p(-p)


def apply_temperature_probs(p: torch.Tensor, temperature: float) -> torch.Tensor:
    logits = logits_from_probs(p)
    temp = torch.tensor(float(temperature), device=logits.device, dtype=logits.dtype)
    return torch.sigmoid(logits / temp)


def fit_temperature(
    logits: torch.Tensor,
    targets: torch.Tensor,
    max_iter: int = 50,
) -> float:
    t = torch.tensor(1.0, device=logits.device, dtype=logits.dtype, requires_grad=True)
    opt = torch.optim.LBFGS([t], max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        temp = torch.clamp(t, min=1e-3)
        preds = torch.sigmoid(logits / temp)
        loss = F.binary_cross_entropy(preds, targets)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.clamp(t, min=1e-3).detach().cpu().item())


def fit_linear_scale(pred: np.ndarray, target: np.ndarray) -> Tuple[float, float]:
    x = pred.reshape(-1).astype(np.float64)
    y = target.reshape(-1).astype(np.float64)
    if x.size == 0:
        return 1.0, 0.0
    A = np.stack([x, np.ones_like(x)], axis=1)
    sol, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    return float(sol[0]), float(sol[1])


def apply_calibration(
    outputs: Dict[str, torch.Tensor],
    calib: Optional[Dict[str, float]],
) -> Dict[str, torch.Tensor]:
    if not calib:
        return outputs
    out = dict(outputs)
    temps = calib.get("temperature", {}) if isinstance(calib.get("temperature", {}), dict) else {}
    for key, t in temps.items():
        if key in out:
            out[key] = apply_temperature_probs(out[key], float(t))
    if "e_u" in out and "eu_scale" in calib:
        scale = float(calib.get("eu_scale", 1.0))
        bias = float(calib.get("eu_bias", 0.0))
        out["e_u"] = out["e_u"] * scale + bias
    return out


__all__ = [
    "logits_from_probs",
    "apply_temperature_probs",
    "fit_temperature",
    "fit_linear_scale",
    "apply_calibration",
]
