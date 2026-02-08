"""Calibration helpers for ConfidenceNet outputs."""

from __future__ import annotations

from typing import Dict, Iterable, Mapping, Optional, Tuple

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


def fit_isotonic(
    pred: np.ndarray,
    target: np.ndarray,
    max_points: int = 200,
) -> Tuple[np.ndarray, np.ndarray]:
    x = pred.reshape(-1).astype(np.float64)
    y = target.reshape(-1).astype(np.float64)
    if x.size == 0:
        return np.array([0.0, 1.0], dtype=np.float32), np.array([0.0, 1.0], dtype=np.float32)
    order = np.argsort(x)
    x_sorted = x[order]
    y_sorted = y[order]

    blocks = []
    for xi, yi in zip(x_sorted, y_sorted):
        blocks.append([xi, xi, yi, 1.0, yi])  # min_x, max_x, sum_y, sum_w, mean
        while len(blocks) >= 2 and blocks[-2][4] > blocks[-1][4]:
            b2 = blocks.pop()
            b1 = blocks.pop()
            sum_y = b1[2] + b2[2]
            sum_w = b1[3] + b2[3]
            mean = sum_y / sum_w
            blocks.append([b1[0], b2[1], sum_y, sum_w, mean])

    xs = np.array([b[1] for b in blocks], dtype=np.float64)
    ys = np.array([b[4] for b in blocks], dtype=np.float64)

    xs[0] = min(xs[0], x_sorted[0])
    xs[-1] = max(xs[-1], x_sorted[-1])

    if max_points is not None and max_points > 1 and xs.size > max_points:
        xi = np.linspace(xs[0], xs[-1], max_points)
        yi = np.interp(xi, xs, ys)
        xs, ys = xi, yi

    return xs.astype(np.float32), ys.astype(np.float32)


def apply_isotonic_probs(
    p: torch.Tensor, knots: Iterable[float], values: Iterable[float]
) -> torch.Tensor:
    x = torch.tensor(list(knots), device=p.device, dtype=p.dtype)
    y = torch.tensor(list(values), device=p.device, dtype=p.dtype)
    if x.numel() == 0 or y.numel() == 0:
        return p
    if x.numel() == 1:
        return torch.full_like(p, float(y[0].item()))
    idx = torch.bucketize(p, x, right=True)
    idx = torch.clamp(idx, 1, x.numel() - 1)
    x0 = x[idx - 1]
    x1 = x[idx]
    y0 = y[idx - 1]
    y1 = y[idx]
    denom = torch.where((x1 - x0).abs() < 1e-8, torch.ones_like(x1), x1 - x0)
    t = torch.clamp((p - x0) / denom, 0.0, 1.0)
    return y0 + t * (y1 - y0)


def apply_calibration(
    outputs: Dict[str, torch.Tensor],
    calib: Optional[Mapping[str, object]],
) -> Dict[str, torch.Tensor]:
    def _to_float_strict(field: str, value: object, default: float) -> float:
        if value is None:
            return float(default)
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            text = value.strip()
            if not text:
                raise ValueError(f"Calibration field '{field}' must be numeric, got empty string.")
            try:
                return float(text)
            except ValueError as exc:
                raise ValueError(
                    f"Calibration field '{field}' must be numeric, got {value!r}."
                ) from exc
        raise TypeError(
            f"Calibration field '{field}' must be numeric, got {type(value).__name__}."
        )

    out = dict(outputs)
    calib_map = dict(calib) if calib is not None else {}
    temps_obj = calib_map.get("temperature", {})
    iso_obj = calib_map.get("isotonic", {})
    temps = temps_obj if isinstance(temps_obj, dict) else {}
    iso = iso_obj if isinstance(iso_obj, dict) else {}

    for key, t in temps.items():
        if key in out and key not in iso:
            out[key] = apply_temperature_probs(
                out[key],
                _to_float_strict(f"temperature.{key}", t, 1.0),
            )
    for key, mapping in iso.items():
        if key in out and isinstance(mapping, dict):
            knots = mapping.get("x", [])
            values = mapping.get("y", [])
            out[key] = apply_isotonic_probs(out[key], knots, values)
    if "e_u" in out:
        eu_eps = _to_float_strict("eu_log_eps", calib_map.get("eu_log_eps"), 1e-6)
        log_eu = out["e_u"]
        if "eu_scale" in calib_map:
            scale = _to_float_strict("eu_scale", calib_map.get("eu_scale"), 1.0)
            bias = _to_float_strict("eu_bias", calib_map.get("eu_bias"), 0.0)
            log_eu = log_eu * scale + bias
        log_min = calib_map.get("eu_log_min")
        log_max = calib_map.get("eu_log_max")
        if log_min is not None or log_max is not None:
            min_val = (
                _to_float_strict("eu_log_min", log_min, -float("inf"))
                if log_min is not None
                else -float("inf")
            )
            max_val = (
                _to_float_strict("eu_log_max", log_max, float("inf"))
                if log_max is not None
                else float("inf")
            )
            log_eu = torch.clamp(log_eu, min=min_val, max=max_val)
        out["e_u"] = torch.clamp(torch.exp(log_eu) - eu_eps, min=0.0)
    return out


__all__ = [
    "logits_from_probs",
    "apply_temperature_probs",
    "fit_temperature",
    "fit_linear_scale",
    "fit_isotonic",
    "apply_isotonic_probs",
    "apply_calibration",
]
