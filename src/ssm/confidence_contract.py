from __future__ import annotations

import math
from typing import Tuple

import torch
from torch import Tensor


def flatten_bt_hw(name: str, x: Tensor) -> Tensor:
    if x.dim() == 5:
        if x.shape[2] != 1:
            raise ValueError(
                f"{name} must have exactly one channel when 5D, got shape {tuple(x.shape)}."
            )
        return x[:, :, 0]
    if x.dim() == 4:
        return x
    raise ValueError(f"{name} must be shaped (B,T,H,W) or (B,T,1,H,W), got {tuple(x.shape)}.")


def _min_max(name: str, x: Tensor) -> Tuple[float, float]:
    if x.numel() == 0:
        raise ValueError(f"{name} cannot be empty.")
    x_min = float(x.min().item())
    x_max = float(x.max().item())
    return x_min, x_max


def require_finite(name: str, x: Tensor) -> None:
    if not bool(torch.isfinite(x).all().item()):
        raise ValueError(f"{name} contains non-finite values.")


def require_prob_map(name: str, x: Tensor) -> None:
    require_finite(name, x)
    x_min, x_max = _min_max(name, x)
    if x_min < 0.0 or x_max > 1.0:
        raise ValueError(f"{name} must be in [0,1], got min={x_min:.6g}, max={x_max:.6g}.")


def require_non_negative(name: str, x: Tensor) -> None:
    require_finite(name, x)
    x_min, _ = _min_max(name, x)
    if x_min < 0.0:
        raise ValueError(f"{name} must be >= 0, got min={x_min:.6g}.")


def require_positive_scale(name: str, x: Tensor) -> None:
    require_finite(name, x)
    x_min, _ = _min_max(name, x)
    if x_min <= 0.0:
        raise ValueError(f"{name} must be > 0, got min={x_min:.6g}.")


def validate_c_final_floor(floor: float) -> float:
    floor_f = float(floor)
    if not math.isfinite(floor_f) or floor_f < 0.0 or floor_f > 1.0:
        raise ValueError(f"c_final_floor must be finite and in [0,1], got {floor_f}.")
    return floor_f


def compute_c_final(
    conf_depth: Tensor,
    conf_covis_sharp: Tensor,
    *,
    floor: float,
) -> Tensor:
    conf_depth_bt = flatten_bt_hw("conf_depth", conf_depth)
    conf_covis_sharp_bt = flatten_bt_hw("conf_covis_sharp", conf_covis_sharp)
    if conf_depth_bt.shape != conf_covis_sharp_bt.shape:
        raise ValueError(
            "conf_depth and conf_covis_sharp must have the same shape after channel flattening; "
            f"got {tuple(conf_depth_bt.shape)} vs {tuple(conf_covis_sharp_bt.shape)}."
        )
    require_prob_map("conf_depth", conf_depth_bt)
    require_prob_map("conf_covis_sharp", conf_covis_sharp_bt)
    c_final = conf_depth_bt * conf_covis_sharp_bt
    c_floor = validate_c_final_floor(floor)
    if c_floor > 0.0:
        c_final = torch.clamp(c_final, min=c_floor, max=1.0)
    return c_final


__all__ = [
    "compute_c_final",
    "flatten_bt_hw",
    "require_finite",
    "require_non_negative",
    "require_positive_scale",
    "require_prob_map",
    "validate_c_final_floor",
]
