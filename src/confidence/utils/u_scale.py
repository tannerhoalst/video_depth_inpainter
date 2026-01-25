"""Helpers for resolving u_scale values from numeric or file specs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np

UScaleSpec = Optional[Union[int, float, str, Path]]


def parse_u_scale_spec(spec: UScaleSpec) -> Tuple[Optional[float], Optional[Path]]:
    """Return (value, path) parsed from a scalar or path-like spec."""
    if spec is None:
        return None, None
    if isinstance(spec, (int, float)):
        return float(spec), None
    if isinstance(spec, Path):
        return None, spec
    if isinstance(spec, str):
        stripped = spec.strip()
        if not stripped:
            return None, None
        try:
            return float(stripped), None
        except ValueError:
            return None, Path(stripped)
    raise TypeError(f"Unsupported u_scale spec type: {type(spec).__name__}")


def _load_u_scale_file(path: Path) -> float:
    if not path.exists():
        raise FileNotFoundError(f"u_scale file not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".npy":
        arr = np.load(path)
        return float(np.asarray(arr).reshape(-1)[0])
    if suffix in {".json", ".jsn"}:
        payload = json.loads(path.read_text())
        if isinstance(payload, dict) and "u_scale" in payload:
            return float(payload["u_scale"])
        if isinstance(payload, (int, float)):
            return float(payload)
        raise ValueError(f"Unsupported JSON format for u_scale: {path}")
    raise ValueError(f"Unsupported u_scale file type: {path}")


def resolve_u_scale(
    value: Optional[float],
    path: Optional[Path],
) -> Tuple[Optional[float], Optional[Path]]:
    """Normalize (value, path); loads JSON to value, keeps NPY as path."""
    if value is not None:
        return float(value), None
    if path is None:
        return None, None
    path = Path(path)
    if path.suffix.lower() == ".npy":
        return None, path
    return _load_u_scale_file(path), None


def resolve_u_scale_value(
    value: Optional[float],
    path: Optional[Path],
) -> Optional[float]:
    """Always resolve to a scalar u_scale value when possible."""
    resolved_value, resolved_path = resolve_u_scale(value, path)
    if resolved_value is not None:
        return float(resolved_value)
    if resolved_path is not None:
        return _load_u_scale_file(resolved_path)
    return None


__all__ = ["parse_u_scale_spec", "resolve_u_scale", "resolve_u_scale_value"]
