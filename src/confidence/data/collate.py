"""Safe collate utilities for DataLoader.

Avoids shared-memory resizing issues by stacking tensors without preallocated storage.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Iterable, Optional

import numpy as np
import torch
import torch.nn.functional as F

_SPATIAL_KEYS = {
    "features",
    "labels_c_covis_prev",
    "labels_c_covis_next",
    "labels_c_covis_bi",
    "labels_b_covis",
    "labels_covis_dist",
    "labels_e_u",
    "labels_y_u",
    "labels_e_rel",
    "labels_y_m",
    "labels_m_eu",
    "labels_valid_prev",
    "labels_valid_next",
    "labels_valid_temporal",
    "m_gt",
    "features_prev_center",
    "tc_prev_u",
    "tc_prev_v",
    "tc_prev_valid",
    "rgb_seq",
    "invdepth_seq",
}


def _pad_to_hw(t: torch.Tensor, height: int, width: int) -> torch.Tensor:
    if t.dim() < 2:
        return t
    h, w = int(t.shape[-2]), int(t.shape[-1])
    pad_h = height - h
    pad_w = width - w
    if pad_h < 0 or pad_w < 0:
        raise ValueError(f"Cannot pad tensor with shape {t.shape} to {height}x{width}.")
    if pad_h == 0 and pad_w == 0:
        return t
    return F.pad(t, (0, pad_w, 0, pad_h))


def _stack_tensors(tensors: Iterable[torch.Tensor], key: Optional[str]) -> torch.Tensor:
    tensors = list(tensors)
    if key in _SPATIAL_KEYS and tensors:
        if any(t.dim() < 2 for t in tensors):
            raise ValueError(f"Spatial key {key} contains non-spatial tensor.")
        max_h = max(int(t.shape[-2]) for t in tensors)
        max_w = max(int(t.shape[-1]) for t in tensors)
        padded = [_pad_to_hw(t, max_h, max_w).contiguous() for t in tensors]
        return torch.stack(padded, dim=0)
    try:
        return torch.stack([t.contiguous() for t in tensors], dim=0)
    except RuntimeError as exc:
        raise RuntimeError(
            f"Mixed tensor sizes for key {key or '<unknown>'}. "
            "Set batch_size=1 or add the key to spatial padding."
        ) from exc


def safe_collate(batch: Sequence[Any], key: Optional[str] = None) -> Any:
    """Collate a batch without using shared-memory preallocation."""
    if not batch:
        return batch
    elem = batch[0]

    if isinstance(elem, torch.Tensor):
        return _stack_tensors(batch, key)

    if isinstance(elem, np.ndarray):
        return _stack_tensors([torch.as_tensor(b) for b in batch], key)

    if isinstance(elem, (float, int, np.number)):
        return torch.as_tensor(batch)

    if isinstance(elem, Mapping):
        return {k: safe_collate([d[k] for d in batch], key=k) for k in elem}

    if isinstance(elem, tuple) and hasattr(elem, "_fields"):
        return type(elem)(*(safe_collate(samples) for samples in zip(*batch)))

    if isinstance(elem, Sequence) and not isinstance(elem, (str, bytes)):
        return [safe_collate(samples) for samples in zip(*batch)]

    return batch


__all__ = ["safe_collate"]
