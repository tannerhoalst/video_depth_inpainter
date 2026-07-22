from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np
import torch

from .config import ShotDetectionConfig


@dataclass(frozen=True)
class ShotBoundary:
    frame_index: int
    reason: str
    score: float


def _rgb_array(frame: np.ndarray | torch.Tensor) -> np.ndarray:
    value = frame.detach().cpu().numpy() if torch.is_tensor(frame) else np.asarray(frame)
    if value.ndim != 3:
        raise ValueError("Each RGB frame must be three-dimensional.")
    if value.shape[0] in {3, 4}:
        value = np.moveaxis(value[:3], 0, -1)
    elif value.shape[-1] in {3, 4}:
        value = value[..., :3]
    else:
        raise ValueError("Each RGB frame must have three color channels.")
    value = value.astype(np.float32)
    if value.max(initial=0.0) > 1.5:
        value /= 255.0
    return np.clip(value, 0.0, 1.0)


def _histogram(frame: np.ndarray | torch.Tensor, bins: int) -> np.ndarray:
    rgb = _rgb_array(frame)
    small = cv2.resize(rgb, (96, 96), interpolation=cv2.INTER_AREA)
    histograms = [np.histogram(small[..., c], bins=bins, range=(0.0, 1.0))[0] for c in range(3)]
    histogram = np.concatenate(histograms).astype(np.float64)
    histogram /= max(float(histogram.sum()), 1.0)
    return histogram


def _hellinger(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.linalg.norm(np.sqrt(first) - np.sqrt(second)) / np.sqrt(2.0))


def detect_shot_boundaries(
    frames: Sequence[np.ndarray | torch.Tensor],
    intrinsics: Sequence[np.ndarray],
    timestamps: Sequence[float],
    config: ShotDetectionConfig,
) -> tuple[tuple[int, ...], tuple[ShotBoundary, ...]]:
    """Return [0, ..., T] boundaries from cuts, focal jumps, and time gaps."""

    frame_count = len(frames)
    if frame_count != len(intrinsics) or frame_count != len(timestamps):
        raise ValueError("Frames, intrinsics, and timestamps must have equal lengths.")
    if frame_count == 0:
        raise ValueError("At least one frame is required.")
    histograms = [_histogram(frame, config.histogram_bins) for frame in frames]
    deltas = np.diff(np.asarray(timestamps, dtype=np.float64))
    positive_deltas = deltas[np.isfinite(deltas) & (deltas > 0)]
    nominal_delta = float(np.median(positive_deltas)) if positive_deltas.size else np.inf

    candidates: list[ShotBoundary] = []
    for index in range(1, frame_count):
        cut_score = _hellinger(histograms[index - 1], histograms[index])
        fx_previous = float(np.asarray(intrinsics[index - 1])[0, 0])
        fx_current = float(np.asarray(intrinsics[index])[0, 0])
        focal_jump = abs(fx_current / max(fx_previous, 1e-12) - 1.0)
        time_gap = float(timestamps[index] - timestamps[index - 1])
        if focal_jump >= config.focal_relative_jump:
            candidates.append(ShotBoundary(index, "focal_change", focal_jump))
        elif np.isfinite(nominal_delta) and time_gap > config.timestamp_gap_factor * nominal_delta:
            candidates.append(ShotBoundary(index, "timestamp_gap", time_gap / nominal_delta))
        elif cut_score >= config.histogram_distance_threshold:
            candidates.append(ShotBoundary(index, "hard_cut", cut_score))

    accepted: list[ShotBoundary] = []
    last = 0
    for candidate in candidates:
        if candidate.frame_index - last < config.min_shot_frames:
            continue
        if frame_count - candidate.frame_index < config.min_shot_frames:
            continue
        accepted.append(candidate)
        last = candidate.frame_index
    return (0, *(item.frame_index for item in accepted), frame_count), tuple(accepted)


__all__ = ["ShotBoundary", "detect_shot_boundaries"]
