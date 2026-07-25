"""Small deterministic hard-cut detector for temporal-state isolation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
from torch import Tensor
from torch.nn import functional as F


@dataclass(frozen=True, slots=True)
class HardCutDetectorConfig:
    threshold: float = 0.35
    thumbnail_size: int = 64
    histogram_bins: int = 32

    def __post_init__(self) -> None:
        if not 0 < self.threshold <= 1:
            raise ValueError("threshold must lie in (0,1].")
        if self.thumbnail_size < 8:
            raise ValueError("thumbnail_size must be at least eight.")
        if self.histogram_bins < 4:
            raise ValueError("histogram_bins must be at least four.")


@dataclass(frozen=True, slots=True)
class HardCutDecision:
    is_cut: bool
    score: float


class HardCutDetector:
    """Detect hard cuts from low-resolution appearance and color-distribution change."""

    def __init__(self, config: HardCutDetectorConfig | None = None) -> None:
        self.config = config or HardCutDetectorConfig()
        self._previous_thumbnail: Tensor | None = None
        self._previous_histogram: Tensor | None = None

    def reset(self) -> None:
        self._previous_thumbnail = None
        self._previous_histogram = None

    def _prepare(self, rgb: Tensor) -> tuple[Tensor, Tensor]:
        if rgb.ndim != 3 or rgb.shape[0] != 3:
            raise ValueError("rgb must have shape [3,H,W].")
        if not rgb.is_floating_point() or not torch.isfinite(rgb).all():
            raise ValueError("rgb must be finite and floating.")
        if torch.any((rgb < 0) | (rgb > 1)):
            raise ValueError("rgb must lie in [0,1].")
        thumbnail = F.interpolate(
            rgb[None].float(),
            size=(self.config.thumbnail_size, self.config.thumbnail_size),
            mode="area",
        )[0].cpu()
        histograms = []
        for channel in thumbnail:
            histogram = torch.histc(
                channel,
                bins=self.config.histogram_bins,
                min=0,
                max=1,
            )
            histograms.append(histogram / histogram.sum().clamp_min(1))
        return thumbnail, torch.stack(histograms)

    def update(self, rgb: Tensor) -> HardCutDecision:
        thumbnail, histogram = self._prepare(rgb)
        if self._previous_thumbnail is None or self._previous_histogram is None:
            self._previous_thumbnail = thumbnail
            self._previous_histogram = histogram
            return HardCutDecision(is_cut=True, score=1.0)
        pixel_change = float((thumbnail - self._previous_thumbnail).abs().mean())
        histogram_change = float(
            0.5 * (histogram - self._previous_histogram).abs().sum(dim=1).mean()
        )
        # Histogram bins are intentionally sensitive, but a tiny exposure change can move a nearly
        # constant frame into an adjacent bin. Couple distribution change to pixel change so this
        # quantization effect cannot manufacture a hard cut.
        score = max(pixel_change, (pixel_change * histogram_change) ** 0.5)
        self._previous_thumbnail = thumbnail
        self._previous_histogram = histogram
        return HardCutDecision(is_cut=score >= self.config.threshold, score=score)


def detect_hard_cut_boundaries(
    frames: Iterable[Tensor],
    config: HardCutDetectorConfig | None = None,
) -> list[int]:
    detector = HardCutDetector(config)
    boundaries = []
    frame_count = 0
    for index, frame in enumerate(frames):
        if detector.update(frame).is_cut:
            boundaries.append(index)
        frame_count = index + 1
    if frame_count == 0:
        raise ValueError("Cannot detect shots in an empty frame sequence.")
    if boundaries[0] != 0:
        raise RuntimeError("The first frame must start a shot.")
    boundaries.append(frame_count)
    return boundaries


__all__ = [
    "HardCutDecision",
    "HardCutDetector",
    "HardCutDetectorConfig",
    "detect_hard_cut_boundaries",
]
