from __future__ import annotations

import pytest
import torch

from temporal_depth import HardCutDetectorConfig, detect_hard_cut_boundaries


def test_hard_cut_detector_keeps_similar_frames_in_one_shot() -> None:
    frames = [
        torch.full((3, 24, 32), value)
        for value in (0.10, 0.11, 0.12, 0.13)
    ]

    assert detect_hard_cut_boundaries(frames) == [0, 4]


def test_hard_cut_detector_splits_large_appearance_change() -> None:
    frames = [
        torch.zeros((3, 24, 32)),
        torch.full((3, 24, 32), 0.01),
        torch.ones((3, 24, 32)),
        torch.full((3, 24, 32), 0.99),
    ]

    assert detect_hard_cut_boundaries(
        frames,
        HardCutDetectorConfig(threshold=0.3),
    ) == [0, 2, 4]


def test_hard_cut_detector_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="empty"):
        detect_hard_cut_boundaries([])
