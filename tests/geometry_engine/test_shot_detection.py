from __future__ import annotations

import numpy as np

from geometry_engine import ShotDetectionConfig, detect_shot_boundaries


def _intrinsics(focal: float) -> np.ndarray:
    return np.array([[focal, 0.0, 15.5], [0.0, focal, 15.5], [0.0, 0.0, 1.0]])


def test_detects_hard_cut_without_creating_cross_shot_pair() -> None:
    frames = [np.zeros((32, 32, 3), dtype=np.uint8) for _ in range(3)]
    frames += [np.full((32, 32, 3), 255, dtype=np.uint8) for _ in range(3)]
    intrinsics = [_intrinsics(32.0) for _ in frames]
    timestamps = [index / 30.0 for index in range(len(frames))]

    boundaries, events = detect_shot_boundaries(
        frames,
        intrinsics,
        timestamps,
        ShotDetectionConfig(min_shot_frames=2),
    )

    assert boundaries == (0, 3, 6)
    assert [(event.frame_index, event.reason) for event in events] == [(3, "hard_cut")]


def test_focal_change_is_a_boundary_even_when_appearance_is_constant() -> None:
    frames = [np.full((32, 32, 3), 127, dtype=np.uint8) for _ in range(8)]
    intrinsics = [_intrinsics(32.0) for _ in range(4)] + [
        _intrinsics(40.0) for _ in range(4)
    ]
    timestamps = [index / 30.0 for index in range(len(frames))]

    boundaries, events = detect_shot_boundaries(
        frames,
        intrinsics,
        timestamps,
        ShotDetectionConfig(focal_relative_jump=0.1),
    )

    assert boundaries == (0, 4, 8)
    assert events[0].reason == "focal_change"


def test_timestamp_gap_is_a_boundary() -> None:
    frames = [np.full((32, 32, 3), 127, dtype=np.uint8) for _ in range(6)]
    intrinsics = [_intrinsics(32.0) for _ in frames]
    timestamps = [0.0, 1 / 30, 2 / 30, 1.0, 1 + 1 / 30, 1 + 2 / 30]

    boundaries, events = detect_shot_boundaries(
        frames,
        intrinsics,
        timestamps,
        ShotDetectionConfig(),
    )

    assert boundaries == (0, 3, 6)
    assert events[0].reason == "timestamp_gap"
