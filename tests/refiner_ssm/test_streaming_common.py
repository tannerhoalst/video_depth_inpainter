import pytest
import torch
from refiner_ssm.streaming_common import (
    compute_scene_cut_boundaries,
    decay_streaming_state,
    iter_time_segments,
    validate_state_controls,
)


def test_iter_time_segments_splits_on_decay_and_reset_boundaries() -> None:
    segments = list(
        iter_time_segments(
            start_idx=3,
            time=10,
            chunk_len=6,
            state_decay_interval=4,
            state_reset_interval=5,
        )
    )
    assert segments == [
        (0, 1, 4),
        (1, 2, 5),
        (2, 5, 8),
        (5, 7, 10),
        (7, 9, 12),
        (9, 10, 13),
    ]


def test_decay_streaming_state_applies_recursively() -> None:
    a = torch.tensor([1.0, 2.0])
    b = torch.tensor([3.0])
    c = torch.tensor([4.0])
    state = [{"a": a, "b": (b,)}, [c]]

    decay_streaming_state(state, 0.25)

    torch.testing.assert_close(a, torch.tensor([0.75, 1.5]))
    torch.testing.assert_close(b, torch.tensor([2.25]))
    torch.testing.assert_close(c, torch.tensor([3.0]))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        (
            dict(
                state_decay=-0.1,
                state_decay_interval=10,
                state_reset_interval=0,
            ),
            "state_decay must be in",
        ),
        (
            dict(
                state_decay=0.1,
                state_decay_interval=-1,
                state_reset_interval=0,
            ),
            "state_decay_interval must be >= 0",
        ),
        (
            dict(
                state_decay=0.1,
                state_decay_interval=10,
                state_reset_interval=-1,
            ),
            "state_reset_interval must be >= 0",
        ),
        (
            dict(
                state_decay=0.1,
                state_decay_interval=10,
                state_reset_interval=0,
                scene_cut_rho_threshold=-0.1,
            ),
            "scene_cut_rho_threshold must be >= 0",
        ),
        (
            dict(
                state_decay=0.1,
                state_decay_interval=10,
                state_reset_interval=0,
                scene_cut_luma_threshold=-0.1,
            ),
            "scene_cut_luma_threshold must be >= 0",
        ),
    ],
)
def test_validate_state_controls_rejects_invalid_inputs(kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        validate_state_controls(**kwargs)


def test_validate_state_controls_accepts_valid_inputs() -> None:
    validate_state_controls(
        state_decay=0.3,
        state_decay_interval=0,
        state_reset_interval=64,
        scene_cut_rho_threshold=0.0,
        scene_cut_luma_threshold=0.0,
    )


def test_compute_scene_cut_boundaries_detects_rho_discontinuities() -> None:
    rho = torch.tensor([0.0, 0.0, 10.0, 10.0], dtype=torch.float32).view(1, 4, 1, 1)
    rho = rho.expand(1, 4, 2, 2).clone()
    boundaries = compute_scene_cut_boundaries(
        rho_pro=rho,
        luma=None,
        rho_threshold=1.0,
        luma_threshold=0.0,
        base_frame_idx=7,
    )
    assert boundaries == [9]


def test_compute_scene_cut_boundaries_requires_luma_when_luma_threshold_enabled() -> None:
    rho = torch.zeros((1, 4, 2, 2), dtype=torch.float32)
    with pytest.raises(ValueError, match="requires luma or rgb-derived luma"):
        _ = compute_scene_cut_boundaries(
            rho_pro=rho,
            luma=None,
            rho_threshold=0.0,
            luma_threshold=0.5,
            base_frame_idx=0,
        )
