import pytest
import torch
from ssm.streaming_common import (
    apply_keyframe_anchoring,
    compute_scene_cut_boundaries,
    decay_streaming_state,
    iter_time_segments,
    keyframe_mix_weight,
    validate_state_controls,
)


def test_keyframe_mix_weight_floor_and_non_floor_modes() -> None:
    ref = torch.zeros(1, 2, 2)
    c_lo = torch.full_like(ref, 0.0)
    c_hi = torch.full_like(ref, 1.0)

    w_non_floor_lo = keyframe_mix_weight(
        keyframe_weight=0.8,
        use_keyframe_weight_floor=False,
        rho_ref=ref,
        c_value=c_lo,
    )
    w_non_floor_hi = keyframe_mix_weight(
        keyframe_weight=0.8,
        use_keyframe_weight_floor=False,
        rho_ref=ref,
        c_value=c_hi,
    )
    w_floor_lo = keyframe_mix_weight(
        keyframe_weight=0.8,
        use_keyframe_weight_floor=True,
        rho_ref=ref,
        c_value=c_lo,
    )
    w_floor_hi = keyframe_mix_weight(
        keyframe_weight=0.8,
        use_keyframe_weight_floor=True,
        rho_ref=ref,
        c_value=c_hi,
    )

    assert float(w_non_floor_lo.mean()) == pytest.approx(0.0)
    assert float(w_non_floor_hi.mean()) == pytest.approx(0.8)
    assert float(w_floor_lo.mean()) == pytest.approx(0.8)
    assert float(w_floor_hi.mean()) == pytest.approx(1.0)


def test_apply_keyframe_anchoring_is_functional_and_selective() -> None:
    rho_pred = torch.arange(12, dtype=torch.float32).view(1, 4, 1, 3)
    rho_ref = torch.zeros_like(rho_pred)
    c_final = torch.ones_like(rho_pred)
    anchored = apply_keyframe_anchoring(
        rho_pred=rho_pred,
        rho_ref=rho_ref,
        c_final=c_final,
        chunk_start_idx=0,
        keyframe_interval=2,
        keyframe_weight=0.5,
        use_keyframe_weight_floor=False,
    )

    expected = rho_pred.clone()
    expected[:, 0] = 0.5 * rho_pred[:, 0]
    expected[:, 2] = 0.5 * rho_pred[:, 2]

    torch.testing.assert_close(anchored, expected, rtol=0.0, atol=0.0)
    torch.testing.assert_close(rho_pred, torch.arange(12, dtype=torch.float32).view(1, 4, 1, 3))


def test_apply_keyframe_anchoring_validates_shapes() -> None:
    rho_pred = torch.zeros(1, 2, 3, 3)
    rho_ref = torch.zeros(1, 3, 3, 3)
    with pytest.raises(ValueError, match="matching shapes"):
        apply_keyframe_anchoring(
            rho_pred=rho_pred,
            rho_ref=rho_ref,
            c_final=None,
            chunk_start_idx=0,
            keyframe_interval=2,
            keyframe_weight=0.5,
            use_keyframe_weight_floor=False,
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


def test_iter_time_segments_splits_on_keyframe_boundaries() -> None:
    segments = list(
        iter_time_segments(
            start_idx=0,
            time=7,
            chunk_len=7,
            state_decay_interval=0,
            state_reset_interval=0,
            keyframe_interval=3,
        )
    )
    assert segments == [
        (0, 3, 3),
        (3, 6, 6),
        (6, 7, 7),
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
                keyframe_interval=1,
            ),
            "state_decay must be in",
        ),
        (
            dict(
                state_decay=0.1,
                state_decay_interval=-1,
                state_reset_interval=0,
                keyframe_interval=1,
            ),
            "state_decay_interval must be >= 0",
        ),
        (
            dict(
                state_decay=0.1,
                state_decay_interval=10,
                state_reset_interval=-1,
                keyframe_interval=1,
            ),
            "state_reset_interval must be >= 0",
        ),
        (
            dict(
                state_decay=0.1,
                state_decay_interval=10,
                state_reset_interval=0,
                keyframe_interval=-1,
            ),
            "keyframe_interval must be >= 0",
        ),
        (
            dict(
                state_decay=0.1,
                state_decay_interval=10,
                state_reset_interval=0,
                keyframe_interval=1,
                scene_cut_rho_threshold=-0.1,
            ),
            "scene_cut_rho_threshold must be >= 0",
        ),
        (
            dict(
                state_decay=0.1,
                state_decay_interval=10,
                state_reset_interval=0,
                keyframe_interval=1,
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
        keyframe_interval=0,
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
