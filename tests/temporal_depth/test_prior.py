from __future__ import annotations

import torch

from temporal_depth import build_temporal_depth_prior


def _inputs() -> dict[str, torch.Tensor | int]:
    batch, time, height, width = 1, 5, 4, 6
    raw = torch.ones((batch, time, height, width))
    raw[:, time // 2] = 4
    valid = torch.ones_like(raw, dtype=torch.bool)
    flow = torch.zeros((batch, time, 2, height, width))
    correspondence = torch.ones_like(raw, dtype=torch.bool)
    correspondence[:, time // 2] = False
    confidence = torch.ones_like(raw)
    confidence[:, time // 2] = 0
    context = torch.ones((batch, time), dtype=torch.bool)
    return {
        "raw_depth_m": raw,
        "raw_depth_valid": valid,
        "flow_target_to_frame": flow,
        "correspondence_valid": correspondence,
        "correspondence_confidence": confidence,
        "context_frame_valid": context,
        "target_index": time // 2,
    }


def test_log_depth_prior_blends_raw_and_robust_geometrically() -> None:
    prior = build_temporal_depth_prior(
        **_inputs(),
        blend_ratio=0.5,
        minimum_depth_m=0.05,
        maximum_depth_m=500,
        maximum_log_inverse_depth_correction=2.0,
    )

    torch.testing.assert_close(prior.depth_m, torch.full_like(prior.depth_m, 2.0))
    assert prior.temporal_support.all()
    assert torch.all(prior.blend_weight == 0.5)


def test_temporal_prior_falls_back_exactly_to_raw_without_support() -> None:
    inputs = _inputs()
    inputs["correspondence_valid"] = torch.zeros_like(
        inputs["raw_depth_valid"],
        dtype=torch.bool,
    )
    prior = build_temporal_depth_prior(
        **inputs,
        blend_ratio=1.0,
        minimum_depth_m=0.05,
        maximum_depth_m=500,
    )
    raw = inputs["raw_depth_m"]
    assert isinstance(raw, torch.Tensor)

    torch.testing.assert_close(prior.depth_m, raw[:, 2])
    assert not prior.temporal_support.any()
    assert not prior.blend_weight.any()


def test_one_sided_support_is_rejected_instead_of_triggering_a_strong_blend() -> None:
    inputs = _inputs()
    correspondence = torch.zeros_like(inputs["raw_depth_valid"], dtype=torch.bool)
    correspondence[:, 1] = True
    inputs["correspondence_valid"] = correspondence

    prior = build_temporal_depth_prior(
        **inputs,
        blend_ratio=1.0,
        minimum_depth_m=0.05,
        maximum_depth_m=500,
    )

    raw = inputs["raw_depth_m"]
    assert isinstance(raw, torch.Tensor)
    torch.testing.assert_close(prior.depth_m, raw[:, 2])
    assert not prior.temporal_support.any()


def test_bracketing_pair_uses_symmetric_target_time_interpolation() -> None:
    inputs = _inputs()
    raw = inputs["raw_depth_m"]
    assert isinstance(raw, torch.Tensor)
    raw[:, 0].fill_(1.0)
    raw[:, 1].fill_(1.0)
    raw[:, 2].fill_(4.0)
    raw[:, 3].fill_(4.0)
    raw[:, 4].fill_(4.0)

    prior = build_temporal_depth_prior(
        **inputs,
        blend_ratio=1.0,
        minimum_depth_m=0.05,
        maximum_depth_m=500,
        maximum_pair_disagreement_log=2.0,
        maximum_log_inverse_depth_correction=2.0,
    )

    torch.testing.assert_close(prior.depth_m, torch.full_like(prior.depth_m, 2.0))


def test_continuous_correspondence_confidence_scales_the_correction() -> None:
    inputs = _inputs()
    confidence = inputs["correspondence_confidence"]
    assert isinstance(confidence, torch.Tensor)
    confidence.fill_(0.25)
    confidence[:, 2] = 0

    prior = build_temporal_depth_prior(
        **inputs,
        blend_ratio=1.0,
        minimum_depth_m=0.05,
        maximum_depth_m=500,
        maximum_log_inverse_depth_correction=2.0,
    )

    torch.testing.assert_close(
        prior.blend_weight,
        torch.full_like(prior.blend_weight, 0.25),
    )
    torch.testing.assert_close(
        prior.depth_m,
        torch.full_like(prior.depth_m, 4**0.75),
    )


def test_contradictory_symmetric_pairs_fall_back_to_raw() -> None:
    inputs = _inputs()
    raw = inputs["raw_depth_m"]
    assert isinstance(raw, torch.Tensor)
    raw[:, 0].fill_(4.0)
    raw[:, 1].fill_(1.0)
    raw[:, 2].fill_(2.0)
    raw[:, 3].fill_(1.0)
    raw[:, 4].fill_(4.0)

    prior = build_temporal_depth_prior(
        **inputs,
        blend_ratio=1.0,
        minimum_depth_m=0.05,
        maximum_depth_m=500,
        maximum_pair_disagreement_log=0.05,
        maximum_log_inverse_depth_correction=2.0,
    )

    torch.testing.assert_close(prior.depth_m, raw[:, 2])
    assert not prior.temporal_support.any()


def test_even_consensus_has_no_lower_middle_depth_bias() -> None:
    inputs = _inputs()
    raw = inputs["raw_depth_m"]
    assert isinstance(raw, torch.Tensor)
    raw[:, 0].fill_(4.0)
    raw[:, 1].fill_(1.0)
    raw[:, 2].fill_(3.0)
    raw[:, 3].fill_(1.0)
    raw[:, 4].fill_(4.0)

    prior = build_temporal_depth_prior(
        **inputs,
        blend_ratio=1.0,
        minimum_depth_m=0.05,
        maximum_depth_m=500,
        maximum_pair_disagreement_log=2.0,
        maximum_log_inverse_depth_correction=2.0,
    )

    robust_depth = torch.exp(-prior.robust_log_inverse_depth)
    torch.testing.assert_close(robust_depth, torch.full_like(robust_depth, 2.0))


def test_depth_warp_uses_nearest_surface_instead_of_bilinear_mixture() -> None:
    inputs = _inputs()
    raw = inputs["raw_depth_m"]
    flow = inputs["flow_target_to_frame"]
    assert isinstance(raw, torch.Tensor)
    assert isinstance(flow, torch.Tensor)
    raw.fill_(1.0)
    raw[:, 2].fill_(4.0)
    raw[:, :, :, 2:].fill_(9.0)
    raw[:, 2].fill_(4.0)
    flow[:, :, 0].fill_(0.49)

    prior = build_temporal_depth_prior(
        **inputs,
        blend_ratio=1.0,
        minimum_depth_m=0.05,
        maximum_depth_m=500,
        maximum_pair_disagreement_log=2.0,
        maximum_log_inverse_depth_correction=3.0,
        boundary_threshold_log=10.0,
        boundary_dilation_px=0,
    )

    torch.testing.assert_close(
        prior.depth_m[..., 1],
        torch.ones_like(prior.depth_m[..., 1]),
    )


def test_target_depth_boundaries_remain_exactly_raw() -> None:
    inputs = _inputs()
    raw = inputs["raw_depth_m"]
    assert isinstance(raw, torch.Tensor)
    raw.fill_(1.0)
    raw[:, 2, :, 3:].fill_(4.0)
    raw[:, 0].fill_(2.0)
    raw[:, 1].fill_(2.0)
    raw[:, 3].fill_(2.0)
    raw[:, 4].fill_(2.0)

    prior = build_temporal_depth_prior(
        **inputs,
        blend_ratio=1.0,
        minimum_depth_m=0.05,
        maximum_depth_m=500,
        maximum_log_inverse_depth_correction=2.0,
        boundary_dilation_px=0,
    )

    torch.testing.assert_close(prior.depth_m[..., 2:4], raw[:, 2, :, 2:4])
    assert not prior.temporal_support[..., 2:4].any()
    assert prior.temporal_support[..., :2].all()


def test_correction_is_bounded_in_log_inverse_depth() -> None:
    inputs = _inputs()
    prior = build_temporal_depth_prior(
        **inputs,
        blend_ratio=1.0,
        minimum_depth_m=0.05,
        maximum_depth_m=500,
        maximum_log_inverse_depth_correction=0.1,
    )
    raw = inputs["raw_depth_m"]
    assert isinstance(raw, torch.Tensor)
    correction = raw[:, 2].log() - prior.depth_m.log()

    assert torch.all(correction.abs() <= 0.100001)


def test_off_center_target_counts_only_complete_bracketing_pairs():
    inputs = _inputs()
    inputs["target_index"] = 1
    inputs["correspondence_valid"].fill_(True)
    inputs["correspondence_confidence"].fill_(1)
    inputs["raw_depth_m"][:, 3:].fill_(50)
    opts = dict(
        **inputs,
        blend_ratio=1,
        minimum_depth_m=0.05,
        maximum_depth_m=500,
        maximum_log_inverse_depth_correction=2.0,
    )
    prior = build_temporal_depth_prior(**opts)
    torch.testing.assert_close(prior.depth_m, torch.full_like(prior.depth_m, 2.0))
    assert not build_temporal_depth_prior(
        **opts, minimum_supporting_neighbors=3
    ).temporal_support.any()


def test_uniform_depth_estimate_survives_small_positive_confidence():
    inputs = _inputs()
    inputs["raw_depth_m"].fill_(4)
    inputs["correspondence_confidence"].fill_(1e-30)
    prior = build_temporal_depth_prior(
        **inputs, blend_ratio=1, minimum_depth_m=0.05, maximum_depth_m=500
    )
    assert prior.temporal_support.all()
    torch.testing.assert_close(
        (-prior.robust_log_inverse_depth).exp(), torch.full_like(prior.depth_m, 4.0)
    )
    torch.testing.assert_close(
        prior.blend_weight, torch.full_like(prior.blend_weight, 1e-30), atol=0, rtol=1e-5
    )


def test_frame_median_is_per_frame_and_handles_empty_support():
    from temporal_depth.prior import frame_median

    values = torch.tensor([[[9.0, 3.0, 1.0]], [[2.0, 7.0, 5.0]], [[8.0, 4.0, 6.0]]])
    valid = torch.tensor([[[False, True, True]], [[True, True, True]], [[False, False, False]]])
    torch.testing.assert_close(frame_median(values, valid).flatten(), torch.tensor([1.0, 5.0, 0.0]))
