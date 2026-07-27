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
    context = torch.ones((batch, time), dtype=torch.bool)
    return {
        "raw_depth_m": raw,
        "raw_depth_valid": valid,
        "flow_target_to_frame": flow,
        "correspondence_valid": correspondence,
        "context_frame_valid": context,
        "target_index": time // 2,
    }


def test_log_depth_prior_blends_raw_and_robust_geometrically() -> None:
    prior = build_temporal_depth_prior(
        **_inputs(),
        blend_ratio=0.5,
        minimum_depth_m=0.05,
        maximum_depth_m=500,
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
