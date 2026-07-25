from __future__ import annotations

import torch

from temporal_depth import (
    CorrespondenceValidationConfig,
    forward_backward_cycle_error,
    resize_flow,
    sample_with_flow,
    validate_bidirectional_correspondence,
)


def test_resize_flow_scales_pixel_displacements() -> None:
    flow = torch.zeros((2, 2, 4))
    flow[0] = 2
    flow[1] = 1

    resized = resize_flow(flow, (4, 8))

    torch.testing.assert_close(resized[0], torch.full((4, 8), 4.0))
    torch.testing.assert_close(resized[1], torch.full((4, 8), 2.0))


def test_target_to_neighbor_sampling_has_declared_direction() -> None:
    neighbor = torch.arange(5, dtype=torch.float32).reshape(1, 1, 5)
    flow = torch.zeros((2, 1, 5))
    flow[0] = 1

    sampled, valid = sample_with_flow(neighbor, flow)

    torch.testing.assert_close(sampled[0, 0, :4], torch.tensor([1.0, 2.0, 3.0, 4.0]))
    assert valid[0, :4].all()
    assert not valid[0, 4]


def test_opposite_constant_flows_are_cycle_consistent_in_bounds() -> None:
    forward = torch.zeros((2, 3, 6))
    backward = torch.zeros_like(forward)
    forward[0] = 1
    backward[0] = -1

    error, in_bounds = forward_backward_cycle_error(forward, backward)

    assert torch.equal(error[in_bounds], torch.zeros_like(error[in_bounds]))
    assert in_bounds[:, :-1].all()
    assert not in_bounds[:, -1].any()


def test_validation_rejects_occlusion_low_confidence_and_shot_cut() -> None:
    flow = torch.zeros((2, 3, 4))
    confidence = torch.ones((3, 4))
    occlusion = torch.zeros((3, 4))
    confidence[0, 0] = 0.1
    occlusion[0, 1] = 0.9
    config = CorrespondenceValidationConfig(
        minimum_confidence=0.5,
        maximum_occlusion_probability=0.5,
    )

    result = validate_bidirectional_correspondence(
        flow,
        flow,
        confidence,
        occlusion,
        config=config,
    )

    assert not result.valid[0, 0]
    assert not result.valid[0, 1]
    assert result.valid[1:, :].all()
    cut = validate_bidirectional_correspondence(
        flow,
        flow,
        confidence,
        occlusion,
        same_shot=False,
        config=config,
    )
    assert not cut.valid.any()
