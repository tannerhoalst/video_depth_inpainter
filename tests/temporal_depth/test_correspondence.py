from __future__ import annotations

import pytest
import torch
from temporal_depth.correspondence import (
    _bilinear_pixels,
    _target_coordinates,
    resize_correspondence,
)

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


def test_pixel_bilinear_sampler_matches_grid_sample_values_and_gradients() -> None:
    field = torch.arange(45, dtype=torch.float64).reshape(1, 3, 3, 5).square().requires_grad_()
    flow = torch.tensor(
        [[0, 0.25, -1.5, 0.75, 0.25], [0, -0.5, -2.5, -1.0, 0], [0.25, -0.25, 0, 1, 0]],
        dtype=field.dtype,
    )
    flow = torch.stack((flow, flow.flip((1,)))).unsqueeze(0).requires_grad_()
    expected, _ = sample_with_flow(field, flow)
    x, y, _ = _target_coordinates(flow)
    actual = _bilinear_pixels(field, x, y)
    weights = torch.linspace(0.1, 1, field.numel(), dtype=field.dtype).reshape_as(field)
    torch.testing.assert_close(actual, expected)
    for observed, reference in zip(
        torch.autograd.grad((actual * weights).sum(), (field, flow)),
        torch.autograd.grad((expected * weights).sum(), (field, flow)),
        strict=True,
    ):
        torch.testing.assert_close(observed, reference)

def test_flow_validity_and_confidence_use_the_vector_interpolation_footprint():
    flow = torch.tensor([[[[1.0, 3.0, 90.0]], [[0.0, 0.0, 0.0]]]])
    confidence = torch.tensor([[[0.5, 1.0, 0.0]]])
    valid = torch.tensor([[[True, True, False]]])
    vectors, conf, keep = resize_correspondence(flow, confidence, valid, (1, 9))
    assert keep.flatten().tolist() == [True] * 5 + [False] * 4
    torch.testing.assert_close(conf[0, 0, :5], torch.linspace(0.5, 1.0, 5))
    torch.testing.assert_close(vectors[0, 0, 0, :5], torch.linspace(3.0, 9.0, 5))
    assert not conf[~keep].any()
    assert not vectors.masked_select(~keep[:, None]).any()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_half_precision_flow_keeps_subpixel_coordinates_across_wide_images(dtype):
    flow = torch.zeros(2, 1, 4096, dtype=dtype)
    flow[0] = 0.5
    field = (torch.arange(4096) % 2).to(dtype).reshape(1, 1, -1)
    sampled, valid = sample_with_flow(field, flow)
    assert sampled[0, 0, 3001].item() == pytest.approx(0.5, abs=3e-4)
    assert valid[0, :-1].all()
    assert not valid[0, -1]
