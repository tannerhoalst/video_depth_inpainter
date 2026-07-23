from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from warping.spherical_renderer import _spherical_splat_cuda

from warping import (
    AngularParallaxBaselineSelector,
    AngularParallaxConfig,
    PinholeProjection,
    SphericalStereoRenderer,
    SphericalStereoRendererConfig,
    TemporalEvidenceFusion,
    VR180Projection,
)


def test_spherical_renderer_preserves_constant_front_hemisphere_at_zero_baseline() -> None:
    size = 24
    projection = VR180Projection(size, size)
    left = torch.full((1, 3, size, size), 0.625)
    source_range = torch.full((1, size, size), 3.0)
    renderer = SphericalStereoRenderer(
        SphericalStereoRendererConfig(
            output_width=size,
            output_height=size,
            atlas_face_size=size // 2,
            splat_radius_px=1.8,
            edge_dilation_px=0,
            source_chunk_size=128,
        )
    )

    output = renderer(left, source_range, projection, torch.eye(4))

    assert output.coverage.float().mean() > 0.95
    assert torch.allclose(
        output.right_warped.masked_select(output.coverage[:, None]),
        torch.full_like(output.right_warped.masked_select(output.coverage[:, None]), 0.625),
        atol=1e-5,
    )
    assert torch.allclose(
        output.target_range[output.coverage],
        torch.full_like(output.target_range[output.coverage], 3.0),
        atol=1e-5,
    )


def test_spherical_visibility_uses_right_eye_range() -> None:
    height, width = 8, 12
    intrinsics = torch.tensor(
        [[10.0, 0.0, 5.5], [0.0, 10.0, 3.5], [0.0, 0.0, 1.0]]
    )
    projection = PinholeProjection(intrinsics, width, height)
    left = torch.ones((1, 1, height, width))
    optical_depth = torch.full((1, height, width), 2.0)
    transform = torch.eye(4)
    transform[0, 3] = -0.065
    renderer = SphericalStereoRenderer(
        SphericalStereoRendererConfig(
            output_width=16,
            output_height=16,
            atlas_face_size=8,
            edge_dilation_px=0,
            source_chunk_size=64,
        )
    )

    output = renderer(left, optical_depth, projection, transform)

    assert output.coverage.any()
    assert torch.all(output.target_range[output.coverage] >= 2.0)
    assert torch.any(output.target_range[output.coverage] > 2.01)


def test_invalid_source_geometry_cannot_poison_valid_spherical_output() -> None:
    size = 12
    projection = VR180Projection(size, size)
    left = torch.full((1, 1, size, size), 0.5)
    source_range = torch.full((1, size, size), 2.0)
    source_range[:, 2, 3] = float("nan")
    source_range[:, 5, 7] = 0
    renderer = SphericalStereoRenderer(
        SphericalStereoRendererConfig(
            output_width=size,
            output_height=size,
            atlas_face_size=size // 2,
            edge_dilation_px=0,
            source_chunk_size=64,
        )
    )

    output = renderer(left, source_range, projection, torch.eye(4))

    assert torch.isfinite(output.right_warped).all()
    assert torch.isfinite(output.target_range).all()
    assert torch.isfinite(output.confidence).all()


def test_shot_baseline_selector_enforces_one_angular_limit() -> None:
    height, width = 12, 16
    intrinsics = torch.tensor(
        [[20.0, 0.0, 7.5], [0.0, 20.0, 5.5], [0.0, 0.0, 1.0]]
    )
    projection = PinholeProjection(intrinsics, width, height)
    depth = torch.full((4, height, width), 0.5)
    selector = AngularParallaxBaselineSelector(
        AngularParallaxConfig(maximum_angle_rad=0.05, percentile=1.0, sample_stride=2)
    )

    selection = selector.select(depth, projection, requested_baseline_m=0.065)

    assert 0 < selection.selected_baseline_m < 0.065
    assert selection.selected_parallax_rad <= 0.05 + 1e-6
    assert selection.requested_parallax_rad > 0.05


def test_temporal_evidence_fills_only_missing_current_pixels() -> None:
    size = 8
    projection = VR180Projection(size, size)
    renderer = SphericalStereoRenderer(
        SphericalStereoRendererConfig(
            output_width=size,
            output_height=size,
            atlas_face_size=4,
            edge_dilation_px=0,
            source_chunk_size=64,
        )
    )
    current = renderer(
        torch.zeros((1, 1, size, size)),
        torch.full((1, size, size), 2.0),
        projection,
        torch.eye(4),
    )
    missing = torch.zeros_like(current.coverage)
    missing[:, 2, 3] = True
    current = replace(
        current,
        coverage=current.coverage & ~missing,
        disocclusion=current.disocclusion | missing,
        right_warped=current.right_warped.masked_fill(missing[:, None], 0),
    )
    neighbor = replace(
        current,
        right_warped=torch.ones_like(current.right_warped),
        coverage=torch.ones_like(current.coverage),
        disocclusion=torch.zeros_like(current.disocclusion),
        confidence=torch.ones_like(current.confidence),
    )

    fused = TemporalEvidenceFusion().fuse(current, [neighbor], temporal_offsets=[-1])

    assert fused.coverage[0, 2, 3]
    assert fused.right_warped[0, 0, 2, 3] == 1
    supported = current.coverage
    assert torch.equal(
        fused.right_warped.masked_select(supported[:, None]),
        current.right_warped.masked_select(supported[:, None]),
    )


@pytest.mark.skipif(
    not torch.cuda.is_available() or _spherical_splat_cuda is None,
    reason="The compiled spherical CUDA backend requires a CUDA runtime.",
)
def test_cuda_spherical_splat_matches_torch_reference() -> None:
    size = 16
    intrinsics = torch.tensor(
        [[16.0, 0.0, 7.5], [0.0, 16.0, 7.5], [0.0, 0.0, 1.0]]
    )
    left = torch.linspace(0, 1, size).reshape(1, 1, 1, size).expand(1, 1, size, size)
    depth = torch.full((1, size, size), 2.0)
    transform = torch.eye(4)
    transform[0, 3] = -0.065
    config = SphericalStereoRendererConfig(
        output_width=size,
        output_height=size,
        atlas_face_size=size // 2,
        edge_dilation_px=0,
        source_chunk_size=64,
    )
    cpu_output = SphericalStereoRenderer(config)(
        left,
        depth,
        PinholeProjection(intrinsics, size, size),
        transform,
    )
    cuda_output = SphericalStereoRenderer(config).cuda()(
        left.cuda(),
        depth.cuda(),
        PinholeProjection(intrinsics.cuda(), size, size),
        transform.cuda(),
    )

    assert torch.equal(cuda_output.coverage.cpu(), cpu_output.coverage)
    assert torch.allclose(
        cuda_output.target_range.cpu(), cpu_output.target_range, atol=1e-5, rtol=1e-5
    )
    assert torch.allclose(
        cuda_output.right_warped.cpu(), cpu_output.right_warped, atol=2e-5, rtol=2e-5
    )
