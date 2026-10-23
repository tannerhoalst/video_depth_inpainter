from __future__ import annotations

import math

import pytest
import torch
from inpainter.pipeline import (
    InpaintConditioning,
    InpaintMaskConfig,
    StereoVideoPipeline,
    build_inpaint_mask,
)
from warping.stereo_renderer import (
    RectilinearStereoRenderer,
    RectilinearStereoRendererConfig,
)


def _calibration(batch: int, height: int, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    intrinsics = (
        torch.tensor([[20.0, 0.0, (width - 1) / 2], [0.0, 20.0, (height - 1) / 2], [0.0, 0.0, 1.0]])
        .unsqueeze(0)
        .repeat(batch, 1, 1)
    )
    transform = torch.eye(4).unsqueeze(0).repeat(batch, 1, 1)
    transform[:, 0, 3] = -0.1
    return intrinsics, transform


def test_rectified_plane_has_expected_disparity_and_hole() -> None:
    height, width = 6, 10
    left = torch.arange(width, dtype=torch.float32).reshape(1, 1, 1, width)
    left = left.expand(1, 1, height, width) / width
    depth = torch.full((1, height, width), 2.0)
    intrinsics, transform = _calibration(1, height, width)
    renderer = RectilinearStereoRenderer(
        RectilinearStereoRendererConfig(edge_dilation_px=0, edge_threshold=10.0)
    )

    output = renderer(left, depth, intrinsics, intrinsics, transform)

    # f*b/z = 1 pixel and T_right_from_left shifts toward negative x.
    assert torch.allclose(output.right_warped[:, :, :, :-1], left[:, :, :, 1:], atol=1e-6)
    assert torch.all(output.disocclusion[:, :, -1])
    assert torch.all(output.provenance[:, :, :-1] >= 0)
    assert torch.all(output.source_uv[:, :, :-1] >= 0)
    assert torch.all(output.source_uv[:, :, -1] == -1)


def test_nearer_surface_wins_z_buffer_collision() -> None:
    height, width = 5, 8
    left = torch.zeros((1, 1, height, width))
    left[:, :, :, 3] = 1.0
    depth = torch.full((1, height, width), 4.0)
    depth[:, :, 3] = 2.0
    intrinsics, transform = _calibration(1, height, width)
    output = RectilinearStereoRenderer(RectilinearStereoRendererConfig(edge_dilation_px=0))(
        left, depth, intrinsics, intrinsics, transform
    )

    assert output.collision.any()
    collision_values = output.right_warped[0, 0][output.collision[0]]
    assert torch.any(collision_values > 0.9)


@pytest.mark.parametrize("coverage_threshold", [1e-3, 1e-2])
def test_subthreshold_foreground_splat_cannot_erase_supported_background(coverage_threshold):
    height, width = 3, 24
    left = torch.full((1, 1, height, width), 0.2)
    depth = torch.full((1, height, width), 10.0)
    intrinsics, transform = _calibration(1, height, width)
    intrinsics[:, 0, 0] = 40  # fx * baseline = 4.
    left[..., 13] = 0.7
    depth[..., 13] = 4 / 2.8  # Projects to x=10.2; strongly covers target x=10.
    left[..., 14] = 1.0
    depth[..., 14] = 4 / (3 + coverage_threshold / 2)  # Barely touches x=10, mainly covers x=11.
    output = RectilinearStereoRenderer(
        RectilinearStereoRendererConfig(
            coverage_threshold=coverage_threshold,
            edge_dilation_px=0,
        )
    )(left, depth, intrinsics, intrinsics, transform)

    # The tiny foreground fringe must not win z-buffering and then fail coverage,
    # turning a fully supported pixel into an isolated diffusion edit.
    assert output.coverage[0, 1, 10]
    assert not output.disocclusion[0, 1, 10]
    torch.testing.assert_close(output.right_warped[0, 0, 1, 10], torch.tensor(0.7))
    assert output.provenance[0, 1, 10] == width + 13
    # The same foreground sample still occludes correctly where it has real support.
    torch.testing.assert_close(output.right_warped[0, 0, 1, 11], torch.tensor(1.0))
    assert output.provenance[0, 1, 11] == width + 14


def test_interior_disocclusion_has_conservative_occluder_depth_bound() -> None:
    height, width = 3, 12
    left = torch.zeros((1, 1, height, width))
    depth = torch.full((1, height, width), 4.0)
    depth[:, :, 4:7] = 1.0
    intrinsics, transform = _calibration(1, height, width)
    output = RectilinearStereoRenderer(
        RectilinearStereoRendererConfig(
            edge_dilation_px=0,
            edge_threshold=10.0,
            bound_separation_m=0.01,
        )
    )(left, depth, intrinsics, intrinsics, transform)

    assert output.disocclusion[0, :, 5].all()
    assert output.occluder_bound_valid[0, :, 5].all()
    torch.testing.assert_close(
        output.occluder_depth_lower_bound[0, :, 5],
        torch.full((height,), 1.01),
    )
    assert torch.all(
        output.occluder_depth_lower_bound[output.occluder_bound_valid] > torch.tensor(1.0)
    )


def test_border_disocclusion_never_receives_depth_bound() -> None:
    height, width = 3, 8
    left = torch.zeros((1, 1, height, width))
    depth = torch.full((1, height, width), 2.0)
    intrinsics, transform = _calibration(1, height, width)
    output = RectilinearStereoRenderer(
        RectilinearStereoRendererConfig(edge_dilation_px=0, edge_threshold=10.0)
    )(left, depth, intrinsics, intrinsics, transform)

    assert output.disocclusion.any()
    assert not output.occluder_bound_valid[output.disocclusion].any()
    assert not output.occluder_depth_lower_bound[output.disocclusion].any()


def test_yaw_rotation_matches_analytic_pinhole_projection() -> None:
    height = width = 9
    focal = 20.0
    intrinsics = torch.tensor([[focal, 0.0, 4.0], [0.0, focal, 4.0], [0.0, 0.0, 1.0]])
    left = torch.zeros((1, 1, height, width))
    left[0, 0, 4, 4] = 1.0
    depth = torch.zeros((1, height, width))
    depth[0, 4, 4] = 2.0
    angle = math.atan(1 / focal)
    cosine, sine = math.cos(angle), math.sin(angle)
    transform = torch.eye(4)
    transform[:3, :3] = torch.tensor([[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]])

    output = RectilinearStereoRenderer(RectilinearStereoRendererConfig(edge_dilation_px=0))(
        left, depth, intrinsics, intrinsics, transform
    )

    assert output.coverage[0, 4, 5]
    torch.testing.assert_close(output.right_warped[0, 0, 4, 5], torch.tensor(1.0))
    torch.testing.assert_close(
        output.target_depth[0, 4, 5],
        torch.tensor(2 * cosine),
        atol=1e-6,
        rtol=0,
    )


class _WhiteInpainter:
    def __call__(self, conditioning: InpaintConditioning) -> torch.Tensor:
        return torch.ones_like(conditioning.warped_right)


def test_edit_mask_uses_only_edge_uncertainty_connected_to_holes() -> None:
    shape = (1, 1, 7, 11)
    disocclusion = torch.zeros(shape, dtype=torch.bool)
    disocclusion[..., 3, 2] = True
    edge = torch.zeros_like(disocclusion)
    edge[..., 3, 4] = True
    edge[..., 3, 9] = True
    confidence = torch.ones(shape)

    mask = build_inpaint_mask(
        disocclusion,
        confidence,
        torch.zeros_like(disocclusion),
        edge,
        InpaintMaskConfig(
            confidence_threshold=0.0,
            edge_uncertainty_radius_px=2,
            dilation_px=0,
        ),
    )

    assert mask[..., 3, 2]
    assert mask[..., 3, 4]
    assert not mask[..., 3, 9]


def test_pipeline_preserves_every_known_renderer_pixel_exactly() -> None:
    height, width = 6, 10
    left = torch.rand((1, 2, 3, height, width))
    depth = torch.full((1, 2, height, width), 2.0)
    intrinsics, transform = _calibration(1, height, width)
    pipeline = StereoVideoPipeline(
        RectilinearStereoRenderer(
            RectilinearStereoRendererConfig(edge_dilation_px=0, edge_threshold=10.0)
        ),
        _WhiteInpainter(),
        InpaintMaskConfig(
            confidence_threshold=0.0,
            include_edge_uncertainty=False,
            dilation_px=0,
        ),
        composition_mode="masked-exact",
    )

    output = pipeline(left, depth, intrinsics, intrinsics, transform)
    known = ~output.inpaint_mask

    assert torch.equal(output.left, left)
    assert torch.equal(
        output.right.masked_select(known.unsqueeze(2)),
        output.warped_right.masked_select(known.unsqueeze(2)),
    )
    assert torch.all(output.right.masked_select(output.inpaint_mask.unsqueeze(2)) == 1)


def test_default_composition_uses_the_model_prediction_at_every_pixel() -> None:
    height, width = 6, 10
    left = torch.rand((1, 2, 3, height, width))
    depth = torch.full((1, 2, height, width), 2.0)
    intrinsics, transform = _calibration(1, height, width)
    pipeline = StereoVideoPipeline(
        RectilinearStereoRenderer(
            RectilinearStereoRendererConfig(edge_dilation_px=0, edge_threshold=10.0)
        ),
        _WhiteInpainter(),
        InpaintMaskConfig(
            confidence_threshold=0.0,
            include_edge_uncertainty=False,
            dilation_px=0,
        ),
    )

    output = pipeline(left, depth, intrinsics, intrinsics, transform)

    assert (~output.inpaint_mask).any()
    assert torch.equal(output.right, output.generated_right)
    assert torch.all(output.right == 1)
    assert not torch.equal(
        output.right.masked_select((~output.inpaint_mask).unsqueeze(2)),
        output.warped_right.masked_select((~output.inpaint_mask).unsqueeze(2)),
    )


def test_calibrated_source_confidence_expands_stereo_edit_mask() -> None:
    height, width = 6, 10
    left = torch.rand((1, 1, 3, height, width))
    depth = torch.full((1, 1, height, width), 2.0)
    confidence = torch.ones_like(depth)
    confidence[..., 2:4, 4:6] = 0.0
    intrinsics, transform = _calibration(1, height, width)
    pipeline = StereoVideoPipeline(
        RectilinearStereoRenderer(
            RectilinearStereoRendererConfig(edge_dilation_px=0, edge_threshold=10.0)
        ),
        _WhiteInpainter(),
        InpaintMaskConfig(
            confidence_threshold=0.05,
            include_edge_uncertainty=False,
            dilation_px=0,
        ),
        composition_mode="masked-exact",
    )

    output = pipeline(
        left,
        depth,
        intrinsics,
        intrinsics,
        transform,
        confidence_left=confidence,
    )

    assert output.inpaint_mask[..., 2:4, 3:5].all()
    assert torch.all(output.right.masked_select(output.inpaint_mask.unsqueeze(2)) == 1)
