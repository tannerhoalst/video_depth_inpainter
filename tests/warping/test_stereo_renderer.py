from __future__ import annotations

import torch
from inpainter.pipeline import InpaintConditioning, InpaintMaskConfig, StereoVideoPipeline
from warping.stereo_renderer import (
    RectilinearStereoRenderer,
    RectilinearStereoRendererConfig,
)


def _calibration(batch: int, height: int, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    intrinsics = torch.tensor(
        [[20.0, 0.0, (width - 1) / 2], [0.0, 20.0, (height - 1) / 2], [0.0, 0.0, 1.0]]
    ).unsqueeze(0).repeat(batch, 1, 1)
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


class _WhiteInpainter:
    def __call__(self, conditioning: InpaintConditioning) -> torch.Tensor:
        return torch.ones_like(conditioning.warped_right)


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
    )

    output = pipeline(left, depth, intrinsics, intrinsics, transform)
    known = ~output.inpaint_mask

    assert torch.equal(
        output.right.masked_select(known.unsqueeze(2)),
        output.warped_right.masked_select(known.unsqueeze(2)),
    )
    assert torch.all(output.right.masked_select(output.inpaint_mask.unsqueeze(2)) == 1)
