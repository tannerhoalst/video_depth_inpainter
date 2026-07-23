from __future__ import annotations

import torch
from warping.projections import FisheyeProjection, PinholeProjection, VR180Projection


def test_vr180_projection_round_trip_is_pole_safe() -> None:
    projection = VR180Projection(width=64, height=32)
    pixels = projection.pixel_grid(device=torch.device("cpu"), dtype=torch.float64)
    rays, valid = projection.pixel_to_unit_ray(pixels)
    reconstructed, ray_valid = projection.unit_ray_to_pixel(rays)

    assert valid.all()
    assert ray_valid.all()
    assert torch.isfinite(rays).all()
    assert torch.allclose(reconstructed, pixels, atol=1e-10)
    assert torch.allclose(torch.linalg.vector_norm(rays, dim=-1), torch.ones_like(rays[..., 0]))


def test_vr180_rejects_rear_hemisphere_without_wrapping() -> None:
    projection = VR180Projection(width=64, height=32)
    pixels, valid = projection.unit_ray_to_pixel(
        torch.tensor([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    )

    assert not valid[0]
    assert valid[1:].all()
    assert pixels[1, 0] < 0.0
    assert pixels[2, 0] > projection.width - 1


def test_pinhole_and_fisheye_ray_round_trip() -> None:
    intrinsics = torch.tensor([[50.0, 0.0, 31.5], [0.0, 50.0, 23.5], [0.0, 0.0, 1.0]])
    pixels = torch.tensor([[31.5, 23.5], [20.0, 10.0], [45.0, 35.0]])
    for projection in (
        PinholeProjection(intrinsics, width=64, height=48),
        FisheyeProjection(intrinsics, width=64, height=48, distortion=(0.01, -0.001, 0.0, 0.0)),
    ):
        rays, valid = projection.pixel_to_unit_ray(pixels)
        reconstructed, ray_valid = projection.unit_ray_to_pixel(rays)
        assert valid.all() and ray_valid.all()
        assert torch.allclose(reconstructed, pixels, atol=2e-5)


def test_batched_pinhole_intrinsics_apply_one_matrix_per_frame() -> None:
    intrinsics = torch.tensor(
        [
            [[40.0, 0.0, 15.5], [0.0, 40.0, 11.5], [0.0, 0.0, 1.0]],
            [[80.0, 0.0, 15.5], [0.0, 80.0, 11.5], [0.0, 0.0, 1.0]],
        ]
    )
    pixels = torch.tensor([[15.5, 11.5], [25.0, 11.5]])[None].expand(2, -1, -1)
    projection = PinholeProjection(intrinsics, width=32, height=24)

    rays, valid = projection.pixel_to_unit_ray(pixels)
    reconstructed, ray_valid = projection.unit_ray_to_pixel(rays)

    assert valid.all() and ray_valid.all()
    assert rays.shape == (2, 2, 3)
    assert rays[1, 1, 0] < rays[0, 1, 0]
    assert torch.allclose(reconstructed, pixels, atol=1e-5)
