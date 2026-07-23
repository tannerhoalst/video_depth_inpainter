from __future__ import annotations

import torch
from refiner_ssm.geometry import forward_warp
from refiner_ssm.losses import SSMLossConfig, loss_flicker_mc


def test_inverse_depth_value_is_transformed_along_optical_axis() -> None:
    inverse_depth = torch.full((1, 1, 5, 5), 0.5)
    depth = inverse_depth.reciprocal()
    transform = torch.eye(4).unsqueeze(0)
    transform[:, 2, 3] = 1.0
    intrinsics = torch.tensor(
        [[[20.0, 0.0, 2.0], [0.0, 20.0, 2.0], [0.0, 0.0, 1.0]]]
    )

    warped, valid = forward_warp(
        inverse_depth,
        depth,
        transform,
        intrinsics,
        transform_inverse_depth=True,
    )

    assert valid[0, 0, 2, 2] == 1
    assert torch.allclose(warped[0, 0, 2, 2], torch.tensor(1.0 / 3.0), atol=1e-6)
    assert not torch.allclose(warped[0, 0, 2, 2], inverse_depth[0, 0, 2, 2])


def test_identity_transform_preserves_inverse_depth() -> None:
    inverse_depth = torch.linspace(0.25, 1.0, 25).reshape(1, 1, 5, 5)
    depth = inverse_depth.reciprocal()
    transform = torch.eye(4).unsqueeze(0)
    intrinsics = torch.tensor(
        [[[20.0, 0.0, 2.0], [0.0, 20.0, 2.0], [0.0, 0.0, 1.0]]]
    )

    warped, valid = forward_warp(
        inverse_depth,
        depth,
        transform,
        intrinsics,
        transform_inverse_depth=True,
    )

    assert torch.all(valid == 1)
    assert torch.allclose(warped, inverse_depth, atol=1e-6)


def test_flicker_loss_transforms_inverse_depth_into_target_camera_basis() -> None:
    height = width = 9
    rho = torch.empty((1, 2, height, width), dtype=torch.float32)
    rho[:, 0] = 0.5  # Source-camera depth 2 m.
    rho[:, 1] = 1.0 / 3.0  # Same plane is 3 m along the target optical axis.
    poses = torch.eye(4, dtype=torch.float32).view(1, 1, 4, 4).repeat(1, 2, 1, 1)
    poses[:, 1, 2, 3] = -1.0
    intrinsics = torch.tensor(
        [[[20.0, 0.0, 4.0], [0.0, 20.0, 4.0], [0.0, 0.0, 1.0]]],
        dtype=torch.float32,
    )
    zeros = torch.zeros_like(rho)
    ones = torch.ones_like(rho)
    correspondence = torch.zeros((1, 2, 3, height, width), dtype=torch.float32)

    loss = loss_flicker_mc(
        rho,
        correspondence,
        correspondence,
        poses,
        intrinsics,
        None,
        zeros,
        zeros,
        ones,
        zeros,
        zeros,
        torch.tensor(1.0),
        SSMLossConfig(),
    )

    assert float(loss) < 1e-6


def test_geometry_correct_flicker_loss_has_finite_gradients() -> None:
    rho = torch.tensor([0.5, 0.4], dtype=torch.float32).view(1, 2, 1, 1)
    rho = rho.expand(1, 2, 5, 5).clone().requires_grad_()
    poses = torch.eye(4).view(1, 1, 4, 4).repeat(1, 2, 1, 1)
    poses[:, 1, 2, 3] = -1.0
    intrinsics = torch.tensor(
        [[[20.0, 0.0, 2.0], [0.0, 20.0, 2.0], [0.0, 0.0, 1.0]]]
    )
    zeros = torch.zeros_like(rho)
    ones = torch.ones_like(rho)
    correspondence = torch.zeros((1, 2, 3, 5, 5))

    loss = loss_flicker_mc(
        rho,
        correspondence,
        correspondence,
        poses,
        intrinsics,
        None,
        zeros,
        zeros,
        ones,
        zeros,
        zeros,
        torch.tensor(1.0),
        SSMLossConfig(),
    )
    loss.backward()

    assert rho.grad is not None
    assert torch.isfinite(rho.grad).all()
    assert float(rho.grad.abs().sum()) > 0.0
