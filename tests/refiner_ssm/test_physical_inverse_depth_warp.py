from __future__ import annotations

import torch
from refiner_ssm.geometry import forward_warp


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
