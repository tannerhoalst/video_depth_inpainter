import math

import pytest
import torch
from temporal_depth.rgbd_smoother import same_pixel_depth_average


def test_rgbd_window_starts_at_control_and_learns_from_only_rgb_and_depth():
    from temporal_depth.rgbd_smoother import RGBDWindowSmoother, same_pixel_depth_average

    torch.manual_seed(8)
    model = RGBDWindowSmoother()
    rgb = torch.rand(2, 5, 3, 12, 14)
    depth = 1 + torch.rand(2, 5, 12, 14)
    depth[:, 0, :, :4] = float("nan")
    depth[:, 2, 1] = 0
    valid = depth.isfinite() & (depth > 0)
    color = (rgb - rgb[:, 2:3]).abs().mean(2)
    baseline = same_pixel_depth_average(depth, valid, 2, neighbor_weights=(-color / 0.12).exp())
    prediction = model(rgb, depth, valid)
    torch.testing.assert_close(prediction, torch.where(valid[:, 2], baseline, 0))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    prediction.mean().backward()
    optimizer.step()
    revised = model(rgb, depth, valid)
    assert torch.isfinite(revised).all()
    assert (prediction - revised).abs().max() > 1e-5
    assert torch.equal(revised[:, 1], torch.zeros_like(revised[:, 1]))


def test_symmetric_weights_reflect_log_depth_corrections_around_the_center():
    from temporal_depth.rgbd_smoother import RGBDWindowSmoother

    torch.manual_seed(23)
    model = RGBDWindowSmoother(symmetric_depth_weights=True)
    # Exercise nonzero learned weights, including spatially varying offsets and missing neighbors.
    torch.nn.init.normal_(model.reliability[-1].weight)
    log_depth = torch.randn(1, 5, 9, 11)
    center = log_depth[:, 2:3]
    rgb = torch.rand(1, 5, 3, 9, 11)
    valid = torch.rand_like(log_depth) > 0.2
    valid[:, 2] = True
    direct = model(rgb, log_depth.exp(), valid).log()
    reflected = model(rgb, (2 * center - log_depth).exp(), valid).log()
    torch.testing.assert_close(direct + reflected, 2 * center[:, 0], atol=2e-6, rtol=2e-6)
    direct.mean().backward()
    grad = model.reliability[0].weight.grad
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_same_pixel_smoother_decay_and_missing_neighbors() -> None:
    depth = torch.tensor([float("nan"), 2.0, 8.0, 2.0, float("nan")]).view(1, 5, 1, 1)
    valid = depth.isfinite()
    uniform = same_pixel_depth_average(depth, valid, 2, decay=0.0)
    assert uniform.item() == pytest.approx((2 * 8 * 2) ** (1 / 3))
    original = same_pixel_depth_average(depth, valid, 2)
    weight = math.exp(-1)
    assert original.item() == pytest.approx(2 ** ((3 + 2 * weight) / (1 + 2 * weight)))
    center_only = torch.zeros_like(depth)
    center_only[:, 2] = 1
    assert same_pixel_depth_average(depth, valid, 2, neighbor_weights=center_only).item() == 8.0
    torch.testing.assert_close(
        same_pixel_depth_average(depth, valid, 2, neighbor_weights=torch.ones_like(depth)), original
    )
    with pytest.raises(ValueError, match="decay"):
        same_pixel_depth_average(depth, valid, 2, decay=-1)
