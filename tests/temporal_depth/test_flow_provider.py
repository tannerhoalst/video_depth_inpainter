from __future__ import annotations

import torch
from torch import nn

from temporal_depth import (
    CorrespondenceValidationConfig,
    FrozenBidirectionalRAFT,
    FrozenRAFTConfig,
)


class _ZeroFlowEstimator(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(()))

    def forward(self, image1: torch.Tensor, image2: torch.Tensor) -> list[torch.Tensor]:
        del image2
        batch, _, height, width = image1.shape
        return [torch.zeros((batch, 2, height, width), device=image1.device) * self.scale]


class _OppositeTranslationEstimator(nn.Module):
    def forward(self, image1: torch.Tensor, image2: torch.Tensor) -> torch.Tensor:
        del image2
        batch, _, height, width = image1.shape
        flow = torch.zeros((batch, 2, height, width), device=image1.device)
        half = batch // 2
        flow[:half, 0] = 1
        flow[half:, 0] = -1
        return flow


def _config() -> FrozenRAFTConfig:
    return FrozenRAFTConfig(
        pad_multiple=8,
        autocast_dtype=None,
        validity=CorrespondenceValidationConfig(
            minimum_confidence=0.1,
            maximum_occlusion_probability=0.9,
        ),
    )


def test_injected_estimator_is_frozen_and_identity_is_valid() -> None:
    estimator = _ZeroFlowEstimator()
    provider = FrozenBidirectionalRAFT(_config(), estimator=estimator)
    image = torch.rand((1, 3, 7, 9))

    result = provider(image, image)

    assert not estimator.training
    assert not estimator.scale.requires_grad
    assert result.target_to_neighbor.valid.all()
    assert result.neighbor_to_target.valid.all()
    assert result.target_to_neighbor.flow_target_to_neighbor.shape == (1, 2, 7, 9)


def test_provider_keeps_direction_and_rejects_out_of_bounds() -> None:
    provider = FrozenBidirectionalRAFT(_config(), estimator=_OppositeTranslationEstimator())
    target = torch.zeros((1, 3, 8, 10))
    neighbor = target.clone()

    result = provider(target, neighbor)

    torch.testing.assert_close(
        result.target_to_neighbor.flow_target_to_neighbor[:, 0],
        torch.ones((1, 8, 10)),
    )
    torch.testing.assert_close(
        result.neighbor_to_target.flow_target_to_neighbor[:, 0],
        -torch.ones((1, 8, 10)),
    )
    assert not result.target_to_neighbor.valid[..., -1].any()
    assert not result.neighbor_to_target.valid[..., 0].any()


def test_provider_rejects_every_cross_shot_correspondence() -> None:
    provider = FrozenBidirectionalRAFT(_config(), estimator=_ZeroFlowEstimator())
    image = torch.rand((2, 3, 8, 8))

    result = provider(image, image, same_shot=False)

    assert not result.target_to_neighbor.valid.any()
    assert not result.neighbor_to_target.valid.any()
