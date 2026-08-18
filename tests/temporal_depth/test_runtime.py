from __future__ import annotations

import hashlib

import pytest
import torch
from torch import nn

from temporal_depth import (
    CalibratedTemporalDepthPriorConfig,
    CorrespondenceValidationConfig,
    FrameKey,
    FrozenBidirectionalRAFT,
    FrozenRAFTConfig,
    FullShotRuntimeConfig,
    FullShotTemporalDepthPriorRuntime,
    FullShotTemporalDepthRuntime,
    ProviderIdentity,
    RawRGBDFrame,
    TemporalDepthStabilizer,
    TemporalDepthStabilizerConfig,
)


class _ZeroFlowEstimator(nn.Module):
    def forward(self, image1: torch.Tensor, image2: torch.Tensor) -> torch.Tensor:
        del image2
        batch, _, height, width = image1.shape
        return torch.zeros((batch, 2, height, width), device=image1.device)


class _TensorShot:
    def __init__(self, frames: list[RawRGBDFrame]) -> None:
        self.frames = frames
        self.load_counts = [0] * len(frames)

    def __len__(self) -> int:
        return len(self.frames)

    def load(self, index: int) -> RawRGBDFrame:
        self.load_counts[index] += 1
        return self.frames[index]


def _identity() -> ProviderIdentity:
    digest = hashlib.sha256(b"test").hexdigest()
    return ProviderIdentity(
        name="test-stabilizer",
        version="1",
        checkpoint_sha256=digest,
        config_sha256=digest,
    )


def _shot(frame_count: int, *, shot_id: str = "shot-0") -> _TensorShot:
    frames = []
    for index in range(frame_count):
        height, width = 16, 24
        frames.append(
            RawRGBDFrame(
                frame=FrameKey(
                    sequence_id="sequence",
                    shot_id=shot_id,
                    frame_index=index,
                    timestamp_s=index / 30,
                    width=width,
                    height=height,
                ),
                rgb=torch.full((3, height, width), index / max(frame_count, 1)),
                depth_m=torch.full((height, width), 2.0 + 0.01 * index),
                valid=torch.ones((height, width), dtype=torch.bool),
            )
        )
    return _TensorShot(frames)


def _runtime() -> FullShotTemporalDepthRuntime:
    model = TemporalDepthStabilizer(TemporalDepthStabilizerConfig(channels=(8, 8, 8)))
    flow = FrozenBidirectionalRAFT(
        FrozenRAFTConfig(
            autocast_dtype=None,
            photometric_confidence_scale=1.0,
            validity=CorrespondenceValidationConfig(
                minimum_confidence=0,
                maximum_occlusion_probability=1,
            ),
        ),
        estimator=_ZeroFlowEstimator(),
    )
    return FullShotTemporalDepthRuntime(
        model,
        flow,
        output_provider=_identity(),
        config=FullShotRuntimeConfig(autocast_dtype=None),
    )


def test_full_shot_runtime_encodes_each_frame_once_and_bounds_caches() -> None:
    source = _shot(9)
    runtime = _runtime()

    outputs = list(runtime.stabilize(source))

    assert len(outputs) == len(source)
    assert runtime.stats.encoded_frames == len(source)
    assert runtime.stats.flow_pairs == 2 * len(source) - 3
    assert runtime.stats.maximum_feature_cache_frames <= 5
    assert runtime.stats.maximum_flow_cache_pairs <= 7
    assert source.load_counts == [1] * len(source)
    for source_frame, output in zip(source.frames, outputs, strict=True):
        torch.testing.assert_close(output.depth_m, source_frame.depth_m)


def test_endpoint_context_is_explicitly_unsupported() -> None:
    source = _shot(1)
    runtime = _runtime()

    [output] = list(runtime.stabilize(source))

    assert not output.temporal_support.any()
    assert runtime.stats.encoded_frames == 1
    assert runtime.stats.flow_pairs == 0


def test_prior_runtime_applies_bounded_confidence_weighted_correction() -> None:
    source = _shot(5)
    source.frames[2] = RawRGBDFrame(
        frame=source.frames[2].frame,
        rgb=source.frames[2].rgb,
        depth_m=torch.full_like(source.frames[2].depth_m, 4.0),
        valid=source.frames[2].valid,
    )
    flow = FrozenBidirectionalRAFT(
        FrozenRAFTConfig(
            autocast_dtype=None,
            photometric_confidence_scale=1.0,
            validity=CorrespondenceValidationConfig(
                minimum_confidence=0,
                maximum_occlusion_probability=1,
            ),
        ),
        estimator=_ZeroFlowEstimator(),
    )
    runtime = FullShotTemporalDepthPriorRuntime(
        flow,
        output_provider=_identity(),
        device="cpu",
        prior_config=CalibratedTemporalDepthPriorConfig(blend_ratio=1.0),
        config=FullShotRuntimeConfig(autocast_dtype=None),
    )

    outputs = list(runtime.stabilize(source))

    assert len(outputs) == len(source)
    assert runtime.stats.encoded_frames == 0
    assert runtime.stats.maximum_feature_cache_frames == 0
    assert runtime.stats.maximum_flow_cache_pairs <= 7
    assert source.load_counts == [1] * len(source)
    assert torch.all(outputs[2].depth_m < source.frames[2].depth_m)
    correction = source.frames[2].depth_m.log() - outputs[2].depth_m.log()
    assert torch.all(correction >= 0)
    assert torch.all(correction <= 0.120001)
    assert outputs[2].temporal_support.all()
    assert torch.all(
        (outputs[2].correction_confidence > 0) & (outputs[2].correction_confidence < 1)
    )


def test_runtime_rejects_a_cross_shot_source() -> None:
    source = _shot(3)
    source.frames[2] = _shot(1, shot_id="shot-1").frames[0]
    runtime = _runtime()

    with torch.no_grad(), pytest.raises(ValueError, match="crossed a shot boundary"):
        list(runtime.stabilize(source))
