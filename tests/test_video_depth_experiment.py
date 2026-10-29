from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch


def _experiment():
    path = Path(__file__).resolve().parents[1] / "scripts/experiments/evaluate_video_depth.py"
    spec = importlib.util.spec_from_file_location("video_depth_experiment", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SpatialEncoder(torch.nn.Module):
    """A small, real spatial attention stack with the upstream feature interface."""

    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList(
            torch.nn.TransformerEncoderLayer(
                d_model=8, nhead=2, dim_feedforward=16, dropout=0, batch_first=True
            )
            for _ in range(3)
        )

    def get_intermediate_layers(self, images, indices, *, return_class_token):
        assert return_class_token
        features = []
        for index, layer in enumerate(self.layers):
            images = layer(images)
            if index in indices:
                features.append((images[:, 1:], images[:, 0]))
        return tuple(features)


@pytest.mark.parametrize("batch_size", [1, 3, 8])
def test_spatial_batching_preserves_all_frames_layers_and_class_tokens(batch_size):
    torch.manual_seed(22)
    encoder = SpatialEncoder().eval()
    images = torch.randn(7, 9, 8)
    wrapper = _experiment().FrameBatchedEncoder(encoder, batch_size).eval()
    with torch.inference_mode():
        reference = encoder.get_intermediate_layers(images, [0, 2], return_class_token=True)
        actual = wrapper.get_intermediate_layers(images, [0, 2], return_class_token=True)
    assert len(actual) == len(reference)
    for actual_layer, reference_layer in zip(actual, reference, strict=True):
        for actual_feature, reference_feature in zip(actual_layer, reference_layer, strict=True):
            torch.testing.assert_close(actual_feature, reference_feature, atol=1e-6, rtol=1e-5)
