from __future__ import annotations

import torch

from temporal_depth import (
    EncodedRGBDFeatures,
    TemporalDepthBatch,
    TemporalDepthStabilizer,
    TemporalDepthStabilizerConfig,
)


def _batch(*, valid_context: bool = True) -> TemporalDepthBatch:
    batch, time, height, width = 1, 5, 32, 40
    rgb = torch.rand((batch, time, 3, height, width))
    depth = torch.rand((batch, time, height, width)) * 4 + 1
    depth_valid = torch.ones_like(depth, dtype=torch.bool)
    flow = torch.zeros((batch, time, 2, height, width))
    correspondence_valid = torch.full(
        (batch, time, height, width),
        valid_context,
        dtype=torch.bool,
    )
    correspondence_valid[:, time // 2] = False
    confidence = torch.ones((batch, time, height, width))
    context_frame_valid = torch.full((batch, time), valid_context, dtype=torch.bool)
    context_frame_valid[:, time // 2] = True
    return TemporalDepthBatch(
        rgb=rgb,
        raw_depth_m=depth,
        raw_depth_valid=depth_valid,
        flow_target_to_frame=flow,
        correspondence_valid=correspondence_valid,
        correspondence_confidence=confidence,
        context_frame_valid=context_frame_valid,
    )


def _model() -> TemporalDepthStabilizer:
    return TemporalDepthStabilizer(
        TemporalDepthStabilizerConfig(
            channels=(8, 12, 16),
            attention_samples=3,
        )
    )


def test_identity_initialization_preserves_raw_target_depth() -> None:
    model = _model().eval()
    batch = _batch()

    with torch.inference_mode():
        output = model(batch)

    torch.testing.assert_close(output.depth_m, batch.raw_depth_m[:, 2], atol=1e-6, rtol=1e-6)
    assert torch.equal(output.log_inverse_depth_correction, torch.zeros_like(output.depth_m))
    assert torch.isfinite(output.depth_m).all()
    assert output.correction_confidence.max() < 0.02


def test_invalid_temporal_evidence_forces_identity_and_zero_confidence() -> None:
    model = _model().eval()
    batch = _batch(valid_context=False)

    with torch.inference_mode():
        output = model(batch)

    torch.testing.assert_close(output.depth_m, batch.raw_depth_m[:, 2], atol=1e-6, rtol=1e-6)
    assert not output.temporal_support.any()
    assert not output.correction_confidence.any()
    assert not output.log_inverse_depth_correction.any()


def test_applied_correction_is_bounded_and_gradients_are_finite() -> None:
    model = _model().train()
    with torch.no_grad():
        model.correction_head.bias.fill_(20)
        model.gate_head.bias.fill_(20)
    batch = _batch()

    output = model(batch)
    loss = output.depth_m.mean()
    loss.backward()

    maximum = model.config.maximum_log_inverse_depth_correction
    assert torch.all(output.learned_log_inverse_depth_residual.abs() <= maximum + 1e-6)
    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    assert gradients
    assert all(torch.isfinite(gradient).all() for gradient in gradients)


def test_cached_encoded_frames_match_direct_forward() -> None:
    model = _model().eval()
    batch = _batch()
    cached_frames = [
        model.encode(
            batch.rgb[:, index : index + 1],
            batch.raw_depth_m[:, index : index + 1],
            batch.raw_depth_valid[:, index : index + 1],
        )
        for index in range(batch.rgb.shape[1])
    ]
    encoded = EncodedRGBDFeatures.concatenate(cached_frames)

    with torch.inference_mode():
        direct = model(batch)
        cached = model.forward_encoded(batch, encoded)

    torch.testing.assert_close(cached.depth_m, direct.depth_m)
    torch.testing.assert_close(
        cached.log_inverse_depth_correction,
        direct.log_inverse_depth_correction,
    )


def test_identity_initialization_outputs_calibrated_flow_robust_prior() -> None:
    batch = _batch()
    batch.raw_depth_m[:, 2].fill_(2.0)
    batch.raw_depth_m[:, 0].fill_(1.0)
    batch.raw_depth_m[:, 1].fill_(1.0)
    batch.raw_depth_m[:, 3].fill_(1.0)
    batch.raw_depth_m[:, 4].fill_(1.0)
    model = TemporalDepthStabilizer(
        TemporalDepthStabilizerConfig(
            channels=(8, 12, 16),
            attention_samples=1,
            temporal_prior_blend_ratio=0.5,
        )
    ).eval()

    with torch.inference_mode():
        output = model(batch)

    expected = torch.full_like(output.depth_m, 2.0 * float(torch.exp(torch.tensor(-0.06))))
    torch.testing.assert_close(output.prior_depth_m, expected)
    torch.testing.assert_close(output.depth_m, output.prior_depth_m)
    assert torch.all(output.prior_blend_weight == 0.5)
    assert not output.learned_log_inverse_depth_residual.any()
