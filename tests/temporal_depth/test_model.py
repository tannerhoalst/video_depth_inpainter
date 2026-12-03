from __future__ import annotations

import pytest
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

def test_encoder_masks_invalid_depth_differences_per_axis():
    depth = torch.tensor([[[4.0, 0], [8.0, 4.0]]])
    features = TemporalDepthStabilizer._rgbd_input(torch.zeros(1, 3, 2, 2), depth, depth > 0)
    dx, dy = features[0, 4:6]
    assert dx[0, 0] == 0 and dy[0, 1] == 0
    torch.testing.assert_close(dy[0, 0], -torch.tensor(2.0).log())
    torch.testing.assert_close(dx[1, 0], torch.tensor(2.0).log())


@pytest.mark.parametrize("height,width", [(32, 48), (35, 47)])
@pytest.mark.parametrize("level,stride", [("quarter", 4), ("eighth", 8), ("sixteenth", 16)])
def test_attention_uses_the_strided_encoder_grid(height, width, level, stride):
    model = TemporalDepthStabilizer(
        TemporalDepthStabilizerConfig(channels=(8, 8, 8), attention_samples=1)
    )
    attention = getattr(model, f"attention_{level}")
    # Zero logits give equal weight to the neighbor and the zero-valued self token.
    with torch.no_grad():
        for layer in (attention.query, attention.key, attention.self_value, attention.value):
            layer.weight.zero_()
            layer.bias.zero_()
        attention.value.weight[0, 0] = 1
    h, w = (height - 1) // stride + 1, (width - 1) // stride + 1
    feature = torch.arange(w).float().expand(1, 8, h, w)
    flow = torch.zeros(1, 1, 2, height, width)
    flow[:, :, 0] = torch.arange(width) * 0.25 + stride * 0.5
    valid = torch.ones(1, 1, height, width, dtype=torch.bool)
    valid[..., stride, stride] = False
    fused, support = attention(feature, feature[:, None], flow, valid, valid.float())
    assert support[0, 0, 1].item() == pytest.approx(0.5)
    assert fused[0, 0, 0, 1].item() == pytest.approx(0.5 * 1.75)
    assert support[0, 1, 1].item() == 0

    # Decoder features and confidence must reproduce the samples at the same centers.
    y = torch.arange(h).float()[:, None]
    decoded = model._upsample(feature[:, :1] + y, (height, width), stride)
    expected_x = (torch.arange(width) / stride).clamp_max(w - 1)
    expected_y = (torch.arange(height) / stride).clamp_max(h - 1)
    torch.testing.assert_close(decoded[0, 0], expected_y[:, None] + expected_x)


def test_frame_correction_uses_shared_evidence_and_keeps_invalid_pixels_invalid():
    batch = _batch()
    batch.raw_depth_m.fill_(4.0)
    batch.raw_depth_m[:, 2].fill_(5.0)
    batch.correspondence_valid[..., :20] = False
    batch.raw_depth_valid[:, 2, 0, 0] = False
    model = TemporalDepthStabilizer(
        TemporalDepthStabilizerConfig(
            channels=(8, 12, 16),
            attention_samples=3,
            temporal_prior_blend_ratio=0.9,
            frame_correction=True,
        )
    )
    initial = model(batch)
    assert torch.equal(initial.depth_m, initial.prior_depth_m)
    # Only the right half has local matches. Supervision on the left must train the frame head.
    initial.depth_m[:, 1:, :20].mean().backward()
    assert model.frame_correction.head[-1].bias.grad[0].abs() > 0
    with torch.no_grad():
        model.frame_correction.head[-1].bias[0] = 1.0
        corrected = model(batch)
    assert corrected.depth_m[0, 0, 0] == 0
    assert not corrected.temporal_support[0, 0, 0]
    ratio = corrected.depth_m[corrected.valid] / corrected.prior_depth_m[corrected.valid]
    assert (ratio < 1).all()
    # With no local blend the full scale applies. Locally corrected pixels retain only
    # their raw share of that same log-scale adjustment.
    raw_weight = 1 - corrected.prior_blend_weight[corrected.valid]
    shifts = ratio.log() / raw_weight
    torch.testing.assert_close(shifts, shifts[0].expand_as(shifts), atol=2e-6, rtol=1e-4)


def test_frame_correction_preserves_bracketed_motion_and_rejects_isolated_matches():
    batch = _batch()
    model = TemporalDepthStabilizer(
        TemporalDepthStabilizerConfig(
            channels=(8, 12, 16),
            attention_samples=3,
            temporal_prior_blend_ratio=0.9,
            frame_correction=True,
        )
    )
    with torch.no_grad():
        model.frame_correction.head[-1].bias[0] = 4.0
        for i in range(5):
            batch.raw_depth_m[:, i].fill_(2.0 ** (i + 1))
        output = model(batch)
        torch.testing.assert_close(output.depth_m, batch.raw_depth_m[:, 2])
        batch.raw_depth_m[:, 2].fill_(7.0)
        batch.correspondence_valid.fill_(False)
        batch.correspondence_valid[:, :, 16, 20] = True
        output = model(batch)
        assert output.depth_m[0, 0, 0] == 7.0
        assert not output.temporal_support[0, 0, 0]


def test_median_start_matches_fixed_rule_and_can_suppress_or_strengthen_it():
    batch = _batch()
    batch.raw_depth_m.fill_(4.0)
    batch.raw_depth_m[:, 2].fill_(5.0)
    batch.correspondence_valid[..., :20] = False
    batch.raw_depth_valid[:, 2, 0, 0] = False
    model = TemporalDepthStabilizer(
        TemporalDepthStabilizerConfig(
            channels=(8, 12, 16),
            attention_samples=3,
            frame_correction=True,
            frame_correction_start="median",
            temporal_prior_blend_ratio=0.5,
        )
    )
    out = model(batch)
    supported = out.prior_blend_weight > 0
    raw = batch.raw_depth_m[:, 2]
    shift = (out.prior_depth_m[supported].log() - raw[supported].log()).median()
    expected = torch.where(supported, out.prior_depth_m, raw * shift.exp())
    torch.testing.assert_close(out.depth_m[out.valid], expected[out.valid], atol=0, rtol=0)
    assert out.depth_m[0, 0, 0] == 0
    out.depth_m[:, 1:, :20].mean().backward()
    assert model.frame_correction.head[-1].bias.grad[0].abs() > 0
    with torch.no_grad():
        model.frame_correction.head[-1].bias[0] = -1
        assert torch.equal(model(batch).depth_m, out.prior_depth_m)
        model.frame_correction.head[-1].bias[0] = 1
        stronger = model(batch)
        torch.testing.assert_close(stronger.depth_m[supported], out.prior_depth_m[supported])
        assert (stronger.depth_m[out.valid & ~supported] < expected[out.valid & ~supported]).all()
        batch.correspondence_valid.fill_(False)
        batch.correspondence_valid[:, :, 16, 20] = True
        weak = model(batch)
        assert torch.equal(weak.depth_m, weak.prior_depth_m)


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
