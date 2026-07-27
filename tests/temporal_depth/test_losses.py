from __future__ import annotations

import torch

from temporal_depth import (
    TemporalDepthOutput,
    cross_window_consistency_loss,
    motion_compensated_temporal_gradient_loss,
    motion_compensated_temporal_gradient_terms,
    supervised_stabilizer_losses,
    temporal_improvement_confidence_terms,
    temporal_prior_improvement_terms,
)


def _output(depth: torch.Tensor) -> TemporalDepthOutput:
    valid = torch.ones_like(depth, dtype=torch.bool)
    return TemporalDepthOutput(
        depth_m=depth,
        valid=valid,
        prior_depth_m=depth,
        prior_blend_weight=torch.zeros_like(depth),
        log_inverse_depth_correction=torch.zeros_like(depth),
        learned_log_inverse_depth_residual=torch.zeros_like(depth),
        correction_confidence=torch.full_like(depth, 0.5),
        temporal_support=valid,
    )


def test_supervised_accuracy_and_boundary_losses_are_zero_for_exact_depth() -> None:
    depth = torch.linspace(1, 4, 24).reshape(1, 4, 6)
    losses = supervised_stabilizer_losses(
        _output(depth),
        raw_depth_m=depth,
        ground_truth_depth_m=depth,
        ground_truth_valid=torch.ones_like(depth, dtype=torch.bool),
    )

    assert losses["metric_log_l1"] == 0
    assert losses["metric_relative_l1"] == 0
    assert losses["inverse_depth_l1"] == 0
    assert losses["scale_invariant"] == 0
    assert losses["boundary"] == 0


def test_temporal_loss_accepts_real_depth_change_when_it_matches_ground_truth() -> None:
    target = torch.full((1, 4, 6), 2.0)
    neighbor = torch.full_like(target, 3.0)
    flow = torch.zeros((1, 2, 4, 6))
    valid = torch.ones_like(target, dtype=torch.bool)

    loss = motion_compensated_temporal_gradient_loss(
        target_depth_m=target,
        neighbor_depth_m=neighbor,
        target_ground_truth_m=target,
        neighbor_ground_truth_m=neighbor,
        flow_target_to_neighbor=flow,
        correspondence_valid=valid,
        correspondence_confidence=torch.ones_like(target),
        target_valid=valid,
        neighbor_valid=valid,
        target_ground_truth_valid=valid,
        neighbor_ground_truth_valid=valid,
    )

    assert loss == 0


def test_temporal_loss_penalizes_flicker_but_ignores_invalid_pixels() -> None:
    target = torch.full((1, 3, 5), 2.0)
    neighbor = torch.full_like(target, 2.5)
    ground_truth = torch.full_like(target, 2.0)
    flow = torch.zeros((1, 2, 3, 5))
    valid = torch.ones_like(target, dtype=torch.bool)

    full_loss = motion_compensated_temporal_gradient_loss(
        target_depth_m=target,
        neighbor_depth_m=neighbor,
        target_ground_truth_m=ground_truth,
        neighbor_ground_truth_m=ground_truth,
        flow_target_to_neighbor=flow,
        correspondence_valid=valid,
        correspondence_confidence=torch.ones_like(target),
        target_valid=valid,
        neighbor_valid=valid,
        target_ground_truth_valid=valid,
        neighbor_ground_truth_valid=valid,
    )
    invalid_loss = motion_compensated_temporal_gradient_loss(
        target_depth_m=target,
        neighbor_depth_m=neighbor,
        target_ground_truth_m=ground_truth,
        neighbor_ground_truth_m=ground_truth,
        flow_target_to_neighbor=flow,
        correspondence_valid=torch.zeros_like(valid),
        correspondence_confidence=torch.ones_like(target),
        target_valid=valid,
        neighbor_valid=valid,
        target_ground_truth_valid=valid,
        neighbor_ground_truth_valid=valid,
    )

    assert full_loss > 0
    assert invalid_loss == 0


def test_temporal_loss_uses_correspondence_confidence_as_weight() -> None:
    target = torch.full((1, 3, 5), 2.0)
    neighbor = torch.full_like(target, 2.5)
    ground_truth = torch.full_like(target, 2.0)
    flow = torch.zeros((1, 2, 3, 5))
    valid = torch.ones_like(target, dtype=torch.bool)
    confidence = torch.zeros_like(target)
    confidence[..., 0, 0] = 1

    terms = motion_compensated_temporal_gradient_terms(
        target_depth_m=target,
        neighbor_depth_m=neighbor,
        target_ground_truth_m=ground_truth,
        neighbor_ground_truth_m=ground_truth,
        flow_target_to_neighbor=flow,
        correspondence_valid=valid,
        correspondence_confidence=confidence,
        target_valid=valid,
        neighbor_valid=valid,
        target_ground_truth_valid=valid,
        neighbor_ground_truth_valid=valid,
    )

    assert terms["temporal_gradient"] > 0
    assert terms["denominator/temporal_gradient"] == 1
    torch.testing.assert_close(
        terms["coverage/temporal_gradient"],
        torch.tensor(1 / target.numel()),
    )


def test_temporal_gate_target_tracks_refined_pair_improvement() -> None:
    ground_truth = torch.full((1, 3, 5), 2.0)
    target_raw = ground_truth.clone()
    neighbor_raw = ground_truth * 1.5
    flow = torch.zeros((1, 2, 3, 5))
    valid = torch.ones_like(ground_truth, dtype=torch.bool)
    confidence = torch.ones_like(ground_truth)

    terms = temporal_improvement_confidence_terms(
        target_output=_output(ground_truth),
        neighbor_output=_output(ground_truth),
        target_reference_depth_m=target_raw,
        neighbor_reference_depth_m=neighbor_raw,
        target_ground_truth_m=ground_truth,
        neighbor_ground_truth_m=ground_truth,
        flow_target_to_neighbor=flow,
        correspondence_valid=valid,
        correspondence_confidence=confidence,
        target_reference_valid=valid,
        neighbor_reference_valid=valid,
        target_ground_truth_valid=valid,
        neighbor_ground_truth_valid=valid,
        improvement_temperature=0.05,
    )

    assert terms["temporal_confidence_brier"] > 0
    assert terms["denominator/temporal_confidence"] > 0.99 * ground_truth.numel()
    assert terms["coverage/temporal_confidence"] > 0.99
    assert terms["empty/temporal_confidence"] == 0


def test_temporal_gate_target_does_not_push_identity_ties() -> None:
    depth = torch.full((1, 3, 5), 2.0)
    flow = torch.zeros((1, 2, 3, 5))
    valid = torch.ones_like(depth, dtype=torch.bool)

    terms = temporal_improvement_confidence_terms(
        target_output=_output(depth),
        neighbor_output=_output(depth),
        target_reference_depth_m=depth,
        neighbor_reference_depth_m=depth,
        target_ground_truth_m=depth,
        neighbor_ground_truth_m=depth,
        flow_target_to_neighbor=flow,
        correspondence_valid=valid,
        correspondence_confidence=torch.ones_like(depth),
        target_reference_valid=valid,
        neighbor_reference_valid=valid,
        target_ground_truth_valid=valid,
        neighbor_ground_truth_valid=valid,
        improvement_temperature=0.05,
    )

    assert terms["temporal_confidence_brier"] == 0
    assert terms["denominator/temporal_confidence"] == 0
    assert terms["coverage/temporal_confidence"] == 0
    assert terms["empty/temporal_confidence"] == 1


def test_anchor_boundary_and_coverage_diagnostics_are_active() -> None:
    ground_truth = torch.ones((1, 8, 10))
    ground_truth[..., :, 5:] = 3
    raw = ground_truth.clone()
    output = _output(raw * 1.1)
    output = TemporalDepthOutput(
        depth_m=output.depth_m,
        valid=output.valid,
        prior_depth_m=output.prior_depth_m,
        prior_blend_weight=output.prior_blend_weight,
        log_inverse_depth_correction=torch.full_like(raw, 0.05),
        learned_log_inverse_depth_residual=torch.full_like(raw, 0.05),
        correction_confidence=output.correction_confidence,
        temporal_support=torch.zeros_like(output.temporal_support),
    )

    losses = supervised_stabilizer_losses(
        output,
        raw_depth_m=raw,
        ground_truth_depth_m=ground_truth,
        ground_truth_valid=torch.ones_like(raw, dtype=torch.bool),
    )

    assert losses["raw_anchor"] > 0
    assert losses["denominator/thin_boundary"] > 0
    assert losses["coverage/thin_boundary"] > 0
    assert losses["empty/metric"] == 0


def test_cross_window_consistency_reports_denominator() -> None:
    depth = torch.full((1, 4, 6), 2.0)
    shifted = _output(depth * 1.1)

    result = cross_window_consistency_loss(_output(depth), shifted)

    assert result["cross_window"] > 0
    assert result["denominator/cross_window"] == depth.numel()
    assert result["coverage/cross_window"] == 1


def test_temporal_prior_do_no_harm_penalizes_harmful_refinement() -> None:
    target_prior = torch.full((1, 3, 5), 2.0)
    neighbor_prior = torch.full_like(target_prior, 2.2)
    target_refined = target_prior.clone()
    neighbor_refined = torch.full_like(target_prior, 2.8)
    target_gt = torch.full_like(target_prior, 2.0)
    neighbor_gt = torch.full_like(target_prior, 2.0)
    target_output = _output(target_refined)
    target_output = TemporalDepthOutput(
        depth_m=target_output.depth_m,
        valid=target_output.valid,
        prior_depth_m=target_prior,
        prior_blend_weight=target_output.prior_blend_weight,
        log_inverse_depth_correction=target_output.log_inverse_depth_correction,
        learned_log_inverse_depth_residual=(
            target_output.learned_log_inverse_depth_residual
        ),
        correction_confidence=target_output.correction_confidence,
        temporal_support=target_output.temporal_support,
    )
    neighbor_output = _output(neighbor_refined)
    neighbor_output = TemporalDepthOutput(
        depth_m=neighbor_output.depth_m,
        valid=neighbor_output.valid,
        prior_depth_m=neighbor_prior,
        prior_blend_weight=neighbor_output.prior_blend_weight,
        log_inverse_depth_correction=neighbor_output.log_inverse_depth_correction,
        learned_log_inverse_depth_residual=(
            neighbor_output.learned_log_inverse_depth_residual
        ),
        correction_confidence=neighbor_output.correction_confidence,
        temporal_support=neighbor_output.temporal_support,
    )
    valid = torch.ones_like(target_prior, dtype=torch.bool)

    terms = temporal_prior_improvement_terms(
        target_output=target_output,
        neighbor_output=neighbor_output,
        target_ground_truth_m=target_gt,
        neighbor_ground_truth_m=neighbor_gt,
        flow_target_to_neighbor=torch.zeros((1, 2, 3, 5)),
        correspondence_valid=valid,
        correspondence_confidence=torch.ones_like(target_prior),
        target_ground_truth_valid=valid,
        neighbor_ground_truth_valid=valid,
        minimum_relative_improvement=0.05,
    )

    assert terms["temporal_prior_improvement"] > 0
    assert terms["diagnostic/refined_temporal_error"] > terms[
        "diagnostic/prior_temporal_error"
    ]
    assert terms["diagnostic/temporal_prior_harm_fraction"] == 1
