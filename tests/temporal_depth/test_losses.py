from __future__ import annotations

import torch

from temporal_depth import (
    TemporalDepthOutput,
    cross_window_consistency_loss,
    motion_compensated_temporal_gradient_loss,
    supervised_stabilizer_losses,
)


def _output(depth: torch.Tensor) -> TemporalDepthOutput:
    valid = torch.ones_like(depth, dtype=torch.bool)
    return TemporalDepthOutput(
        depth_m=depth,
        valid=valid,
        log_inverse_depth_correction=torch.zeros_like(depth),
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
        target_valid=valid,
        neighbor_valid=valid,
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
        target_valid=valid,
        neighbor_valid=valid,
    )
    invalid_loss = motion_compensated_temporal_gradient_loss(
        target_depth_m=target,
        neighbor_depth_m=neighbor,
        target_ground_truth_m=ground_truth,
        neighbor_ground_truth_m=ground_truth,
        flow_target_to_neighbor=flow,
        correspondence_valid=torch.zeros_like(valid),
        target_valid=valid,
        neighbor_valid=valid,
    )

    assert full_loss > 0
    assert invalid_loss == 0


def test_anchor_boundary_and_coverage_diagnostics_are_active() -> None:
    ground_truth = torch.ones((1, 8, 10))
    ground_truth[..., :, 5:] = 3
    raw = ground_truth.clone()
    output = _output(raw * 1.1)
    output = TemporalDepthOutput(
        depth_m=output.depth_m,
        valid=output.valid,
        log_inverse_depth_correction=torch.full_like(raw, 0.05),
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
