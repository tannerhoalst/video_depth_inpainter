"""Losses for metric, detail-preserving temporal depth stabilization."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from .correspondence import sample_with_flow, temporal_log_depth_changes
from .gradients import valid_forward_differences
from .model import TemporalDepthOutput


def masked_mean(value: Tensor, valid: Tensor) -> Tensor:
    return masked_mean_with_count(value, valid)[0]


def masked_mean_with_count(
    value: Tensor, valid: Tensor, *, per_image: bool = False
) -> tuple[Tensor, Tensor]:
    if value.shape != valid.shape or valid.dtype is not torch.bool:
        raise ValueError("value and boolean valid mask must have identical shape.")
    dtype = torch.promote_types(value.dtype, torch.float32)
    dims = (-2, -1) if per_image else None
    denominator = valid.sum(dim=dims, dtype=dtype)
    numerator = torch.where(valid, value, 0).sum(dim=dims, dtype=dtype)
    mean = numerator / denominator.clamp_min(1)
    return (mean.mean(), denominator.sum()) if per_image else (mean, denominator)


def _image_mean(value: Tensor, valid: Tensor) -> Tensor:
    """Average valid pixels within each sampled image, then average the images."""
    return masked_mean_with_count(value, valid, per_image=True)[0]


def weighted_masked_mean_with_count(
    value: Tensor,
    valid: Tensor,
    confidence: Tensor,
    *,
    per_image: bool = False,
) -> tuple[Tensor, Tensor]:
    if (
        value.shape != valid.shape
        or value.shape != confidence.shape
        or valid.dtype is not torch.bool
    ):
        raise ValueError("value, boolean valid, and confidence tensors must have identical shape.")
    if not confidence.is_floating_point():
        raise TypeError("confidence must use a floating dtype.")
    dtype = torch.promote_types(torch.promote_types(value.dtype, confidence.dtype), torch.float32)
    weight = torch.where(valid, confidence, 0).clamp(0, 1).to(dtype)
    dims = (-2, -1) if per_image else None
    denominator = weight.sum(dim=dims)
    numerator = (torch.where(weight != 0, value, 0) * weight).sum(dim=dims)
    mean = numerator / torch.where(denominator > 0, denominator, 1.0)
    return (mean.mean(), denominator.sum()) if per_image else (mean, denominator)


def _valid_log_inverse(depth_m: Tensor, valid: Tensor) -> tuple[Tensor, Tensor]:
    finite_positive = torch.isfinite(depth_m) & (depth_m > 0)
    canonical_valid = valid & finite_positive
    safe_depth = torch.where(canonical_valid, depth_m, torch.ones_like(depth_m))
    return -safe_depth.to(torch.promote_types(depth_m.dtype, torch.float32)).log(), canonical_valid


def _gradient_loss(prediction: Tensor, target: Tensor, valid: Tensor) -> Tensor:
    valid_x = valid[..., 1:] & valid[..., :-1]
    valid_y = valid[..., 1:, :] & valid[..., :-1, :]
    pred_x = prediction[..., 1:] - prediction[..., :-1]
    target_x = target[..., 1:] - target[..., :-1]
    pred_y = prediction[..., 1:, :] - prediction[..., :-1, :]
    target_y = target[..., 1:, :] - target[..., :-1, :]
    return _image_mean((pred_x - target_x).abs(), valid_x) + _image_mean(
        (pred_y - target_y).abs(),
        valid_y,
    )


def _gradient_magnitude(value: Tensor, valid: Tensor) -> Tensor:
    dx, dy = valid_forward_differences(value, valid)
    return torch.sqrt(dx.square() + dy.square() + 1e-8)


@dataclass(frozen=True, slots=True)
class TemporalDepthLossConfig:
    metric_log_l1_weight: float = 1.0
    metric_relative_l1_weight: float = 0.25
    inverse_depth_l1_weight: float = 0.25
    scale_invariant_weight: float = 0.25
    boundary_weight: float = 0.25
    thin_boundary_weight: float = 0.25
    raw_anchor_weight: float = 0.05
    correction_regularization_weight: float = 0.01
    correction_bound_weight: float = 0.01
    confidence_brier_weight: float = 0.05
    temporal_confidence_brier_weight: float = 0.05
    scale_invariant_lambda: float = 0.5
    confidence_improvement_temperature: float = 0.05
    thin_boundary_log_gradient: float = 0.04
    maximum_log_inverse_depth_correction: float = 0.35
    correction_bound_fraction: float = 0.8

    def __post_init__(self) -> None:
        for name in (
            "metric_log_l1_weight",
            "metric_relative_l1_weight",
            "inverse_depth_l1_weight",
            "scale_invariant_weight",
            "boundary_weight",
            "thin_boundary_weight",
            "raw_anchor_weight",
            "correction_regularization_weight",
            "correction_bound_weight",
            "confidence_brier_weight",
            "temporal_confidence_brier_weight",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be non-negative.")
        if not 0 <= self.scale_invariant_lambda <= 1:
            raise ValueError("scale_invariant_lambda must lie in [0,1].")
        if not 0 < self.confidence_improvement_temperature < math.inf:
            raise ValueError("confidence_improvement_temperature must be positive.")
        if not 0 < self.thin_boundary_log_gradient < math.inf:
            raise ValueError("thin_boundary_log_gradient must be positive.")
        if not 0 < self.maximum_log_inverse_depth_correction < math.inf:
            raise ValueError("maximum_log_inverse_depth_correction must be positive.")
        if not 0 < self.correction_bound_fraction < 1:
            raise ValueError("correction_bound_fraction must lie in (0,1).")


def supervised_stabilizer_losses(
    output: TemporalDepthOutput,
    *,
    raw_depth_m: Tensor,
    ground_truth_depth_m: Tensor,
    ground_truth_valid: Tensor,
    config: TemporalDepthLossConfig | None = None,
) -> dict[str, Tensor]:
    """Compute metric accuracy, detail, anchoring, and gate-quality losses."""

    cfg = config or TemporalDepthLossConfig()
    shape = output.depth_m.shape
    for name, value in (
        ("raw_depth_m", raw_depth_m),
        ("ground_truth_depth_m", ground_truth_depth_m),
        ("ground_truth_valid", ground_truth_valid),
    ):
        if value.shape != shape:
            raise ValueError(f"{name} must have shape {shape}.")
    if ground_truth_valid.dtype is not torch.bool:
        raise TypeError("ground_truth_valid must use torch.bool.")
    predicted_log_rho, predicted_valid = _valid_log_inverse(output.depth_m, output.valid)
    target_log_rho, target_valid = _valid_log_inverse(
        ground_truth_depth_m,
        ground_truth_valid,
    )
    raw_log_rho, raw_valid = _valid_log_inverse(raw_depth_m, output.valid)
    valid = predicted_valid & target_valid & raw_valid

    log_residual = predicted_log_rho - target_log_rho
    metric_log_l1 = _image_mean(log_residual.abs(), valid)
    metric_relative_l1 = _image_mean(
        (
            torch.where(valid, output.depth_m, 1.0) / torch.where(valid, ground_truth_depth_m, 1.0)
            - 1
        ).abs(),
        valid,
    )
    predicted_rho = predicted_log_rho.exp()
    target_rho = target_log_rho.exp()
    inverse_depth_l1 = _image_mean((predicted_rho - target_rho).abs(), valid)

    # Estimate each image's log-scale offset from its own valid pixels.
    count = valid.sum(dim=(-2, -1), keepdim=True)
    image_mean = torch.where(valid, log_residual, 0).sum(dim=(-2, -1), keepdim=True)
    image_mean = image_mean / count.clamp_min(1)
    scale_invariant = _image_mean(
        (log_residual - image_mean).square()
        + (1 - cfg.scale_invariant_lambda) * image_mean.square(),
        valid,
    )
    boundary = _gradient_loss(predicted_log_rho, target_log_rho, valid)
    target_gradient = _gradient_magnitude(target_log_rho, valid)
    raw_gradient = _gradient_magnitude(raw_log_rho, valid)
    thin_boundary_valid = valid & (
        (target_gradient >= cfg.thin_boundary_log_gradient)
        | (raw_gradient >= cfg.thin_boundary_log_gradient)
    )
    thin_boundary = _image_mean(
        (_gradient_magnitude(predicted_log_rho, valid) - target_gradient).abs(),
        thin_boundary_valid,
    )
    weak_temporal_support = ~output.temporal_support
    anchor_importance = (
        1
        + 2 * weak_temporal_support.to(output.depth_m.dtype)
        + (_gradient_magnitude(raw_log_rho, raw_valid) / cfg.thin_boundary_log_gradient).clamp(0, 4)
    )
    raw_anchor = _image_mean(
        output.log_inverse_depth_correction.abs() * anchor_importance,
        output.valid,
    )
    correction_regularization = _image_mean(
        output.learned_log_inverse_depth_residual.square(),
        output.valid,
    )
    normalized_correction = (
        output.learned_log_inverse_depth_residual.abs()
        / cfg.maximum_log_inverse_depth_correction
    )
    correction_bound = _image_mean(
        F.relu(normalized_correction - cfg.correction_bound_fraction).square(),
        output.valid,
    )

    prior_log_rho, prior_valid = _valid_log_inverse(
        output.prior_depth_m,
        output.valid,
    )
    confidence_valid = valid & prior_valid & output.temporal_support
    prior_error = (prior_log_rho - target_log_rho).abs()
    refined_error = log_residual.abs()
    improvement_target = torch.sigmoid(
        (prior_error - refined_error) / cfg.confidence_improvement_temperature
    ).detach()
    confidence_brier, confidence_count = masked_mean_with_count(
        (output.correction_confidence - improvement_target).square(),
        confidence_valid,
        per_image=True,
    )
    total = (
        cfg.metric_log_l1_weight * metric_log_l1
        + cfg.metric_relative_l1_weight * metric_relative_l1
        + cfg.inverse_depth_l1_weight * inverse_depth_l1
        + cfg.scale_invariant_weight * scale_invariant
        + cfg.boundary_weight * boundary
        + cfg.thin_boundary_weight * thin_boundary
        + cfg.raw_anchor_weight * raw_anchor
        + cfg.correction_regularization_weight * correction_regularization
        + cfg.correction_bound_weight * correction_bound
        + cfg.confidence_brier_weight * confidence_brier
    )
    valid_count = valid.sum(dtype=metric_log_l1.dtype)
    output_valid_count = output.valid.sum(dtype=metric_log_l1.dtype)
    thin_count = thin_boundary_valid.sum(dtype=metric_log_l1.dtype)
    pixel_count = valid.numel()
    return {
        "total": total,
        "metric_log_l1": metric_log_l1,
        "metric_relative_l1": metric_relative_l1,
        "inverse_depth_l1": inverse_depth_l1,
        "scale_invariant": scale_invariant,
        "boundary": boundary,
        "thin_boundary": thin_boundary,
        "raw_anchor": raw_anchor,
        "correction_regularization": correction_regularization,
        "correction_bound": correction_bound,
        "confidence_brier": confidence_brier,
        "valid_fraction": valid.float().mean(),
        "denominator/metric": valid_count,
        "denominator/thin_boundary": thin_count,
        "denominator/raw_anchor": output_valid_count,
        "denominator/confidence": confidence_count,
        "coverage/metric": valid_count / max(pixel_count, 1),
        "coverage/thin_boundary": thin_count / max(pixel_count, 1),
        "coverage/confidence": confidence_count / max(pixel_count, 1),
        "empty/confidence": (confidence_count == 0).float(),
        "coverage/temporal_support": output.temporal_support.float().mean(),
        "empty/metric": (valid_count == 0).to(output.depth_m.dtype),
        "empty/thin_boundary": (thin_count == 0).to(output.depth_m.dtype),
    }


def cross_window_consistency_loss(
    first: TemporalDepthOutput,
    second: TemporalDepthOutput,
) -> dict[str, Tensor]:
    """Train the first prediction against the detached second on mutually supported pixels."""

    if first.depth_m.shape != second.depth_m.shape:
        raise ValueError("Cross-window outputs must have matching shapes.")
    valid = first.valid & second.valid & first.temporal_support & second.temporal_support
    first_log_rho, first_valid = _valid_log_inverse(first.depth_m, valid)
    second_log_rho, second_valid = _valid_log_inverse(second.depth_m.detach(), valid)
    valid &= first_valid & second_valid
    loss, denominator = masked_mean_with_count(
        F.smooth_l1_loss(
            first_log_rho,
            second_log_rho,
            reduction="none",
            beta=0.01,
        ),
        valid,
        per_image=True,
    )
    pixel_count = torch.tensor(
        valid.numel(),
        device=loss.device,
        dtype=loss.dtype,
    )
    return {
        "cross_window": loss,
        "denominator/cross_window": denominator,
        "coverage/cross_window": denominator / pixel_count.clamp_min(1),
        "empty/cross_window": (denominator == 0).to(loss.dtype),
    }


def motion_compensated_temporal_gradient_terms(
    *,
    target_depth_m: Tensor,
    neighbor_depth_m: Tensor,
    target_ground_truth_m: Tensor,
    neighbor_ground_truth_m: Tensor,
    flow_target_to_neighbor: Tensor,
    correspondence_valid: Tensor,
    correspondence_confidence: Tensor,
    target_valid: Tensor,
    neighbor_valid: Tensor,
    target_ground_truth_valid: Tensor,
    neighbor_ground_truth_valid: Tensor,
    per_image: bool = False,
) -> dict[str, Tensor]:
    """Match predicted depth evolution to ground-truth evolution along correspondence.

    This does not force equal camera-space depth. It supervises the change in log inverse depth
    between corresponding target and neighbor pixels against the true change.
    """

    reference_shape = target_depth_m.shape
    for name, value in (
        ("neighbor_depth_m", neighbor_depth_m),
        ("target_ground_truth_m", target_ground_truth_m),
        ("neighbor_ground_truth_m", neighbor_ground_truth_m),
        ("correspondence_valid", correspondence_valid),
        ("correspondence_confidence", correspondence_confidence),
        ("target_valid", target_valid),
        ("neighbor_valid", neighbor_valid),
        ("target_ground_truth_valid", target_ground_truth_valid),
        ("neighbor_ground_truth_valid", neighbor_ground_truth_valid),
    ):
        if value.shape != reference_shape:
            raise ValueError(f"{name} must have shape {reference_shape}.")
    if (
        correspondence_valid.dtype is not torch.bool
        or target_valid.dtype is not torch.bool
        or neighbor_valid.dtype is not torch.bool
        or target_ground_truth_valid.dtype is not torch.bool
        or neighbor_ground_truth_valid.dtype is not torch.bool
    ):
        raise TypeError("Temporal validity tensors must use torch.bool.")
    if not correspondence_confidence.is_floating_point():
        raise TypeError("correspondence_confidence must use a floating dtype.")

    changes, valid = temporal_log_depth_changes(
        torch.stack((target_depth_m, target_ground_truth_m), dim=1),
        torch.stack((neighbor_depth_m, neighbor_ground_truth_m), dim=1),
        target_valid & target_ground_truth_valid,
        neighbor_valid & neighbor_ground_truth_valid,
        flow_target_to_neighbor,
        correspondence_valid,
    )
    predicted_change, ground_truth_change = changes.unbind(dim=1)
    temporal_error = (predicted_change - ground_truth_change).abs()
    loss, denominator = weighted_masked_mean_with_count(
        temporal_error,
        valid,
        correspondence_confidence,
        per_image=per_image,
    )
    pixel_count = torch.tensor(
        valid.numel(),
        device=loss.device,
        dtype=loss.dtype,
    )
    return {
        "temporal_gradient": loss,
        "denominator/temporal_gradient": denominator,
        "coverage/temporal_gradient": denominator / pixel_count.clamp_min(1),
        "empty/temporal_gradient": (denominator == 0).to(loss.dtype),
    }


def motion_compensated_temporal_gradient_loss(
    *,
    target_depth_m: Tensor,
    neighbor_depth_m: Tensor,
    target_ground_truth_m: Tensor,
    neighbor_ground_truth_m: Tensor,
    flow_target_to_neighbor: Tensor,
    correspondence_valid: Tensor,
    correspondence_confidence: Tensor,
    target_valid: Tensor,
    neighbor_valid: Tensor,
    target_ground_truth_valid: Tensor,
    neighbor_ground_truth_valid: Tensor,
) -> Tensor:
    """Return the confidence-weighted refined-to-refined temporal loss."""

    return motion_compensated_temporal_gradient_terms(
        target_depth_m=target_depth_m,
        neighbor_depth_m=neighbor_depth_m,
        target_ground_truth_m=target_ground_truth_m,
        neighbor_ground_truth_m=neighbor_ground_truth_m,
        flow_target_to_neighbor=flow_target_to_neighbor,
        correspondence_valid=correspondence_valid,
        correspondence_confidence=correspondence_confidence,
        target_valid=target_valid,
        neighbor_valid=neighbor_valid,
        target_ground_truth_valid=target_ground_truth_valid,
        neighbor_ground_truth_valid=neighbor_ground_truth_valid,
    )["temporal_gradient"]


def temporal_improvement_confidence_terms(
    *,
    target_output: TemporalDepthOutput,
    neighbor_output: TemporalDepthOutput,
    target_reference_depth_m: Tensor,
    neighbor_reference_depth_m: Tensor,
    target_ground_truth_m: Tensor,
    neighbor_ground_truth_m: Tensor,
    flow_target_to_neighbor: Tensor,
    correspondence_valid: Tensor,
    correspondence_confidence: Tensor,
    target_reference_valid: Tensor,
    neighbor_reference_valid: Tensor,
    target_ground_truth_valid: Tensor,
    neighbor_ground_truth_valid: Tensor,
    improvement_temperature: float,
) -> dict[str, Tensor]:
    """Calibrate pair confidence against actual temporal-error improvement."""

    if improvement_temperature <= 0:
        raise ValueError("improvement_temperature must be positive.")
    reference_shape = target_output.depth_m.shape
    image_values = (
        ("neighbor_output.depth_m", neighbor_output.depth_m),
        ("target_reference_depth_m", target_reference_depth_m),
        ("neighbor_reference_depth_m", neighbor_reference_depth_m),
        ("target_ground_truth_m", target_ground_truth_m),
        ("neighbor_ground_truth_m", neighbor_ground_truth_m),
        ("correspondence_valid", correspondence_valid),
        ("correspondence_confidence", correspondence_confidence),
        ("target_reference_valid", target_reference_valid),
        ("neighbor_reference_valid", neighbor_reference_valid),
        ("target_ground_truth_valid", target_ground_truth_valid),
        ("neighbor_ground_truth_valid", neighbor_ground_truth_valid),
    )
    for name, value in image_values:
        if value.shape != reference_shape:
            raise ValueError(f"{name} must have shape {reference_shape}.")

    changes, valid = temporal_log_depth_changes(
        torch.stack(
            (target_output.depth_m, target_reference_depth_m, target_ground_truth_m), dim=1
        ),
        torch.stack(
            (neighbor_output.depth_m, neighbor_reference_depth_m, neighbor_ground_truth_m), dim=1
        ),
        target_output.valid & target_reference_valid & target_ground_truth_valid,
        neighbor_output.valid & neighbor_reference_valid & neighbor_ground_truth_valid,
        flow_target_to_neighbor,
        correspondence_valid,
    )
    refined_change, reference_change, ground_truth_change = changes.unbind(dim=1)
    reference_error = (reference_change - ground_truth_change).abs()
    refined_error = (refined_change - ground_truth_change).abs()
    improvement_delta = reference_error - refined_error
    improvement_target = torch.sigmoid(improvement_delta / improvement_temperature).detach()
    evidence_strength = (1 - torch.exp(-improvement_delta.abs() / improvement_temperature)).detach()
    sampled_confidence, _ = sample_with_flow(
        neighbor_output.correction_confidence[:, None], flow_target_to_neighbor
    )
    pair_confidence = (
        target_output.correction_confidence + sampled_confidence[:, 0].clamp(0, 1)
    ) / 2
    brier, denominator = weighted_masked_mean_with_count(
        (pair_confidence - improvement_target).square(),
        valid,
        correspondence_confidence * evidence_strength,
        per_image=True,
    )
    pixel_count = torch.tensor(
        valid.numel(),
        device=brier.device,
        dtype=brier.dtype,
    )
    return {
        "temporal_confidence_brier": brier,
        "denominator/temporal_confidence": denominator,
        "coverage/temporal_confidence": denominator / pixel_count.clamp_min(1),
        "empty/temporal_confidence": (denominator == 0).to(brier.dtype),
    }


def temporal_prior_improvement_terms(
    *,
    target_output: TemporalDepthOutput,
    neighbor_output: TemporalDepthOutput,
    target_ground_truth_m: Tensor,
    neighbor_ground_truth_m: Tensor,
    flow_target_to_neighbor: Tensor,
    correspondence_valid: Tensor,
    correspondence_confidence: Tensor,
    target_ground_truth_valid: Tensor,
    neighbor_ground_truth_valid: Tensor,
    minimum_relative_improvement: float,
) -> dict[str, Tensor]:
    """Require learned refinement to improve the fixed prior's temporal error.

    The prior is detached and acts as a per-pixel do-no-harm reference. The hinge remains active
    when learned output merely reproduces a nonzero prior error, so the requested improvement is
    optimized directly instead of emerging only from an aggregate weighted objective.
    """

    if not 0 <= minimum_relative_improvement < 1:
        raise ValueError("minimum_relative_improvement must lie in [0,1).")
    reference_shape = target_output.depth_m.shape
    for name, value in (
        ("neighbor_output.depth_m", neighbor_output.depth_m),
        ("target_ground_truth_m", target_ground_truth_m),
        ("neighbor_ground_truth_m", neighbor_ground_truth_m),
        ("correspondence_valid", correspondence_valid),
        ("correspondence_confidence", correspondence_confidence),
        ("target_ground_truth_valid", target_ground_truth_valid),
        ("neighbor_ground_truth_valid", neighbor_ground_truth_valid),
    ):
        if value.shape != reference_shape:
            raise ValueError(f"{name} must have shape {reference_shape}.")

    changes, valid = temporal_log_depth_changes(
        torch.stack(
            (target_output.depth_m, target_output.prior_depth_m.detach(), target_ground_truth_m),
            dim=1,
        ),
        torch.stack(
            (
                neighbor_output.depth_m,
                neighbor_output.prior_depth_m.detach(),
                neighbor_ground_truth_m,
            ),
            dim=1,
        ),
        target_output.valid & target_ground_truth_valid,
        neighbor_output.valid & neighbor_ground_truth_valid,
        flow_target_to_neighbor,
        correspondence_valid,
    )
    refined_change, prior_change, ground_truth_change = changes.unbind(dim=1)
    refined_error = (refined_change - ground_truth_change).abs()
    prior_error = (prior_change - ground_truth_change).abs()
    improvement_target = prior_error * (1 - minimum_relative_improvement)
    hinge = torch.relu(refined_error - improvement_target)
    loss, denominator = weighted_masked_mean_with_count(
        hinge,
        valid,
        correspondence_confidence,
        per_image=True,
    )
    refined_mean, _ = weighted_masked_mean_with_count(
        refined_error.detach(),
        valid,
        correspondence_confidence,
        per_image=True,
    )
    prior_mean, _ = weighted_masked_mean_with_count(
        prior_error,
        valid,
        correspondence_confidence,
        per_image=True,
    )
    violation, _ = weighted_masked_mean_with_count(
        (refined_error.detach() > prior_error).to(refined_error.dtype),
        valid,
        correspondence_confidence,
        per_image=True,
    )
    pixel_count = torch.tensor(
        valid.numel(),
        device=loss.device,
        dtype=loss.dtype,
    )
    return {
        "temporal_prior_improvement": loss,
        "diagnostic/refined_temporal_error": refined_mean,
        "diagnostic/prior_temporal_error": prior_mean,
        "diagnostic/temporal_prior_harm_fraction": violation,
        "denominator/temporal_prior_improvement": denominator,
        "coverage/temporal_prior_improvement": denominator
        / pixel_count.clamp_min(1),
        "empty/temporal_prior_improvement": (denominator == 0).to(loss.dtype),
    }


__all__ = [
    "TemporalDepthLossConfig",
    "cross_window_consistency_loss",
    "masked_mean",
    "masked_mean_with_count",
    "motion_compensated_temporal_gradient_loss",
    "motion_compensated_temporal_gradient_terms",
    "supervised_stabilizer_losses",
    "temporal_improvement_confidence_terms",
    "temporal_prior_improvement_terms",
    "weighted_masked_mean_with_count",
]
