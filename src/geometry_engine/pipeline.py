from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Callable, Sequence

import cv2
import numpy as np
import torch

from .artifacts import (
    DirectionalGeometry,
    FlowResult,
    GeometryDiagnostics,
    GeometryStatus,
    PairGeometry,
    ShotGeometry,
)
from .config import GeometryEngineConfig
from .correspondence import CorrespondenceProvider, build_correspondence_provider
from .flow_consistency import ValidatedFlow, validate_forward_backward_flow
from .motion_segmentation import static_dynamic_probabilities
from .pnp import JointPoseResult, solve_joint_pnp
from .pose_graph import (
    BundleAdjustmentEdge,
    ShotBundleAdjuster,
    initialize_trajectory,
)
from .reliability import (
    invert_se3_covariance,
    pair_reliability,
    pixel_reliability,
    pose_projection_std,
)
from .sampling import CorrespondenceSet, build_metric_correspondences
from .warps import DenseRigidProjection, dense_rigid_projection


@dataclass(frozen=True)
class _PairEstimation:
    pair: PairGeometry
    edge: BundleAdjustmentEdge | None
    source_depth: np.ndarray
    target_depth: np.ndarray
    intrinsics_source: np.ndarray
    intrinsics_target: np.ndarray
    validated_forward: ValidatedFlow
    validated_backward: ValidatedFlow
    covariance: np.ndarray | None


def _numpy(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().numpy()


def _subset_correspondences(
    correspondences: CorrespondenceSet,
    keep: np.ndarray,
    weights: np.ndarray,
) -> CorrespondenceSet:
    return CorrespondenceSet(
        object_points=correspondences.object_points[keep],
        image_points=correspondences.image_points[keep],
        source_pixels=correspondences.source_pixels[keep],
        confidence=np.clip(correspondences.confidence[keep] * weights[keep], 1e-4, 1.0),
    )


def _rotation_angle(transform: np.ndarray) -> float:
    rotation_vector, _ = cv2.Rodrigues(transform[:3, :3])
    return float(np.linalg.norm(rotation_vector))


class PairGeometryEstimator:
    def __init__(self, config: GeometryEngineConfig) -> None:
        self.config = config

    def estimate_from_flows(
        self,
        *,
        source_index: int,
        target_index: int,
        source_depth: np.ndarray,
        target_depth: np.ndarray,
        intrinsics_source: np.ndarray,
        intrinsics_target: np.ndarray,
        forward: FlowResult,
        backward: FlowResult,
        elapsed_seconds: float,
    ) -> PairGeometry:
        return self._estimate_internal(
            source_index=source_index,
            target_index=target_index,
            source_depth=source_depth,
            target_depth=target_depth,
            intrinsics_source=intrinsics_source,
            intrinsics_target=intrinsics_target,
            forward=forward,
            backward=backward,
            elapsed_seconds=elapsed_seconds,
        ).pair

    def _estimate_internal(
        self,
        *,
        source_index: int,
        target_index: int,
        source_depth: np.ndarray,
        target_depth: np.ndarray,
        intrinsics_source: np.ndarray,
        intrinsics_target: np.ndarray,
        forward: FlowResult,
        backward: FlowResult,
        elapsed_seconds: float,
    ) -> _PairEstimation:
        start = time.perf_counter()
        validated_forward = validate_forward_backward_flow(forward, backward, self.config.flow)
        validated_backward = validate_forward_backward_flow(backward, forward, self.config.flow)
        correspondences_forward = build_metric_correspondences(
            source_depth,
            intrinsics_source,
            validated_forward,
            self.config.sampling,
        )
        correspondences_backward = build_metric_correspondences(
            target_depth,
            intrinsics_target,
            validated_backward,
            self.config.sampling,
        )
        minimum = self.config.sampling.min_points
        correspondence_count = min(
            len(correspondences_forward.object_points),
            len(correspondences_backward.object_points),
        )
        if correspondence_count < minimum:
            pair = self._rejected_pair(
                source_index,
                target_index,
                forward,
                backward,
                validated_forward,
                validated_backward,
                intrinsics_source,
                intrinsics_target,
                elapsed_seconds,
                GeometryStatus.REJECTED_CORRESPONDENCE,
                "Too few valid bidirectional metric correspondences.",
                time.perf_counter() - start,
            )
            return _PairEstimation(
                pair,
                None,
                source_depth,
                target_depth,
                intrinsics_source,
                intrinsics_target,
                validated_forward,
                validated_backward,
                None,
            )

        solve = solve_joint_pnp(
            correspondences_forward,
            correspondences_backward,
            intrinsics_source,
            intrinsics_target,
            self.config.solver,
        )
        if solve is None:
            pair = self._rejected_pair(
                source_index,
                target_index,
                forward,
                backward,
                validated_forward,
                validated_backward,
                intrinsics_source,
                intrinsics_target,
                elapsed_seconds,
                GeometryStatus.REJECTED_CORRESPONDENCE,
                "RANSAC PnP found no valid hypothesis.",
                time.perf_counter() - start,
            )
            return _PairEstimation(
                pair,
                None,
                source_depth,
                target_depth,
                intrinsics_source,
                intrinsics_target,
                validated_forward,
                validated_backward,
                None,
            )

        dense = dense_rigid_projection(
            source_depth,
            intrinsics_source,
            intrinsics_target,
            solve.refined.transform_target_from_source,
            _numpy(validated_forward.flow),
            _numpy(validated_forward.valid),
        )
        static_probability, _ = static_dynamic_probabilities(
            dense.reprojection_error,
            _numpy(validated_forward.confidence),
            dense.valid,
            self.config.motion,
        )
        if self.config.motion.refinement_passes == 2:
            source_pixels = correspondences_forward.source_pixels.astype(np.int64)
            target_pixels = correspondences_backward.source_pixels.astype(np.int64)
            forward_static = static_probability[source_pixels[:, 1], source_pixels[:, 0]]

            dense_backward = dense_rigid_projection(
                target_depth,
                intrinsics_target,
                intrinsics_source,
                np.linalg.inv(solve.refined.transform_target_from_source),
                _numpy(validated_backward.flow),
                _numpy(validated_backward.valid),
            )
            backward_static_probability, _ = static_dynamic_probabilities(
                dense_backward.reprojection_error,
                _numpy(validated_backward.confidence),
                dense_backward.valid,
                self.config.motion,
            )
            backward_static = backward_static_probability[target_pixels[:, 1], target_pixels[:, 0]]
            keep_forward = forward_static >= 0.5
            keep_backward = backward_static >= 0.5
            if keep_forward.sum() >= minimum and keep_backward.sum() >= minimum:
                second = solve_joint_pnp(
                    _subset_correspondences(correspondences_forward, keep_forward, forward_static),
                    _subset_correspondences(
                        correspondences_backward, keep_backward, backward_static
                    ),
                    intrinsics_source,
                    intrinsics_target,
                    self.config.solver,
                )
                if (
                    second is not None
                    and second.refined.objective_after <= solve.refined.objective_after
                ):
                    solve = second
                    dense = dense_rigid_projection(
                        source_depth,
                        intrinsics_source,
                        intrinsics_target,
                        solve.refined.transform_target_from_source,
                        _numpy(validated_forward.flow),
                        _numpy(validated_forward.valid),
                    )
                    static_probability, _ = static_dynamic_probabilities(
                        dense.reprojection_error,
                        _numpy(validated_forward.confidence),
                        dense.valid,
                        self.config.motion,
                    )

        pair, edge = self._finalize_pair(
            source_index=source_index,
            target_index=target_index,
            source_depth=source_depth,
            target_depth=target_depth,
            intrinsics_source=intrinsics_source,
            intrinsics_target=intrinsics_target,
            forward=forward,
            backward=backward,
            validated_forward=validated_forward,
            validated_backward=validated_backward,
            solve=solve,
            correspondences_forward=correspondences_forward,
            correspondences_backward=correspondences_backward,
            elapsed_seconds=elapsed_seconds,
            compute_seconds=time.perf_counter() - start,
        )
        return _PairEstimation(
            pair,
            edge,
            source_depth,
            target_depth,
            intrinsics_source,
            intrinsics_target,
            validated_forward,
            validated_backward,
            solve.refined.covariance,
        )

    def _finalize_pair(
        self,
        *,
        source_index: int,
        target_index: int,
        source_depth: np.ndarray,
        target_depth: np.ndarray,
        intrinsics_source: np.ndarray,
        intrinsics_target: np.ndarray,
        forward: FlowResult,
        backward: FlowResult,
        validated_forward: ValidatedFlow,
        validated_backward: ValidatedFlow,
        solve: JointPoseResult,
        correspondences_forward: CorrespondenceSet,
        correspondences_backward: CorrespondenceSet,
        elapsed_seconds: float,
        compute_seconds: float,
    ) -> tuple[PairGeometry, BundleAdjustmentEdge | None]:
        transform = solve.refined.transform_target_from_source.copy()
        dense = dense_rigid_projection(
            source_depth,
            intrinsics_source,
            intrinsics_target,
            transform,
            _numpy(validated_forward.flow),
            _numpy(validated_forward.valid),
        )
        dense_backward = dense_rigid_projection(
            target_depth,
            intrinsics_target,
            intrinsics_source,
            np.linalg.inv(transform),
            _numpy(validated_backward.flow),
            _numpy(validated_backward.valid),
        )
        static_probability, _ = static_dynamic_probabilities(
            dense.reprojection_error,
            _numpy(validated_forward.confidence),
            dense.valid,
            self.config.motion,
        )
        backward_static_probability, _ = static_dynamic_probabilities(
            dense_backward.reprojection_error,
            _numpy(validated_backward.confidence),
            dense_backward.valid,
            self.config.motion,
        )
        residual = dense.reprojection_error
        valid = dense.valid
        inlier = valid & (residual <= self.config.solver.ransac_reprojection_px)
        inlier_count = int(inlier.sum())
        candidate_count = int(valid.sum())
        inlier_ratio = inlier_count / max(candidate_count, 1)
        grid_coverage = self._grid_coverage(inlier)
        valid_residual = residual[valid]
        flow_magnitude = np.linalg.norm(_numpy(validated_forward.flow), axis=-1)
        parallax = self._rotation_compensated_parallax(
            source_depth,
            intrinsics_source,
            intrinsics_target,
            transform,
            _numpy(validated_forward.flow),
            valid,
        )
        status = GeometryStatus.ACCEPTED
        message = solve.refined.message
        if (
            not solve.refined.success
            or solve.refined.objective_after > solve.refined.objective_before
        ):
            status = GeometryStatus.REJECTED_DEGENERATE
            message = "Joint SE(3) refinement failed or increased its objective."
        elif (
            inlier_count < self.config.solver.min_inliers
            or inlier_ratio < self.config.solver.min_inlier_ratio
        ):
            status = GeometryStatus.REJECTED_CORRESPONDENCE
            message = "Insufficient robust inlier support."
        elif grid_coverage < self.config.solver.min_grid_coverage:
            status = GeometryStatus.REJECTED_DEGENERATE
            message = "Inliers are too spatially concentrated."
        elif solve.refined.condition_number > self.config.solver.max_condition_number:
            if parallax < 0.25 and np.isfinite(transform[:3, :3]).all():
                status = GeometryStatus.ROTATION_ONLY
                transform[:3, 3] = 0.0
                message = "Translation is degenerate; retaining rotation only."
            else:
                status = GeometryStatus.REJECTED_DEGENERATE
                message = "The robust normal system is ill-conditioned."

        dt = max(float(elapsed_seconds), 1e-6)
        translation_speed = float(np.linalg.norm(transform[:3, 3]) / dt)
        rotation_speed = float(np.degrees(_rotation_angle(transform)) / dt)
        if (
            translation_speed > self.config.solver.max_translation_m_per_s
            or rotation_speed > self.config.solver.max_rotation_deg_per_s
        ):
            status = GeometryStatus.REJECTED_MOTION
            message = "Estimated camera motion exceeds configured physical bounds."

        diagnostics = GeometryDiagnostics(
            candidate_count=candidate_count,
            inlier_count=inlier_count,
            inlier_ratio=inlier_ratio,
            grid_coverage=grid_coverage,
            median_residual_px=float(np.median(valid_residual)) if valid_residual.size else 1e6,
            p90_residual_px=float(np.quantile(valid_residual, 0.9)) if valid_residual.size else 1e6,
            max_residual_px=float(valid_residual.max()) if valid_residual.size else 1e6,
            median_flow_px=float(np.median(flow_magnitude[valid])) if valid.any() else 0.0,
            median_parallax_px=parallax,
            positive_depth_fraction=solve.refined.positive_depth_fraction,
            condition_number=solve.refined.condition_number,
            objective_before=solve.refined.objective_before,
            objective_after=solve.refined.objective_after,
            initializer_inverse_error=solve.initializer_inverse_error,
            elapsed_seconds=compute_seconds,
            message=message,
        )
        transform_valid = status in {GeometryStatus.ACCEPTED, GeometryStatus.ROTATION_ONLY}
        pair_value = pair_reliability(diagnostics, status, self.config.reliability)
        if not transform_valid:
            pair_value = 0.0
        pose_std = pose_projection_std(
            source_depth,
            intrinsics_source,
            intrinsics_target,
            transform,
            solve.refined.covariance,
        )
        pixel_value = pixel_reliability(
            pair_value,
            residual,
            pose_std,
            _numpy(validated_forward.confidence),
            valid,
            self.config.reliability,
        )
        backward_pose_std = pose_projection_std(
            target_depth,
            intrinsics_target,
            intrinsics_source,
            np.linalg.inv(transform),
            invert_se3_covariance(transform, solve.refined.covariance),
        )
        backward_pixel_value = pixel_reliability(
            pair_value,
            dense_backward.reprojection_error,
            backward_pose_std,
            _numpy(validated_backward.confidence),
            dense_backward.valid,
            self.config.reliability,
        )
        if not transform_valid:
            transform = np.eye(4, dtype=np.float64)
            pixel_value.fill(0)
            backward_pixel_value.fill(0)
        source_direction = self._directional_geometry(
            forward,
            validated_forward,
            dense,
            static_probability,
            pixel_value,
        )
        target_direction = self._directional_geometry(
            backward,
            validated_backward,
            dense_backward,
            backward_static_probability,
            backward_pixel_value,
        )
        pair = PairGeometry(
            source_index=source_index,
            target_index=target_index,
            transform_target_from_source=transform,
            transform_valid=transform_valid,
            status=status,
            pair_reliability=pair_value,
            source_to_target=source_direction,
            target_to_source=target_direction,
            diagnostics=diagnostics,
            metadata={
                "flow_model": forward.model_name,
                "elapsed_seconds": float(elapsed_seconds),
                "intrinsics_source": intrinsics_source.tolist(),
                "intrinsics_target": intrinsics_target.tolist(),
            },
        )
        edge = None
        if transform_valid:
            edge = BundleAdjustmentEdge(
                source_index=source_index,
                target_index=target_index,
                forward=correspondences_forward,
                backward=correspondences_backward,
                intrinsics_source=intrinsics_source,
                intrinsics_target=intrinsics_target,
                reliability=pair_value,
            )
        return pair, edge

    def _directional_geometry(
        self,
        flow: FlowResult,
        validated: ValidatedFlow,
        dense: DenseRigidProjection,
        static_probability: np.ndarray,
        reliability: np.ndarray,
    ) -> DirectionalGeometry:
        inlier = dense.valid & (
            dense.reprojection_error <= self.config.solver.ransac_reprojection_px
        )
        dynamic = np.where(dense.valid, 1.0 - static_probability, 0.0).astype(np.float32)
        return DirectionalGeometry(
            observed_flow=_numpy(flow.flow).astype(np.float32),
            valid=_numpy(validated.valid),
            flow_confidence=_numpy(validated.confidence).astype(np.float32),
            flow_fb_error=_numpy(validated.fb_error).astype(np.float32),
            static_probability=static_probability.astype(np.float32),
            dynamic_probability=dynamic,
            rigid_inlier=inlier,
            rigid_reprojection_error=dense.reprojection_error.astype(np.float32),
            pixel_reliability=reliability.astype(np.float32),
        )

    def refresh_after_bundle_adjustment(
        self,
        estimate: _PairEstimation,
        transform_target_from_source: np.ndarray,
    ) -> PairGeometry:
        """Regenerate every transform-dependent dense artifact after shot BA."""
        pair = estimate.pair
        if not pair.transform_valid:
            return pair
        transform = np.asarray(transform_target_from_source, dtype=np.float64)
        inverse = np.linalg.inv(transform)
        forward_dense = dense_rigid_projection(
            estimate.source_depth,
            estimate.intrinsics_source,
            estimate.intrinsics_target,
            transform,
            _numpy(estimate.validated_forward.flow),
            _numpy(estimate.validated_forward.valid),
        )
        backward_dense = dense_rigid_projection(
            estimate.target_depth,
            estimate.intrinsics_target,
            estimate.intrinsics_source,
            inverse,
            _numpy(estimate.validated_backward.flow),
            _numpy(estimate.validated_backward.valid),
        )
        forward_static, _ = static_dynamic_probabilities(
            forward_dense.reprojection_error,
            _numpy(estimate.validated_forward.confidence),
            forward_dense.valid,
            self.config.motion,
        )
        backward_static, _ = static_dynamic_probabilities(
            backward_dense.reprojection_error,
            _numpy(estimate.validated_backward.confidence),
            backward_dense.valid,
            self.config.motion,
        )
        residuals = forward_dense.reprojection_error[forward_dense.valid]
        inliers = forward_dense.valid & (
            forward_dense.reprojection_error <= self.config.solver.ransac_reprojection_px
        )
        diagnostics = replace(
            pair.diagnostics,
            candidate_count=int(forward_dense.valid.sum()),
            inlier_count=int(inliers.sum()),
            inlier_ratio=float(inliers.sum() / max(forward_dense.valid.sum(), 1)),
            grid_coverage=self._grid_coverage(inliers),
            median_residual_px=float(np.median(residuals)) if residuals.size else 1e6,
            p90_residual_px=float(np.quantile(residuals, 0.9)) if residuals.size else 1e6,
            max_residual_px=float(residuals.max()) if residuals.size else 1e6,
            median_parallax_px=self._rotation_compensated_parallax(
                estimate.source_depth,
                estimate.intrinsics_source,
                estimate.intrinsics_target,
                transform,
                _numpy(estimate.validated_forward.flow),
                forward_dense.valid,
            ),
            message=f"{pair.diagnostics.message} Shot BA artifacts refreshed.",
        )
        pair_value = pair_reliability(diagnostics, pair.status, self.config.reliability)
        forward_std = pose_projection_std(
            estimate.source_depth,
            estimate.intrinsics_source,
            estimate.intrinsics_target,
            transform,
            estimate.covariance,
        )
        backward_std = pose_projection_std(
            estimate.target_depth,
            estimate.intrinsics_target,
            estimate.intrinsics_source,
            inverse,
            invert_se3_covariance(transform, estimate.covariance),
        )
        forward_reliability = pixel_reliability(
            pair_value,
            forward_dense.reprojection_error,
            forward_std,
            _numpy(estimate.validated_forward.confidence),
            forward_dense.valid,
            self.config.reliability,
        )
        backward_reliability = pixel_reliability(
            pair_value,
            backward_dense.reprojection_error,
            backward_std,
            _numpy(estimate.validated_backward.confidence),
            backward_dense.valid,
            self.config.reliability,
        )
        return replace(
            pair,
            transform_target_from_source=transform,
            pair_reliability=pair_value,
            source_to_target=self._directional_geometry(
                FlowResult(
                    flow=estimate.validated_forward.flow,
                    confidence=estimate.validated_forward.confidence,
                    valid=estimate.validated_forward.valid,
                    model_name=str(pair.metadata.get("flow_model", "unknown")),
                ),
                estimate.validated_forward,
                forward_dense,
                forward_static,
                forward_reliability,
            ),
            target_to_source=self._directional_geometry(
                FlowResult(
                    flow=estimate.validated_backward.flow,
                    confidence=estimate.validated_backward.confidence,
                    valid=estimate.validated_backward.valid,
                    model_name=str(pair.metadata.get("flow_model", "unknown")),
                ),
                estimate.validated_backward,
                backward_dense,
                backward_static,
                backward_reliability,
            ),
            diagnostics=diagnostics,
            metadata={
                **pair.metadata,
                "raw_pair_transform_target_from_source": (
                    pair.transform_target_from_source.tolist()
                ),
                "shot_bundle_adjusted": True,
            },
        )

    def _rejected_pair(
        self,
        source_index: int,
        target_index: int,
        forward: FlowResult,
        backward: FlowResult,
        validated: ValidatedFlow,
        validated_backward: ValidatedFlow,
        intrinsics_source: np.ndarray,
        intrinsics_target: np.ndarray,
        elapsed_seconds: float,
        status: GeometryStatus,
        message: str,
        compute_seconds: float,
    ) -> PairGeometry:
        height, width = forward.flow.shape[:2]
        zeros = np.zeros((height, width), dtype=np.float32)
        diagnostics = GeometryDiagnostics(
            candidate_count=int(validated.valid.sum().item()),
            elapsed_seconds=compute_seconds,
            message=message,
        )

        def rejected_direction(flow: FlowResult, direction: ValidatedFlow) -> DirectionalGeometry:
            return DirectionalGeometry(
                observed_flow=_numpy(flow.flow).astype(np.float32),
                valid=_numpy(direction.valid),
                flow_confidence=_numpy(direction.confidence).astype(np.float32),
                flow_fb_error=_numpy(direction.fb_error).astype(np.float32),
                static_probability=zeros.copy(),
                dynamic_probability=zeros.copy(),
                rigid_inlier=np.zeros((height, width), dtype=bool),
                rigid_reprojection_error=np.full((height, width), 1e6, dtype=np.float32),
                pixel_reliability=zeros.copy(),
            )

        return PairGeometry(
            source_index=source_index,
            target_index=target_index,
            transform_target_from_source=np.eye(4, dtype=np.float64),
            transform_valid=False,
            status=status,
            pair_reliability=0.0,
            source_to_target=rejected_direction(forward, validated),
            target_to_source=rejected_direction(backward, validated_backward),
            diagnostics=diagnostics,
            metadata={
                "flow_model": forward.model_name,
                "elapsed_seconds": float(elapsed_seconds),
                "intrinsics_source": intrinsics_source.tolist(),
                "intrinsics_target": intrinsics_target.tolist(),
            },
        )

    def _grid_coverage(self, mask: np.ndarray) -> float:
        rows, cols = np.nonzero(mask)
        if rows.size == 0:
            return 0.0
        height, width = mask.shape
        grid_x = np.minimum(
            cols * self.config.sampling.grid_cols // max(width, 1),
            self.config.sampling.grid_cols - 1,
        )
        grid_y = np.minimum(
            rows * self.config.sampling.grid_rows // max(height, 1),
            self.config.sampling.grid_rows - 1,
        )
        occupied = np.unique(grid_y * self.config.sampling.grid_cols + grid_x).size
        return occupied / (self.config.sampling.grid_rows * self.config.sampling.grid_cols)

    @staticmethod
    def _rotation_compensated_parallax(
        depth: np.ndarray,
        intrinsics_source: np.ndarray,
        intrinsics_target: np.ndarray,
        transform: np.ndarray,
        observed_flow: np.ndarray,
        valid: np.ndarray,
    ) -> float:
        rotation_only = transform.copy()
        rotation_only[:3, 3] = 0.0
        projection = dense_rigid_projection(
            depth,
            intrinsics_source,
            intrinsics_target,
            rotation_only,
            observed_flow,
            valid,
        )
        if not projection.valid.any():
            return 0.0
        return float(np.median(projection.reprojection_error[projection.valid]))


class TemporalGeometryEngine:
    def __init__(
        self,
        config: GeometryEngineConfig,
        provider: CorrespondenceProvider | None = None,
    ) -> None:
        self.config = config
        self.provider = provider or build_correspondence_provider(config.flow)
        self.pair_estimator = PairGeometryEstimator(config)
        self.bundle_adjuster = ShotBundleAdjuster(config.bundle_adjustment)

    def estimate_shot(
        self,
        rgb_frames: Sequence[torch.Tensor],
        depths: Sequence[np.ndarray],
        intrinsics: Sequence[np.ndarray],
        timestamps: Sequence[float],
        *,
        progress: Callable[[str, int, int], None] | None = None,
    ) -> ShotGeometry:
        frame_count = len(rgb_frames)
        if not (frame_count == len(depths) == len(intrinsics) == len(timestamps)):
            raise ValueError("Shot RGB, depth, intrinsics, and timestamp counts must match.")
        if frame_count == 0:
            raise ValueError("Cannot estimate geometry for an empty shot.")
        estimates: list[_PairEstimation] = []
        directional_pairs = [
            pair
            for source in range(frame_count - 1)
            for pair in (
                (rgb_frames[source], rgb_frames[source + 1]),
                (rgb_frames[source + 1], rgb_frames[source]),
            )
        ]
        estimate_batch = getattr(self.provider, "estimate_batch", None)
        if estimate_batch is not None:
            flows = estimate_batch(
                directional_pairs,
                progress=(
                    (lambda completed, total: progress("RAFT flow", completed, total))
                    if progress is not None
                    else None
                ),
            )
        else:
            flows = []
            flow_total = len(directional_pairs)
            if progress is not None:
                progress("RAFT flow", 0, flow_total)
            for flow_index, (source, target) in enumerate(directional_pairs, start=1):
                flows.append(self.provider.estimate(source, target))
                if progress is not None:
                    progress("RAFT flow", flow_index, flow_total)
        if len(flows) != 2 * (frame_count - 1):
            raise RuntimeError("Correspondence provider returned an invalid batch length.")
        pair_total = frame_count - 1
        if progress is not None:
            progress("pair geometry", 0, pair_total)
        for source in range(frame_count - 1):
            target = source + 1
            forward = flows[2 * source]
            backward = flows[2 * source + 1]
            estimates.append(
                self.pair_estimator._estimate_internal(
                    source_index=source,
                    target_index=target,
                    source_depth=depths[source],
                    target_depth=depths[target],
                    intrinsics_source=intrinsics[source],
                    intrinsics_target=intrinsics[target],
                    forward=forward,
                    backward=backward,
                    elapsed_seconds=timestamps[target] - timestamps[source],
                )
            )
            if progress is not None:
                progress("pair geometry", source + 1, pair_total)
        relative = {
            (item.pair.source_index, item.pair.target_index): item.pair.transform_target_from_source
            for item in estimates
            if item.pair.transform_valid
        }
        initial = initialize_trajectory(frame_count, relative)
        edges = [item.edge for item in estimates if item.edge is not None]
        optimized = self.bundle_adjuster.optimize(
            initial,
            edges,
            progress=(
                (lambda completed, total: progress("bundle adjustment", completed, total))
                if progress is not None
                else None
            ),
        )
        if edges and self.config.bundle_adjustment.enabled:
            refreshed_pairs = []
            if progress is not None:
                progress("geometry refresh", 0, len(estimates))
            for index, item in enumerate(estimates, start=1):
                refreshed_pairs.append(
                    self.pair_estimator.refresh_after_bundle_adjustment(
                        item,
                        optimized[item.pair.target_index]
                        @ np.linalg.inv(optimized[item.pair.source_index]),
                    )
                )
                if progress is not None:
                    progress("geometry refresh", index, len(estimates))
            pairs = tuple(refreshed_pairs)
        else:
            pairs = tuple(item.pair for item in estimates)
        return ShotGeometry(
            camera_from_world=optimized,
            pair_geometry=pairs,
            optimized=bool(edges and self.config.bundle_adjustment.enabled),
            metadata={"frame_count": frame_count},
        )
