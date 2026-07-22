from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import SolverConfig
from .sampling import CorrespondenceSet
from .se3_refine import RefinedTransform, directional_residuals, refine_joint_transform


@dataclass(frozen=True)
class PnPCandidate:
    transform_target_from_source: np.ndarray
    inlier_indices: np.ndarray
    direction: str


@dataclass(frozen=True)
class JointPoseResult:
    refined: RefinedTransform
    initial_transform: np.ndarray
    forward_inlier: np.ndarray
    backward_inlier: np.ndarray
    initializer_inverse_error: float


def _solve_direction(
    correspondences: CorrespondenceSet,
    intrinsics_target: np.ndarray,
    config: SolverConfig,
    *,
    direction: str,
) -> PnPCandidate | None:
    if len(correspondences.object_points) < max(config.min_inliers, 4):
        return None
    success, rotation_vector, translation, inliers = cv2.solvePnPRansac(
        objectPoints=correspondences.object_points,
        imagePoints=correspondences.image_points,
        cameraMatrix=np.asarray(intrinsics_target, dtype=np.float64),
        distCoeffs=None,
        iterationsCount=config.ransac_iterations,
        reprojectionError=config.ransac_reprojection_px,
        confidence=config.ransac_confidence,
        flags=cv2.SOLVEPNP_SQPNP,
    )
    if not success or inliers is None:
        return None
    rotation, _ = cv2.Rodrigues(rotation_vector)
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation[:, 0]
    return PnPCandidate(
        transform_target_from_source=transform,
        inlier_indices=inliers[:, 0].astype(np.int64),
        direction=direction,
    )


def _joint_score(
    transform: np.ndarray,
    forward: CorrespondenceSet,
    backward: CorrespondenceSet,
    intrinsics_source: np.ndarray,
    intrinsics_target: np.ndarray,
) -> float:
    residual_forward, _ = directional_residuals(forward, transform, intrinsics_target)
    residual_backward, _ = directional_residuals(
        backward, np.linalg.inv(transform), intrinsics_source
    )
    return float(np.median(np.concatenate((residual_forward, residual_backward))))


def solve_joint_pnp(
    forward: CorrespondenceSet,
    backward: CorrespondenceSet,
    intrinsics_source: np.ndarray,
    intrinsics_target: np.ndarray,
    config: SolverConfig,
) -> JointPoseResult | None:
    candidate_forward = _solve_direction(
        forward, intrinsics_target, config, direction="source_to_target"
    )
    candidate_backward_native = _solve_direction(
        backward, intrinsics_source, config, direction="target_to_source"
    )
    candidates: list[PnPCandidate] = []
    if candidate_forward is not None:
        candidates.append(candidate_forward)
    if candidate_backward_native is not None:
        candidates.append(
            PnPCandidate(
                transform_target_from_source=np.linalg.inv(
                    candidate_backward_native.transform_target_from_source
                ),
                inlier_indices=candidate_backward_native.inlier_indices,
                direction="target_to_source_inverted",
            )
        )
    if not candidates:
        return None
    scores = [
        _joint_score(
            candidate.transform_target_from_source,
            forward,
            backward,
            intrinsics_source,
            intrinsics_target,
        )
        for candidate in candidates
    ]
    initial = candidates[int(np.argmin(scores))].transform_target_from_source
    initializer_inverse_error = float("inf")
    if candidate_forward is not None and candidate_backward_native is not None:
        inverse_candidate = np.linalg.inv(candidate_backward_native.transform_target_from_source)
        delta = np.linalg.inv(candidate_forward.transform_target_from_source) @ inverse_candidate
        rotation_vector, _ = cv2.Rodrigues(delta[:3, :3])
        initializer_inverse_error = float(
            np.linalg.norm(delta[:3, 3]) + np.linalg.norm(rotation_vector)
        )

    refined = refine_joint_transform(
        initial,
        forward,
        backward,
        intrinsics_source,
        intrinsics_target,
        config,
    )
    forward_inlier = refined.residual_forward <= config.ransac_reprojection_px
    backward_inlier = refined.residual_backward <= config.ransac_reprojection_px
    return JointPoseResult(
        refined=refined,
        initial_transform=initial,
        forward_inlier=forward_inlier,
        backward_inlier=backward_inlier,
        initializer_inverse_error=initializer_inverse_error,
    )
