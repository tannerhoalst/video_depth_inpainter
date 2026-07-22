from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .config import SolverConfig
from .sampling import CorrespondenceSet


def _skew(vector: np.ndarray) -> np.ndarray:
    x, y, z = vector
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)


def se3_exp(twist: np.ndarray) -> np.ndarray:
    """SE(3) exponential for twist ordered as translation then rotation."""
    value = np.asarray(twist, dtype=np.float64)
    if value.shape != (6,):
        raise ValueError("SE(3) twist must have shape [6].")
    velocity = value[:3]
    omega = value[3:]
    theta = float(np.linalg.norm(omega))
    omega_hat = _skew(omega)
    if theta < 1e-8:
        rotation = np.eye(3) + omega_hat
        left_jacobian = np.eye(3) + 0.5 * omega_hat
    else:
        rotation = Rotation.from_rotvec(omega).as_matrix()
        theta2 = theta * theta
        left_jacobian = (
            np.eye(3)
            + (1.0 - np.cos(theta)) / theta2 * omega_hat
            + (theta - np.sin(theta)) / (theta2 * theta) * (omega_hat @ omega_hat)
        )
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[:3, 3] = left_jacobian @ velocity
    return transform


def project_points(
    object_points: np.ndarray,
    transform_target_from_source: np.ndarray,
    intrinsics_target: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    points_target = (
        transform_target_from_source[:3, :3] @ object_points.T
        + transform_target_from_source[:3, 3:4]
    ).T
    depth = points_target[:, 2]
    safe_depth = np.where(depth > 1e-8, depth, 1.0)
    homogeneous = (intrinsics_target @ points_target.T).T
    pixels = homogeneous[:, :2] / safe_depth[:, None]
    valid = (depth > 1e-8) & np.isfinite(pixels).all(axis=1)
    return pixels, valid


def directional_residuals(
    correspondences: CorrespondenceSet,
    transform_target_from_source: np.ndarray,
    intrinsics_target: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    projected, valid = project_points(
        correspondences.object_points,
        transform_target_from_source,
        intrinsics_target,
    )
    residual = np.linalg.norm(projected - correspondences.image_points, axis=1)
    residual = np.where(valid & np.isfinite(residual), residual, 1e6)
    return residual, valid


@dataclass(frozen=True)
class RefinedTransform:
    transform_target_from_source: np.ndarray
    residual_forward: np.ndarray
    residual_backward: np.ndarray
    positive_depth_fraction: float
    condition_number: float
    covariance: np.ndarray | None
    objective_before: float
    objective_after: float
    success: bool
    message: str


def refine_joint_transform(
    initial_transform: np.ndarray,
    forward: CorrespondenceSet,
    backward: CorrespondenceSet,
    intrinsics_source: np.ndarray,
    intrinsics_target: np.ndarray,
    config: SolverConfig,
) -> RefinedTransform:
    initial = np.asarray(initial_transform, dtype=np.float64)
    if initial.shape != (4, 4):
        raise ValueError("initial_transform must have shape [4,4].")

    def residual_vector(delta: np.ndarray) -> np.ndarray:
        transform = se3_exp(delta) @ initial
        projected_forward, valid_forward = project_points(
            forward.object_points, transform, intrinsics_target
        )
        projected_backward, valid_backward = project_points(
            backward.object_points, np.linalg.inv(transform), intrinsics_source
        )
        error_forward = projected_forward - forward.image_points
        error_backward = projected_backward - backward.image_points
        error_forward[~valid_forward] = config.ransac_reprojection_px * 10
        error_backward[~valid_backward] = config.ransac_reprojection_px * 10
        weight_forward = np.sqrt(np.clip(forward.confidence, 1e-3, 1.0))[:, None]
        weight_backward = np.sqrt(np.clip(backward.confidence, 1e-3, 1.0))[:, None]
        return np.concatenate(
            ((error_forward * weight_forward).ravel(), (error_backward * weight_backward).ravel())
        )

    zero = np.zeros(6, dtype=np.float64)
    before_vector = residual_vector(zero)
    result = least_squares(
        residual_vector,
        zero,
        method="trf",
        loss="huber",
        f_scale=config.robust_scale_px,
        max_nfev=config.refinement_max_evaluations,
        ftol=config.objective_tolerance,
        xtol=config.objective_tolerance,
        gtol=config.objective_tolerance,
    )
    transform = se3_exp(result.x) @ initial
    residual_forward, valid_forward = directional_residuals(
        forward, transform, intrinsics_target
    )
    residual_backward, valid_backward = directional_residuals(
        backward, np.linalg.inv(transform), intrinsics_source
    )
    positive_fraction = float(
        (valid_forward.sum() + valid_backward.sum())
        / max(len(valid_forward) + len(valid_backward), 1)
    )
    normal = result.jac.T @ result.jac
    singular_values = np.linalg.svd(normal, compute_uv=False)
    condition = float(singular_values[0] / max(singular_values[-1], 1e-15))
    covariance: np.ndarray | None = None
    if np.isfinite(condition) and condition <= config.max_condition_number:
        degrees = max(result.fun.size - 6, 1)
        variance = float(np.dot(result.fun, result.fun) / degrees)
        covariance = np.linalg.pinv(normal, rcond=1e-12) * variance
    return RefinedTransform(
        transform_target_from_source=transform,
        residual_forward=residual_forward,
        residual_backward=residual_backward,
        positive_depth_fraction=positive_fraction,
        condition_number=condition,
        covariance=covariance,
        objective_before=float(np.mean(before_vector**2)),
        objective_after=float(np.mean(result.fun**2)),
        success=bool(result.success and np.isfinite(transform).all()),
        message=str(result.message),
    )
