from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize

from .artifacts import GeometryDiagnostics, GeometryStatus
from .config import ReliabilityConfig


def pair_reliability(
    diagnostics: GeometryDiagnostics,
    status: GeometryStatus,
    config: ReliabilityConfig,
) -> float:
    if status not in {GeometryStatus.ACCEPTED, GeometryStatus.ROTATION_ONLY}:
        return 0.0
    if config.calibration_coefficients is not None:
        features = reliability_features(diagnostics)
        coefficients = np.asarray(config.calibration_coefficients, dtype=np.float64)
        logit = coefficients[0] + float(features @ coefficients[1:])
        value = float(1.0 / (1.0 + math.exp(-float(np.clip(logit, -40, 40)))))
        return value if value >= config.minimum_pair_reliability else 0.0
    residual_term = math.exp(-diagnostics.median_residual_px / config.residual_scale_px)
    inlier_term = float(np.clip(diagnostics.inlier_ratio, 0.0, 1.0))
    coverage_term = float(np.clip(diagnostics.grid_coverage, 0.0, 1.0)) ** 0.5
    parallax_term = 1.0 - math.exp(
        -max(diagnostics.median_parallax_px, 0.0) / config.parallax_scale_px
    )
    if status is GeometryStatus.ROTATION_ONLY:
        parallax_term = 1.0
    condition = max(diagnostics.condition_number, 1.0)
    condition_term = math.exp(-math.log(condition) / config.condition_log_scale)
    cheirality_term = float(np.clip(diagnostics.positive_depth_fraction, 0.0, 1.0))
    value = (
        residual_term
        * inlier_term
        * coverage_term
        * max(parallax_term, 0.05)
        * condition_term
        * cheirality_term
    )
    value = float(np.clip(value, 0.0, 1.0))
    return value if value >= config.minimum_pair_reliability else 0.0


def reliability_features(diagnostics: GeometryDiagnostics) -> np.ndarray:
    """Stable six-dimensional feature vector used by the reliability calibrator."""
    residual = float(diagnostics.median_residual_px)
    residual = residual if math.isfinite(residual) else 100.0
    parallax = float(diagnostics.median_parallax_px)
    parallax = parallax if math.isfinite(parallax) else 100.0
    condition = float(diagnostics.condition_number)
    condition_log = (
        math.log(max(condition, 1.0)) if math.isfinite(condition) else 50.0
    )
    return np.array(
        [
            -min(max(residual, 0.0), 100.0),
            diagnostics.inlier_ratio,
            diagnostics.grid_coverage,
            math.log1p(min(max(parallax, 0.0), 100.0)),
            diagnostics.positive_depth_fraction,
            -min(condition_log, 50.0),
        ],
        dtype=np.float64,
    )


def fit_reliability_calibrator(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    l2: float = 1e-3,
) -> tuple[float, ...]:
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    if x.ndim != 2 or x.shape[1] != 6 or x.shape[0] != y.size:
        raise ValueError("features must be [N,6] and labels must be [N].")
    if y.size < 2 or not np.isin(y, (0.0, 1.0)).all() or np.unique(y).size != 2:
        raise ValueError("Calibration labels must contain both binary classes.")
    design = np.concatenate((np.ones((len(x), 1)), x), axis=1)

    def objective(coefficients: np.ndarray) -> tuple[float, np.ndarray]:
        logits = np.clip(design @ coefficients, -40, 40)
        probabilities = 1.0 / (1.0 + np.exp(-logits))
        loss = -np.mean(
            y * np.log(probabilities + 1e-12)
            + (1.0 - y) * np.log(1.0 - probabilities + 1e-12)
        )
        loss += 0.5 * l2 * float(coefficients[1:] @ coefficients[1:])
        gradient = design.T @ (probabilities - y) / y.size
        gradient[1:] += l2 * coefficients[1:]
        return float(loss), gradient

    result = minimize(
        objective,
        np.zeros(7, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
    )
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(f"Reliability calibration failed: {result.message}")
    return tuple(float(value) for value in result.x)


def _skew_batch(points: np.ndarray) -> np.ndarray:
    result = np.zeros((len(points), 3, 3), dtype=np.float64)
    result[:, 0, 1] = -points[:, 2]
    result[:, 0, 2] = points[:, 1]
    result[:, 1, 0] = points[:, 2]
    result[:, 1, 2] = -points[:, 0]
    result[:, 2, 0] = -points[:, 1]
    result[:, 2, 1] = points[:, 0]
    return result


def invert_se3_covariance(
    transform_target_from_source: np.ndarray,
    covariance: np.ndarray | None,
) -> np.ndarray | None:
    """Propagate left-perturbation covariance through SE(3) inversion."""
    if covariance is None:
        return None
    transform_inverse = np.linalg.inv(transform_target_from_source)
    rotation = transform_inverse[:3, :3]
    translation = transform_inverse[:3, 3]
    translation_skew = np.array(
        [
            [0.0, -translation[2], translation[1]],
            [translation[2], 0.0, -translation[0]],
            [-translation[1], translation[0], 0.0],
        ]
    )
    adjoint = np.zeros((6, 6), dtype=np.float64)
    adjoint[:3, :3] = rotation
    adjoint[:3, 3:] = translation_skew @ rotation
    adjoint[3:, 3:] = rotation
    return adjoint @ covariance @ adjoint.T


def pose_projection_std(
    depth_source: np.ndarray,
    intrinsics_source: np.ndarray,
    intrinsics_target: np.ndarray,
    transform_target_from_source: np.ndarray,
    covariance: np.ndarray | None,
) -> np.ndarray:
    height, width = depth_source.shape
    if covariance is None or covariance.shape != (6, 6) or not np.isfinite(covariance).all():
        return np.full((height, width), np.inf, dtype=np.float32)
    y, x = np.mgrid[:height, :width]
    pixels = np.stack((x, y, np.ones_like(x)), axis=-1).reshape(-1, 3)
    rays = (np.linalg.inv(intrinsics_source) @ pixels.T).T
    points_source = rays * depth_source.reshape(-1, 1)
    points_target = (
        transform_target_from_source[:3, :3] @ points_source.T
        + transform_target_from_source[:3, 3:4]
    ).T
    z = points_target[:, 2]
    valid = np.isfinite(points_target).all(axis=1) & (z > 1e-6)
    safe_z = np.where(valid, z, 1.0)
    fx = intrinsics_target[0, 0]
    fy = intrinsics_target[1, 1]
    x_t = points_target[:, 0]
    y_t = points_target[:, 1]
    projection_jacobian = np.zeros((len(points_target), 2, 3), dtype=np.float64)
    projection_jacobian[:, 0, 0] = fx / safe_z
    projection_jacobian[:, 0, 2] = -fx * x_t / safe_z**2
    projection_jacobian[:, 1, 1] = fy / safe_z
    projection_jacobian[:, 1, 2] = -fy * y_t / safe_z**2
    motion_jacobian = np.concatenate(
        (np.broadcast_to(np.eye(3), (len(points_target), 3, 3)), -_skew_batch(points_target)),
        axis=2,
    )
    jacobian = projection_jacobian @ motion_jacobian
    projected_covariance = np.einsum("nij,jk,nlk->nil", jacobian, covariance, jacobian)
    variance = np.trace(projected_covariance, axis1=1, axis2=2)
    std = np.sqrt(np.maximum(variance, 0.0))
    std[~valid] = np.inf
    return std.reshape(height, width).astype(np.float32)


def pixel_reliability(
    pair_value: float,
    reprojection_error: np.ndarray,
    pose_std_px: np.ndarray,
    flow_confidence: np.ndarray,
    valid: np.ndarray,
    config: ReliabilityConfig,
) -> np.ndarray:
    value = (
        pair_value
        * np.clip(flow_confidence, 0.0, 1.0)
        * np.exp(-reprojection_error / config.residual_scale_px)
        * np.exp(-pose_std_px / config.residual_scale_px)
    )
    return np.where(valid & np.isfinite(value), np.clip(value, 0.0, 1.0), 0.0).astype(
        np.float32
    )
