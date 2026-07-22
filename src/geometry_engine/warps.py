from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DenseRigidProjection:
    target_pixels: np.ndarray
    target_depth: np.ndarray
    valid: np.ndarray
    reprojection_error: np.ndarray


def dense_rigid_projection(
    depth_source: np.ndarray,
    intrinsics_source: np.ndarray,
    intrinsics_target: np.ndarray,
    transform_target_from_source: np.ndarray,
    observed_flow: np.ndarray,
    flow_valid: np.ndarray,
) -> DenseRigidProjection:
    depth = np.asarray(depth_source, dtype=np.float64)
    height, width = depth.shape
    y, x = np.mgrid[:height, :width]
    pixels = np.stack((x, y, np.ones_like(x)), axis=-1).reshape(-1, 3)
    rays = (np.linalg.inv(intrinsics_source) @ pixels.T).T
    points_source = rays * depth.reshape(-1, 1)
    points_target = (
        transform_target_from_source[:3, :3] @ points_source.T
        + transform_target_from_source[:3, 3:4]
    ).T
    target_depth = points_target[:, 2]
    safe_depth = np.where(target_depth > 1e-8, target_depth, 1.0)
    homogeneous = (intrinsics_target @ points_target.T).T
    target_pixels = homogeneous[:, :2] / safe_depth[:, None]
    observed = pixels[:, :2] + observed_flow.reshape(-1, 2)
    valid = (
        np.isfinite(depth.reshape(-1))
        & (depth.reshape(-1) > 0)
        & np.isfinite(target_pixels).all(axis=1)
        & (target_depth > 1e-8)
        & (target_pixels[:, 0] >= 0)
        & (target_pixels[:, 0] <= width - 1)
        & (target_pixels[:, 1] >= 0)
        & (target_pixels[:, 1] <= height - 1)
        & flow_valid.reshape(-1)
    )
    residual = np.linalg.norm(target_pixels - observed, axis=1)
    residual = np.where(valid & np.isfinite(residual), residual, 1e6)
    return DenseRigidProjection(
        target_pixels=target_pixels.reshape(height, width, 2).astype(np.float32),
        target_depth=target_depth.reshape(height, width).astype(np.float32),
        valid=valid.reshape(height, width),
        reprojection_error=residual.reshape(height, width).astype(np.float32),
    )


def zbuffer_forward_depth(
    projection: DenseRigidProjection,
    output_shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    height, width = output_shape
    output_depth = np.full((height * width,), np.inf, dtype=np.float32)
    source_index = np.full((height * width,), -1, dtype=np.int64)
    pixels = np.rint(projection.target_pixels.reshape(-1, 2)).astype(np.int64)
    depth = projection.target_depth.reshape(-1)
    valid = projection.valid.reshape(-1)
    valid &= (pixels[:, 0] >= 0) & (pixels[:, 0] < width)
    valid &= (pixels[:, 1] >= 0) & (pixels[:, 1] < height)
    valid_indices = np.flatnonzero(valid)
    flat_target = pixels[valid_indices, 1] * width + pixels[valid_indices, 0]
    # Stable lexicographic sorting makes the closest sample the first item for
    # each target pixel; unlike repeated advanced assignment, this is defined.
    order = np.lexsort((depth[valid_indices], flat_target))
    sorted_target = flat_target[order]
    first = np.empty_like(sorted_target, dtype=bool)
    first[0:1] = True
    first[1:] = sorted_target[1:] != sorted_target[:-1]
    winners = valid_indices[order[first]]
    winner_target = flat_target[order[first]]
    output_depth[winner_target] = depth[winners]
    source_index[winner_target] = winners
    coverage = source_index >= 0
    output_depth[~coverage] = 0.0
    return (
        output_depth.reshape(height, width),
        coverage.reshape(height, width),
        source_index.reshape(height, width),
    )
