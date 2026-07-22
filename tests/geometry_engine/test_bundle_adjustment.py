from __future__ import annotations

import numpy as np
from geometry_engine.config import BundleAdjustmentConfig
from geometry_engine.pose_graph import BundleAdjustmentEdge, ShotBundleAdjuster
from geometry_engine.sampling import CorrespondenceSet
from geometry_engine.se3_refine import project_points


def _correspondences(
    rng: np.random.Generator,
    transform: np.ndarray,
    intrinsics: np.ndarray,
) -> tuple[CorrespondenceSet, CorrespondenceSet]:
    forward_points = rng.uniform((-1.0, -0.7, 3.0), (1.0, 0.7, 7.0), size=(80, 3))
    forward_pixels, _ = project_points(forward_points, transform, intrinsics)
    backward_points = rng.uniform((-1.0, -0.7, 3.0), (1.0, 0.7, 7.0), size=(80, 3))
    backward_pixels, _ = project_points(backward_points, np.linalg.inv(transform), intrinsics)
    source_pixels = np.zeros((80, 2), dtype=np.float64)
    confidence = np.ones(80, dtype=np.float64)
    return (
        CorrespondenceSet(forward_points, forward_pixels, source_pixels, confidence),
        CorrespondenceSet(backward_points, backward_pixels, source_pixels, confidence),
    )


def test_shot_bundle_adjustment_reduces_relative_pose_error() -> None:
    rng = np.random.default_rng(3)
    intrinsics = np.array([[90.0, 0.0, 48.0], [0.0, 90.0, 36.0], [0.0, 0.0, 1.0]])
    true_poses = np.repeat(np.eye(4)[None], 3, axis=0)
    true_poses[1, 0, 3] = 0.08
    true_poses[2, 0, 3] = 0.16
    edges = []
    for source, target in ((0, 1), (1, 2), (0, 2)):
        relative = true_poses[target] @ np.linalg.inv(true_poses[source])
        forward, backward = _correspondences(rng, relative, intrinsics)
        edges.append(
            BundleAdjustmentEdge(
                source,
                target,
                forward,
                backward,
                intrinsics,
                intrinsics,
                1.0,
            )
        )
    initial = true_poses.copy()
    initial[1, :3, 3] += np.array([0.025, -0.015, 0.01])
    initial[2, :3, 3] += np.array([-0.02, 0.012, -0.008])
    before = np.linalg.norm(initial[:, :3, 3] - true_poses[:, :3, 3])

    optimized = ShotBundleAdjuster(
        BundleAdjustmentConfig(window_size=3, overlap=1, max_evaluations=100)
    ).optimize(initial, edges)
    after = np.linalg.norm(optimized[:, :3, 3] - true_poses[:, :3, 3])

    assert after < before * 0.05
