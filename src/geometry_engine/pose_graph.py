from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.optimize import least_squares

from .config import BundleAdjustmentConfig
from .sampling import CorrespondenceSet
from .se3_refine import project_points, se3_exp


@dataclass(frozen=True)
class BundleAdjustmentEdge:
    source_index: int
    target_index: int
    forward: CorrespondenceSet
    backward: CorrespondenceSet
    intrinsics_source: np.ndarray
    intrinsics_target: np.ndarray
    reliability: float


def initialize_trajectory(
    frame_count: int,
    relative_transforms: dict[tuple[int, int], np.ndarray],
) -> np.ndarray:
    poses = np.repeat(np.eye(4, dtype=np.float64)[None], frame_count, axis=0)
    for target in range(1, frame_count):
        source = target - 1
        relative = relative_transforms.get((source, target))
        poses[target] = relative @ poses[source] if relative is not None else poses[source]
    return poses


class ShotBundleAdjuster:
    """Motion-only sliding-window BA with fixed per-observation metric 3D points."""

    def __init__(self, config: BundleAdjustmentConfig) -> None:
        self.config = config

    def optimize(
        self,
        initial_poses: np.ndarray,
        edges: list[BundleAdjustmentEdge],
        *,
        progress: Callable[[int, int], None] | None = None,
    ) -> np.ndarray:
        poses = np.asarray(initial_poses, dtype=np.float64).copy()
        if not self.config.enabled or len(poses) < 2:
            if progress is not None:
                progress(1, 1)
            return poses
        step = self.config.window_size - self.config.overlap
        window_starts = range(0, len(poses) - 1, step)
        window_total = len(window_starts)
        if progress is not None:
            progress(0, window_total)
        for window_index, start in enumerate(window_starts, start=1):
            stop = min(start + self.config.window_size, len(poses))
            window_edges = [
                edge
                for edge in edges
                if start <= edge.source_index < stop
                and start <= edge.target_index < stop
                and edge.reliability >= self.config.min_edge_reliability
            ]
            if window_edges:
                poses[start:stop] = self._optimize_window(poses[start:stop], window_edges, start)
            if progress is not None:
                progress(window_index, window_total)
        return poses

    def _optimize_window(
        self,
        initial: np.ndarray,
        edges: list[BundleAdjustmentEdge],
        offset: int,
    ) -> np.ndarray:
        variable_count = len(initial) - 1
        if variable_count == 0:
            return initial

        def unpack(parameters: np.ndarray) -> np.ndarray:
            result = initial.copy()
            for local_index in range(1, len(initial)):
                delta = parameters[(local_index - 1) * 6 : local_index * 6]
                result[local_index] = se3_exp(delta) @ initial[local_index]
            return result

        def residual(parameters: np.ndarray) -> np.ndarray:
            poses = unpack(parameters)
            values: list[np.ndarray] = []
            for edge in edges:
                source = edge.source_index - offset
                target = edge.target_index - offset
                relative = poses[target] @ np.linalg.inv(poses[source])
                projected_forward, valid_forward = project_points(
                    edge.forward.object_points,
                    relative,
                    edge.intrinsics_target,
                )
                projected_backward, valid_backward = project_points(
                    edge.backward.object_points,
                    np.linalg.inv(relative),
                    edge.intrinsics_source,
                )
                forward_error = projected_forward - edge.forward.image_points
                backward_error = projected_backward - edge.backward.image_points
                forward_error[~valid_forward] = self.config.robust_scale_px * 10
                backward_error[~valid_backward] = self.config.robust_scale_px * 10
                weight = np.sqrt(max(edge.reliability, 1e-4))
                values.extend((weight * forward_error.ravel(), weight * backward_error.ravel()))
            return np.concatenate(values)

        result = least_squares(
            residual,
            np.zeros(variable_count * 6, dtype=np.float64),
            loss="huber",
            f_scale=self.config.robust_scale_px,
            max_nfev=self.config.max_evaluations,
        )
        return unpack(result.x) if result.success else initial
