from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .config import SamplingConfig
from .flow_consistency import ValidatedFlow


@dataclass(frozen=True)
class CorrespondenceSet:
    object_points: np.ndarray
    image_points: np.ndarray
    source_pixels: np.ndarray
    confidence: np.ndarray

    def __post_init__(self) -> None:
        count = self.object_points.shape[0]
        if self.object_points.shape != (count, 3):
            raise ValueError("object_points must have shape [N,3].")
        if self.image_points.shape != (count, 2) or self.source_pixels.shape != (count, 2):
            raise ValueError("Image/source points must have shape [N,2].")
        if self.confidence.shape != (count,):
            raise ValueError("confidence must have shape [N].")


def _depth_edge_mask(depth: np.ndarray, radius: int) -> np.ndarray:
    valid = np.isfinite(depth) & (depth > 0)
    safe = np.where(valid, depth, 1.0)
    log_depth = np.log(safe)
    grad_x = ndimage.sobel(log_depth, axis=1, mode="nearest")
    grad_y = ndimage.sobel(log_depth, axis=0, mode="nearest")
    magnitude = np.hypot(grad_x, grad_y)
    values = magnitude[valid]
    threshold = np.quantile(values, 0.9) if values.size else 0.0
    edges = magnitude > max(float(threshold), 0.05)
    if radius > 0:
        edges = ndimage.binary_dilation(edges, iterations=radius)
    return edges


def build_metric_correspondences(
    depth_source: np.ndarray,
    intrinsics_source: np.ndarray,
    flow: ValidatedFlow,
    config: SamplingConfig,
) -> CorrespondenceSet:
    depth = np.asarray(depth_source, dtype=np.float64)
    intrinsics = np.asarray(intrinsics_source, dtype=np.float64)
    if depth.ndim != 2 or intrinsics.shape != (3, 3):
        raise ValueError("Expected depth [H,W] and intrinsics [3,3].")
    height, width = depth.shape
    if flow.flow.shape[:2] != (height, width):
        raise ValueError("Depth and flow resolutions do not match.")

    flow_np = flow.flow.detach().cpu().numpy().astype(np.float64, copy=False)
    confidence = flow.confidence.detach().cpu().numpy().astype(np.float64, copy=False)
    valid = flow.valid.detach().cpu().numpy().copy()
    valid &= np.isfinite(depth)
    valid &= (depth >= config.min_depth_m) & (depth <= config.max_depth_m)
    valid &= ~_depth_edge_mask(depth, config.depth_edge_exclusion_px)

    rows, cols = np.nonzero(valid)
    if rows.size == 0:
        return CorrespondenceSet(
            object_points=np.empty((0, 3), dtype=np.float64),
            image_points=np.empty((0, 2), dtype=np.float64),
            source_pixels=np.empty((0, 2), dtype=np.float64),
            confidence=np.empty((0,), dtype=np.float64),
        )

    source_pixels = np.column_stack((cols, rows)).astype(np.float64)
    inverse_depth = 1.0 / depth[rows, cols]
    grid_x = np.minimum(cols * config.grid_cols // max(width, 1), config.grid_cols - 1)
    grid_y = np.minimum(rows * config.grid_rows // max(height, 1), config.grid_rows - 1)
    quantile_edges = np.quantile(
        inverse_depth,
        np.linspace(0, 1, config.inverse_depth_quantiles + 1),
    )
    depth_bin = np.searchsorted(quantile_edges[1:-1], inverse_depth, side="right")
    strata = (grid_y * config.grid_cols + grid_x) * config.inverse_depth_quantiles + depth_bin

    rng = np.random.default_rng(config.seed)
    selected: list[int] = []
    unique = np.unique(strata)
    quota = max(1, config.max_points // max(len(unique), 1))
    point_confidence = confidence[rows, cols]
    for stratum in unique:
        indices = np.flatnonzero(strata == stratum)
        jitter = rng.uniform(0, 1e-8, size=indices.size)
        order = np.argsort(-(point_confidence[indices] + jitter))
        selected.extend(indices[order[:quota]].tolist())
    if len(selected) > config.max_points:
        selected_array = np.asarray(selected)
        order = np.argsort(-point_confidence[selected_array])[: config.max_points]
        selected = selected_array[order].tolist()
    selected_idx = np.asarray(selected, dtype=np.int64)

    pixels = source_pixels[selected_idx]
    z = depth[rows[selected_idx], cols[selected_idx]]
    homogeneous = np.column_stack((pixels, np.ones(len(pixels), dtype=np.float64)))
    rays = (np.linalg.inv(intrinsics) @ homogeneous.T).T
    object_points = rays * z[:, None]
    image_points = pixels + flow_np[rows[selected_idx], cols[selected_idx]]
    return CorrespondenceSet(
        object_points=np.ascontiguousarray(object_points),
        image_points=np.ascontiguousarray(image_points),
        source_pixels=np.ascontiguousarray(pixels),
        confidence=np.ascontiguousarray(point_confidence[selected_idx]),
    )
