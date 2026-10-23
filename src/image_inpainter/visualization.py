"""Display-only metric depth coloring; the renderer always uses the original depth."""

from __future__ import annotations

import numpy as np


def disparity_diagnostics(
    depth: np.ndarray, focal_px: float, baseline_m: float
) -> tuple[np.ndarray, dict]:
    """Analytic source-pixel disparity for parallel pinhole cameras (positive left shift)."""
    if depth.ndim != 2 or not np.isfinite(depth).all() or np.any(depth <= 0):
        raise ValueError("Disparity diagnostics require positive finite [H,W] depth.")
    disparity = (focal_px * baseline_m / depth).astype(np.float32)
    p2, p50, p98 = np.percentile(disparity, [2, 50, 98])
    relief = float(p98 - p2)
    return disparity, {
        "units": "pixels-at-processed-resolution",
        "direction": "leftward-source-to-target",
        "p2_px": float(p2),
        "median_px": float(p50),
        "p98_px": float(p98),
        "relief_p98_minus_p2_px": relief,
        "relief_fraction_of_width": relief / depth.shape[1],
        "near_flat": relief < depth.shape[1] * 0.002,
        "near_flat_threshold_fraction_of_width": 0.002,
    }


def save_geometry_preview(path, depth: np.ndarray, disparity: np.ndarray, units: str) -> None:
    """Annotated scales prevent normalized depth colour from disguising flat geometry."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(12, 5), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 2)
    near, far = np.percentile(depth, [2, 98])
    if far <= near:
        near, far = near * 0.99, far * 1.01
    panel = axes[0].imshow(depth, cmap="inferno", vmin=near, vmax=far)
    figure.colorbar(panel, ax=axes[0], label=units)
    axes[0].set_title("Render depth (p2–p98 display range)")
    panel = axes[1].imshow(disparity, cmap="viridis", vmin=0, vmax=max(float(disparity.max()), 1))
    figure.colorbar(panel, ax=axes[1], label="Horizontal shift (pixels)")
    p2, p98 = np.percentile(disparity, [2, 98])
    axes[1].set_title(f"Disparity: {p98 - p2:.2f} px of p2–p98 relief")
    for axis in axes:
        axis.set_axis_off()
    figure.savefig(path, dpi=120)


def colorize_depth(depth: np.ndarray) -> tuple[np.ndarray, dict]:
    """Map metric depth to inferno: dark is near, bright is far, invalid is black."""
    from matplotlib import colormaps

    if depth.ndim != 2:
        raise ValueError("Depth visualization requires a two-dimensional depth map.")
    valid = np.isfinite(depth) & (depth > 0)
    if not valid.any():
        raise ValueError("Depth map has no positive finite values to visualize.")
    values = depth[valid].astype(np.float64)
    near, far = np.percentile(values, (2, 98))
    if far <= near:
        near, far = values.min(), values.max()
    normalized = np.zeros(depth.shape, dtype=np.float64)
    normalized[valid] = np.clip((values - near) / (far - near), 0, 1) if far > near else 0.5
    rgb = colormaps["inferno"](normalized, bytes=True)[..., :3].copy()
    rgb[~valid] = 0
    return rgb, {
        "colormap": "inferno",
        "normalization": "linear-metric-depth",
        "percentiles": [2, 98],
        "near_m": float(near),
        "far_m": float(far),
        "near_color": "dark",
        "far_color": "bright",
        "invalid_color": "black",
        "constant_depth_normalized_value": 0.5,
    }
