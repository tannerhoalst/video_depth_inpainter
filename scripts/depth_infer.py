"""Minimal CLI for running DepthPro single-image inference."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
import matplotlib.cm as cm

import depth_pro


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run DepthPro inference on one image.")
    parser.add_argument("image", type=Path, help="Path to an RGB image.")
    parser.add_argument("--out", type=Path, default=None,
                        help="Output file (.npy for raw depth, or .png/.jpg to save a visualization). "
                        "Defaults to <image>.depth.npy")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image_path = args.image
    out_path = args.out or image_path.with_suffix(".depth.npy")

    model, transform = depth_pro.create_model_and_transforms()
    model.eval()

    image, _, f_px = depth_pro.load_rgb(image_path)
    image = transform(image)

    with torch.no_grad():
        prediction = model.infer(image, f_px=f_px)

    depth = prediction["depth"].cpu().numpy()  # Depth in meters.

    if out_path.suffix.lower() == ".npy":
        np.save(out_path, depth)
        msg = "raw depth (meters)"
    elif out_path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
        vis = depth_to_colormap(depth)
        Image.fromarray(vis).save(out_path)
        msg = "colored depth visualization (uint8)"
    else:
        raise ValueError(f"Unsupported output extension {out_path.suffix}; use .npy, .png, or .jpg")

    print(f"Saved {msg} to {out_path} with shape {depth.shape}, range [{np.nanmin(depth):.3f}, {np.nanmax(depth):.3f}] m.")
    print(f"Estimated focal length (px): {prediction['focallength_px']}")


def depth_to_colormap(depth: np.ndarray) -> np.ndarray:
    """Convert depth (meters) to a uint8 RGB colormap image."""
    finite = np.isfinite(depth)
    if not finite.any():
        raise ValueError("Depth map has no finite values to visualize.")

    d = depth[finite]
    # Robust normalization to reduce outlier influence.
    vmin, vmax = np.percentile(d, [2, 98])
    if vmax <= vmin:
        vmin, vmax = d.min(), d.max()

    depth_norm = np.clip((depth - vmin) / (vmax - vmin + 1e-8), 0, 1)
    depth_norm[~finite] = 0

    rgba = cm.inferno(depth_norm)  # values in [0,1], shape HxWx4
    rgb = (rgba[..., :3] * 255).astype(np.uint8)
    return rgb


if __name__ == "__main__":
    main()
