"""Minimal CLI for running DepthPro single-image inference."""

import argparse
from pathlib import Path
from typing import cast

import depth_pro
import numpy as np
import torch
from matplotlib import colormaps
from PIL import Image
from temporal_depth.config import load_config


def parse_args() -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, help="Optional YAML/JSON config.")
    pre_args, _ = pre.parse_known_args()
    defaults = load_config(pre_args.config)

    parser = argparse.ArgumentParser(description="Run DepthPro inference on one image.")
    parser.add_argument("--config", type=Path, help="Optional YAML/JSON config.")
    parser.add_argument("image", type=Path, help="Path to an RGB image.")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output file (.npy for raw depth, or .png/.jpg to save a visualization). "
        "Defaults to <image>.depth.npy",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cuda", "cpu", "mps"],
        help="Device to run on. Defaults to CUDA if available.",
    )
    parser.add_argument(
        "--precision",
        default="auto",
        choices=["auto", "float32", "bfloat16", "float16"],
        help="Autocast precision for inference. 'auto' picks bfloat16 on CUDA.",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Enable torch.compile for faster inference (CUDA only).",
    )
    parser.add_argument(
        "--no-channels-last",
        dest="channels_last",
        action="store_false",
        help="Disable channels-last memory layout.",
    )
    parser.add_argument(
        "--no-flash-attn",
        dest="flash_attn",
        action="store_false",
        help="Disable flash/scaled-dot-product attention kernels.",
    )
    if defaults:
        parser.set_defaults(**defaults)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image_path = args.image
    out_path = args.out or image_path.with_suffix(".depth.npy")

    if args.device == "auto":
        device = torch.device("cuda")
    else:
        device = torch.device(args.device)
    if device.type != "cuda":
        raise SystemExit(
            "DepthPro inference CLI requires CUDA for production performance. "
            f"Got --device={args.device!r}."
        )
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required but not available in this environment.")

    prec_map = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }
    if args.precision == "auto":
        autocast_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    else:
        autocast_dtype = prec_map[args.precision]

    model, transform = depth_pro.create_model_and_transforms(
        device=device,
        precision=None,  # keep weights in FP32; rely on autocast for speed.
        autocast_dtype=autocast_dtype,
        enable_flash_attention=args.flash_attn,
        compile_model=args.compile and device.type == "cuda",
        channels_last=args.channels_last and device.type == "cuda",
    )
    model.eval()

    image, _, f_px = depth_pro.load_rgb(image_path)
    image = cast(torch.Tensor, transform(image))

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

    print(
        f"Saved {msg} to {out_path} with shape {depth.shape}, "
        f"range [{np.nanmin(depth):.3f}, {np.nanmax(depth):.3f}] m."
    )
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

    rgba = colormaps["inferno"](depth_norm)  # values in [0,1], shape HxWx4
    rgb = (rgba[..., :3] * 255).astype(np.uint8)
    return rgb


if __name__ == "__main__":
    main()
