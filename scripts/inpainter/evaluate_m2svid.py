"""Run an M2SVid renderer/inpainter smoke test on a prepared real sequence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from inpainter import M2SVideoConfig, M2SVideoInpainter, StereoVideoPipeline
from PIL import Image
from torch.nn import functional as F

from warping import RectilinearStereoRenderer, RectilinearStereoRendererConfig


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--baseline", type=float, default=0.065)
    return parser.parse_args()


def _load(args: argparse.Namespace, device: torch.device) -> tuple[torch.Tensor, ...]:
    paths = sorted((args.sequence / "rgb").glob("*.png"))[: args.frames]
    if not paths:
        raise FileNotFoundError(f"No RGB frames under {args.sequence / 'rgb'}.")
    frames = []
    for path in paths:
        with Image.open(path) as image:
            frames.append(np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0)
    left = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)
    original_height, original_width = left.shape[-2:]
    left = F.interpolate(
        left,
        size=(args.resolution, args.resolution),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )
    depth_root = args.sequence / "depthpro"
    if not depth_root.exists():
        depth_root = args.sequence / "depth"
    depth_paths = [depth_root / f"mono_depth_{index:06d}.npy" for index in range(len(paths))]
    depth = torch.from_numpy(np.stack([np.load(path) for path in depth_paths])).unsqueeze(1)
    depth = F.interpolate(
        depth,
        size=(args.resolution, args.resolution),
        mode="bilinear",
        align_corners=False,
    )[:, 0]
    intrinsics = np.load(args.sequence / "K.npy").astype(np.float32)
    if intrinsics.ndim == 2:
        intrinsics = np.repeat(intrinsics[None], len(paths), axis=0)
    intrinsics = intrinsics[: len(paths)].copy()
    intrinsics[:, 0] *= args.resolution / original_width
    intrinsics[:, 1] *= args.resolution / original_height
    return (
        left.to(device=device, dtype=torch.float16).unsqueeze(0),
        depth.to(device=device, dtype=torch.float32).unsqueeze(0),
        torch.from_numpy(intrinsics).to(device=device, dtype=torch.float32).unsqueeze(0),
    )


def main() -> None:
    args = _parse_args()
    if args.frames < 2 or args.frames > 25 or args.resolution < 64:
        raise ValueError("Use 2-25 frames and resolution >= 64.")
    if not torch.cuda.is_available():
        raise RuntimeError("M2SVid evaluation requires CUDA.")
    device = torch.device("cuda:0")
    left, depth, intrinsics = _load(args, device)
    transform = torch.eye(4, device=device, dtype=torch.float32)
    transform[0, 3] = -float(args.baseline)
    pipeline = StereoVideoPipeline(
        RectilinearStereoRenderer(RectilinearStereoRendererConfig()),
        M2SVideoInpainter(
            M2SVideoConfig(
                tile_size=256,
                tile_overlap=32,
                generate_all_tiles=True,
            ),
            eager=True,
        ),
        composition_mode="generated-full",
    ).to(device)
    with torch.inference_mode():
        output = pipeline(left, depth, intrinsics, intrinsics, transform)
    known = ~output.inpaint_mask
    source_supported_change = float(
        (output.right - output.warped_right).abs().masked_select(known.unsqueeze(2)).max()
    )
    temporal_left = float((output.left[:, 1:] - output.left[:, :-1]).abs().mean())
    temporal_right = float((output.right[:, 1:] - output.right[:, :-1]).abs().mean())
    gradient_x = (output.right[..., 1:] - output.right[..., :-1]).abs()
    gradient_y = (output.right[..., 1:, :] - output.right[..., :-1, :]).abs()
    all_gradient = 0.5 * (float(gradient_x.mean()) + float(gradient_y.mean()))
    seams = []
    tile = 256
    overlap = 32
    stride = tile - overlap
    starts = list(range(0, max(args.resolution - tile, 0) + 1, stride))
    if args.resolution > tile and starts[-1] != args.resolution - tile:
        starts.append(args.resolution - tile)
    boundaries = sorted(
        {
            boundary
            for start in starts
            for boundary in (start, start + tile)
            if 0 < boundary < args.resolution
        }
    )
    for boundary in boundaries:
        seams.extend(
            (
                float(gradient_x[..., boundary - 1].mean()),
                float(gradient_y[..., boundary - 1, :].mean()),
            )
        )
    report = {
        "frames": int(left.shape[1]),
        "resolution": args.resolution,
        "finite": bool(torch.isfinite(output.right).all()),
        "source_supported_max_absolute_change": source_supported_change,
        "right_composition_mode": "generated-full",
        "inpaint_mask_fraction": float(output.inpaint_mask.float().mean()),
        "temporal_l1_left": temporal_left,
        "temporal_l1_right": temporal_right,
        "temporal_l1_right_to_left_ratio": temporal_right / max(temporal_left, 1e-8),
        "tile_seam_gradient_ratio": (
            float(np.mean(seams)) / max(all_gradient, 1e-8) if seams else 0.0
        ),
        "baseline_m": args.baseline,
    }
    if not report["finite"]:
        raise RuntimeError(f"Inpainter validation invariant failed: {report}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    right = output.right[0, 0].float().clamp(0, 1).mul(255).byte().cpu()
    Image.fromarray(right.permute(1, 2, 0).numpy()).save(args.output.with_suffix(".png"))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
