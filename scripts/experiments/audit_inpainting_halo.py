#!/usr/bin/env python3
"""Short controlled halo diagnostic; no production settings are changed."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from inpainter import InpaintMaskConfig, M2SVideoConfig, M2SVideoInpainter, StereoVideoPipeline
from inpainter.video_io import VideoMetadata, encode_rgb_video
from PIL import Image, ImageDraw
from torch.nn import functional as F

from warping import RectilinearStereoRenderer, RectilinearStereoRendererConfig


class DiagnosticInpainter(M2SVideoInpainter):
    preserve_seeded_holes = False

    def _prepare_masks(self, mask):
        zeroing, attention = super()._prepare_masks(mask)
        if self.preserve_seeded_holes:
            zeroing = torch.zeros_like(zeroing)
        return zeroing, attention


class WarpOnly:
    def __call__(self, conditioning):
        return conditioning.warped_right


def background_seed(warped, target_depth, mask):
    """Seed bounded same-frame gaps from their farther visible scanline boundary.

    This is a diagnostic input guess, not recovered background geometry. Border holes
    are left black. M2SVid still receives the complete original attention mask.
    """
    width = mask.shape[-1]
    x = torch.arange(width, device=mask.device).expand_as(mask)
    left = torch.cummax(torch.where(~mask, x, -1), dim=-1).values
    right = torch.cummin(torch.where(~mask, x, width).flip(-1), dim=-1).values.flip(-1)
    bounded = mask & (left >= 0) & (right < width)
    left = left.clamp(0, width - 1)
    right = right.clamp(0, width - 1)
    left_depth = target_depth.gather(-1, left)
    right_depth = target_depth.gather(-1, right)
    farther = torch.where(right_depth > left_depth, right, left)
    colors = warped.gather(-1, farther.unsqueeze(2).expand_as(warped))
    return torch.where(bounded.unsqueeze(2), colors, warped)


def to_rgb(tensor):
    return tensor[0].float().clamp(0, 1).mul(255).byte().permute(0, 2, 3, 1).cpu().numpy()


def read_video_frames(paths):
    frames = []
    for path in paths:
        with Image.open(path) as image:
            frames.append(np.asarray(image.convert("RGB")))
    return np.stack(frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-output", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--start", type=int, default=40)
    args = parser.parse_args()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    torch.set_num_threads(8)
    report = json.loads(args.reference_output.with_suffix(".report.json").read_text())
    sequence = Path(report["stage_exports"]["raw_sequence"])
    depth_dir = Path(report["stage_exports"]["metric_depth"]["directory"])
    pattern = report["stage_exports"]["metric_depth"]["pattern"]
    indices = list(range(args.start, args.start + 25))
    if args.start < 0 or indices[-1] >= report["frame_count"]:
        raise ValueError("The diagnostic requires 25 real source frames.")
    if any(args.start < cut <= indices[-1] for cut in report["shot_boundaries"]):
        raise ValueError("The diagnostic must not cross a shot cut.")
    if args.output_dir.exists():
        raise FileExistsError("Choose a new diagnostic output directory.")
    args.output_dir.mkdir(parents=True)
    source = Path(report["input"])
    left_np = read_video_frames([sequence / "image" / f"{i:06d}.png" for i in indices])
    left = torch.from_numpy(left_np).permute(0, 3, 1, 2).cuda().half().div_(255)[None]
    depth = torch.from_numpy(
        np.stack([np.load(depth_dir / pattern.format(index=i)) for i in indices])
    ).cuda()[None]
    intrinsics = torch.from_numpy(np.load(sequence / "K.npy")[indices]).cuda()[None]
    frame_indices = torch.tensor(indices, device="cuda")[None]
    shot = next(
        s for s in report["shot_baselines"] if s["shot_start"] <= args.start < s["shot_stop"]
    )
    baseline = shot["selected_baseline_m"]
    transform = torch.eye(4, device="cuda")
    transform[0, 3] = -baseline
    base_mask = InpaintMaskConfig(
        confidence_threshold=report["renderer_confidence_threshold"],
        edge_uncertainty_radius_px=report["renderer_uncertainty_band_px"],
        dilation_px=report["renderer_mask_dilation_px"],
    )
    renderer = StereoVideoPipeline(
        RectilinearStereoRenderer(RectilinearStereoRendererConfig()), WarpOnly(), base_mask
    ).cuda()

    def render(shift_px=0):
        right_intrinsics = intrinsics.clone()
        right_intrinsics[:, :, 0, 2] += shift_px
        warps, masks, target_depths = [], [], []
        with torch.inference_mode():
            for start in range(0, 25, 4):
                end = start + 4
                output = renderer(
                    left[:, start:end],
                    depth[:, start:end],
                    intrinsics[:, start:end],
                    right_intrinsics[:, start:end],
                    transform,
                )
                warps.append(output.warped_right.cpu())
                masks.append(output.inpaint_mask.cpu())
                target_depths.append(output.render.target_depth.cpu())
                del output
        return torch.cat(warps, 1), torch.cat(masks, 1), torch.cat(target_depths)[None]

    original = render()
    saved_warp = read_video_frames([sequence / "warped_right" / f"{i:06d}.png" for i in indices])
    warp_error = int(np.max(np.abs(to_rgb(original[0]).astype(int) - saved_warp.astype(int))))
    if warp_error > 1:
        raise ValueError(f"Diagnostic warp differs from the reference: {warp_error} levels.")
    disparity = intrinsics[0, :, 0, 0, None, None] * baseline / depth[0]
    convergence_shift = float(torch.median(disparity).item())
    convergence_shift = round(convergence_shift / 8) * 8
    shifted = render(convergence_shift)
    renderer = depth = intrinsics = None
    del disparity
    torch.cuda.empty_cache()
    base_config = M2SVideoConfig(
        tile_size=576,
        tile_overlap=64,
        temporal_overlap=20,
        fps_condition=report["fps"],
        seed=17,
    )

    def progress(event, index, total, required):
        if event == "complete":
            print(f"  tile {index}/{total}", flush=True)

    model = DiagnosticInpainter(base_config, eager=True, progress_callback=progress)
    height, width = left_np.shape[1:3]
    metadata = VideoMetadata(width, height, report["fps"], str(report["fps"]))
    variants = (
        ("baseline", 0, "black", original),
        ("mask_plus8", 8, "black", original),
        ("mask_plus16", 16, "black", original),
        ("neutral_holes", 0, "gray", original),
        ("background_seed", 0, "background", original),
        ("convergence", 0, "black", shifted),
    )
    results = {}
    predictions = {}
    for name, dilation, fill, conditioning in variants:
        print(f"START {name}", flush=True)
        warped, mask, target_depth = (x.cuda() for x in conditioning)
        if dilation:
            mask = F.max_pool2d(mask.float(), 2 * dilation + 1, stride=1, padding=dilation) > 0
        model.config = replace(base_config)
        model.preserve_seeded_holes = fill != "black"
        closed, _ = M2SVideoInpainter._prepare_masks(model, mask)
        if fill == "gray":
            warped = warped.masked_fill(closed.unsqueeze(2), 0.5)
        elif fill == "background":
            warped = background_seed(warped, target_depth, closed)
        started = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            prediction = model._generate_spatial_tiles(left, warped, mask, frame_indices, None)
        array = to_rgb(prediction)
        predictions[name] = array
        result = {
            "seconds": time.monotonic() - started,
            "mask_fraction": float(mask.float().mean()),
            "extra_mask_radius_px": dilation,
            "hole_placeholder": fill,
            "attention_mask_preserved": True,
            "right_principal_point_offset_px": convergence_shift if name == "convergence" else 0,
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        }
        results[name] = result
        encode_rgb_video(
            array,
            source,
            args.output_dir / f"{name}_right.mp4",
            metadata,
            frame_count=25,
            copy_audio=False,
        )
        encode_rgb_video(
            (
                np.concatenate((left_frame, right_frame), axis=1)
                for left_frame, right_frame in zip(left_np, array, strict=True)
            ),
            source,
            args.output_dir / f"{name}_Full_SBS.mp4",
            VideoMetadata(2 * width, height, report["fps"], str(report["fps"])),
            frame_count=25,
            stereo_mode="left_right",
            copy_audio=False,
        )
        for offset in (0, 12, 20, 24):
            Image.fromarray(array[offset]).save(
                args.output_dir / f"{name}_{indices[offset]:06d}.png"
            )
        (args.output_dir / "variants.json").write_text(json.dumps(results, indent=2) + "\n")
        del warped, mask, target_depth, closed, prediction
        torch.cuda.empty_cache()

    def grid_frames():
        for frame in range(25):
            canvas = Image.new("RGB", (3 * 672, 2 * 410), "white")
            draw = ImageDraw.Draw(canvas)
            for position, (name, array) in enumerate(predictions.items()):
                col, row = position % 3, position // 3
                canvas.paste(
                    Image.fromarray(array[frame]).resize((672, 384)), (col * 672, row * 410 + 26)
                )
                draw.text((col * 672 + 8, row * 410 + 6), name, fill="black")
            yield np.asarray(canvas)

    encode_rgb_video(
        grid_frames(),
        source,
        args.output_dir / "comparison_2D.mp4",
        VideoMetadata(2016, 820, report["fps"], str(report["fps"])),
        frame_count=25,
        copy_audio=False,
    )
    for offset in (12, 20):
        canvas = Image.new("RGB", (3 * 500, 2 * 526), "white")
        draw = ImageDraw.Draw(canvas)
        for position, (name, array) in enumerate(predictions.items()):
            col, row = position % 3, position // 3
            crop = Image.fromarray(array[offset]).crop((760, 160, 1160, 560)).resize((500, 500))
            canvas.paste(crop, (col * 500, row * 526 + 26))
            draw.text((col * 500 + 8, row * 526 + 6), name, fill="black")
        canvas.save(args.output_dir / f"contour_comparison_{indices[offset]:06d}.jpg", quality=95)
    with args.reference_output.open("rb") as stream:
        reference_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    summary = {
        "reference": str(args.reference_output.resolve()),
        "reference_sha256": reference_hash,
        "frame_indices": indices,
        "fps": report["fps"],
        "baseline_m": baseline,
        "saved_warp_max_error_u8": warp_error,
        "seed": 17,
        "tile_size": 576,
        "limits": (
            "One 25-frame window; no production temporal-overlap blending. "
            "No true right-eye ground truth."
        ),
        "variants": results,
    }
    (args.output_dir / "experiment.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
