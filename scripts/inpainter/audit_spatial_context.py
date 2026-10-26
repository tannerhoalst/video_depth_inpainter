#!/usr/bin/env python3
"""Reproduce cached stereo conditioning and compare M2SVid spatial context.

This is an offline experiment; it never changes production settings. Native variants
share exact input tensors and global-frame noise. Reduced-resolution variants share
one aspect-preserving resize and square replicate padding, then crop that padding.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import torch
from inpainter import (
    InpaintMaskConfig,
    M2SVideoConfig,
    M2SVideoInpainter,
    StereoVideoPipeline,
    blend_temporal_overlap,
    temporal_window_starts,
)
from PIL import Image
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from export_stereo_diagnostics import (  # noqa: E402
    _depth_to_rgb,
    _overview,
    _WarpOnly,
)

from warping import RectilinearStereoRenderer, RectilinearStereoRendererConfig  # noqa: E402


class AuditVideoWriter:
    """Use the installed PyAV codecs without depending on a system FFmpeg binary."""

    def __init__(self, path: Path, *, width: int, height: int, fps: float):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.container = av.open(str(path), mode="w", options={"movflags": "+faststart"})
        self.stream = self.container.add_stream(
            "libx264", rate=Fraction(str(fps)).limit_denominator()
        )
        self.stream.width = width + width % 2
        self.stream.height = height + height % 2
        self.stream.pix_fmt = "yuv420p"
        self.stream.options = {"crf": "18", "preset": "medium"}

    def write(self, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        if h % 2 or w % 2:
            frame = np.pad(frame, ((0, h % 2), (0, w % 2), (0, 0)), mode="edge")
        for packet in self.stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
            self.container.mux(packet)

    def close(self) -> None:
        try:
            for packet in self.stream.encode():
                self.container.mux(packet)
        finally:
            self.container.close()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB")).copy()


def video_tensor(array: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(array).permute(0, 3, 1, 2).cuda().half().div_(255)[None]


def tile_layout(height: int, width: int, tile_size: int, *, aligned: bool = False) -> dict:
    tile = max(64, min(tile_size, height, width) // 64 * 64)
    padded_h, padded_w = (height + 63) // 64 * 64, (width + 63) // 64 * 64
    starts = AlignedInpainter._axis_starts if aligned else M2SVideoInpainter._axis_starts
    ys, xs = starts(padded_h, tile, 64), starts(padded_w, tile, 64)
    return {"tile": tile, "y_starts": ys, "x_starts": xs, "count": len(ys) * len(xs)}


class AlignedInpainter(M2SVideoInpainter):
    """Experimental spatial-grid control, leaving the production implementation intact."""

    @staticmethod
    def _axis_starts(length: int, tile: int, overlap: int) -> list[int]:
        return [round(x / 8) * 8 for x in M2SVideoInpainter._axis_starts(length, tile, overlap)]


def prepare(args: argparse.Namespace) -> None:
    sequence = args.work / "sequence"
    report = json.loads(args.report.read_text())
    cached_report = json.loads((sequence / "stereo_render_report.json").read_text())
    if cached_report["stage_identity"] != report["stage_identity"]:
        raise ValueError("Cached frames and requested report have different stage identities.")
    if report.get("right_composition_mode") != "generated-full":
        raise ValueError("Use a verified current generated-full baseline for this audit.")
    if report["temporal_depth"]["method"] != "raw-depth":
        raise ValueError("This experiment locks raw-depth conditioning.")
    stop = args.start + args.frames
    shot = next(
        s for s in report["shot_baselines"] if s["shot_start"] <= args.start < s["shot_stop"]
    )
    if stop > shot["shot_stop"]:
        raise ValueError("An audit clip must stay inside a single shot.")
    indices = np.arange(args.start, stop)
    left = np.stack([load_rgb(sequence / "image" / f"{i:06d}.png") for i in indices])
    height, width = left.shape[1:3]
    reference = np.stack(
        [load_rgb(sequence / "stereo_frames" / f"{i:06d}.png")[:, width:] for i in indices]
    )
    depth = np.stack(
        [np.load(sequence / "depthpro" / f"mono_depth_{i:06d}.npy") for i in indices]
    ).astype(np.float32)
    intrinsics = np.load(sequence / "K.npy")[indices].astype(np.float32)
    mask_config = InpaintMaskConfig(
        confidence_threshold=report["renderer_confidence_threshold"],
        edge_uncertainty_radius_px=report["renderer_uncertainty_band_px"],
        dilation_px=report["renderer_mask_dilation_px"],
    )
    pipeline = StereoVideoPipeline(
        RectilinearStereoRenderer(RectilinearStereoRendererConfig()),
        _WarpOnly(),
        mask_config,
    ).cuda()
    transform = torch.eye(4, device="cuda")
    transform[0, 3] = -shot["selected_baseline_m"]
    warps, masks = [], []
    for offset in range(0, len(indices), 4):
        sl = slice(offset, offset + 4)
        with torch.inference_mode():
            out = pipeline(
                video_tensor(left[sl]),
                torch.from_numpy(depth[sl]).cuda()[None],
                torch.from_numpy(intrinsics[sl]).cuda()[None],
                torch.from_numpy(intrinsics[sl]).cuda()[None],
                transform,
            )
        warps.append(out.warped_right[0].cpu().numpy())
        masks.append(out.inpaint_mask[0].cpu().numpy())
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.cache,
        left=left,
        depth=depth,
        K=intrinsics,
        warped=np.concatenate(warps),
        mask=np.concatenate(masks),
        reference=reference,
        indices=indices,
    )
    metadata = {
        "source_report": str(args.report.resolve()),
        "source_report_sha256": sha256(args.report),
        "cache_sha256": sha256(args.cache),
        "work": str(args.work.resolve()),
        "start": args.start,
        "stop": stop,
        "fps": report["fps"],
        "baseline_m": shot["selected_baseline_m"],
        "width": width,
        "height": height,
        "stage_identity": report["stage_identity"],
        "source_window_starts": [
            shot["shot_start"] + x
            for x in temporal_window_starts(
                shot["shot_stop"] - shot["shot_start"], 25, report["inpainter_temporal_overlap"]
            )
        ],
        "source_tile_layout": tile_layout(
            height, width, report["stage_identity"]["inpainter_tile_size"]
        ),
    }
    write_json(args.cache.with_suffix(".json"), metadata)
    print(json.dumps(metadata), flush=True)


def resize_conditioning(left, warped, mask, size: int):
    """Resize once, conservatively retain holes, and pad identically for both controls."""
    height, width = left.shape[-2:]
    out_h, out_w = (
        round(height * size / max(height, width)),
        round(width * size / max(height, width)),
    )
    shape = (out_h, out_w)
    left = F.interpolate(
        left[0].float(), size=shape, mode="bilinear", align_corners=False, antialias=True
    ).half()[None]
    warped = F.interpolate(
        warped[0].float(), size=shape, mode="bilinear", align_corners=False, antialias=True
    ).half()[None]
    mask = F.adaptive_max_pool2d(mask.float(), shape) > 0
    pad = (0, size - out_w, 0, size - out_h)
    left = F.pad(left[0], pad, mode="replicate")[None]
    warped = F.pad(warped[0], pad, mode="replicate")[None]
    mask = F.pad(mask.float(), pad, mode="replicate") > 0.5
    return left, warped, mask, shape


def pad_conditioning_to_tile(left, warped, mask, tile: int):
    """Expand only undersized dimensions so the requested native tile is actually used."""
    height, width = left.shape[-2:]
    padding = (0, max(0, tile - width), 0, max(0, tile - height))
    if not any(padding):
        return left, warped, mask

    def pad_video(value):
        batch, time, channels, height, width = value.shape
        padded = F.pad(value.reshape(-1, channels, height, width), padding, mode="replicate")
        return padded.reshape(batch, time, channels, *padded.shape[-2:])

    return (
        pad_video(left),
        pad_video(warped),
        F.pad(mask.float(), padding, mode="replicate") > 0.5,
    )


def generate(args: argparse.Namespace) -> None:
    config = M2SVideoConfig(
        tile_size=args.tile, tile_overlap=64, temporal_overlap=args.temporal_overlap
    )
    metadata = json.loads(args.cache.with_suffix(".json").read_text())
    if sha256(args.cache) != metadata["cache_sha256"]:
        raise ValueError("Conditioning cache changed since preparation.")
    with np.load(args.cache) as data:
        left = video_tensor(data["left"])
        warped = torch.from_numpy(data["warped"]).cuda()[None]
        mask = torch.from_numpy(data["mask"]).cuda()[None]
        indices = torch.from_numpy(data["indices"]).cuda()[None]
    shape = tuple(left.shape[-2:])
    if args.low_resolution:
        left, warped, mask, shape = resize_conditioning(left, warped, mask, args.low_resolution)
    if args.pad_to_tile:
        left, warped, mask = pad_conditioning_to_tile(left, warped, mask, args.tile)
    cls = AlignedInpainter if args.aligned else M2SVideoInpainter
    progress_start = time.monotonic()

    def progress(event, index, total, required):
        if event == "complete":
            print(
                f"tile {index}/{total}; elapsed {time.monotonic() - progress_start:.1f}s",
                flush=True,
            )

    inpainter = cls(config, progress_callback=progress)
    starts = temporal_window_starts(
        left.shape[1], config.frames_per_window, config.temporal_overlap
    )
    result = {
        "cache_sha256": metadata["cache_sha256"],
        "tile_size": args.tile,
        "low_resolution": args.low_resolution,
        "aligned": args.aligned,
        "pad_to_tile": args.pad_to_tile,
        "model_input_shape": list(left.shape[-2:]),
        "layout": tile_layout(*left.shape[-2:], args.tile, aligned=args.aligned),
        "window_starts": [int(indices[0, x]) for x in starts],
        "seed": config.seed,
        "dtype": str(config.dtype),
        "frames_per_window": config.frames_per_window,
        "overlap": config.temporal_overlap,
        "allocator_config": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
        "mask_closing_kernel": config.mask_closing_kernel,
        "mask_dilation_kernel": config.mask_dilation_kernel,
        "composition": "generated-full",
        "crop_shape": shape,
        "checkpoint_sha256": sha256(config.checkpoint),
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
        "edge_evaluation_exclusion_frames": 12,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    predictions, disagreement = [], []
    torch.cuda.reset_peak_memory_stats()
    try:
        with torch.inference_mode():
            for number, start in enumerate(starts, 1):
                stop = min(start + config.frames_per_window, left.shape[1])
                prediction = inpainter._generate_spatial_tiles(
                    left[:, start:stop],
                    warped[:, start:stop],
                    mask[:, start:stop],
                    indices[:, start:stop],
                    None,
                )
                predictions.append(prediction.cpu())
                # Inspect competing predictions of the same reported event before blending.
                for frame in (206, 210, 214, 218, 222, 226):
                    relative = frame - int(indices[0, start])
                    if 0 <= relative < stop - start:
                        view = prediction[0, relative, :, : shape[0], : shape[1]]
                        rgb = view.float().clamp(0, 1).mul(255).byte().permute(1, 2, 0)
                        name = f"window_{int(indices[0, start]):06d}_frame_{frame:06d}.png"
                        Image.fromarray(rgb.cpu().numpy()).save(args.output / name)
                print(f"window {number}/{len(starts)} complete", flush=True)
        fused = predictions[0].clone()
        for number, prediction in enumerate(predictions[1:], 1):
            start = starts[number]
            overlap = fused.shape[1] - start
            delta = (fused[:, start:].float() - prediction[:, :overlap].float()).abs().mean(2)
            disagreement.append(
                {
                    "start": int(indices[0, start]),
                    "frames": overlap,
                    "mean_absolute_difference": float(delta[..., : shape[0], : shape[1]].mean()),
                    "per_frame_mean": delta[..., : shape[0], : shape[1]].mean((-1, -2))[0].tolist(),
                }
            )
            ones = torch.ones_like(delta, dtype=torch.bool)
            prefix = blend_temporal_overlap(fused[:, start:], prediction[:, :overlap], ones, ones)
            fused = torch.cat((fused[:, :start], prefix, prediction[:, overlap:]), dim=1)
        right = fused[0, :, :, : shape[0], : shape[1]].float().clamp(0, 1)
        right_u8 = right.mul(255).byte().permute(0, 2, 3, 1).numpy()
        np.savez_compressed(args.output / "prediction.npz", right=right_u8)
        result.update(status="complete", overlap_disagreement=disagreement)
        result.update(
            seconds=time.monotonic() - progress_start,
            peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        )
        write_json(args.output / "run.json", result)
        writer = AuditVideoWriter(
            args.output / "right.mp4",
            width=shape[1],
            height=shape[0],
            fps=metadata["fps"],
        )
        try:
            for frame in right_u8:
                writer.write(frame)
        finally:
            writer.close()
        result.update(status="complete", overlap_disagreement=disagreement)
    except torch.OutOfMemoryError as error:
        result.update(status="out_of_memory", error=str(error))
    result.update(
        seconds=time.monotonic() - progress_start,
        peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
    )
    write_json(args.output / "run.json", result)
    print(json.dumps(result), flush=True)


def overview(args: argparse.Namespace) -> None:
    metadata = json.loads(args.cache.with_suffix(".json").read_text())
    with np.load(args.cache) as data:
        left, depth, warped, mask, right, indices = (
            data[k] for k in ("left", "depth", "warped", "mask", "reference", "indices")
        )
    near, far = np.quantile(depth[depth > 0], [0.02, 0.98])
    layout = metadata["source_tile_layout"]
    edges_x = sorted(
        {
            x
            for start in layout["x_starts"]
            for x in (start, start + layout["tile"])
            if 0 < x < left.shape[2]
        }
    )
    edges_y = sorted(
        {
            y
            for start in layout["y_starts"]
            for y in (start, start + layout["tile"])
            if 0 < y < left.shape[1]
        }
    )
    panel_w = 480 if left.shape[2] >= left.shape[1] else 270
    panel_h = round(panel_w * left.shape[1] / left.shape[2] / 2) * 2
    args.output.mkdir(parents=True, exist_ok=True)
    writer = AuditVideoWriter(
        args.output / "stages.mp4",
        width=panel_w * 3,
        height=panel_h * 2,
        fps=metadata["fps"],
    )
    try:
        for offset, index in enumerate(indices):
            grid = right[offset].copy()
            grid[:, edges_x] = (255, 200, 0)
            grid[edges_y] = (255, 200, 0)
            active = [s for s in metadata["source_window_starts"] if s <= index < s + 25]
            mask_rgb = np.zeros_like(left[offset])
            mask_rgb[mask[offset]] = (255, 0, 255)
            frame = _overview(
                [
                    (f"LEFT | frame {index} | {index / metadata['fps']:.2f}s", left[offset]),
                    (
                        "METRIC DEPTH | fixed inverse-depth scale",
                        _depth_to_rgb(depth[offset], near_m=near, far_m=far),
                    ),
                    (
                        "WARP | before M2SVid",
                        (warped[offset].transpose(1, 2, 0).clip(0, 1) * 255).astype(np.uint8),
                    ),
                    ("EDIT MASK", mask_rgb),
                    ("PRODUCTION RIGHT", right[offset]),
                    (f"TILE EDGES | active windows {active}", grid),
                ],
                panel_width=panel_w,
                panel_height=panel_h,
            )
            writer.write(frame)
            if offset % 13 == 0:
                Image.fromarray(frame).save(args.output / f"stages_{index:06d}.jpg")
    finally:
        writer.close()


def sweep(args: argparse.Namespace) -> None:
    """Isolate GPU allocation failures and preserve each completed experimental result."""
    variants = {
        "native320": (320, 0, False),
        "native384": (384, 0, False),
        "native512": (512, 0, False),
        "aligned320": (320, 0, True),
        "low384_tiled320": (320, 384, False),
        "low384_whole384": (384, 384, False),
    }
    cache_identity = json.loads(args.cache.with_suffix(".json").read_text())["cache_sha256"]

    def measure(output: Path | None) -> None:
        destination = (
            args.output / "baseline_metrics.json" if output is None else output / "metrics.json"
        )
        command = [
            sys.executable,
            str(Path(__file__).with_name("measure_context_audit.py")),
            "--cache",
            str(args.cache),
            "--output",
            str(destination),
        ]
        if output is not None:
            command.extend(("--variant", str(output)))
        subprocess.run(command, check=True)

    if args.measure:
        measure(None)
    for name in args.variants:
        tile, low, aligned = variants[name]
        output = args.output / name
        report = output / "run.json"
        if report.exists():
            saved = json.loads(report.read_text())
            if (
                saved["cache_sha256"] == cache_identity
                and saved["tile_size"] == tile
                and saved["low_resolution"] == low
                and saved["aligned"] == aligned
                and saved["overlap"] == args.temporal_overlap
                and not saved.get("pad_to_tile", False)
                and saved["status"] == "complete"
            ):
                print(f"Reuse verified {name}", flush=True)
                if args.measure:
                    measure(output)
                continue
            raise ValueError(f"Existing variant identity differs or is incomplete: {output}")
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "generate",
            "--cache",
            str(args.cache),
            "--output",
            str(output),
            "--tile",
            str(tile),
            "--low-resolution",
            str(low),
            "--temporal-overlap",
            str(args.temporal_overlap),
        ]
        if aligned:
            command.append("--aligned")
        output.mkdir(parents=True, exist_ok=True)
        print(f"Starting {name}", flush=True)
        with (output / "inference.log").open("w") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        print(f"Finished {name}: {json.loads(report.read_text())['status']}", flush=True)
        if args.measure and json.loads(report.read_text())["status"] == "complete":
            measure(output)


def extract(args: argparse.Namespace) -> None:
    metadata = json.loads(args.cache.with_suffix(".json").read_text())
    if sha256(args.cache) != metadata["cache_sha256"]:
        raise ValueError("Source cache identity mismatch.")
    first = args.start - metadata["start"]
    last = first + args.frames
    if first < 0 or last > metadata["stop"] - metadata["start"]:
        raise ValueError("Requested interval is outside the source cache.")
    with np.load(args.cache) as data:
        arrays = {name: data[name][first:last] for name in data.files}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **arrays)
    metadata.update(
        start=args.start,
        stop=args.start + args.frames,
        parent_cache_sha256=metadata["cache_sha256"],
        cache_sha256=sha256(args.output),
    )
    write_json(args.output.with_suffix(".json"), metadata)
    print(f"Extracted frames {metadata['start']}:{metadata['stop']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "generate", "overview", "sweep", "extract"))
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--start", type=int, default=26)
    parser.add_argument("--frames", type=int, default=77)
    parser.add_argument("--tile", type=int, default=320)
    parser.add_argument(
        "--temporal-overlap",
        type=int,
        choices=range(25),
        default=12,
        help="Shared frames between successive 25-frame windows (default: 12).",
    )
    parser.add_argument("--low-resolution", type=int, default=0)
    parser.add_argument("--aligned", action="store_true")
    parser.add_argument(
        "--pad-to-tile",
        action="store_true",
        help="Pad narrow frames to the requested tile size; crop padding after inference.",
    )
    parser.add_argument("--measure", action="store_true")
    parser.add_argument(
        "--variants",
        nargs="+",
        default=[
            "native320",
            "native384",
            "native512",
            "aligned320",
            "low384_tiled320",
            "low384_whole384",
        ],
        choices=(
            "native320",
            "native384",
            "native512",
            "aligned320",
            "low384_tiled320",
            "low384_whole384",
        ),
    )
    args = parser.parse_args()
    if args.mode == "prepare" and (args.work is None or args.report is None):
        parser.error("prepare requires --work and --report")
    if args.mode != "prepare" and args.output is None:
        parser.error("generate and overview require --output")
    if args.frames < 2 or args.start < 0:
        parser.error("require at least two frames and a nonnegative start")
    if args.low_resolution and (args.low_resolution < 64 or args.low_resolution % 64):
        parser.error("low-resolution must be a positive multiple of 64")
    torch.set_num_threads(4)
    {
        "prepare": prepare,
        "generate": generate,
        "overview": overview,
        "sweep": sweep,
        "extract": extract,
    }[args.mode](args)


if __name__ == "__main__":
    main()
