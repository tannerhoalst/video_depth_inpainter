#!/usr/bin/env python3
"""Change only the final window's overlap conditioning in a retained SC2 run."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from inpainter.stereocrafter2 import file_sha256, load_installation, write_json
from inpainter.video_io import VideoMetadata, encode_rgb_video, encode_sbs, probe_video
from PIL import Image, ImageDraw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument(
        "--mode", choices=("known-context", "source-context", "remasked-context"), required=True
    )
    args = parser.parse_args()
    report = json.loads(args.reference_report.read_text())
    source = Path(report["stage_exports"]["raw_sequence"])
    config = report["config"]
    model_root = Path(config["model_root"])
    if len(report["windows"]) != 2:
        raise ValueError("This controlled probe expects exactly two temporal windows.")
    first_start, first_stop = report["windows"][0]
    start, stop = report["windows"][1]
    if first_start != 0 or stop != report["frame_count"] or not start < first_stop < stop:
        raise ValueError("Expected overlapping windows that cover one entire shot.")
    if args.work_dir.exists():
        raise FileExistsError("Choose a new work directory for each controlled probe.")
    args.work_dir.mkdir(parents=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    load_installation(model_root)
    sys.path[:0] = [str(model_root / "python"), str(model_root / "source")]
    worker_path = Path(__file__).parents[1] / "stereocrafter2_worker.py"
    spec = importlib.util.spec_from_file_location("stereocrafter2_context_worker", worker_path)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    torch.set_num_threads(8)
    device = torch.device("cuda:0")
    size = tuple(report["model_size"])
    native = tuple(report["output_size"])
    models = worker.load_models(model_root, device, config["memory_mode"])
    indices = list(range(start, stop))
    warp = worker.load_video(source, "warped_right", indices, size)
    mask = worker.load_video(source, "inpaint_mask", indices, size, mask=True)
    condition = warp * (1 - mask) + 0.5 * mask
    if args.mode != "source-context":
        previous = source / f"stereocrafter2/window_{first_start:06d}_{first_stop:06d}"
        for index in range(start, first_stop):
            with Image.open(previous / f"{index:06d}.png") as image:
                condition[0, :, index - start] = (
                    torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255
                )
        if args.mode == "known-context":
            mask[:, :, : first_stop - start] = 0
        else:
            # Keep generated context only where the original mask calls it known.
            # Masked RGB must stay neutral before VACE's inactive/reactive split.
            condition = condition * (1 - mask) + 0.5 * mask
    torch.manual_seed(config["seed"] + start)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    output = worker.infer_window(*models, condition, mask, config["steps"], device)
    inference_seconds = time.perf_counter() - started
    if output.shape != (1, 3, stop - start, size[1], size[0]) or not torch.isfinite(output).all():
        raise ValueError("Invalid prediction shape or nonfinite output.")
    frames = args.work_dir / "stereo_frames"
    generated = args.work_dir / "model_frames"
    frames.mkdir()
    generated.mkdir()
    for index in range(first_stop):
        (frames / f"{index:06d}.png").symlink_to(
            (source / "stereo_frames" / f"{index:06d}.png").resolve()
        )
    for index in range(start, stop):
        pixels = output[0, :, index - start].permute(1, 2, 0).mul(255).round().byte().numpy()
        right = Image.fromarray(pixels)
        right.save(generated / f"{index:06d}.png")
        if index >= first_stop:
            with Image.open(source / "image" / f"{index:06d}.png") as left:
                sbs = np.concatenate(
                    (
                        np.array(left.convert("RGB")),
                        np.array(right.resize(native, Image.Resampling.LANCZOS)),
                    ),
                    axis=1,
                )
            Image.fromarray(sbs).save(frames / f"{index:06d}.png")
    video = Path(report["input"])
    metadata = probe_video(video)
    encode_sbs(frames, video, args.output, metadata)

    def comparison():
        for index in range(stop):
            canvas = Image.new("RGB", (1344, 416))
            draw = ImageDraw.Draw(canvas)
            for column, (label, folder) in enumerate(
                (("Original SC2 right", source / "stereo_frames"), (f"SC2 {args.mode}", frames))
            ):
                with Image.open(folder / f"{index:06d}.png") as image:
                    right = image.crop((native[0], 0, native[0] * 2, native[1]))
                    canvas.paste(right.resize((672, 384)), (column * 672, 32))
                draw.text((column * 672 + 8, 8), label, fill="white")
            yield np.array(canvas)

    comparison_path = args.output.with_name(args.output.stem + "_comparison_2D.mp4")
    encode_rgb_video(
        comparison(),
        video,
        comparison_path,
        VideoMetadata(1344, 416, metadata.fps, metadata.frame_rate),
        frame_count=stop,
    )
    write_json(
        args.output.with_suffix(".report.json"),
        {
            "reference_report": str(args.reference_report.resolve()),
            "reference_sha256": file_sha256(args.reference_report),
            "mode": args.mode,
            "original_sequence": str(source),
            "stereo_frames": str(frames.resolve()),
            "model_frames": str(generated.resolve()),
            "tested_window": [start, stop],
            "changed_output_frames": [first_stop, stop],
            "seed": config["seed"] + start,
            "config": config,
            "inference_seconds": inference_seconds,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3,
            "output": str(args.output.resolve()),
            "comparison": str(comparison_path.resolve()),
        },
    )
    print(f"Context probe complete: {args.output}", flush=True)


if __name__ == "__main__":
    main()
