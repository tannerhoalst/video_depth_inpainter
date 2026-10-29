#!/usr/bin/env python3
"""Compare StereoCrafter2 with retained inputs or an explicit replacement-depth experiment."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from inpainter.stage_export import export_stages
from inpainter.stereocrafter2 import StereoCrafter2Config, file_sha256, run_inpainting, write_json
from inpainter.video_io import VideoMetadata, encode_rgb_video, encode_sbs, probe_video
from PIL import Image, ImageDraw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument(
        "--model-root",
        type=Path,
        default=Path.home() / ".local/share/video_depth_inpainter/stereocrafter2",
    )
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--width", type=int, default=896)
    parser.add_argument("--window", type=int, default=81)
    parser.add_argument("--overlap", type=int, default=20)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261028)
    parser.add_argument("--repair-small-holes", action="store_true")
    parser.add_argument("--depth-directory", type=Path)
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument(
        "--memory-mode", choices=("bf16-offload", "fp8-storage"), default="bf16-offload"
    )
    args = parser.parse_args()
    reference = json.loads(args.reference_report.read_text())
    if len(reference["shot_baselines"]) != 1:
        raise ValueError("This controlled comparison requires a single-shot reference.")
    total = reference["frame_count"]
    if not 0 <= args.start_frame < total or args.max_frames < 0:
        raise ValueError("Invalid source frame range.")
    stop = min(total, args.start_frame + (args.max_frames or total))
    indices = list(range(args.start_frame, stop))
    source_sequence = Path(reference["stage_exports"]["raw_sequence"])
    depth_spec = reference["stage_exports"]["metric_depth"]
    sequence = args.work_dir.resolve() / "sequence"
    sequence.mkdir(parents=True, exist_ok=True)
    binding = {
        "reference_report": str(args.reference_report.resolve()),
        "reference_sha256": file_sha256(args.reference_report),
        "source_frame_range": [args.start_frame, stop],
        "output": str(args.output.resolve()),
    }
    if args.depth_directory:
        binding["depth_override"] = {
            "directory": str(args.depth_directory.resolve()),
            "sha256": {
                f"{index:06d}.npy": file_sha256(args.depth_directory / f"{index:06d}.npy")
                for index in indices
            },
        }
    binding_path = sequence / "comparison_source.json"
    if binding_path.exists() and json.loads(binding_path.read_text()) != binding:
        raise ValueError("Comparison work directory belongs to a different source or frame range.")
    write_json(binding_path, binding)
    folders = (
        ("image", "metric_depth")
        if args.depth_directory
        else ("image", "metric_depth", "warped_right", "inpaint_mask")
    )
    for folder in folders:
        (sequence / folder).mkdir(exist_ok=True)
        for local, index in enumerate(indices):
            source = (
                (
                    args.depth_directory / f"{index:06d}.npy"
                    if args.depth_directory
                    else Path(depth_spec["directory"]) / depth_spec["pattern"].format(index=index)
                )
                if folder == "metric_depth"
                else source_sequence / folder / f"{index:06d}.png"
            )
            if not source.is_file():
                raise FileNotFoundError(source)
            destination = sequence / folder / f"{local:06d}{source.suffix}"
            if args.depth_directory and folder == "metric_depth":
                if not destination.exists():
                    shutil.copy2(source, destination)
                elif file_sha256(destination) != file_sha256(source):
                    raise ValueError(f"Depth cache differs from bound experiment: {destination}")
                continue
            if not destination.exists():
                destination.symlink_to(source.resolve())
            elif destination.resolve() != source.resolve():
                raise ValueError(f"Unexpected existing input: {destination}")
    np.save(sequence / "K.npy", np.load(source_sequence / "K.npy")[indices])
    source_video = Path(reference["input"])
    metadata = probe_video(source_video)
    render_report = None
    if args.depth_directory:
        import torch

        sys.path.insert(0, str(Path(__file__).parents[1]))
        import run_stereo_pipeline as stereo

        torch.set_num_threads(8)
        release = replace(
            stereo.ReleaseConfig.load(
                Path(__file__).parents[2] / "configs/pipeline/stereocrafter2.yaml"
            ),
            baseline_m=reference["shot_baselines"][0]["selected_baseline_m"],
            # Hold physical camera separation fixed despite the bounded depth adjustment.
            maximum_angular_parallax_deg=3.0,
        )
        _, render_report = stereo._render_and_inpaint(
            sequence,
            release,
            [0, len(indices)],
            sequence / "metric_depth",
            temporal_depth_report={
                "method": "experimental-depth-override",
                **binding["depth_override"],
            },
            fps=metadata.fps,
            device=torch.device("cpu"),
            skip_inpaint=True,
            resume=True,
            save_stages=True,
            conditioning_only=True,
        )
    if args.render_only:
        print(f"Prepared renderer inputs: {sequence}", flush=True)
        return
    if args.start_frame != 0 or stop != total:
        source_video = sequence / "source_excerpt.mp4"

        def source_frames():
            for local in range(len(indices)):
                with Image.open(sequence / "image" / f"{local:06d}.png") as image:
                    yield np.asarray(image.convert("RGB"))

        encode_rgb_video(
            source_frames(),
            Path(reference["input"]),
            source_video,
            metadata,
            frame_count=len(indices),
            copy_audio=False,
        )
    stereo, report = run_inpainting(
        sequence,
        StereoCrafter2Config(
            model_root=args.model_root,
            width=args.width,
            window_size=args.window,
            overlap=args.overlap,
            steps=args.steps,
            seed=args.seed,
            memory_mode=args.memory_mode,
            repair_small_holes=args.repair_small_holes,
        ),
        [0, len(indices)],
        fps=metadata.fps,
        resume=True,
    )
    encode_sbs(stereo, source_video, args.output, metadata)
    stages = args.output.parent / f"{args.output.stem}_stages"
    report["stage_exports"] = export_stages(
        sequence,
        sequence / "metric_depth",
        "{index:06d}.npy",
        source_video,
        args.output,
        stages,
        metadata,
        len(indices),
    )
    preview_width = min(672, metadata.width)
    preview_height = round(metadata.height * preview_width / metadata.width / 2) * 2

    def comparison_frames():
        for local, index in enumerate(indices):
            with Image.open(stereo / f"{local:06d}.png") as image:
                left = image.crop((0, 0, metadata.width, metadata.height))
                right = image.crop((metadata.width, 0, metadata.width * 2, metadata.height))
            with Image.open(source_sequence / "stereo_frames" / f"{index:06d}.png") as image:
                previous = image.crop((metadata.width, 0, metadata.width * 2, metadata.height))
            canvas = Image.new("RGB", (preview_width * 3, preview_height + 32))
            draw = ImageDraw.Draw(canvas)
            for column, (label, frame) in enumerate(
                (
                    ("Original left", left),
                    ("Reference right", previous),
                    ("StereoCrafter2 right", right),
                )
            ):
                canvas.paste(
                    frame.resize((preview_width, preview_height), Image.Resampling.LANCZOS),
                    (column * preview_width, 32),
                )
                draw.text((column * preview_width + 12, 8), label, fill="white")
            yield np.asarray(canvas)

    comparison_path = args.output.parent / f"{args.output.stem}_comparison_2D.mp4"
    encode_rgb_video(
        comparison_frames(),
        source_video,
        comparison_path,
        VideoMetadata(preview_width * 3, preview_height + 32, metadata.fps, metadata.frame_rate),
        frame_count=len(indices),
    )
    report.update(binding)
    if args.depth_directory and (args.depth_directory / "report.json").is_file():
        report["depth_refinement"] = json.loads((args.depth_directory / "report.json").read_text())
    report["comparison_video"] = str(comparison_path.resolve())
    report["input"] = str(source_video.resolve())
    report["shot_baselines"] = (
        render_report["shot_baselines"] if render_report else reference["shot_baselines"]
    )
    report["geometry_policy"] = (
        "Experimental replacement depth; same renderer, source RGB, intrinsics and eye separation."
        if render_report
        else "Exact retained reference RGB warp and mask; no rerendering."
    )
    if render_report:
        report["render_report"] = render_report
    write_json(args.output.with_suffix(".report.json"), report)
    print(f"StereoCrafter2 SBS: {args.output}\nStages: {stages}\nComparison: {comparison_path}")


if __name__ == "__main__":
    main()
