#!/usr/bin/env python3
"""Compare DepthDirector against an existing single-shot stereo run, reusing its depth."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from inpainter import InpaintMaskConfig
from inpainter.depthdirector import DepthDirectorConfig, render_and_complete, sha256, write_json
from inpainter.stage_export import export_stages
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
        default=Path.home() / ".local/share/video_depth_inpainter/depthdirector",
    )
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--window", type=int, default=81)
    parser.add_argument("--overlap", type=int, default=20)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20261028)
    parser.add_argument(
        "--prompt", default=DepthDirectorConfig.__dataclass_fields__["prompt"].default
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
        "reference_sha256": sha256(args.reference_report),
        "source_frame_range": [args.start_frame, stop],
        "output": str(args.output.resolve()),
    }
    binding_path = sequence / "comparison_source.json"
    if binding_path.exists() and json.loads(binding_path.read_text()) != binding:
        raise ValueError("Comparison work directory belongs to a different source or frame range.")
    write_json(binding_path, binding)
    for folder in ("image", "metric_depth"):
        (sequence / folder).mkdir(exist_ok=True)
        for local, index in enumerate(indices):
            source = (
                source_sequence / "image" / f"{index:06d}.png"
                if folder == "image"
                else Path(depth_spec["directory"]) / depth_spec["pattern"].format(index=index)
            )
            destination = sequence / folder / f"{local:06d}{source.suffix}"
            if not destination.exists():
                destination.symlink_to(source.resolve())
            elif destination.resolve() != source.resolve():
                raise ValueError(f"Unexpected existing input: {destination}")
    np.save(sequence / "K.npy", np.load(source_sequence / "K.npy")[indices])
    source_video = Path(reference["input"])
    metadata = probe_video(source_video)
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
    stereo, report = render_and_complete(
        sequence,
        sequence / "metric_depth",
        "{index:06d}.npy",
        [0, len(indices)],
        DepthDirectorConfig(
            model_root=args.model_root,
            width=args.width,
            window_size=args.window,
            overlap=args.overlap,
            steps=args.steps,
            seed=args.seed,
            prompt=args.prompt,
        ),
        baseline_m=reference["shot_baselines"][0]["selected_baseline_m"],
        # Preserve the already measured reference baseline instead of fitting a new
        # one to a shorter diagnostic excerpt. No geometry/post-warp changes.
        maximum_angle_deg=30,
        mask_config=InpaintMaskConfig(
            confidence_threshold=reference["renderer_confidence_threshold"],
            edge_uncertainty_radius_px=reference["renderer_uncertainty_band_px"],
            dilation_px=reference["renderer_mask_dilation_px"],
        ),
        device=torch.device("cuda:0"),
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
                    ("M2SVid right", previous),
                    ("DepthDirector right", right),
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
    report["comparison_video"] = str(comparison_path.resolve())
    report["input"] = str(source_video.resolve())
    write_json(args.output.with_suffix(".report.json"), report)
    print(f"DepthDirector SBS: {args.output}\nStages: {stages}\nComparison: {comparison_path}")


if __name__ == "__main__":
    main()
