#!/usr/bin/env python3
"""Compare official metric Video Depth Anything with a saved stereo run.

This experiment reuses the source frames, intrinsics, renderer, and M2SVid settings.
It does not change the production depth backend or its defaults.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from inpainter.stage_export import export_stages
from inpainter.video_io import encode_sbs, probe_video
from temporal_depth.video_depth_anything import FrameBatchedEncoder as FrameBatchedEncoder
from temporal_depth.video_depth_anything import infer_metric_video_depth


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str) + "\n")
    temporary.replace(path)


def infer_depth(args, frames: list[Path], boundaries: list[int], fps: float, destination: Path):
    return infer_metric_video_depth(
        frames,
        boundaries,
        fps,
        destination,
        model_root=args.model_root,
        device=torch.device("cuda:0"),
        input_size=args.input_size,
        encoder_batch_size=args.encoder_batch_size,
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-output", required=True, type=Path)
    parser.add_argument("--release", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--model-root",
        type=Path,
        default=Path.home() / ".local/share/video_depth_inpainter/video-depth-anything",
    )
    parser.add_argument("--input-size", type=int, default=518)
    parser.add_argument("--encoder-batch-size", type=int, default=4)
    parser.add_argument("--depth-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.input_size < 14 or args.input_size % 14 or args.encoder_batch_size < 0:
        parser.error(
            "input-size must be a positive multiple of 14; batch size must be nonnegative."
        )
    if args.output.resolve() == args.reference_output.resolve():
        parser.error("The comparison must have its own output path.")
    return args


def main() -> None:
    args = parse_args()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    torch.set_num_threads(8)
    if not torch.cuda.is_available():
        raise RuntimeError("This experiment requires a CUDA GPU.")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import run_stereo_pipeline as stereo

    reference = json.loads(args.reference_output.with_suffix(".report.json").read_text())
    reference_sequence = Path(reference["stage_exports"]["raw_sequence"])
    source = Path(reference["input"])
    metadata = probe_video(source)
    frames = sorted((reference_sequence / "image").glob("*.png"))
    if len(frames) != reference["frame_count"]:
        raise ValueError("Reference frame cache is incomplete.")
    boundaries = reference["shot_boundaries"]
    baselines = {shot["selected_baseline_m"] for shot in reference["shot_baselines"]}
    if len(baselines) != 1:
        raise ValueError("This controlled comparison requires one reference camera separation.")
    baseline = baselines.pop()
    release = replace(stereo.ReleaseConfig.load(args.release), baseline_m=baseline)
    for key in (
        "inpainter_tile_size",
        "inpainter_tile_overlap",
        "inpainter_temporal_overlap",
        "right_composition_mode",
        "renderer_confidence_threshold",
        "renderer_uncertainty_band_px",
        "renderer_mask_dilation_px",
    ):
        if getattr(release, key) != reference["stage_identity"][key]:
            raise ValueError(f"Comparison changes reference rendering setting: {key}.")
    installation = json.loads((args.model_root / "installation.json").read_text())
    code_revision = subprocess.check_output(
        ["git", "-C", str(args.model_root), "rev-parse", "HEAD"], text=True
    ).strip()
    if code_revision != installation["code_revision"]:
        raise ValueError("Upstream code revision differs from the installation manifest.")
    stages = args.output.parent / f"{args.output.stem}_stages"
    sequence = stages / "raw/sequence"
    identity = {
        "schema_version": "metric-video-depth-comparison-v1",
        "source": str(source.resolve()),
        "source_sha256": sha256(source),
        "reference": str(args.reference_output.resolve()),
        "reference_sha256": sha256(args.reference_output),
        "intrinsics_sha256": sha256(reference_sequence / "K.npy"),
        "installation": installation,
        "input_size": args.input_size,
        "spatial_encoder_batch_size": args.encoder_batch_size,
        "temporal_window": 32,
        "temporal_overlap": 10,
        "depth_scale": 1.0,
        "baseline_m": baseline,
        "frame_count": len(frames),
        "fps": metadata.fps,
        "shot_boundaries": boundaries,
    }
    identity_path = args.output.parent / "experiment.json"
    if identity_path.exists():
        if not args.resume or json.loads(identity_path.read_text()) != identity:
            raise ValueError(
                "Use --resume with identical settings or choose a new output directory."
            )
    elif sequence.exists() or args.output.exists():
        raise FileExistsError("The experiment requires a new output directory.")
    write_json(identity_path, identity)
    sequence.mkdir(parents=True, exist_ok=True)
    image_dir = sequence / "image"
    if not image_dir.exists():
        image_dir.symlink_to(reference_sequence / "image", target_is_directory=True)
    np.save(sequence / "K.npy", np.load(reference_sequence / "K.npy"))
    depth_dir = sequence / "metric_depth"
    manifest_path = sequence / "video_depth_manifest.json"
    if args.resume and manifest_path.exists():
        depth_report = json.loads(manifest_path.read_text())
        for index in range(len(frames)):
            if not (depth_dir / f"{index:06d}.npy").exists():
                raise FileNotFoundError(f"Missing cached video depth frame {index}.")
    else:
        performance = infer_depth(args, frames, boundaries, metadata.fps, depth_dir)
        depth_report = {
            **identity,
            "method": "metric-video-depth-anything-large",
            "source": "official-metric-video-depth-anything",
            "temporal_processing": True,
            "flow_processing": False,
            "units": "metres",
            "axis": "optical-z",
            "performance": performance,
        }
        write_json(manifest_path, depth_report)
        print(json.dumps(performance, indent=2), flush=True)
    if args.depth_only:
        print(f"Metric video depth: {depth_dir}", flush=True)
        return
    release.validate_assets(require_inpainter=True)
    write_json(args.output.parent / "render_settings.json", asdict(release))
    stereo_frames, report = stereo._render_and_inpaint(
        sequence,
        release,
        boundaries,
        depth_dir,
        temporal_depth_report=depth_report,
        fps=metadata.fps,
        device=torch.device("cuda:0"),
        skip_inpaint=False,
        resume=args.resume,
        save_stages=True,
    )
    encode_sbs(stereo_frames, source, args.output, metadata)
    report["stage_exports"] = export_stages(
        sequence, depth_dir, "{index:06d}.npy", source, args.output, stages, metadata, len(frames)
    )
    report.update(
        input=str(source),
        output=str(args.output),
        frame_count=len(frames),
        shot_boundaries=boundaries,
        fps=metadata.fps,
        video_backend="pyav",
        temporal_depth=depth_report,
        reference_output=str(args.reference_output),
    )
    write_json(args.output.with_suffix(".report.json"), report)
    print(f"Stereo comparison: {args.output}", flush=True)


if __name__ == "__main__":
    main()
