#!/usr/bin/env python3
"""Measure a higher-resolution VDA pass without changing the production depth cache."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from inpainter.stereocrafter2 import file_sha256, write_json
from temporal_depth.video_depth_anything import (
    DEFAULT_MODEL_ROOT,
    infer_metric_video_depth,
    load_installation,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument("--input-size", type=int, default=770)
    args = parser.parse_args()
    if args.input_size < 14 or args.input_size % 14:
        parser.error("Input size must be a positive multiple of the model's 14px patch size.")
    reference = json.loads(args.reference_report.read_text())
    if len(reference["shot_baselines"]) != 1:
        raise ValueError("This controlled diagnostic expects a single-shot reference.")
    sequence = Path(reference["stage_exports"]["raw_sequence"])
    frames = [sequence / "image" / f"{index:06d}.png" for index in range(reference["frame_count"])]
    args.output_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(8)
    performance = infer_metric_video_depth(
        frames,
        [0, len(frames)],
        reference["fps"],
        args.output_dir,
        model_root=args.model_root,
        device=torch.device("cuda:0"),
        input_size=args.input_size,
    )
    report = {
        "method": "experimental-video-depth-resolution",
        "reference_report": str(args.reference_report.resolve()),
        "reference_sha256": file_sha256(args.reference_report),
        "installation": load_installation(args.model_root),
        "input_size": args.input_size,
        "encoder_batch_size": 4,
        "frame_count": len(frames),
        "fps": reference["fps"],
        "performance": performance,
        "units": "metres",
        "axis": "optical-z",
        "output_sha256": {
            f"{index:06d}.npy": file_sha256(args.output_dir / f"{index:06d}.npy")
            for index in range(len(frames))
        },
    }
    write_json(args.output_dir / "report.json", report)
    print(json.dumps(performance, indent=2))


if __name__ == "__main__":
    main()
