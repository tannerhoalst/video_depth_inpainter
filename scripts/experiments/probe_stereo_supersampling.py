#!/usr/bin/env python3
"""Isolate silhouette aliasing using a calibrated supersampled crop of the same warp."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from inpainter.stereocrafter2 import write_json
from inpainter.video_io import encode_rgb_video, probe_video
from torch.nn import functional as F
from warping.stereo_renderer import RectilinearStereoRenderer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--factor", type=int, default=4)
    args = parser.parse_args()
    if args.factor < 2:
        parser.error("Supersampling requires a factor >=2.")
    reference = json.loads(args.reference_report.read_text())
    sequence = Path(reference["stage_exports"]["raw_sequence"])
    spec = reference["stage_exports"]["metric_depth"]
    args.output_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(8)
    device = torch.device("cuda:0")
    renderer = RectilinearStereoRenderer().to(device)
    intrinsics = np.load(sequence / "K.npy")
    transform = torch.eye(4, device=device)
    transform[0, 3] = -reference["shot_baselines"][0]["selected_baseline_m"]
    x0, y0, x1, y1 = 190, 80, 690, 660
    start, stop = 24, 65
    original, refined = [], []
    torch.cuda.reset_peak_memory_stats()
    for index in range(start, stop):
        name = f"{index:06d}.png"
        rgb = cv2.cvtColor(cv2.imread(str(sequence / "image" / name)), cv2.COLOR_BGR2RGB)
        depth = np.load(Path(spec["directory"]) / spec["pattern"].format(index=index))
        left = torch.from_numpy(rgb[y0:y1, x0:x1].copy()).permute(2, 0, 1)[None].to(device)
        left = F.interpolate(left.float() / 255, scale_factor=args.factor, mode="nearest")
        depth = torch.from_numpy(depth[y0:y1, x0:x1].copy())[None, None].to(device)
        depth = F.interpolate(depth, scale_factor=args.factor, mode="nearest")
        k = torch.from_numpy(intrinsics[index].copy()).float().to(device)
        k[0, 2] -= x0
        k[1, 2] -= y0
        k[:2] *= args.factor
        k[:2, 2] += (args.factor - 1) / 2  # Preserve pixel-center calibration.
        with torch.inference_mode():
            rendered = renderer(left, depth, k, k, transform)
            reduced = F.avg_pool2d(rendered.right_warped, args.factor)
            rgb = reduced[0].permute(1, 2, 0).mul(255).round().byte().cpu().numpy()
        cv2.imwrite(str(args.output_dir / name), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        previous = cv2.imread(str(sequence / "warped_right" / name))[y0:y1, x0:x1]
        original.append(cv2.cvtColor(previous, cv2.COLOR_BGR2RGB))
        refined.append(rgb)
        del left, depth, rendered, reduced
    source = Path(reference["input"])

    def comparisons():
        for before, after in zip(original, refined):
            panels = []
            for label, frame in (
                ("Original warp", before),
                (f"{args.factor}x supersampled", after),
            ):
                frame = frame.copy()
                cv2.putText(frame, label, (8, 24), 0, 0.6, (255, 255, 255), 1)
                panels.append(frame)
            yield np.concatenate(panels, axis=1)

    encode_rgb_video(
        comparisons(),
        source,
        args.output_dir / "Arm_Warp_Comparison_2D.mp4",
        probe_video(source),
        frame_count=stop - start,
        copy_audio=False,
    )
    write_json(
        args.output_dir / "report.json",
        {
            "method": "experimental-nearest-source-supersampled-pinhole-warp",
            "reference_report": str(args.reference_report.resolve()),
            "factor": args.factor,
            "crop": [x0, y0, x1, y1],
            "frame_interval": [start, stop],
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "caveat": (
                "Warp-only crop diagnostic; missing background is not inpainted. No depth changes."
            ),
        },
    )


if __name__ == "__main__":
    main()
