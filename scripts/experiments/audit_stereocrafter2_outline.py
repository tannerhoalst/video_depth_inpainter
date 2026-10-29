#!/usr/bin/env python3
"""Compare the measured portrait-arm silhouette on synchronized retained frames.

This source-guided edge diagnostic is specific to the reported portrait failure.
It is not a segmentation model or a general perceptual quality score.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from inpainter.stereocrafter2 import file_sha256, write_json
from inpainter.video_io import encode_rgb_video, probe_video


def strongest_edge(gradient, rows, anchors, radius):
    return np.array(
        [
            x - radius + np.argmax(gradient[y, x - radius : x + radius + 1])
            for y, x in zip(rows, np.rint(anchors).astype(int))
        ],
        dtype=np.float32,
    )


def image_gradient(gray):
    return np.diff(cv2.GaussianBlur(gray.astype(np.float32), (5, 3), 0.8), axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-report", type=Path, required=True)
    parser.add_argument("--candidate-sequence", type=Path, required=True)
    parser.add_argument("--candidate-label", default="candidate")
    parser.add_argument("--stage", choices=("completed", "warp"), default="completed")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--start-frame", type=int, default=24)
    parser.add_argument("--stop-frame", type=int, default=65)
    parser.add_argument("--roi", type=int, nargs=4, default=[780, 180, 1100, 420])
    parser.add_argument(
        "--foreground-side",
        choices=("left", "right"),
        default="left",
        help="Side of the traced outline occupied by the foreground body.",
    )
    args = parser.parse_args()
    reference = json.loads(args.reference_report.read_text())
    sequence = Path(reference["stage_exports"]["raw_sequence"])
    width, height = reference["output_size"]
    x0, y0, x1, y1 = args.roi
    if not (0 <= args.start_frame < args.stop_frame <= reference["frame_count"]):
        parser.error("Frame interval must lie inside the reference clip.")
    if not (20 < x0 < x1 < width - 20 and 0 <= y0 < y1 <= height):
        parser.error("ROI must be inside the reference frame, away from its horizontal borders.")
    if args.candidate_label in {"source", "reference", "depth_projection", "mask_boundary"}:
        parser.error("Candidate label conflicts with a reference label.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(4)
    intrinsics = np.load(sequence / "K.npy")
    baseline = reference["shot_baselines"][0]["selected_baseline_m"]
    spec = reference["stage_exports"]["metric_depth"]
    rows = np.arange(y0, y1)
    folders = {"reference": sequence, args.candidate_label: args.candidate_sequence}
    mask_labels = ("mask_boundary",) if args.foreground_side == "left" else ()
    warp_labels = tuple(f"{label}_warp" for label in folders)
    curves = {
        label: [] for label in ("source", "depth_projection", *mask_labels, *folders, *warp_labels)
    }
    for index in range(args.start_frame, args.stop_frame):
        name = f"{index:06d}.png"
        left = cv2.imread(str(sequence / "image" / name), cv2.IMREAD_GRAYSCALE)
        depth = np.load(Path(spec["directory"]) / spec["pattern"].format(index=index))
        mask = cv2.imread(str(sequence / "inpaint_mask" / name), cv2.IMREAD_GRAYSCALE)
        polarity = 1 if args.foreground_side == "left" else -1
        anchor = x0 + np.argmax(polarity * np.diff(depth, axis=1)[rows, x0:x1], axis=1)
        source = strongest_edge(image_gradient(left), rows, anchor, 8)
        source_x = source.astype(int)
        # Sample inside the foreground, clear of the mixed-depth silhouette fringe.
        offset = (-14, -5) if args.foreground_side == "left" else (6, 15)
        foreground = np.array(
            [np.median(depth[y, x + offset[0] : x + offset[1]]) for y, x in zip(rows, source_x)]
        )
        projected = source - intrinsics[index, 0, 0] * baseline / foreground
        if np.any(projected < 20) or np.any(projected > width - 20):
            raise ValueError("Projected outline leaves the measurable frame region.")
        traced = {"source": source, "depth_projection": projected}
        if mask_labels:
            traced["mask_boundary"] = np.array(
                [
                    x - 12 + np.argmax(mask[y, x - 12 : x + 20] > 0)
                    for y, x in zip(rows, np.rint(projected).astype(int))
                ]
            )
        for label, folder in folders.items():
            image_folder = "stereo_frames" if args.stage == "completed" else "warped_right"
            stereo = cv2.imread(str(folder / image_folder / name), cv2.IMREAD_GRAYSCALE)
            expected_width = width * (2 if args.stage == "completed" else 1)
            if stereo is None or stereo.shape != (height, expected_width):
                raise ValueError(f"Missing or invalid stereo frame: {folder / name}")
            right = stereo[:, width:] if args.stage == "completed" else stereo
            traced[label] = strongest_edge(image_gradient(right), rows, projected, 18)
            warp = cv2.imread(str(folder / "warped_right" / name), cv2.IMREAD_GRAYSCALE)
            traced[f"{label}_warp"] = strongest_edge(image_gradient(warp), rows, projected, 18)
        for label, curve in traced.items():
            curves[label].append(curve.tolist())

    source = np.array(curves["source"], dtype=np.float32)
    summary = {}
    for label, values in curves.items():
        if label == "source":
            continue
        displacement = np.array(values, dtype=np.float32) - source
        ripple = displacement - cv2.GaussianBlur(displacement, (0, 1), 10)
        summary[label] = {
            "outline_ripple_median_px": float(np.median(np.abs(ripple))),
            "outline_ripple_p95_px": float(np.quantile(np.abs(ripple), 0.95)),
            "temporal_ripple_change_p95_px": float(
                np.quantile(np.abs(np.diff(ripple, axis=0)), 0.95)
            ),
        }
    write_json(
        args.output_dir / "outline_audit.json",
        {
            "reference_report": str(args.reference_report.resolve()),
            "reference_sha256": file_sha256(args.reference_report),
            "candidate_sequence": str(args.candidate_sequence.resolve()),
            "frame_interval": [args.start_frame, args.stop_frame],
            "roi": args.roi,
            "foreground_side": args.foreground_side,
            "stage": args.stage,
            "method": "Luminance-gradient outline; subtract source shape and 10px vertical blur.",
            "caveat": (
                "Heuristic silhouette localization; hair, highlights and edge mismatches can "
                "affect these numbers. Estimated depth is not ground truth. Inspect the video."
            ),
            "summary": summary,
            "curves": curves,
        },
    )
    print(json.dumps(summary, indent=2), flush=True)
    source_video = Path(reference["input"])
    metadata = probe_video(source_video)

    def comparison():
        for index in range(args.start_frame, args.stop_frame):
            panels = []
            for label, folder in folders.items():
                image_folder = "stereo_frames" if args.stage == "completed" else "warped_right"
                stereo = cv2.imread(str(folder / image_folder / f"{index:06d}.png"))
                offset = width if args.stage == "completed" else 0
                crop = stereo[80:660, offset + x0 - 100 : offset + x1 + 50].copy()
                cv2.putText(crop, label, (8, 24), 0, 0.6, (0, 0, 0), 3)
                cv2.putText(crop, label, (8, 24), 0, 0.6, (255, 255, 255), 1)
                panels.append(crop)
            yield cv2.cvtColor(np.concatenate(panels, axis=1), cv2.COLOR_BGR2RGB)

    encode_rgb_video(
        comparison(),
        source_video,
        args.output_dir / "Arm_Outline_Comparison_2D.mp4",
        metadata,
        frame_count=args.stop_frame - args.start_frame,
        copy_audio=False,
    )


if __name__ == "__main__":
    main()
