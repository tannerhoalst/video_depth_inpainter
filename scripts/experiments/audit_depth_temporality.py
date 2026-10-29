#!/usr/bin/env python3
"""Compare depth changes on identical tracked background points in a portrait clip.

The background bands match the existing test_girl diagnostic. These are motion proxies,
not ground-truth depth or perceptual quality scores.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def sample(array, points):
    return cv2.remap(
        array.astype(np.float32),
        points[:, 0].astype(np.float32)[None],
        points[:, 1].astype(np.float32)[None],
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )[0]


def summarize(values):
    values = np.asarray(values)
    return {
        "median_abs_frame_median": float(np.median(np.abs(values))),
        "p95_abs_frame_median": float(np.quantile(np.abs(values), 0.95)),
        "maximum_abs_frame_median": float(np.max(np.abs(values))),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-report", type=Path, required=True)
    parser.add_argument("--candidate-depth-dir", type=Path, required=True)
    parser.add_argument("--candidate-baseline", type=float, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    reference = json.loads(args.reference_report.read_text())
    sequence = Path(reference["stage_exports"]["raw_sequence"])
    intrinsics = np.load(sequence / "K.npy")
    paths = sorted((sequence / "image").glob("*.png"))
    cv2.setNumThreads(4)
    original_baseline = reference["shot_baselines"][0]["selected_baseline_m"]
    models = {
        "depth_pro": (sequence / "depthpro", "mono_depth_{index:06d}.npy", original_baseline),
        "video_depth_anything": (
            args.candidate_depth_dir,
            "{index:06d}.npy",
            args.candidate_baseline,
        ),
    }

    def load_depths(index):
        return {
            name: np.load(directory / pattern.format(index=index))
            for name, (directory, pattern, _) in models.items()
        }

    previous = cv2.imread(str(paths[0]), cv2.IMREAD_GRAYSCALE)
    old_depths = load_depths(0)
    rows = []
    for index in range(1, len(paths)):
        current = cv2.imread(str(paths[index]), cv2.IMREAD_GRAYSCALE)
        new_depths = load_depths(index)
        select = np.zeros_like(previous)
        select[24:-24, 150:400] = 255
        select[24:-24, 1050:-24] = 255
        points = cv2.goodFeaturesToTrack(
            previous, maxCorners=500, qualityLevel=0.015, minDistance=10, mask=select
        )
        next_points, ok, error = cv2.calcOpticalFlowPyrLK(
            previous, current, points, None, winSize=(25, 25), maxLevel=3
        )
        back, back_ok, _ = cv2.calcOpticalFlowPyrLK(
            current, previous, next_points, None, winSize=(25, 25), maxLevel=3
        )
        valid = (
            ok[:, 0].astype(bool)
            & back_ok[:, 0].astype(bool)
            & (np.linalg.norm(back[:, 0] - points[:, 0], axis=1) < 1)
            & (error[:, 0] < 25)
        )
        points, next_points = points[valid, 0], next_points[valid, 0]
        row = {"frame": index, "seconds": index / reference["fps"], "tracks": len(points)}
        for name, (_, _, baseline) in models.items():
            old = sample(old_depths[name], points)
            new = sample(new_depths[name], next_points)
            dx = baseline * (intrinsics[index - 1, 0, 0] / old - intrinsics[index, 0, 0] / new)
            log_change = np.log(new / old)
            row[name] = {
                "added_horizontal_px": float(np.median(dx)),
                "median_absolute_point_change_px": float(np.median(np.abs(dx))),
                "relative_depth_change_percent": float(np.median(log_change) * 100),
                "median_absolute_relative_change_percent": float(
                    np.median(np.abs(log_change)) * 100
                ),
            }
        rows.append(row)
        previous, old_depths = current, new_depths

    summary = {}
    for name, (directory, pattern, baseline) in models.items():
        summary[name] = {
            "baseline_m": baseline,
            **{
                metric: summarize([row[name][metric] for row in rows])
                for metric in (
                    "added_horizontal_px",
                    "median_absolute_point_change_px",
                    "relative_depth_change_percent",
                    "median_absolute_relative_change_percent",
                )
            },
        }
        samples = np.stack(
            [
                np.load(directory / pattern.format(index=i))[::8, ::8]
                for i in range(0, len(paths), 4)
            ]
        )
        disparity = baseline * intrinsics[::4, 0, 0, None, None] / samples
        summary[name]["depth_q02_q25_q50_q75_q98_m"] = np.quantile(
            samples, [0.02, 0.25, 0.5, 0.75, 0.98]
        ).tolist()
        summary[name]["disparity_q02_q25_q50_q75_q98_px"] = np.quantile(
            disparity, [0.02, 0.25, 0.5, 0.75, 0.98]
        ).tolist()
    result = {
        "method": __doc__,
        "same_left_tracks_for_both_models": True,
        "depth_rescaling": "none",
        "relative_metric": (
            "log(new depth / old depth) on tracked points; invariant to global scale"
        ),
        "summary": summary,
        "frames": rows,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "depth_comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    for name, label in (
        ("depth_pro", "Depth Pro"),
        ("video_depth_anything", "Video Depth Anything"),
    ):
        for axis, metric in zip(
            axes, ("added_horizontal_px", "relative_depth_change_percent"), strict=True
        ):
            axis.plot([r["seconds"] for r in rows], [r[name][metric] for r in rows], label=label)
    axes[0].set_ylabel("Added horizontal px/frame")
    axes[1].set_ylabel("Tracked depth change (%/frame)")
    axes[1].set_xlabel("Time (seconds)")
    for axis in axes:
        axis.axhline(0, color="black", linewidth=0.5)
        axis.grid(alpha=0.2)
        axis.legend()
    fig.suptitle("Identical tracked background points; unchanged metric depth predictions")
    fig.tight_layout()
    fig.savefig(args.output_dir / "depth_comparison.png", dpi=150)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
