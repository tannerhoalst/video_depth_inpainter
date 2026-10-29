#!/usr/bin/env python3
"""Measure changes in stereo registration on matched moving source features.

This diagnostic uses optical flow only for measurement, never for video generation.
It does not measure perceptual quality or synthesized content without correspondences.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from audit_depthdirector_geometry import track


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-report", type=Path, required=True)
    parser.add_argument("--candidate-report", type=Path, required=True)
    parser.add_argument("--candidate-label", default="stereocrafter2")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.candidate_label == "m2svid":
        parser.error("Candidate label must differ from the M2SVid reference.")
    cv2.setNumThreads(4)
    reference = json.loads(args.reference_report.read_text())
    candidate = json.loads(args.candidate_report.read_text())
    original = Path(reference["stage_exports"]["raw_sequence"])
    sequence = Path(candidate["stage_exports"]["raw_sequence"])
    start, stop = candidate["source_frame_range"]
    k = np.load(original / "K.npy")
    depth_spec = reference["stage_exports"]["metric_depth"]
    if len(reference["shot_baselines"]) != 1:
        raise ValueError("This diagnostic requires a single-shot comparison.")
    baseline = reference["shot_baselines"][0]["selected_baseline_m"]
    models = {"m2svid": (original, 0), args.candidate_label: (sequence, start)}
    rows, pooled = [], {name: [] for name in models}

    def inputs(index):
        left = cv2.imread(str(original / "image" / f"{index:06d}.png"), cv2.IMREAD_GRAYSCALE)
        depth = np.load(Path(depth_spec["directory"]) / depth_spec["pattern"].format(index=index))
        rights = {
            name: cv2.imread(
                str(path / "stereo_frames" / f"{index - offset:06d}.png"), cv2.IMREAD_GRAYSCALE
            )[:, left.shape[1] :]
            for name, (path, offset) in models.items()
        }
        return left, depth, rights

    previous = inputs(start)
    for index in range(start + 1, stop):
        current = inputs(index)
        points = cv2.goodFeaturesToTrack(previous[0], 600, 0.03, 15)
        if points is None:
            previous = current
            continue
        options = dict(winSize=(25, 25), maxLevel=4)
        moved, good, _ = cv2.calcOpticalFlowPyrLK(previous[0], current[0], points, None, **options)
        back, back_good, _ = cv2.calcOpticalFlowPyrLK(
            current[0], previous[0], moved, None, **options
        )
        valid = (
            good[:, 0].astype(bool)
            & back_good[:, 0].astype(bool)
            & (np.linalg.norm(back[:, 0] - points[:, 0], axis=1) < 1)
        )
        points, moved = points[:, 0], moved[:, 0]
        expected = []
        for time_index, frame, positions in (
            (index - 1, previous, points),
            (index, current, moved),
        ):
            height, width = frame[0].shape
            xy = np.rint(positions).astype(int)
            depth = frame[1][np.clip(xy[:, 1], 0, height - 1), np.clip(xy[:, 0], 0, width - 1)]
            disparity = -k[time_index, 0, 0] * baseline / depth
            valid &= (
                np.isfinite(disparity)
                & (positions[:, 0] + disparity > 25)
                & (positions[:, 0] < width - 25)
                & (positions[:, 1] > 25)
                & (positions[:, 1] < height - 25)
            )
            expected.append(disparity)
        points, moved = points[valid], moved[valid]
        expected = [values[valid] for values in expected]
        if not len(points):
            previous = current
            continue
        changes, shared_valid = {}, np.ones(len(points), dtype=bool)
        for name in models:
            before, valid_before = track(previous[0], previous[2][name], points, expected[0])
            after, valid_after = track(current[0], current[2][name], moved, expected[1])
            change = after - before
            change[:, 0] -= expected[1] - expected[0]
            changes[name] = change
            shared_valid &= valid_before & valid_after
        row = {"source_frame": index, "common_tracks": int(shared_valid.sum())}
        if shared_valid.any():
            for name, change in changes.items():
                values = np.abs(change[shared_valid])
                pooled[name].append(values)
                row[name] = {
                    "horizontal_change_median_px": float(np.median(values[:, 0])),
                    "vertical_change_median_px": float(np.median(values[:, 1])),
                }
            rows.append(row)
        previous = current
    summary = {}
    for name, batches in pooled.items():
        if not batches:
            continue
        values = np.concatenate(batches)
        summary[name] = {
            "common_track_observations": len(values),
            "horizontal_change_median_px": float(np.median(values[:, 0])),
            "vertical_change_median_px": float(np.median(values[:, 1])),
            "horizontal_change_p95_px": float(np.quantile(values[:, 0], 0.95)),
            "vertical_change_p95_px": float(np.quantile(values[:, 1], 0.95)),
        }
    report = {
        "reference_report": str(args.reference_report.resolve()),
        "candidate_report": str(args.candidate_report.resolve()),
        "summary": summary,
        "frames": rows,
        "method": "Adjacent-frame stereo residual changes on shared forward/backward-valid tracks.",
        "caveat": (
            "Estimated depth is not ground truth. Only trackable content is measured. "
            "This does not score generated holes, photometric flicker, or overall visual quality."
        ),
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
