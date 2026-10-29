#!/usr/bin/env python3
"""Measure tracked-feature disparity against the retained calibrated stereo render.

This is a diagnostic correspondence test, not ground-truth depth or a VR-quality score.
Both methods are evaluated on the same forward/backward-consistent feature tracks.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def track(left, right, points, expected):
    initial = points.copy()
    initial[:, 0] += expected
    options = dict(winSize=(25, 25), maxLevel=4, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    target, good, _ = cv2.calcOpticalFlowPyrLK(
        left, right, points[:, None], initial[:, None].copy(), **options
    )
    back, back_good, _ = cv2.calcOpticalFlowPyrLK(
        right, left, target, points[:, None].copy(), **options
    )
    valid = (
        good[:, 0].astype(bool)
        & back_good[:, 0].astype(bool)
        & (np.linalg.norm(back[:, 0] - points, axis=1) < 1.5)
    )
    return target[:, 0] - points, valid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-report", type=Path, required=True)
    parser.add_argument("--candidate-report", type=Path, required=True)
    parser.add_argument("--candidate-label", default="depthdirector")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.candidate_label == "m2svid":
        parser.error("Candidate label must differ from the M2SVid reference.")
    reference = json.loads(args.reference_report.read_text())
    candidate = json.loads(args.candidate_report.read_text())
    original = Path(reference["stage_exports"]["raw_sequence"])
    sequence = Path(candidate["stage_exports"]["raw_sequence"])
    start, stop = candidate["source_frame_range"]
    k = np.load(original / "K.npy")
    depth_spec = reference["stage_exports"]["metric_depth"]
    baseline = reference["shot_baselines"][0]["selected_baseline_m"]
    records, pooled = [], {name: [] for name in ("m2svid", args.candidate_label)}
    samples = set(range(start, stop, 8)) | {start, stop - 1}
    for window_start, window_stop in candidate["windows"]:
        for boundary in (window_start, window_stop):
            samples.update(
                i for i in range(start + boundary - 2, start + boundary + 3) if start <= i < stop
            )
    for index in sorted(samples):
        left = cv2.imread(str(original / "image" / f"{index:06d}.png"), cv2.IMREAD_GRAYSCALE)
        depth = np.load(Path(depth_spec["directory"]) / depth_spec["pattern"].format(index=index))
        corners = cv2.goodFeaturesToTrack(left, 600, 0.03, 15)
        if corners is None:
            continue
        points = corners.reshape(-1, 2)
        xy = np.rint(points).astype(int)
        expected = -k[index, 0, 0] * baseline / depth[xy[:, 1], xy[:, 0]]
        keep = (
            np.isfinite(expected)
            & (points[:, 0] + expected > 25)
            & (points[:, 0] < left.shape[1] - 25)
            & (points[:, 1] > 25)
            & (points[:, 1] < left.shape[0] - 25)
        )
        points, expected = points[keep], expected[keep]
        if not len(points):
            continue
        flows, validities = {}, []
        for name, path in (
            ("m2svid", original / "stereo_frames" / f"{index:06d}.png"),
            (args.candidate_label, sequence / "stereo_frames" / f"{index - start:06d}.png"),
        ):
            right = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)[:, left.shape[1] :]
            flow, valid = track(left, right, points, expected)
            flows[name] = flow
            validities.append(valid)
        valid = np.logical_and.reduce(validities)
        if not valid.any():
            continue
        row = {
            "source_frame": index,
            "common_tracks": int(valid.sum()),
            "expected_dx_median_px": float(np.median(expected[valid])),
        }
        for name, flow in flows.items():
            errors = np.stack((np.abs(flow[:, 0] - expected), np.abs(flow[:, 1])), axis=1)[valid]
            pooled[name].append(errors)
            row[name] = {
                "observed_dx_median_px": float(np.median(flow[valid, 0])),
                "horizontal_error_median_px": float(np.median(errors[:, 0])),
                "vertical_error_median_px": float(np.median(errors[:, 1])),
            }
        records.append(row)
    summary = {}
    for name, batches in pooled.items():
        if not batches:
            continue
        errors = np.concatenate(batches)
        summary[name] = {
            "common_track_observations": len(errors),
            "horizontal_error_median_px": float(np.median(errors[:, 0])),
            "vertical_error_median_px": float(np.median(errors[:, 1])),
        }
    report = {
        "reference_report": str(args.reference_report.resolve()),
        "candidate_report": str(args.candidate_report.resolve()),
        "summary": summary,
        "method": "Sparse pyramidal LK; backward error <1.5px; shared valid tracks.",
        "caveat": "Appearance changes affect tracking. Render depth is estimated, not truth.",
        "frames": records,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
