#!/usr/bin/env python3
"""Refine small disparity variations while preserving large depth discontinuities."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
from inpainter.stereocrafter2 import file_sha256, write_json
from tqdm import tqdm


def refine(depth, focal_times_baseline, diameter, sigma_disparity, sigma_spatial):
    factor = np.float64(focal_times_baseline)
    disparity = np.float32(factor / depth)
    smoothed = cv2.bilateralFilter(disparity, diameter, sigma_disparity, sigma_spatial)
    return np.float32(factor / smoothed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--diameter", type=int, default=61)
    parser.add_argument("--sigma-disparity", type=float, default=6)
    parser.add_argument("--sigma-spatial", type=float, default=20)
    args = parser.parse_args()
    if args.diameter < 3 or args.diameter % 2 == 0:
        parser.error("Diameter must be odd and at least 3.")
    if any(
        not math.isfinite(value) or value <= 0
        for value in (
            args.sigma_disparity,
            args.sigma_spatial,
        )
    ):
        parser.error("Filter scales must be positive and finite.")
    reference = json.loads(args.reference_report.read_text())
    if len(reference["shot_baselines"]) != 1:
        raise ValueError("This controlled diagnostic expects a single-shot reference.")
    sequence = Path(reference["stage_exports"]["raw_sequence"])
    spec = reference["stage_exports"]["metric_depth"]
    intrinsics = np.load(sequence / "K.npy")
    baseline = reference["shot_baselines"][0]["selected_baseline_m"]
    args.output_dir.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(4)
    records = []
    for index in tqdm(range(reference["frame_count"]), desc="Smoothing disparity surfaces"):
        depth = np.load(Path(spec["directory"]) / spec["pattern"].format(index=index))
        if not np.isfinite(depth).all() or np.any(depth <= 0):
            raise ValueError(f"Invalid metric depth at frame {index}.")
        result = refine(
            depth,
            intrinsics[index, 0, 0] * baseline,
            args.diameter,
            args.sigma_disparity,
            args.sigma_spatial,
        )
        path = args.output_dir / f"{index:06d}.npy"
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            np.save(stream, result)
        temporary.replace(path)
        records.append(
            {
                "frame": index,
                "maximum_relative_depth_change": float(np.max(np.abs(result / depth - 1))),
                "sha256": file_sha256(path),
            }
        )
    write_json(
        args.output_dir / "report.json",
        {
            "method": "experimental-spatial-disparity-bilateral",
            "reference_report": str(args.reference_report.resolve()),
            "reference_sha256": file_sha256(args.reference_report),
            "source_code_sha256": file_sha256(Path(__file__)),
            "diameter": args.diameter,
            "sigma_disparity_px": args.sigma_disparity,
            "sigma_spatial_px": args.sigma_spatial,
            "eye_separation_m": baseline,
            "frame_count": reference["frame_count"],
            "units": "metres",
            "axis": "optical-z",
            "frames": records,
        },
    )


if __name__ == "__main__":
    main()
