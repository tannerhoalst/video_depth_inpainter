#!/usr/bin/env python3
"""Experimental same-frame RGB-guided depth-boundary refinement.

Tests the measured stretched silhouette fringe; does not change production defaults.
Only large depth discontinuities are considered. A color-weighted median borrows
stable depths from nearby source pixels without mixing foreground and background.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from inpainter.stereocrafter2 import file_sha256, write_json
from tqdm import tqdm


def refine(rgb, z):
    # Extrapolate reliable depths into the narrow depth transition using RGB affinity.
    spread = cv2.morphologyEx(z, cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8))
    near = cv2.erode(z, np.ones((5, 5), np.uint8))
    band = cv2.dilate(np.uint8(spread > near), np.ones((5, 5), np.uint8)) > 0
    stable = spread < 0.08 * z
    ys, xs = np.where(band)
    result = z.copy()
    radius = 8
    dy, dx = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    dy, dx = dy.ravel(), dx.ravel()
    spatial = np.exp(-(dy * dy + dx * dx) / (2 * 4.0**2)).astype(np.float32)
    repaired = 0
    for start in range(0, len(ys), 2048):
        y, x = ys[start : start + 2048], xs[start : start + 2048]
        ny = np.clip(y[:, None] + dy, 0, z.shape[0] - 1)
        nx = np.clip(x[:, None] + dx, 0, z.shape[1] - 1)
        colors = rgb[ny, nx].astype(np.float32) - rgb[y, x, None].astype(np.float32)
        weight = spatial * np.exp(-np.sum(colors**2, axis=-1) / (2 * 18.0**2)) * stable[ny, nx]
        values = z[ny, nx]
        order = np.argsort(values, axis=1)
        sorted_z = np.take_along_axis(values, order, axis=1)
        cumulative = np.cumsum(np.take_along_axis(weight, order, axis=1), axis=1)
        total = cumulative[:, -1]
        index = np.argmax(cumulative >= total[:, None] * 0.5, axis=1)
        selected = sorted_z[np.arange(len(y)), index]
        valid = (total >= 1.5) & (np.sum(weight > 0.1, axis=1) >= 3)
        result[y[valid], x[valid]] = selected[valid]
        repaired += int(valid.sum())
    return result, repaired


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    reference = json.loads(args.reference_report.read_text())
    sequence = Path(reference["stage_exports"]["raw_sequence"])
    spec = reference["stage_exports"]["metric_depth"]
    args.output_dir.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(4)
    records = []
    for index in tqdm(range(reference["frame_count"]), desc="Refining depth boundaries"):
        name = f"{index:06d}.npy"
        rgb = cv2.imread(str(sequence / "image" / f"{index:06d}.png"))
        depth = np.load(Path(spec["directory"]) / spec["pattern"].format(index=index))
        refined, supported = refine(rgb, depth)
        temporary = args.output_dir / f".{name}"
        with temporary.open("wb") as stream:
            np.save(stream, refined)
        temporary.replace(args.output_dir / name)
        records.append(
            {
                "frame": index,
                "supported_pixels": supported,
                "changed_fraction": float(np.mean(refined != depth)),
                "sha256": file_sha256(args.output_dir / name),
            }
        )
    write_json(
        args.output_dir / "report.json",
        {
            "method": "experimental-rgb-guided-depth-boundaries",
            "reference_report": str(args.reference_report.resolve()),
            "reference_sha256": file_sha256(args.reference_report),
            "source_code_sha256": file_sha256(Path(__file__)),
            "opencv": cv2.__version__,
            "policy": {
                "strong_edge_max_min_ratio": 2.0,
                "edge_kernel": 5,
                "edge_band_dilation": 2,
                "support_depth_spread_fraction": 0.08,
                "neighborhood_radius": 8,
                "spatial_sigma": 4.0,
                "rgb_sigma_8bit": 18.0,
                "minimum_total_weight": 1.5,
                "minimum_supporting_samples": 3,
                "minimum_sample_weight": 0.1,
                "estimator": "color-weighted median of stable neighboring depths",
            },
            "frame_count": reference["frame_count"],
            "frames": records,
        },
    )


if __name__ == "__main__":
    main()
