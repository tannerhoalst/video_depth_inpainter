#!/usr/bin/env python3
"""Single-shot diagnostic for the measured arm-depth instability.

Experimental only: neighboring depth is aligned with RGB flow. This deliberately
tests the product's deferred temporal-reprojection option after measuring a specific
failure; it is not enabled by any production profile.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from inpainter.stereocrafter2 import file_sha256, write_json
from tqdm import tqdm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    reference = json.loads(args.reference_report.read_text())
    if len(reference["shot_baselines"]) != 1:
        raise ValueError("This diagnostic requires a single-shot reference.")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(4)
    sequence = Path(reference["stage_exports"]["raw_sequence"])
    depth_spec = reference["stage_exports"]["metric_depth"]
    count = reference["frame_count"]
    images = [
        cv2.imread(str(sequence / "image" / f"{i:06d}.png"), cv2.IMREAD_GRAYSCALE)
        for i in range(count)
    ]
    depths = [
        np.load(Path(depth_spec["directory"]) / depth_spec["pattern"].format(index=i))
        for i in range(count)
    ]
    height, width = images[0].shape
    y, x = np.mgrid[:height, :width].astype(np.float32)
    grid = np.stack((x, y), axis=-1)
    estimator = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flows = {}

    def remap(array, flow):
        mapping = grid + flow
        return cv2.remap(
            array,
            mapping[..., 0],
            mapping[..., 1],
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )

    for i in tqdm(range(count - 1), desc="Adjacent RGB flow"):
        flows[i, i + 1] = estimator.calc(images[i], images[i + 1], None)
        flows[i + 1, i] = estimator.calc(images[i + 1], images[i], None)
    smooth_images = [cv2.GaussianBlur(image, (3, 3), 0).astype(np.float32) for image in images]
    records = []
    for i in tqdm(range(count), desc="Conservative depth stabilization"):
        depth = depths[i]
        inverse = 1.0 / depth
        total = 3.0 * inverse
        denominator = np.full_like(inverse, 3.0)
        supports = []
        for offset in (-2, -1, 1, 2):
            j = i + offset
            if not 0 <= j < count:
                continue
            if abs(offset) == 1:
                forward, backward = flows[i, j], flows[j, i]
            else:
                middle = i + (1 if offset > 0 else -1)
                forward = flows[i, middle] + remap(flows[middle, j], flows[i, middle])
                backward = flows[j, middle] + remap(flows[middle, i], flows[j, middle])
            error = np.linalg.norm(forward + remap(backward, forward), axis=-1)
            sampled = remap(depths[j], forward)
            difference = np.abs(remap(smooth_images[j], forward) - smooth_images[i])
            mapping = grid + forward
            valid = (
                (mapping[..., 0] >= 2)
                & (mapping[..., 0] < width - 2)
                & (mapping[..., 1] >= 2)
                & (mapping[..., 1] < height - 2)
                & (error < 1.0)
                & (difference < 12)
                & (sampled > 0)
                & (np.abs(sampled - depth) < 0.06 * depth)
            )
            # Exclude source/target depth discontinuities rather than smoothing silhouettes.
            current_edge = cv2.morphologyEx(depth, cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8))
            other_edge = cv2.morphologyEx(depths[j], cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8))
            valid &= (current_edge < 0.06 * depth) & (remap(other_edge, forward) < 0.06 * depth)
            weight = (
                (2.0 if abs(offset) == 1 else 1.0)
                * np.exp(-0.5 * (error / 0.75) ** 2)
                * np.maximum(0, 1 - difference / 12)
                * valid
            )
            total += weight / np.maximum(sampled, 0.05)
            denominator += weight
            supports.append(valid)
        stabilized = denominator / total
        stabilized = np.clip(stabilized, depth * 0.98, depth * 1.02).astype(np.float32)
        np.save(args.output_dir / f"{i:06d}.npy", stabilized)
        records.append(
            {
                "frame": i,
                "supported_fraction": float(np.logical_or.reduce(supports).mean()),
                "median_relative_change": float(np.median(np.abs(stabilized / depth - 1))),
                "p99_relative_change": float(np.quantile(np.abs(stabilized / depth - 1), 0.99)),
            }
        )
    write_json(
        args.output_dir / "report.json",
        {
            "reference_report": str(args.reference_report.resolve()),
            "reference_sha256": file_sha256(args.reference_report),
            "experimental": True,
            "policy": "DIS flow; symmetric five-frame inverse-depth mean; current weight 3",
            "gates": "FB <1px, gray difference <12, depth difference/edge <6%, max depth change 2%",
            "frame_count": count,
            "frames": records,
        },
    )


if __name__ == "__main__":
    main()
