#!/usr/bin/env python3
"""Measure bright local outliers near small render-mask components, on identical pixels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


def small_hole_region(mask):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    selected = np.zeros(count, bool)
    height, width = mask.shape
    for index in range(1, count):
        x, y, w, h, area = stats[index]
        selected[index] = (
            area <= 512 and max(w, h) <= 48 and x > 0 and y > 0 and x + w < width and y + h < height
        )
    return cv2.dilate(selected[labels].astype(np.uint8), np.ones((7, 7), np.uint8)) > 0


def bright_outliers(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    contrast = gray.astype(np.float32) - cv2.medianBlur(gray, 15).astype(np.float32)
    return (gray > 140) & (contrast > 50)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-report", type=Path, required=True)
    parser.add_argument("--candidate-report", type=Path)
    parser.add_argument("--candidate-label")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    reference = json.loads(args.reference_report.read_text())
    sequence = Path(reference["stage_exports"]["raw_sequence"])
    folders = {"original": sequence / "stereo_frames"}
    if args.candidate_report:
        candidate = json.loads(args.candidate_report.read_text())
        label = args.candidate_label or candidate.get("mode", "candidate")
        if label == "original":
            parser.error("Candidate label must differ from original.")
        folders[label] = (
            Path(candidate["stage_exports"]["raw_sequence"]) / "stereo_frames"
            if "stage_exports" in candidate
            else Path(candidate["stereo_frames"])
        )
    native = reference["output_size"]
    handoff = reference["windows"][0][1]
    rows = []
    for index in range(reference["frame_count"]):
        name = f"{index:06d}.png"
        mask = np.asarray(Image.open(sequence / "inpaint_mask" / name)) > 0
        region = small_hole_region(mask)
        row = {
            "frame": index,
            "seconds": index / reference["fps"],
            "region_pixels": int(region.sum()),
        }
        for label, folder in folders.items():
            with Image.open(folder / name) as image:
                right = np.asarray(image.convert("RGB"))[:, native[0] :]
            row[label] = int((bright_outliers(right) & region).sum())
        rows.append(row)
    summary = {
        label: {
            "before_handoff_mean_pixels": float(np.mean([r[label] for r in rows[:handoff]])),
            "after_handoff_mean_pixels": float(np.mean([r[label] for r in rows[handoff:]])),
            "after_handoff_total_pixels": int(sum(r[label] for r in rows[handoff:])),
        }
        for label in folders
    }
    if args.candidate_report:
        indices = [84, 88, 96, 108, 120]
        canvas = Image.new("RGB", (1200, 5 * 420))
        draw = ImageDraw.Draw(canvas)
        for row, index in enumerate(indices):
            for col, (label, folder) in enumerate(folders.items()):
                with Image.open(folder / f"{index:06d}.png") as image:
                    crop = image.crop((native[0] + 420, 180, native[0] + 1020, 580))
                    canvas.paste(crop, (col * 600, row * 420 + 20))
                draw.text((col * 600 + 8, row * 420 + 4), f"{label}: frame {index}", fill="white")
        canvas.save(args.output_dir / "body_comparison.png")
    result = {
        "reference_report": str(args.reference_report.resolve()),
        "candidate_report": str(args.candidate_report.resolve()) if args.candidate_report else None,
        "handoff_frame": handoff,
        "method": (
            "Luma >140 and >50 above 15x15 median, within 3px of interior edit components "
            "of area <=512px and span <=48px. Identical regions for every candidate."
        ),
        "caveat": "Artifact-specific diagnostic, not a perceptual metric; highlights can count.",
        "summary": summary,
        "frames": rows,
    }
    (args.output_dir / "speckle_audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
