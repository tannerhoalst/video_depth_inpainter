#!/usr/bin/env python3
"""Separate generated deformation from renderer defects using retained frames."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from inpainter.video_io import VideoMetadata, encode_rgb_video, probe_video
from PIL import Image, ImageDraw


def repair_isolated_holes(warp, mask):
    """Fill small interior components only when other holes cannot enter the stencil."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    selected = np.zeros(count, bool)
    height, width = mask.shape
    for index in range(1, count):
        x, y, w, h, area = stats[index]
        if not (area <= 256 and max(w, h) <= 24 and min(x, y) >= 5):
            continue
        if x + w + 5 >= width or y + h + 5 >= height:
            continue
        nearby = labels[y - 5 : y + h + 5, x - 5 : x + w + 5]
        selected[index] = not np.any((nearby != 0) & (nearby != index))
    tiny = selected[labels]
    repaired = cv2.inpaint(warp, tiny.astype(np.uint8), 3, cv2.INPAINT_TELEA)
    return repaired, tiny


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.reference_report.read_text())
    sequence = Path(report["stage_exports"]["raw_sequence"])
    source = Path(report["input"])
    metadata = probe_video(source)
    width, height = report["output_size"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    modes = ("masked_exact", "isolated_fill", "masked_exact_isolated_fill")
    stats = []

    def inputs(index):
        name = f"{index:06d}.png"
        with Image.open(sequence / "stereo_frames" / name) as image:
            sbs = np.array(image.convert("RGB"))
        with Image.open(sequence / "warped_right" / name) as image:
            warp = np.array(image.convert("RGB"))
        with Image.open(sequence / "inpaint_mask" / name) as image:
            mask = np.asarray(image.convert("L")) > 0
        filled, tiny = repair_isolated_holes(warp, mask)
        return sbs[:, :width], sbs[:, width:], warp, mask, filled, tiny

    def right_for(mode, prediction, warp, mask, filled, tiny):
        if mode == "masked_exact":
            return np.where(mask[..., None], prediction, warp)
        if mode == "isolated_fill":
            return np.where(tiny[..., None], filled, prediction)
        return np.where((mask & ~tiny)[..., None], prediction, filled)

    def frames(mode):
        for index in range(report["frame_count"]):
            left, prediction, warp, mask, filled, tiny = inputs(index)
            if mode == modes[0]:
                stats.append({"frame": index, "filled_pixels": int(tiny.sum())})
            right = right_for(mode, prediction, warp, mask, filled, tiny)
            yield np.concatenate((left, right), axis=1)

    for mode in modes:
        encode_rgb_video(
            frames(mode),
            source,
            args.output_dir / f"{mode}_Full_SBS.mp4",
            metadata,
            frame_count=report["frame_count"],
            stereo_mode="left_right",
        )

    def comparison():
        for index in range(report["frame_count"]):
            _, prediction, warp, mask, filled, tiny = inputs(index)
            canvas = Image.new("RGB", (1344, 816))
            draw = ImageDraw.Draw(canvas)
            for number, (label, rgb) in enumerate(
                [("Current right", prediction)]
                + [(mode, right_for(mode, prediction, warp, mask, filled, tiny)) for mode in modes]
            ):
                x, y = number % 2 * 672, number // 2 * 408
                canvas.paste(Image.fromarray(rgb).resize((672, 384)), (x, y + 24))
                draw.text((x + 8, y + 5), label, fill="white")
            if index in (28, 36, 44, 88, 108):
                canvas.save(args.output_dir / f"comparison_{index:06d}.png")
            yield np.asarray(canvas)

    encode_rgb_video(
        comparison(),
        source,
        args.output_dir / "Comparison_2D.mp4",
        VideoMetadata(1344, 816, metadata.fps, metadata.frame_rate),
        frame_count=report["frame_count"],
    )
    (args.output_dir / "report.json").write_text(
        json.dumps(
            {
                "reference_report": str(args.reference_report.resolve()),
                "modes": modes,
                "small_hole_policy": "area <=256, span <=24, 5px known clearance; Telea radius 3",
                "caveat": "Composition diagnostics only; same existing generated prediction.",
                "frames": stats,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
