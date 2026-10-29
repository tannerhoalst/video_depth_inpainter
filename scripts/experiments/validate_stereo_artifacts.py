#!/usr/bin/env python3
"""Check retained full-clip stereo pixels, calibration, depth bounds, and stage exports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import av
import numpy as np
from inpainter.conditioning_repair import repair_isolated_holes
from inpainter.stereocrafter2 import file_sha256, write_json
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-report", type=Path, required=True)
    parser.add_argument("--candidate-report", type=Path, required=True)
    parser.add_argument("--max-relative-depth-change", type=float)
    args = parser.parse_args()
    reference = json.loads(args.reference_report.read_text())
    candidate = json.loads(args.candidate_report.read_text())
    original = Path(reference["stage_exports"]["raw_sequence"])
    sequence = Path(candidate["stage_exports"]["raw_sequence"])
    count = reference["frame_count"]
    assert candidate["frame_count"] == count
    width, height = candidate["output_size"]
    assert (width, height) == tuple(reference["output_size"])
    assert np.array_equal(np.load(original / "K.npy"), np.load(sequence / "K.npy"))
    assert (
        candidate["shot_baselines"][0]["selected_baseline_m"]
        == (reference["shot_baselines"][0]["selected_baseline_m"])
    )
    repair = candidate.get("conditioning_repair")
    maximum_change = 0.0
    for index in range(count):
        name = f"{index:06d}.png"
        with Image.open(original / "image" / name) as image:
            left = np.array(image.convert("RGB"))
        with Image.open(sequence / "stereo_frames" / name) as image:
            stereo = np.array(image.convert("RGB"))
        assert stereo.shape == (height, width * 2, 3)
        assert np.array_equal(left, stereo[:, :width])
        assert file_sha256(sequence / "stereo_frames" / name) == candidate["output_sha256"][name]
        if repair:
            with Image.open(sequence / "warped_right" / name) as image:
                warp = np.array(image.convert("RGB"))
            with Image.open(sequence / "inpaint_mask" / name) as image:
                mask = np.asarray(image.convert("L")) > 0
            expected, filled = repair_isolated_holes(warp, mask)
            with Image.open(sequence / repair["rgb_folder"] / name) as image:
                assert np.array_equal(expected, np.asarray(image.convert("RGB")))
            with Image.open(sequence / repair["mask_folder"] / name) as image:
                assert np.array_equal(mask & ~filled, np.asarray(image.convert("L")) > 0)
        depths = []
        for report in (reference, candidate):
            spec = report["stage_exports"]["metric_depth"]
            depth = np.load(Path(spec["directory"]) / spec["pattern"].format(index=index))
            assert depth.shape == (height, width) and np.isfinite(depth).all() and (depth > 0).all()
            depths.append(depth)
        maximum_change = max(maximum_change, float(np.max(np.abs(depths[1] / depths[0] - 1))))
    if args.max_relative_depth_change is not None:
        assert maximum_change <= args.max_relative_depth_change + 1e-6
    exports = {}
    manifest = candidate["stage_exports"]
    for name, path in {**manifest["videos"], "sbs": manifest["sbs"]}.items():
        with av.open(path) as video:
            stream = video.streams.video[0]
            result = {
                "width": stream.width,
                "height": stream.height,
                "fps": float(stream.average_rate),
                "audio_streams": len(video.streams.audio),
                "frames": sum(1 for _ in video.decode(stream)),
                "sha256": file_sha256(Path(path)),
            }
        assert result["frames"] == count and result["fps"] == reference["fps"]
        assert (result["width"], result["height"]) == (width * (2 if name == "sbs" else 1), height)
        exports[name] = result
    result = {
        "reference_report": str(args.reference_report.resolve()),
        "candidate_report": str(args.candidate_report.resolve()),
        "raw_left_bit_exact": True,
        "raw_output_checksums_valid": True,
        "intrinsics_and_eye_separation_unchanged": True,
        "conditioning_repair_matches_saved_inputs": bool(repair),
        "maximum_relative_depth_change": maximum_change,
        "exports": exports,
    }
    write_json(args.candidate_report.with_suffix(".validation.json"), result)
    print(json.dumps({key: value for key, value in result.items() if key != "exports"}, indent=2))


if __name__ == "__main__":
    main()
