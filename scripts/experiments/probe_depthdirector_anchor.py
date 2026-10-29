#!/usr/bin/env python3
"""Diagnostic only: test target-view image anchors using retained comparison inputs.

Run with the isolated DepthDirector Python and its source directory on PYTHONPATH.
The M2SVid-anchor variant requires a previous M2SVid result; it is not a standalone backend.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import torch
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    comparison = json.loads(args.comparison_report.read_text())
    reference = json.loads(Path(comparison["reference_report"]).read_text())
    sequence = Path(comparison["stage_exports"]["raw_sequence"])
    job = json.loads((sequence / "depthdirector/job.json").read_text())
    if len(job["windows"]) != 1:
        raise ValueError("Use a short, single-window comparison for this diagnostic.")
    start, stop = job["windows"][0]
    size, native = tuple(job["size"]), tuple(job["native_size"])
    count = stop - start
    padded = 1 + 4 * ((count + 3) // 4)
    indices = list(range(start, stop)) + [stop - 1] * (padded - count - 1)

    def frames(folder, nearest=False):
        images = []
        for index in indices:
            with Image.open(sequence / folder / f"{index:06d}.png") as image:
                images.append(
                    image.convert("RGB").resize(
                        size, Image.Resampling.NEAREST if nearest else Image.Resampling.BICUBIC
                    )
                )
        return images

    left, depth, masks = (
        frames("image"),
        frames("right_depth_condition"),
        frames("right_visibility", True),
    )
    original_index = comparison["source_frame_range"][0]
    reference_frames = Path(reference["stage_exports"]["raw_sequence"]) / "stereo_frames"
    with Image.open(reference_frames / f"{original_index:06d}.png") as image:
        m2s_anchor = image.crop((native[0], 0, native[0] * 2, native[1])).resize(
            size, Image.Resampling.BICUBIC
        )
    warp_anchor = frames("warped_right")[0]
    path = Path(__file__).resolve().parents[1] / "depthdirector_worker.py"
    spec = importlib.util.spec_from_file_location("depthdirector_worker", path)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    torch.set_num_threads(8)
    pipe, weights = worker.load_pipeline(Path(job["config"]["model_root"]), job["device"])
    for name, anchor in (("warped_right_anchor", warp_anchor), ("m2svid_right_anchor", m2s_anchor)):
        destination = args.output_dir / name
        (destination / "stereo_frames").mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        with torch.inference_mode():
            output = pipe(
                prompt=job["config"]["prompt"],
                input_image=anchor,
                concat_video=[left[0], *left],
                warp_video=[depth[0], *depth],
                warp_mask=[masks[0], *masks],
                use_camera_encoder=True,
                height=size[1],
                width=size[0],
                num_frames=padded,
                cfg_scale=1,
                num_inference_steps=job["config"]["steps"],
                seed=job["config"]["seed"],
                rand_device="cpu",
                tiled=True,
            )
        for index, frame in zip(range(start, stop), output[1:]):
            with Image.open(sequence / "image" / f"{index:06d}.png") as source:
                canvas = Image.new("RGB", (native[0] * 2, native[1]))
                canvas.paste(source, (0, 0))
                canvas.paste(frame.resize(native, Image.Resampling.LANCZOS), (native[0], 0))
                canvas.save(destination / "stereo_frames" / f"{index:06d}.png")
        report = {
            **comparison,
            "diagnostic_anchor": name,
            "seconds": time.perf_counter() - started,
            "weights_loaded": weights,
            "stage_exports": {"raw_sequence": str(destination.resolve())},
            "diagnostic_source_report": str(args.comparison_report.resolve()),
            "first_frame_policy": "prepend target-view anchor; discard anchor from output",
        }
        (destination / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"Completed {name}: {destination}", flush=True)


if __name__ == "__main__":
    main()
