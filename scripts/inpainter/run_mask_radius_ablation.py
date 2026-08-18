#!/usr/bin/env python3
"""Run a locked renderer-mask dilation ablation through the full stereo pipeline."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml
from tqdm import tqdm

_PATH_FIELDS = {
    "geometry_adapter_checkpoint",
    "inpainter_checkpoint",
    "open_clip_checkpoint",
    "temporal_depth_checkpoint",
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument(
        "--release",
        type=Path,
        default=Path("configs/pipeline/production.yaml"),
    )
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--working-width", type=int, default=960)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--radii", type=int, nargs="+", default=(1, 2, 3))
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def _load_release(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Release config must be a mapping: {path}")
    release = dict(raw)
    for name in _PATH_FIELDS:
        value = release.get(name)
        if value is None:
            continue
        asset = Path(str(value))
        if not asset.is_absolute():
            asset = (path.parent / asset).resolve()
        release[name] = str(asset)
    return release


def _completed_report(path: Path, radius: int) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    report = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(report, dict):
        return None
    if int(report.get("renderer_mask_dilation_px", -1)) != radius:
        return None
    return report


def _metric_summary(report: dict[str, Any], radius: int) -> dict[str, Any]:
    names = (
        "mean_inpaint_mask_fraction",
        "source_supported_max_absolute_change",
        "known_pixel_max_absolute_error",
        "generated_region_temporal_l1_right",
        "generated_region_temporal_l1_left",
        "generated_region_temporal_l1_right_to_left_ratio",
        "generated_region_temporal_pair_fraction",
        "generated_region_spatial_gradient_l1_right",
        "generated_region_spatial_gradient_l1_left",
        "generated_region_spatial_gradient_right_to_left_ratio",
        "edit_boundary_gradient_l1_right",
        "edit_boundary_gradient_l1_left",
        "edit_boundary_gradient_right_to_left_ratio",
        "tile_seam_gradient_ratio",
    )
    return {
        "radius_px": radius,
        **{name: report.get(name) for name in names},
    }


def main() -> None:
    args = _parse_args()
    if args.working_width < 0 or args.max_frames < 0:
        raise ValueError("working-width and max-frames must be non-negative.")
    radii = tuple(dict.fromkeys(args.radii))
    if not radii or any(radius < 0 for radius in radii):
        raise ValueError("Mask radii must be unique non-negative integers.")

    root = Path(__file__).resolve().parents[2]
    input_path = args.input.resolve()
    work_dir = args.work_dir.resolve()
    output_dir = args.output_dir.resolve()
    release_path = args.release.resolve()
    base_release = _load_release(release_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, Any]] = []
    progress = tqdm(radii, desc="Locked mask-radius ablation", unit="radius")
    for radius in progress:
        progress.set_postfix(radius_px=radius, refresh=True)
        output = output_dir / f"mask_radius_{radius}_sbs.mkv"
        right_output = output_dir / f"mask_radius_{radius}_right.mkv"
        report_path = output.with_suffix(".report.json")
        report = _completed_report(report_path, radius) if args.resume else None
        if report is None:
            variant_release = {
                **base_release,
                "renderer_mask_dilation_px": radius,
            }
            variant_path = output_dir / f"release_mask_radius_{radius}.yaml"
            variant_path.write_text(
                yaml.safe_dump(variant_release, sort_keys=False),
                encoding="utf-8",
            )
            command = [
                sys.executable,
                str(root / "scripts" / "run_stereo_pipeline.py"),
                "--input",
                str(input_path),
                "--output",
                str(output),
                "--right-output",
                str(right_output),
                "--release",
                str(variant_path),
                "--work-dir",
                str(work_dir),
                "--working-width",
                str(args.working_width),
                "--keep-work-dir",
                "--resume",
            ]
            if args.max_frames:
                command.extend(("--max-frames", str(args.max_frames)))
            subprocess.run(command, cwd=root, check=True)
            report = _completed_report(report_path, radius)
            if report is None:
                raise RuntimeError(f"Pipeline did not produce a valid report: {report_path}")
        summaries.append(_metric_summary(report, radius))

    result = {
        "schema_version": "m2svid-mask-radius-ablation-v1",
        "locked_variables": {
            "input": str(args.input.resolve()),
            "base_release": str(release_path),
            "work_dir": str(work_dir),
            "working_width": args.working_width,
            "max_frames": args.max_frames,
            "radii_px": list(radii),
        },
        "selection_policy": (
            "Choose the narrowest radius that removes the visible warped contour, "
            "minimizes source-supported detail changes, and does not materially regress "
            "generated-region temporal or boundary metrics."
        ),
        "variants": summaries,
    }
    result_path = output_dir / "mask_radius_ablation.json"
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote locked ablation report to {result_path}")


if __name__ == "__main__":
    main()
