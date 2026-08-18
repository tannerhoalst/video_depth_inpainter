#!/usr/bin/env python3
"""Prepare fail-closed, geometry-stable temporal segments for one stereo recording."""

from __future__ import annotations

import argparse
from dataclasses import fields
from pathlib import Path
from typing import Any, Mapping, TypeVar

from inpainter.stereo_focal import load_locked_stereo_focal
from inpainter.stereo_manifest import load_stereo_corpus_manifest
from inpainter.stereo_rectification import (
    CalibratedRectificationConfig,
    RectificationConfig,
)
from inpainter.stereo_segments import (
    GeometrySegmentConfig,
    prepare_geometry_segments,
    save_geometry_segment_manifest,
)
from temporal_depth.config import load_config
from tqdm import tqdm

from temporal_depth import sha256_file

_Config = TypeVar(
    "_Config",
    CalibratedRectificationConfig,
    GeometrySegmentConfig,
    RectificationConfig,
)


def _resolve(config: Path, value: Any) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else (config.parent / path).resolve()


def _dataclass_config(
    raw: Any,
    config_type: type[_Config],
    name: str,
) -> _Config:
    if not isinstance(raw, Mapping):
        raise ValueError(f"{name} must be a mapping.")
    allowed = {field.name for field in fields(config_type)}
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f"Unknown {name} keys: {sorted(unknown)}.")
    return config_type(**dict(raw))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    raw = load_config(args.config)
    required = {"manifest", "pair_id", "artifact_directory", "output"}
    missing = required - set(raw)
    if missing:
        raise ValueError(f"Missing geometry-segment configuration keys: {sorted(missing)}.")
    manifest_path = _resolve(args.config, raw["manifest"])
    manifest = load_stereo_corpus_manifest(manifest_path)
    pair_id = str(raw["pair_id"])
    by_id = {pair.pair_id: pair for pair in manifest.pairs}
    if pair_id not in by_id:
        raise KeyError(f"Unknown stereo pair: {pair_id!r}.")
    pair = by_id[pair_id]
    segment_config = _dataclass_config(
        raw.get("segmentation", {}),
        GeometrySegmentConfig,
        "segmentation",
    )
    rectification_config = _dataclass_config(
        raw.get("rectification", {}),
        RectificationConfig,
        "rectification",
    )
    calibrated_config = None
    focal_length_px = None
    focal_estimate_sha256 = None
    if "calibrated_rectification" in raw:
        if "focal_report" not in raw:
            raise ValueError("Calibrated rectification requires focal_report.")
        calibrated_config = _dataclass_config(
            raw["calibrated_rectification"],
            CalibratedRectificationConfig,
            "calibrated_rectification",
        )
        focal_report_path = _resolve(args.config, raw["focal_report"])
        focal_length_px = load_locked_stereo_focal(focal_report_path).focal_length_px
        focal_estimate_sha256 = sha256_file(focal_report_path)
    progress = tqdm(desc="Stereo geometry samples", unit="frame", dynamic_ncols=True)

    def advance(completed: int, total: int, sample: object) -> None:
        del sample
        if progress.total is None:
            progress.total = total
        progress.update(completed - progress.n)

    try:
        result = prepare_geometry_segments(
            pair,
            source_manifest_sha256=sha256_file(manifest_path),
            artifact_directory=_resolve(args.config, raw["artifact_directory"]),
            segment_config=segment_config,
            rectification_config=rectification_config,
            calibrated_config=calibrated_config,
            focal_length_px=focal_length_px,
            focal_estimate_sha256=focal_estimate_sha256,
            progress=advance,
        )
    finally:
        progress.close()
    output = _resolve(args.config, raw["output"])
    save_geometry_segment_manifest(output, result)
    passing = sum(segment.decision == "pass" for segment in result.segments)
    print(
        f"Wrote {len(result.segments)} leaf segments ({passing} passing) for {pair_id}; "
        f"admitted {result.admitted_frame_count}/{result.frame_count} frames "
        f"({result.admitted_fraction:.1%}) to {output}"
    )
    if passing == 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
