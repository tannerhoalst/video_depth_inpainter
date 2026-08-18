#!/usr/bin/env python3
"""Fit and validate one multi-frame rectification for a declared stereo rig unit."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from dataclasses import fields
from pathlib import Path
from typing import Any, Mapping, Sequence

from inpainter.stereo_manifest import (
    StereoPairManifestEntry,
    load_stereo_corpus_manifest,
)
from inpainter.stereo_rectification import (
    RectificationConfig,
    StereoFrameSample,
    calibrate_stereo_rectification,
    save_stereo_rectification,
)
from temporal_depth.config import load_config

from temporal_depth import sha256_file


def _resolve(config: Path, value: Any) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else (config.parent / path).resolve()


def _fractions(value: Any, name: str) -> tuple[float, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must be a sequence.")
    fractions = tuple(float(item) for item in value)
    if not fractions or any(not 0 < item < 1 for item in fractions):
        raise ValueError(f"{name} must lie strictly between zero and one.")
    return fractions


def _pair_ids(value: Any, name: str) -> tuple[str, ...] | None:
    if value is None:
        return None
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must be a sequence.")
    pair_ids = tuple(str(item) for item in value)
    if not pair_ids or any(not pair_id for pair_id in pair_ids):
        raise ValueError(f"{name} must contain non-empty pair IDs.")
    return pair_ids


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(payload, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _select_pair_partitions(
    pairs: Sequence[StereoPairManifestEntry],
    *,
    calibration_pair_count: int,
    validation_pair_count: int,
    calibration_pair_ids: Sequence[str] | None = None,
    validation_pair_ids: Sequence[str] | None = None,
) -> tuple[tuple[StereoPairManifestEntry, ...], tuple[StereoPairManifestEntry, ...]]:
    if (calibration_pair_ids is None) != (validation_pair_ids is None):
        raise ValueError("calibration_pair_ids and validation_pair_ids must be declared together.")
    by_id = {pair.pair_id: pair for pair in pairs}
    if calibration_pair_ids is not None and validation_pair_ids is not None:
        calibration_ids = tuple(str(value) for value in calibration_pair_ids)
        validation_ids = tuple(str(value) for value in validation_pair_ids)
        if not calibration_ids or not validation_ids:
            raise ValueError("Explicit rectification pair partitions must be non-empty.")
        if len(set(calibration_ids)) != len(calibration_ids) or len(set(validation_ids)) != len(
            validation_ids
        ):
            raise ValueError("Explicit rectification pair partitions contain duplicates.")
        unknown = (set(calibration_ids) | set(validation_ids)) - set(by_id)
        if unknown:
            raise ValueError(f"Unknown rectification pair IDs: {sorted(unknown)}.")
        return (
            tuple(by_id[pair_id] for pair_id in calibration_ids),
            tuple(by_id[pair_id] for pair_id in validation_ids),
        )
    if calibration_pair_count < 1 or validation_pair_count < 1:
        raise ValueError("Rectification pair counts must be positive.")
    ordered = tuple(sorted(pairs, key=lambda pair: pair.pair_id))
    required = calibration_pair_count + validation_pair_count
    if len(ordered) < required:
        raise ValueError(
            f"Rectification requires {required} distinct pairs, but the rig has {len(ordered)}."
        )
    return (
        ordered[:calibration_pair_count],
        ordered[calibration_pair_count:required],
    )


def _samples(
    pairs: Sequence[StereoPairManifestEntry],
    fractions: Sequence[float],
) -> tuple[StereoFrameSample, ...]:
    samples = []
    for pair in pairs:
        frame_count = pair.left_stream.frame_count
        frame_rate = pair.left_stream.frame_rate
        for fraction in fractions:
            frame_index = min(frame_count - 1, round((frame_count - 1) * fraction))
            samples.append(
                StereoFrameSample(
                    pair_id=pair.pair_id,
                    left_path=pair.left.path,
                    right_path=pair.right.path,
                    frame_index=frame_index,
                    relative_timestamp_seconds=frame_index / frame_rate,
                )
            )
    return tuple(samples)


def _rectification_config(raw: Mapping[str, Any]) -> RectificationConfig:
    allowed = {field.name for field in fields(RectificationConfig)}
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f"Unknown rectification configuration keys: {sorted(unknown)}.")
    return RectificationConfig(**dict(raw))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    raw = load_config(args.config)
    required = {"manifest", "rectification_unit_id", "output", "report"}
    missing = required - set(raw)
    if missing:
        raise ValueError(f"Missing rectification configuration keys: {sorted(missing)}.")
    manifest_path = _resolve(args.config, raw["manifest"])
    output_path = _resolve(args.config, raw["output"])
    report_path = _resolve(args.config, raw["report"])
    manifest = load_stereo_corpus_manifest(manifest_path)
    rectification_unit_id = str(raw["rectification_unit_id"])
    unit_pairs = manifest.pairs_for_rectification_unit(rectification_unit_id)
    rig_id = unit_pairs[0].rig_id
    calibration_pairs, validation_pairs = _select_pair_partitions(
        unit_pairs,
        calibration_pair_count=int(raw.get("calibration_pair_count", 4)),
        validation_pair_count=int(raw.get("validation_pair_count", 2)),
        calibration_pair_ids=_pair_ids(raw.get("calibration_pair_ids"), "calibration_pair_ids"),
        validation_pair_ids=_pair_ids(raw.get("validation_pair_ids"), "validation_pair_ids"),
    )
    calibration_samples = _samples(
        calibration_pairs,
        _fractions(raw.get("calibration_fractions", (0.15, 0.5, 0.85)), "calibration_fractions"),
    )
    validation_samples = _samples(
        validation_pairs,
        _fractions(raw.get("validation_fractions", (0.25, 0.65)), "validation_fractions"),
    )
    calibration_frames = {(sample.pair_id, sample.frame_index) for sample in calibration_samples}
    validation_frames = {(sample.pair_id, sample.frame_index) for sample in validation_samples}
    overlap = calibration_frames & validation_frames
    if overlap:
        raise ValueError(
            f"Calibration and validation resolve to overlapping frames: {sorted(overlap)}."
        )
    rectification_raw = raw.get("rectification", {})
    if not isinstance(rectification_raw, Mapping):
        raise ValueError("rectification must be a mapping.")
    rectification = calibrate_stereo_rectification(
        rectification_unit_id=rectification_unit_id,
        rig_id=rig_id,
        calibration_samples=calibration_samples,
        validation_samples=validation_samples,
        config=_rectification_config(rectification_raw),
        manifest_sha256=sha256_file(manifest_path),
    )
    save_stereo_rectification(output_path, rectification)
    _atomic_json(report_path, dict(rectification.report))
    print(
        f"Rectification {rectification.report['decision']} for "
        f"{rectification_unit_id} ({rig_id}): "
        f"validation P95 vertical disparity "
        f"{rectification.report['gates']['maximum_validation_p95_vertical_disparity_px']:.3f}px; "
        f"crop {rectification.report['common_crop_area_fraction']:.1%}."
    )
    if rectification.report["decision"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
