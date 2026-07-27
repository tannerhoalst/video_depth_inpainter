#!/usr/bin/env python3
"""Calibrate a raw/flow temporal-depth prior and evaluate its locked ratio once."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from temporal_depth.config import load_config

from temporal_depth import (
    TemporalPriorSelectionConfig,
    TemporalWindowDataset,
    TemporalWindowDatasetConfig,
    calibrate_temporal_prior_blend,
    load_training_manifest,
    validate_locked_temporal_prior_blend,
)


def _resolve(base: Path, value: object) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else (base / path).resolve()


def _write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    payload = load_config(args.config)
    base = args.config.parent
    manifest_path = _resolve(base, payload["manifest"])
    output_dir = _resolve(base, payload["output_dir"])
    device = torch.device(str(payload.get("device", "cuda:0")))
    selection_payload = dict(payload.get("selection", {}))
    if "blend_ratios" in selection_payload:
        selection_payload["blend_ratios"] = tuple(selection_payload["blend_ratios"])
    selection = TemporalPriorSelectionConfig(**selection_payload)
    dataset_config = TemporalWindowDatasetConfig(
        window_size=int(payload.get("window_size", 5)),
        crop_height=payload.get("crop_height"),
        crop_width=payload.get("crop_width"),
        minimum_depth_m=float(payload.get("minimum_depth_m", 0.05)),
        maximum_depth_m=float(payload.get("maximum_depth_m", 500.0)),
        crop_mode="center",
        seed=int(payload.get("seed", 0)),
    )
    batch_size = int(payload.get("batch_size", 1))
    manifest = load_training_manifest(manifest_path)
    calibration = calibrate_temporal_prior_blend(
        TemporalWindowDataset(manifest, "calibration", dataset_config),
        device=device,
        config=selection,
        batch_size=batch_size,
    )
    calibration_path = output_dir / "temporal_prior_calibration.json"
    _write(calibration_path, calibration)
    validation = validate_locked_temporal_prior_blend(
        TemporalWindowDataset(manifest, "validation", dataset_config),
        calibration,
        device=device,
        config=selection,
        batch_size=batch_size,
    )
    validation_path = output_dir / "temporal_prior_validation.json"
    _write(validation_path, validation)
    print(f"Selected temporal-prior blend ratio: {calibration['selected_blend_ratio']:.4f}")
    print(f"Locked validation decision: {validation['decision']}")
    if validation["decision"] != "pass":
        raise RuntimeError("The calibration-selected temporal prior failed locked validation.")


if __name__ == "__main__":
    main()
