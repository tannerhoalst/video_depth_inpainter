#!/usr/bin/env python3
"""Evaluate raw, EMA, flow-robust, and learned temporal-depth methods."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from temporal_depth import (
    TemporalWindowDataset,
    TemporalWindowDatasetConfig,
    evaluate_depth_methods,
    load_stabilizer_checkpoint,
    load_training_manifest_snapshot,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--crop-height", type=int)
    parser.add_argument("--crop-width", type=int)
    args = parser.parse_args()
    manifest, manifest_sha256 = load_training_manifest_snapshot(args.manifest)
    model, metadata = load_stabilizer_checkpoint(
        args.checkpoint,
        device=args.device,
        expected_sha256=args.checkpoint_sha256,
    )
    dataset = TemporalWindowDataset(
        manifest,
        args.split,
        TemporalWindowDatasetConfig(
            window_size=model.config.window_size,
            crop_height=args.crop_height,
            crop_width=args.crop_width,
            minimum_depth_m=model.config.minimum_depth_m,
            maximum_depth_m=model.config.maximum_depth_m,
            crop_mode="center",
        ),
    )
    report = evaluate_depth_methods(
        model,
        dataset,
        device=torch.device(args.device),
        batch_size=args.batch_size,
    )
    report["manifest_sha256"] = manifest_sha256
    report["checkpoint_sha256"] = metadata.sha256
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote evaluation to {args.output}")


if __name__ == "__main__":
    main()
