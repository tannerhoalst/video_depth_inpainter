#!/usr/bin/env python3
"""Validate canonical manifests, source files, and optional precomputed artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path

from temporal_depth import TemporalWindowDataset, load_training_manifest, sha256_file


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--require-artifacts", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    manifest = load_training_manifest(args.manifest)
    sequence_count = 0
    frame_count = 0
    window_count = 0
    for split in ("train", "calibration", "validation", "test"):
        entries = manifest.entries(split)
        sequence_count += len(entries)
        for entry in entries:
            root = Path(entry.root)
            for index, relative in enumerate(entry.rgb_files):
                path = root / relative
                if not path.is_file():
                    raise FileNotFoundError(path)
                if sha256_file(path) != entry.rgb_sha256[index]:
                    raise ValueError(f"RGB checksum mismatch: {path}")
            for index, relative in enumerate(entry.ground_truth_files):
                path = root / relative
                if not path.is_file():
                    raise FileNotFoundError(path)
                if sha256_file(path) != entry.ground_truth_sha256[index]:
                    raise ValueError(f"Ground-truth checksum mismatch: {path}")
            frame_count += entry.frame_count
        if entries and args.require_artifacts:
            dataset = TemporalWindowDataset(manifest, split)
            window_count += len(dataset)
            for index in range(len(dataset)):
                dataset[index]
    print(
        f"Validated {sequence_count} sequences, {frame_count} frames, "
        f"and {window_count} materialized windows."
    )


if __name__ == "__main__":
    main()
