#!/usr/bin/env python3
"""Validate canonical manifests, source files, and optional precomputed artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path

from temporal_depth.manifest import load_prepared_camera
from tqdm import tqdm

from temporal_depth import TemporalWindowDataset, load_training_manifest


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--require-artifacts", action="store_true")
    parser.add_argument(
        "--prepared-root",
        type=Path,
        help="Prepared camera root for entries without embedded poses.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    manifest = load_training_manifest(args.manifest)
    splits = ("train", "calibration", "validation", "test")
    sequence_count = sum(len(manifest.entries(split)) for split in splits)
    frame_count = sum(entry.frame_count for split in splits for entry in manifest.entries(split))
    window_count = 0
    datasets = []
    with tqdm(
        total=2 * frame_count,
        desc="Source checksum validation",
        unit="file",
        dynamic_ncols=True,
        mininterval=0.2,
    ) as progress:
        for split in splits:
            progress.set_postfix(split=split, refresh=False)
            if args.require_artifacts and manifest.entries(split):
                cameras = {}
                for entry in manifest.entries(split):
                    if entry.training_camera is None and args.prepared_root is None:
                        raise ValueError("Provide --prepared-root for geometry label validation.")
                    cameras[entry.sequence_id] = entry.training_camera or load_prepared_camera(
                        entry, args.prepared_root
                    )
                dataset = TemporalWindowDataset(
                    manifest,
                    split,
                    label_cameras=cameras,
                    file_verified=lambda _: progress.update(),
                )
                datasets.append((split, dataset))
            else:
                for entry in manifest.entries(split):
                    entry.verify_sources(file_verified=lambda _: progress.update())

    if datasets:
        window_count = sum(len(dataset) for _, dataset in datasets)
        with tqdm(
            total=window_count,
            desc="Artifact window validation",
            unit="window",
            dynamic_ncols=True,
            mininterval=0.2,
        ) as progress:
            for split, dataset in datasets:
                for index in range(len(dataset)):
                    dataset[index]
                    entry, target = dataset.samples[index]
                    progress.set_postfix(
                        split=split,
                        sequence=entry.sequence_id,
                        frame=target,
                        refresh=False,
                    )
                    progress.update()
    print(
        f"Validated {sequence_count} sequences, {frame_count} frames, "
        f"and {window_count} materialized windows."
    )


if __name__ == "__main__":
    main()
