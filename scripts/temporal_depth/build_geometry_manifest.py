#!/usr/bin/env python3
"""Create a TartanAir training variant with simulator poses and metric-depth correspondences."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image
from temporal_depth.artifacts import sha256_file
from temporal_depth.manifest import (
    TRAINING_MANIFEST_SCHEMA_VERSION,
    SequenceManifestEntry,
    load_training_manifest,
    save_training_manifest,
)
from temporal_depth.rigid_flow import TrainingCamera


def with_camera(entry: SequenceManifestEntry, prepared_root: Path) -> SequenceManifestEntry:
    sequence = prepared_root / entry.sequence_id
    poses = np.load(sequence / "poses.npy", allow_pickle=False)
    k = np.load(sequence / "K.npy", allow_pickle=False)
    indices = []
    for rgb_file, expected in zip(entry.rgb_files, entry.rgb_sha256, strict=True):
        image = sequence / "image" / Path(rgb_file).name
        if not image.stem.isdecimal() or sha256_file(image) != expected:
            raise ValueError(f"Prepared camera row cannot be matched to manifest RGB: {image}")
        # The preparer numbers output image files and pose rows together, even for strided input.
        indices.append(int(image.stem))
    with Image.open(sequence / "image" / Path(entry.rgb_files[0]).name) as image:
        size = (image.height, image.width)
    camera = TrainingCamera(size, k.tolist(), poses[indices].tolist())
    return replace(entry, training_camera=camera)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--prepared-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.resolve() == args.manifest.resolve():
        parser.error("Choose a separate output for the geometry experiment.")
    manifest = load_training_manifest(args.manifest)
    train = tuple(with_camera(entry, args.prepared_root) for entry in manifest.entries("train"))
    result = replace(
        manifest,
        schema_version=TRAINING_MANIFEST_SCHEMA_VERSION,
        splits={**manifest.splits, "train": train},
    )
    save_training_manifest(args.output, result)
    print(f"Wrote {args.output} with simulator cameras for {len(train)} training sequences.")


if __name__ == "__main__":
    main()
