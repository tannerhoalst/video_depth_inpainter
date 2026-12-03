#!/usr/bin/env python3
"""Create a TartanAir training variant with simulator poses and metric-depth correspondences."""

import argparse
from dataclasses import replace
from pathlib import Path

from temporal_depth.manifest import (
    TRAINING_MANIFEST_SCHEMA_VERSION,
    load_prepared_camera,
    load_training_manifest,
    save_training_manifest,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--prepared-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.resolve() == args.manifest.resolve():
        parser.error("Choose a separate output for the geometry experiment.")
    manifest = load_training_manifest(args.manifest)
    train = tuple(
        replace(entry, training_camera=load_prepared_camera(entry, args.prepared_root))
        for entry in manifest.entries("train")
    )
    result = replace(
        manifest,
        schema_version=TRAINING_MANIFEST_SCHEMA_VERSION,
        splits={**manifest.splits, "train": train},
    )
    save_training_manifest(args.output, result)
    print(f"Wrote {args.output} with simulator cameras for {len(train)} training sequences.")


if __name__ == "__main__":
    main()
