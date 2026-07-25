#!/usr/bin/env python3
"""Build one sequence-disjoint canonical temporal-depth manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

from temporal_depth.config import load_config
from tqdm import tqdm

from temporal_depth import (
    ProviderIdentity,
    TrainingManifest,
    discover_prepared_sequence,
    save_training_manifest,
)


def _provider(value: Any, name: str) -> ProviderIdentity:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping.")
    return ProviderIdentity(**dict(value))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    raw = load_config(args.config)
    required = {"root", "split_file", "output", "depth_provider", "flow_provider"}
    missing = required - set(raw)
    if missing:
        raise ValueError(f"Missing manifest configuration keys: {sorted(missing)}.")
    root = Path(str(raw["root"]))
    split_path = Path(str(raw["split_file"]))
    output = Path(str(raw["output"]))
    for name, value in (("root", root), ("split_file", split_path), ("output", output)):
        if not value.is_absolute():
            resolved = (args.config.parent / value).resolve()
            if name == "root":
                root = resolved
            elif name == "split_file":
                split_path = resolved
            else:
                output = resolved
    split_payload = json.loads(split_path.read_text(encoding="utf-8"))
    raw_splits = split_payload.get("splits", split_payload)
    if not isinstance(raw_splits, Mapping):
        raise ValueError("Split file must contain a split mapping.")
    aliases = {
        "train": "train",
        "calibration": "calibration",
        "calib": "calibration",
        "validation": "validation",
        "val": "validation",
        "test": "test",
    }
    splits: dict[str, list[Any]] = {
        "train": [],
        "calibration": [],
        "validation": [],
        "test": [],
    }
    group_mode = str(raw.get("source_group_mode", "prefix"))
    fps = float(raw.get("fps", 10.0))
    sequence_specs: list[tuple[str, str]] = []
    for source_name, names in raw_splits.items():
        destination = aliases.get(str(source_name))
        if destination is None:
            raise ValueError(f"Unknown split name: {source_name!r}.")
        if not isinstance(names, list):
            raise ValueError(f"Split {source_name!r} must contain a list.")
        for sequence_name in names:
            sequence_specs.append((destination, str(sequence_name)))

    source_file_total = 0
    for _, sequence_id in sequence_specs:
        sequence_root = root / sequence_id
        source_file_total += sum(
            path.suffix.lower() in {".png", ".jpg", ".jpeg"}
            for path in (sequence_root / "image").iterdir()
        )
        source_file_total += sum(1 for _ in (sequence_root / "depth").glob("*.npy"))

    with tqdm(
        total=source_file_total,
        desc="Manifest source hashing",
        unit="file",
        dynamic_ncols=True,
        mininterval=0.2,
    ) as progress:
        for sequence_number, (destination, sequence_id) in enumerate(
            sequence_specs,
            start=1,
        ):
            group = (
                sequence_id.split("_", 1)[0]
                if group_mode == "prefix"
                else sequence_id
            )
            progress.set_postfix(
                split=destination,
                sequence=f"{sequence_number}/{len(sequence_specs)}:{sequence_id}",
                refresh=False,
            )
            splits[destination].append(
                discover_prepared_sequence(
                    root / sequence_id,
                    sequence_id=sequence_id,
                    source_group=group,
                    fps=fps,
                    file_hashed=lambda _: progress.update(),
                )
            )
    calibration_count = int(raw.get("calibration_from_validation_count", 0))
    if calibration_count:
        if splits["calibration"]:
            raise ValueError(
                "Cannot carve calibration from validation when calibration is already declared."
            )
        validation_groups = sorted(
            {entry.source_group for entry in splits["validation"]}
        )
        if not 0 < calibration_count < len(validation_groups):
            raise ValueError(
                "calibration_from_validation_count must leave at least one validation group."
            )
        selected_groups = set(validation_groups[:calibration_count])
        splits["calibration"] = [
            entry
            for entry in splits["validation"]
            if entry.source_group in selected_groups
        ]
        splits["validation"] = [
            entry
            for entry in splits["validation"]
            if entry.source_group not in selected_groups
        ]
    manifest = TrainingManifest(
        splits={name: tuple(entries) for name, entries in splits.items()},
        depth_provider=_provider(raw["depth_provider"], "depth_provider"),
        flow_provider=_provider(raw["flow_provider"], "flow_provider"),
    )
    save_training_manifest(output, manifest)
    print(f"Wrote canonical training manifest to {output}")


if __name__ == "__main__":
    main()
