#!/usr/bin/env python3
"""Build one sequence-disjoint canonical temporal-depth manifest."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Iterable, Mapping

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


def _source_group(sequence_id: str, mode: str) -> str:
    return sequence_id.split("_", 1)[0] if mode == "prefix" else sequence_id


def _select_group_diverse(
    sequence_ids: Iterable[str],
    *,
    limit: int | None,
    group_mode: str,
) -> list[str]:
    values = list(sequence_ids)
    if limit is None:
        return values
    if limit < 1:
        raise ValueError("Every configured sequence limit must be positive.")
    if len(values) < limit:
        raise ValueError(
            f"Requested {limit} sequences, but the source split contains only {len(values)}."
        )
    grouped: dict[str, deque[str]] = defaultdict(deque)
    for sequence_id in values:
        grouped[_source_group(sequence_id, group_mode)].append(sequence_id)
    selected: list[str] = []
    groups = sorted(grouped)
    while len(selected) < limit:
        made_progress = False
        for group in groups:
            if grouped[group]:
                selected.append(grouped[group].popleft())
                made_progress = True
                if len(selected) == limit:
                    break
        if not made_progress:
            break
    return selected


def _sequence_limits(value: Any) -> dict[str, int]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError("sequence_limits must be a mapping.")
    allowed = {"train", "calibration", "validation", "test"}
    unknown = set(value) - allowed
    if unknown:
        raise ValueError(f"Unknown sequence limit splits: {sorted(unknown)}.")
    limits = {str(split): int(limit) for split, limit in value.items()}
    if any(limit < 1 for limit in limits.values()):
        raise ValueError("Every configured sequence limit must be positive.")
    return limits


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
    split_names: dict[str, list[str]] = {
        "train": [],
        "calibration": [],
        "validation": [],
        "test": [],
    }
    group_mode = str(raw.get("source_group_mode", "prefix"))
    fps = float(raw.get("fps", 10.0))
    for source_name, names in raw_splits.items():
        destination = aliases.get(str(source_name))
        if destination is None:
            raise ValueError(f"Unknown split name: {source_name!r}.")
        if not isinstance(names, list):
            raise ValueError(f"Split {source_name!r} must contain a list.")
        split_names[destination].extend(str(sequence_name) for sequence_name in names)

    calibration_count = int(raw.get("calibration_from_validation_count", 0))
    if calibration_count:
        if split_names["calibration"]:
            raise ValueError(
                "Cannot carve calibration from validation when calibration is already declared."
            )
        validation_groups = sorted(
            {_source_group(sequence_id, group_mode) for sequence_id in split_names["validation"]}
        )
        if not 0 < calibration_count < len(validation_groups):
            raise ValueError(
                "calibration_from_validation_count must leave at least one validation group."
            )
        selected_groups = set(validation_groups[:calibration_count])
        split_names["calibration"] = [
            sequence_id
            for sequence_id in split_names["validation"]
            if _source_group(sequence_id, group_mode) in selected_groups
        ]
        split_names["validation"] = [
            sequence_id
            for sequence_id in split_names["validation"]
            if _source_group(sequence_id, group_mode) not in selected_groups
        ]

    limits = _sequence_limits(raw.get("sequence_limits"))
    for split, names in split_names.items():
        split_names[split] = _select_group_diverse(
            names,
            limit=limits.get(split),
            group_mode=group_mode,
        )
    maximum_frames = raw.get("maximum_frames_per_sequence")
    if maximum_frames is not None:
        maximum_frames = int(maximum_frames)
        if maximum_frames < 5:
            raise ValueError(
                "maximum_frames_per_sequence must permit at least one five-frame window."
            )

    sequence_specs = [
        (split, sequence_id)
        for split, names in split_names.items()
        for sequence_id in names
    ]
    source_file_total = 0
    for _, sequence_id in sequence_specs:
        sequence_root = root / sequence_id
        rgb_count = sum(
            path.suffix.lower() in {".png", ".jpg", ".jpeg"}
            for path in (sequence_root / "image").iterdir()
        )
        depth_count = sum(1 for _ in (sequence_root / "depth").glob("*.npy"))
        if maximum_frames is not None:
            rgb_count = min(rgb_count, maximum_frames)
            depth_count = min(depth_count, maximum_frames)
        source_file_total += rgb_count + depth_count

    splits: dict[str, list[Any]] = {split: [] for split in split_names}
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
            group = _source_group(sequence_id, group_mode)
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
                    maximum_frames=maximum_frames,
                    file_hashed=lambda _: progress.update(),
                )
            )
    manifest = TrainingManifest(
        splits={name: tuple(entries) for name, entries in splits.items()},
        depth_provider=_provider(raw["depth_provider"], "depth_provider"),
        flow_provider=_provider(raw["flow_provider"], "flow_provider"),
    )
    save_training_manifest(output, manifest)
    print(f"Wrote canonical training manifest to {output}")


if __name__ == "__main__":
    main()
