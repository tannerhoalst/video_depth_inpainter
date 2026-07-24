#!/usr/bin/env python3
"""Select small, scene-diverse pilot splits from source confidence manifests."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from confidence.config_io import load_config
from confidence.manifest_schema import load_manifest_sequences

_FRAME_SUFFIXES = {".png", ".jpg", ".jpeg"}
_SCENE_DELIMITER = re.compile(r"_(?:easy|hard)_", flags=re.IGNORECASE)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    allowed = {"source_template", "output", "counts"}
    unknown = sorted(set(config) - allowed)
    if unknown:
        raise SystemExit(f"Unknown config keys: {', '.join(unknown)}")
    source_template = str(
        config.get("source_template", "manifests/confidence/tartanairv2_{split}.json")
    )
    output = Path(str(config.get("output", "artifacts/pilot_release/pilot_splits.json")))
    raw_counts = config.get("counts", {"train": 6, "val": 2, "test": 1})
    if not isinstance(raw_counts, dict) or not raw_counts:
        raise SystemExit("counts must be a non-empty split-to-count mapping.")
    counts = {str(split): int(count) for split, count in raw_counts.items()}
    if any(count < 1 for count in counts.values()):
        raise SystemExit("Every pilot split count must be positive.")
    return argparse.Namespace(
        source_template=source_template,
        output=output,
        counts=counts,
    )


def _scene_key(name: str) -> str:
    return _SCENE_DELIMITER.split(name, maxsplit=1)[0]


def _frame_count(entry: dict[str, Any]) -> int:
    rgb_dir = Path(str(entry["rgb_dir"]))
    count = sum(
        path.is_file() and path.suffix.lower() in _FRAME_SUFFIXES for path in rgb_dir.iterdir()
    )
    if count < 3:
        raise ValueError(f"Pilot sequence needs at least three RGB frames: {rgb_dir}")
    return count


def select_diverse_short_sequences(
    entries: list[dict[str, Any]],
    count: int,
) -> list[tuple[dict[str, Any], int]]:
    """Select one short sequence per scene before filling from remaining short clips."""
    ranked = sorted(
        ((entry, _frame_count(entry)) for entry in entries),
        key=lambda item: (item[1], str(item[0].get("name", ""))),
    )
    scene_representatives: list[tuple[dict[str, Any], int]] = []
    represented: set[str] = set()
    for entry, frames in ranked:
        name = str(entry.get("name", ""))
        scene = _scene_key(name)
        if scene in represented:
            continue
        represented.add(scene)
        scene_representatives.append((entry, frames))
    selected = scene_representatives[:count]
    selected_names = {str(entry.get("name", "")) for entry, _ in selected}
    if len(selected) < count:
        selected.extend(
            (entry, frames)
            for entry, frames in ranked
            if str(entry.get("name", "")) not in selected_names
        )
        selected = selected[:count]
    if len(selected) != count:
        raise ValueError(f"Requested {count} pilot sequences, but only found {len(selected)}.")
    return selected


def main() -> None:
    args = _parse_args()
    splits: dict[str, list[str]] = {}
    selection: dict[str, list[dict[str, Any]]] = {}
    for split, count in args.counts.items():
        manifest = Path(args.source_template.format(split=split))
        entries = load_manifest_sequences(manifest)
        selected = select_diverse_short_sequences(entries, count)
        splits[split] = [str(entry["name"]) for entry, _ in selected]
        selection[split] = [
            {
                "name": str(entry["name"]),
                "scene": _scene_key(str(entry["name"])),
                "frames": frames,
            }
            for entry, frames in selected
        ]

    seen: set[str] = set()
    for split, names in splits.items():
        overlap = seen.intersection(names)
        if overlap:
            raise ValueError(f"Pilot split leakage in {split}: {sorted(overlap)}")
        seen.update(names)

    payload = {
        "splits": splits,
        "meta": {
            "schema_version": "pilot-splits/v1",
            "strategy": "shortest-sequence-per-scene-then-shortest",
            "source_template": args.source_template,
            "selection": selection,
            "total_frames": sum(
                int(item["frames"]) for items in selection.values() for item in items
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote pilot split selection to {args.output}")
    for split, items in selection.items():
        frames = sum(int(item["frames"]) for item in items)
        print(f"  {split}: {len(items)} sequences, {frames} frames")


if __name__ == "__main__":
    main()
