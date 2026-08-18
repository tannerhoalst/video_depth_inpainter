#!/usr/bin/env python3
"""Build a resumable, source-group-disjoint rectangular stereo corpus manifest."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Mapping

from inpainter.stereo_manifest import (
    SPLITS,
    build_stereo_corpus_manifest,
    discover_stereo_pairs,
    save_stereo_corpus_manifest,
)
from temporal_depth.config import load_config
from tqdm import tqdm


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping.")
    return value


def _resolve(config: Path, value: Any) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else (config.parent / path).resolve()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    raw = load_config(args.config)
    required = {"root", "output", "checksum_cache", "split_seed", "split_counts"}
    missing = required - set(raw)
    if missing:
        raise ValueError(f"Missing stereo manifest configuration keys: {sorted(missing)}.")
    root = _resolve(args.config, raw["root"])
    output = _resolve(args.config, raw["output"])
    checksum_cache = _resolve(args.config, raw["checksum_cache"])
    split_counts_raw = _mapping(raw["split_counts"], "split_counts")
    split_counts = {split: int(split_counts_raw[split]) for split in SPLITS}
    rig_mapping_raw = _mapping(raw.get("rig_mapping", {}), "rig_mapping")
    rig_mapping = {str(group): str(rig) for group, rig in rig_mapping_raw.items()}
    rectification_mapping_raw = _mapping(
        raw.get("rectification_mapping", {}), "rectification_mapping"
    )
    rectification_mapping = {
        str(pair_id): str(unit_id) for pair_id, unit_id in rectification_mapping_raw.items()
    }
    file_count = 2 * len(discover_stereo_pairs(root))
    with tqdm(
        total=file_count,
        desc="Stereo source hashing and probing",
        unit="file",
        dynamic_ncols=True,
        mininterval=0.2,
    ) as progress:

        def advance(path: Path, reused: bool) -> None:
            progress.set_postfix(
                file=path.name,
                checksum="reused" if reused else "computed",
                refresh=False,
            )
            progress.update()

        manifest = build_stereo_corpus_manifest(
            root,
            checksum_cache=checksum_cache,
            split_counts=split_counts,
            split_seed=str(raw["split_seed"]),
            rig_mapping=rig_mapping,
            rectification_mapping=rectification_mapping,
            progress=advance,
        )
    save_stereo_corpus_manifest(output, manifest)
    groups = {pair.source_group for pair in manifest.pairs}
    rigs = {pair.rig_id for pair in manifest.pairs}
    rectification_units = {pair.rectification_unit_id for pair in manifest.pairs}
    print(
        f"Wrote {len(manifest.pairs)} stereo pairs from {len(groups)} source groups "
        f"across {len(rigs)} declared rigs and {len(rectification_units)} rectification "
        f"units to {output}"
    )


if __name__ == "__main__":
    main()
