#!/usr/bin/env python3
"""Build strict PoseSSM manifests from prepared sequence folders."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from confidence.config_io import load_config
from pose_ssm.manifest_schema import build_pose_manifest_payload

_DEFAULTS: dict[str, object] = {
    "out_dir": None,
    "out_prefix": "tartanairv2_pose_ssm",
    "tartanair_root": None,
    "tartanair_pattern": "*",
    "prefix": "mono",
    "require_warp_teacher": True,
    "tartanair_split_json": None,
    "tartanair_split_dir": None,
    "tartanair_split_default": "train",
}


def _merge_strict_defaults(overrides: Dict[str, object]) -> Dict[str, object]:
    unknown = sorted(set(overrides) - set(_DEFAULTS))
    if unknown:
        raise SystemExit(f"Unknown config keys: {', '.join(unknown)}")
    merged = dict(_DEFAULTS)
    merged.update(overrides)
    return merged


def parse_args() -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, help="Optional YAML/JSON config file.")
    pre_args, _ = pre.parse_known_args()
    defaults = _merge_strict_defaults(load_config(pre_args.config))

    p = argparse.ArgumentParser(description="Build strict PoseSSM manifests.")
    p.add_argument("--config", type=Path, help="Optional YAML/JSON config file.")
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--out-prefix", type=str)
    p.add_argument("--tartanair-root", type=Path, help="Prepared sequence root directory.")
    p.add_argument("--tartanair-pattern", type=str)
    p.add_argument("--prefix", type=str, help="Frame prefix used in artifact file names.")
    p.add_argument(
        "--require-warp-teacher",
        type=lambda x: str(x).strip().lower() in {"1", "true", "yes", "y"},
        help="Require confidence/labels/*_r_warp_teacher_*.npy coverage.",
    )
    p.add_argument(
        "--tartanair-split-json",
        type=Path,
        help='Optional split JSON containing {"splits": {...}}.',
    )
    p.add_argument(
        "--tartanair-split-dir",
        type=Path,
        help="Optional directory containing train.txt / val.txt / test.txt.",
    )
    p.add_argument(
        "--tartanair-split-default",
        type=str,
        choices=["train", "val", "test", "none"],
        help="Split name used when split files are not provided.",
    )
    p.set_defaults(**defaults)
    return p.parse_args()


def _list_rgb_paths(rgb_dir: Path) -> List[Path]:
    exts = {".png", ".jpg", ".jpeg"}
    return sorted([p for p in rgb_dir.iterdir() if p.is_file() and p.suffix.lower() in exts])


def _missing_indexed_files(
    base_dir: Path,
    template: str,
    *,
    indices: Sequence[int],
    preview_limit: int = 3,
) -> tuple[int, list[str]]:
    missing_count = 0
    preview: list[str] = []
    for idx in indices:
        path = base_dir / template.format(idx=idx)
        if path.exists():
            continue
        missing_count += 1
        if len(preview) < preview_limit:
            preview.append(path.name)
    return missing_count, preview


def _load_splits(split_json: Optional[Path], split_dir: Optional[Path]) -> Dict[str, List[str]]:
    def _normalize(split_name: str, items: object, source: Path) -> List[str]:
        if not isinstance(items, list):
            raise SystemExit(f"Split '{split_name}' in {source} must be a list of names.")
        names: List[str] = []
        for idx, item in enumerate(items):
            if not isinstance(item, str) or not item.strip():
                raise SystemExit(
                    f"Split '{split_name}' in {source} has invalid entry at index {idx}: {item!r}"
                )
            names.append(item.strip())
        dup = sorted({name for name in names if names.count(name) > 1})
        if dup:
            raise SystemExit(f"Split '{split_name}' in {source} has duplicate names: {dup}")
        return names

    splits: Dict[str, List[str]] = {}
    if split_json is not None:
        payload = json.loads(split_json.read_text())
        raw = payload.get("splits")
        if not isinstance(raw, dict):
            raise SystemExit(f"Split JSON missing object field 'splits': {split_json}")
        for split_name, items in raw.items():
            if not isinstance(split_name, str) or not split_name.strip():
                raise SystemExit(f"Invalid split name in {split_json}: {split_name!r}")
            splits[split_name] = _normalize(split_name, items, split_json)

    if split_dir is not None:
        for split_name in ("train", "val", "test"):
            split_path = split_dir / f"{split_name}.txt"
            if not split_path.exists():
                raise SystemExit(f"Missing split file: {split_path}")
            lines = [line.strip() for line in split_path.read_text().splitlines() if line.strip()]
            splits[split_name] = _normalize(split_name, lines, split_path)

    seen: Dict[str, str] = {}
    overlaps: Dict[str, List[str]] = {}
    for split_name, names in splits.items():
        for seq_name in names:
            prev = seen.get(seq_name)
            if prev is not None and prev != split_name:
                key = f"{prev},{split_name}"
                overlaps.setdefault(key, []).append(seq_name)
            else:
                seen[seq_name] = split_name
    if overlaps:
        detail = "; ".join(
            f"{pair}: {sorted(set(names))}" for pair, names in sorted(overlaps.items())
        )
        raise SystemExit(f"Split leakage detected (same sequence in multiple splits): {detail}")
    return splits


def _collect_sequence_entry(
    seq_dir: Path,
    *,
    prefix: str,
    require_warp_teacher: bool,
) -> tuple[Optional[Dict[str, Any]], List[str]]:
    rgb_dir = seq_dir / "image"
    if not rgb_dir.exists():
        return None, []

    missing: List[str] = []
    rgb_paths = _list_rgb_paths(rgb_dir)
    if not rgb_paths:
        missing.append("image/*.png|*.jpg|*.jpeg")

    depthpro_dir = seq_dir / "depthpro"
    invdepth_dir = depthpro_dir / "invdepth"
    intrinsics_npy = seq_dir / "K.npy"
    poses_npy = seq_dir / "poses.npy"
    confidence_dir = seq_dir / "confidence"
    labels_dir = confidence_dir / "labels"

    if not depthpro_dir.exists():
        missing.append("depthpro/")
    if not invdepth_dir.exists():
        missing.append("depthpro/invdepth/")
    if not intrinsics_npy.exists():
        missing.append("K.npy")
    if not poses_npy.exists():
        missing.append("poses.npy")
    if require_warp_teacher and not labels_dir.exists():
        missing.append("confidence/labels/")

    if intrinsics_npy.exists():
        K = np.load(intrinsics_npy).astype(np.float32)
        if K.shape != (3, 3):
            missing.append(f"K.npy shape {K.shape}, expected (3,3)")

    frame_count = len(rgb_paths)
    if poses_npy.exists():
        poses = np.load(poses_npy).astype(np.float32)
        if poses.ndim != 3 or poses.shape[1:] != (4, 4):
            missing.append(f"poses.npy shape {poses.shape}, expected (N,4,4)")
        elif frame_count > 0 and poses.shape[0] < frame_count:
            missing.append(f"poses.npy count {poses.shape[0]} < frame_count {frame_count}")

    if frame_count > 0 and invdepth_dir.exists():
        missing_count, preview = _missing_indexed_files(
            invdepth_dir,
            f"{prefix}_invdepth_{{idx:06d}}.npy",
            indices=range(frame_count),
        )
        if missing_count > 0:
            preview_text = ", ".join(preview)
            suffix = " ..." if missing_count > len(preview) else ""
            missing.append(
                f"depthpro/invdepth missing {missing_count}/{frame_count} indexed files "
                f"(e.g. {preview_text}{suffix})"
            )

    if require_warp_teacher and frame_count > 1 and labels_dir.exists():
        missing_count, preview = _missing_indexed_files(
            labels_dir,
            f"{prefix}_r_warp_teacher_{{idx:06d}}.npy",
            indices=range(1, frame_count),
        )
        if missing_count > 0:
            preview_text = ", ".join(preview)
            suffix = " ..." if missing_count > len(preview) else ""
            missing.append(
                f"confidence/labels missing {missing_count}/{frame_count - 1} warp teacher files "
                f"(e.g. {preview_text}{suffix})"
            )

    if missing:
        return None, missing

    entry: Dict[str, Any] = {
        "dataset": "tartanairv2",
        "name": seq_dir.name,
        "rgb_dir": str(rgb_dir),
        "depthpro_dir": str(depthpro_dir),
        "intrinsics_npy": str(intrinsics_npy),
        "poses_npy": str(poses_npy),
        "prefix": prefix,
    }
    if confidence_dir.exists():
        entry["confidence_dir"] = str(confidence_dir)
    return entry, []


def _collect_split(
    split_name: str,
    *,
    splits: Dict[str, List[str]],
    sequences: List[Dict[str, Any]],
    split_default: str,
) -> List[Dict[str, Any]]:
    by_name = {str(entry.get("name", "")): entry for entry in sequences if entry.get("name")}
    if splits:
        seq_names = splits.get(split_name, [])
        seqs: List[Dict[str, Any]] = []
        missing: List[str] = []
        for seq_name in seq_names:
            if seq_name in by_name:
                seqs.append(by_name[seq_name])
            else:
                missing.append(seq_name)
        if missing:
            raise SystemExit(
                "Split references sequences missing from prepared root or required artifacts.\n"
                f"split={split_name}, missing={sorted(set(missing))}"
            )
        return seqs
    if split_default != "none" and split_name == split_default:
        return list(sequences)
    return []


def _ordered_splits(names: Sequence[str]) -> List[str]:
    base = ["train", "val", "test"]
    rest = sorted([name for name in names if name not in base])
    return [name for name in base if name in names] + rest


def main() -> None:
    args = parse_args()
    if args.out_dir is None:
        raise SystemExit("Provide --out-dir (or set out_dir in --config).")
    if args.tartanair_root is None:
        raise SystemExit("Provide --tartanair-root (or set tartanair_root in --config).")

    seq_dirs = [p for p in sorted(args.tartanair_root.glob(args.tartanair_pattern)) if p.is_dir()]
    if not seq_dirs:
        raise SystemExit(
            f"No sequences found under {args.tartanair_root} matching {args.tartanair_pattern}."
        )

    sequences: List[Dict[str, Any]] = []
    incomplete: Dict[str, List[str]] = {}
    for seq_dir in seq_dirs:
        entry, missing = _collect_sequence_entry(
            seq_dir,
            prefix=str(args.prefix),
            require_warp_teacher=bool(args.require_warp_teacher),
        )
        if missing:
            incomplete[str(seq_dir)] = missing
            continue
        if entry is not None:
            sequences.append(entry)

    if incomplete:
        details = "\n".join(
            f"- {seq}: missing {', '.join(missing)}"
            for seq, missing in sorted(incomplete.items())
        )
        raise SystemExit(
            "Prepared root contains incomplete sequences for PoseSSM manifest construction.\n"
            "Fix the missing artifacts first:\n"
            f"{details}"
        )

    if not sequences:
        raise SystemExit("No complete sequences found for PoseSSM manifest construction.")

    splits = _load_splits(args.tartanair_split_json, args.tartanair_split_dir)
    split_names: List[str] = []
    if splits:
        split_names = _ordered_splits(list(splits.keys()))
    elif args.tartanair_split_default != "none":
        split_names = [str(args.tartanair_split_default)]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if split_names:
        for split_name in split_names:
            seqs = _collect_split(
                split_name,
                splits=splits,
                sequences=sequences,
                split_default=str(args.tartanair_split_default),
            )
            out_path = args.out_dir / f"{args.out_prefix}_{split_name}.json"
            payload = build_pose_manifest_payload(
                seqs,
                meta={
                    "dataset": "tartanairv2",
                    "split": split_name,
                    "prefix": str(args.prefix),
                    "require_warp_teacher": bool(args.require_warp_teacher),
                    "tartanair_split_json": (
                        str(args.tartanair_split_json) if args.tartanair_split_json else None
                    ),
                },
            )
            out_path.write_text(json.dumps(payload, indent=2))
            print(f"Wrote {len(seqs)} sequences to {out_path}")
    else:
        out_path = args.out_dir / f"{args.out_prefix}.json"
        payload = build_pose_manifest_payload(
            sequences,
            meta={
                "dataset": "tartanairv2",
                "split": None,
                "prefix": str(args.prefix),
                "require_warp_teacher": bool(args.require_warp_teacher),
                "tartanair_split_json": (
                    str(args.tartanair_split_json) if args.tartanair_split_json else None
                ),
            },
        )
        out_path.write_text(json.dumps(payload, indent=2))
        print(f"Wrote {len(sequences)} sequences to {out_path}")


if __name__ == "__main__":
    main()
