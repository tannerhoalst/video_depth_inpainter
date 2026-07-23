#!/usr/bin/env python3
"""Build a TartanAir v2-only ConfidenceNet manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from confidence.config_io import load_config
from confidence.manifest_schema import build_manifest_payload


def _apply_config_defaults(parser: argparse.ArgumentParser, defaults: Dict[str, object]) -> None:
    if not defaults:
        return
    valid = {action.dest for action in parser._actions}
    unknown = sorted(set(defaults) - valid)
    if unknown:
        raise SystemExit(f"Unknown config keys: {', '.join(unknown)}")
    parser.set_defaults(**defaults)


def parse_args() -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, help="Optional YAML/JSON config.")
    pre_args, _ = pre.parse_known_args()
    defaults = load_config(pre_args.config)

    p = argparse.ArgumentParser(description="Build a TartanAir v2 ConfidenceNet manifest.")
    p.add_argument("--config", type=Path, help="Optional YAML/JSON config.")
    p.add_argument("--out-dir", type=Path)
    p.add_argument(
        "--out-prefix", type=str, default="tartanairv2", help="Output manifest name prefix."
    )
    p.add_argument("--include-incomplete", action="store_true")
    p.add_argument("--geometry-artifact-id", default="geometry-v2")

    p.add_argument("--tartanair-root", type=Path, help="Prepared TartanAir v2 sequences root.")
    p.add_argument(
        "--tartanair-pattern", type=str, default="*", help="Glob for TartanAir v2 sequences."
    )
    p.add_argument(
        "--tartanair-split-json", type=Path, help='Optional split JSON with {"splits": {...}}.'
    )
    p.add_argument(
        "--tartanair-split-dir",
        type=Path,
        help="Optional dir containing train.txt/val.txt/test.txt.",
    )
    p.add_argument(
        "--tartanair-split-default",
        type=str,
        default="train",
        choices=["train", "val", "test", "none"],
        help="Split name for TartanAir v2 when no splits are provided.",
    )
    _apply_config_defaults(p, defaults)
    return p.parse_args()


def _sequence_entry(
    seq_dir: Path,
    include_incomplete: bool,
    geometry_artifact_id: str = "geometry-v2",
) -> Optional[Dict[str, Any]]:
    rgb_dir = seq_dir / "image"
    if not rgb_dir.exists():
        return None
    intr = seq_dir / "K.npy"
    if not intr.exists():
        raise SystemExit(f"Missing K.npy in {seq_dir}")
    poses = seq_dir / "poses.npy"

    depthpro_dir = seq_dir / "depthpro"
    invdepth_dir = depthpro_dir / "invdepth"
    mgt_dir = depthpro_dir / "m_gt"
    confidence_dir = seq_dir / "confidence"
    labels_dir = confidence_dir / "labels"
    maps_dir = seq_dir / "geometry" / "maps"
    meta_dir = confidence_dir / "meta"
    u_scale = meta_dir / "mono_u_scale.npy"
    m_scale = meta_dir / "mono_m_scale.npy"
    mc_dir = confidence_dir / "mc"
    if not include_incomplete:
        if not depthpro_dir.exists():
            return None
        if not invdepth_dir.exists():
            return None
        if not mgt_dir.exists():
            return None
        if not labels_dir.exists():
            return None
        if not mc_dir.exists():
            return None
        if not u_scale.exists():
            return None
        if not m_scale.exists():
            return None
        if not poses.exists():
            return None
        required_patterns = [
            (depthpro_dir, "mono_depth_*.npy"),
            (depthpro_dir, "mono_g_invdepth_*.npy"),
            (invdepth_dir, "mono_invdepth_*.npy"),
            (mgt_dir, "mono_m_gt_*.npy"),
            (labels_dir, "mono_c_covis_prev_*.npy"),
            (labels_dir, "mono_c_covis_next_*.npy"),
            (labels_dir, "mono_covis_boundary_*.npy"),
            (labels_dir, "mono_covis_dist_*.npy"),
            (labels_dir, "mono_e_u_*.npy"),
            (labels_dir, "mono_y_u_*.npy"),
            (labels_dir, "mono_m_eu_*.npy"),
            (labels_dir, "mono_e_u_prev_*.npy"),
            (labels_dir, "mono_e_u_next_*.npy"),
            (labels_dir, "mono_y_u_prev_*.npy"),
            (labels_dir, "mono_y_u_next_*.npy"),
            (labels_dir, "mono_m_eu_prev_*.npy"),
            (labels_dir, "mono_m_eu_next_*.npy"),
            (labels_dir, "mono_e_rel_*.npy"),
            (labels_dir, "mono_y_m_*.npy"),
            (labels_dir, "mono_valid_prev_*.npy"),
            (labels_dir, "mono_valid_next_*.npy"),
            (labels_dir, "mono_valid_temporal_*.npy"),
            (mc_dir, "mono_rho_resid_prev_filled_*.npy"),
            (mc_dir, "mono_rho_resid_next_filled_*.npy"),
            (mc_dir, "mono_mc_valid_prev_*.npy"),
            (mc_dir, "mono_mc_valid_next_*.npy"),
        ]
        for base_dir, pattern in required_patterns:
            if not any(base_dir.glob(pattern)):
                return None
        for required in (
            mc_dir / "mono_mc_source_prev.npy",
            mc_dir / "mono_mc_source_next.npy",
            mc_dir / "mono_mc_source_schema.json",
        ):
            if not required.exists():
                return None
        frame_count = sum(
            1
            for path in rgb_dir.iterdir()
            if path.suffix.lower() in {".png", ".jpg", ".jpeg"}
        )
        pair_root = seq_dir / "geometry" / "pairs"
        for index in range(max(0, frame_count - 1)):
            stem = f"{index:06d}_{index + 1:06d}_{geometry_artifact_id}"
            if not (pair_root / f"{stem}.npz").exists():
                return None
            if not (pair_root / f"{stem}.json").exists():
                return None

    entry = {
        "dataset": "tartanairv2",
        "name": seq_dir.name,
        "rgb_dir": str(rgb_dir),
        "depthpro_dir": str(depthpro_dir),
        "invdepth_dir": str(invdepth_dir),
        "mgt_dir": str(mgt_dir),
        "confidence_dir": str(confidence_dir),
        "labels_dir": str(labels_dir),
        "mc_dir": str(mc_dir),
        "mc_source_prev": str(mc_dir / "mono_mc_source_prev.npy"),
        "mc_source_next": str(mc_dir / "mono_mc_source_next.npy"),
        "mc_source_schema": str(mc_dir / "mono_mc_source_schema.json"),
        "mprev_dir": str(maps_dir),
        "mnext_dir": str(maps_dir),
        "geometry_pairs_dir": str(seq_dir / "geometry" / "pairs"),
        "geometry_artifact_id": geometry_artifact_id,
        "intrinsics_npy": str(intr),
        "poses_npy": str(poses),
        "u_scale": str(u_scale),
        "m_scale": str(m_scale),
        "prefix": "mono",
    }
    return entry


def _load_splits(split_json: Optional[Path], split_dir: Optional[Path]) -> Dict[str, List[str]]:
    def _normalize_split_entries(
        split_name: str,
        items: object,
        *,
        source: Path,
    ) -> List[str]:
        if not isinstance(items, list):
            raise SystemExit(
                f"Split '{split_name}' in {source} must be a list of sequence names."
            )
        names: List[str] = []
        for idx, item in enumerate(items):
            if not isinstance(item, str) or not item.strip():
                raise SystemExit(
                    f"Split '{split_name}' in {source} has invalid entry at index {idx}: {item!r}"
                )
            names.append(item.strip())
        dup = sorted({name for name in names if names.count(name) > 1})
        if dup:
            raise SystemExit(
                f"Split '{split_name}' in {source} has duplicate sequence names: {dup}"
            )
        return names

    splits: Dict[str, List[str]] = {}
    if split_json:
        payload = json.loads(split_json.read_text())
        if not isinstance(payload, dict) or "splits" not in payload:
            raise SystemExit(f"Split JSON missing 'splits': {split_json}")
        raw_splits = payload["splits"]
        if not isinstance(raw_splits, dict):
            raise SystemExit(f"Split JSON field 'splits' must be an object: {split_json}")
        for split_name, items in raw_splits.items():
            if not isinstance(split_name, str) or not split_name.strip():
                raise SystemExit(f"Invalid split name in {split_json}: {split_name!r}")
            splits[split_name] = _normalize_split_entries(
                split_name,
                items,
                source=split_json,
            )
    if split_dir:
        for key in ("train", "val", "test"):
            split_path = split_dir / f"{key}.txt"
            if not split_path.exists():
                raise SystemExit(f"Missing split file: {split_path}")
            splits[key] = _normalize_split_entries(
                key,
                [s.strip() for s in split_path.read_text().splitlines() if s.strip()],
                source=split_path,
            )

    seen: Dict[str, str] = {}
    overlaps: Dict[str, List[str]] = {}
    for split_name, names in splits.items():
        for name in names:
            prev = seen.get(name)
            if prev is not None and prev != split_name:
                key = f"{prev},{split_name}"
                overlaps.setdefault(key, []).append(name)
            else:
                seen[name] = split_name
    if overlaps:
        detail = "; ".join(
            f"{pair}: {sorted(set(names))}" for pair, names in sorted(overlaps.items())
        )
        raise SystemExit(f"Split leakage detected (sequence appears in multiple splits): {detail}")
    return splits


def _collect_split(
    split_name: str,
    splits: Dict[str, List[str]],
    sequences: List[Dict[str, Any]],
    split_default: str,
) -> List[Dict[str, Any]]:
    by_name = {str(s.get("name", "")): s for s in sequences if s.get("name")}
    if splits:
        seq_names = splits.get(split_name, [])
        seqs: List[Dict[str, Any]] = []
        missing: List[str] = []
        for s in seq_names:
            if s in by_name:
                seqs.append(by_name[s])
            else:
                missing.append(s)
        if missing:
            raise SystemExit(
                "Split references sequences missing from prepared root or required artifacts.\n"
                f"split={split_name}, missing={sorted(set(missing))}"
            )
        return seqs

    if split_default != "none" and split_name == split_default:
        return list(sequences)
    return []


def _ordered_splits(names: List[str]) -> List[str]:
    base = ["train", "val", "test"]
    rest = sorted([n for n in names if n not in base])
    return [n for n in base if n in names] + rest


def main() -> None:
    args = parse_args()
    if args.out_dir is None:
        raise SystemExit("Provide --out-dir (or set out_dir in --config).")
    if args.tartanair_root is None:
        raise SystemExit("Provide --tartanair-root (or set tartanair_root in --config).")

    seq_dirs = [p for p in sorted(args.tartanair_root.glob(args.tartanair_pattern)) if p.is_dir()]
    if not seq_dirs:
        raise SystemExit(
            f"No sequences found under {args.tartanair_root} matching {args.tartanair_pattern}"
        )

    sequences: List[Dict[str, Any]] = []
    for d in seq_dirs:
        ent = _sequence_entry(
            d,
            bool(args.include_incomplete),
            str(args.geometry_artifact_id),
        )
        if ent is not None:
            sequences.append(ent)
    if not sequences:
        raise SystemExit(
            "No complete sequences found for manifest construction. "
            "Run precompute steps or pass --include-incomplete explicitly."
        )

    splits = _load_splits(args.tartanair_split_json, args.tartanair_split_dir)
    split_names: List[str] = []
    if splits:
        names = set(splits.keys())
        split_names = _ordered_splits(list(names))
    elif args.tartanair_split_default != "none":
        split_names = [args.tartanair_split_default]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if split_names:
        for split_name in split_names:
            seqs = _collect_split(split_name, splits, sequences, args.tartanair_split_default)
            out_path = args.out_dir / f"{args.out_prefix}_{split_name}.json"
            payload = build_manifest_payload(
                seqs,
                meta={
                    "dataset": "tartanairv2",
                    "split": split_name,
                    "tartanair_split_json": (
                        str(args.tartanair_split_json) if args.tartanair_split_json else None
                    ),
                },
            )
            out_path.write_text(json.dumps(payload, indent=2))
            print(f"Wrote {len(seqs)} sequences to {out_path}")
    else:
        out_path = args.out_dir / f"{args.out_prefix}.json"
        payload = build_manifest_payload(
            sequences,
            meta={
                "dataset": "tartanairv2",
                "split": None,
                "tartanair_split_json": (
                    str(args.tartanair_split_json) if args.tartanair_split_json else None
                ),
            },
        )
        out_path.write_text(json.dumps(payload, indent=2))
        print(f"Wrote {len(sequences)} sequences to {out_path}")


if __name__ == "__main__":
    main()
