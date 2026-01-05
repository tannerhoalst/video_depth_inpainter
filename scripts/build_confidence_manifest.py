#!/usr/bin/env python3
"""Build a unified ConfidenceNet manifest across Hypersim + TartanAir v2."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from confidence.config_io import load_config


def parse_args() -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, help="Optional YAML/JSON config.")
    pre_args, _ = pre.parse_known_args()
    defaults = load_config(pre_args.config)

    p = argparse.ArgumentParser(description="Build a unified ConfidenceNet manifest.")
    p.add_argument("--config", type=Path, help="Optional YAML/JSON config.")
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--out-prefix", type=str, default="hypersim_tartanair", help="Output manifest name prefix.")
    p.add_argument("--include-incomplete", action="store_true")

    p.add_argument("--hypersim-root", type=Path, help="Prepared Hypersim sequences root.")
    p.add_argument("--hypersim-pattern", type=str, default="*", help="Glob for hypersim sequences.")
    p.add_argument("--baseline-hypersim-default", type=float, default=0.065)
    p.add_argument("--hypersim-split-json", type=Path, help="Optional split JSON from improved_hypersim_download.py.")
    p.add_argument("--hypersim-split-dir", type=Path, help="Optional dir containing train.txt/val.txt/test.txt.")
    p.add_argument(
        "--hypersim-split-default",
        type=str,
        default="train",
        choices=["train", "val", "test", "none"],
        help="Split name for Hypersim when no splits are provided.",
    )

    p.add_argument("--tartanair-root", type=Path, help="Prepared TartanAir v2 sequences root.")
    p.add_argument("--tartanair-pattern", type=str, default="*", help="Glob for TartanAir v2 sequences.")
    p.add_argument("--baseline-tartanair-default", type=float, default=0.065)
    p.add_argument("--tartanair-split-json", type=Path, help="Optional split JSON with {\"splits\": {...}}.")
    p.add_argument("--tartanair-split-dir", type=Path, help="Optional dir containing train.txt/val.txt/test.txt.")
    p.add_argument(
        "--tartanair-split-default",
        type=str,
        default="train",
        choices=["train", "val", "test", "none"],
        help="Split name for TartanAir v2 when no splits are provided.",
    )
    if defaults:
        p.set_defaults(**defaults)
    return p.parse_args()


def _read_baseline(seq_dir: Path, default: float) -> float:
    p = seq_dir / "baseline.txt"
    if p.exists():
        return float(p.read_text().strip().split()[0])
    return float(default)


def _sequence_entry(
    seq_dir: Path,
    dataset: str,
    baseline_default: float,
    include_incomplete: bool,
) -> Optional[Dict[str, Any]]:
    rgb_dir = seq_dir / "image"
    if not rgb_dir.exists():
        return None
    intr = seq_dir / "K.npy"
    if not intr.exists():
        raise SystemExit(f"Missing K.npy in {seq_dir}")

    depthpro_dir = seq_dir / "depthpro"
    labels_dir = seq_dir / "confidence" / "labels"
    if not include_incomplete:
        if not depthpro_dir.exists():
            return None
        if not labels_dir.exists():
            return None

    return {
        "dataset": dataset,
        "name": seq_dir.name,
        "rgb_dir": str(rgb_dir),
        "depthpro_dir": str(depthpro_dir),
        "invdepth_dir": str(depthpro_dir / "invdepth"),
        "mgt_dir": str(depthpro_dir / "m_gt"),
        "labels_dir": str(labels_dir),
        "mcovis_dir": str(seq_dir / "geometry" / "masks"),
        "intrinsics_npy": str(intr),
        "baseline": _read_baseline(seq_dir, baseline_default),
        "prefix": "mono",
    }


def _load_splits(split_json: Optional[Path], split_dir: Optional[Path]) -> Dict[str, List[str]]:
    splits: Dict[str, List[str]] = {}
    if split_json:
        payload = json.loads(split_json.read_text())
        if not isinstance(payload, dict) or "splits" not in payload:
            raise SystemExit(f"Split JSON missing 'splits': {split_json}")
        splits = {k: list(v) for k, v in payload["splits"].items()}
    if split_dir:
        for key in ("train", "val", "test"):
            split_path = split_dir / f"{key}.txt"
            if not split_path.exists():
                raise SystemExit(f"Missing split file: {split_path}")
            splits[key] = [s.strip() for s in split_path.read_text().splitlines() if s.strip()]
    return splits


def _collect_hypersim_split(
    split_name: str,
    splits: Dict[str, List[str]],
    sequences: List[Dict[str, Any]],
    split_default: str,
) -> List[Dict[str, Any]]:
    by_name = {str(s.get("name", "")): s for s in sequences if s.get("name")}
    by_base: Dict[str, List[Dict[str, Any]]] = {}
    for s in sequences:
        name = str(s.get("name", ""))
        base = re.sub(r"_cam_\d+$", "", name)
        by_base.setdefault(base, []).append(s)

    if splits:
        scene_names = splits.get(split_name, [])
        seqs: List[Dict[str, Any]] = []
        missing: List[str] = []
        for s in scene_names:
            if s in by_name:
                seqs.append(by_name[s])
            elif s in by_base:
                seqs.extend(by_base[s])
                if len(by_base[s]) > 1:
                    print(f"[warn] hypersim {split_name}: scene {s} matches multiple cameras; including all.")
            else:
                missing.append(s)
        if missing:
            print(f"[warn] hypersim {split_name}: missing {len(missing)} scenes in prepared root.")
        return seqs

    if split_default != "none" and split_name == split_default:
        return list(sequences)
    return []


def _collect_simple_split(
    split_name: str,
    splits: Dict[str, List[str]],
    sequences: List[Dict[str, Any]],
    split_default: str,
    label: str,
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
            print(f"[warn] {label} {split_name}: missing {len(missing)} sequences in prepared root.")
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
    if args.hypersim_root is None and args.tartanair_root is None:
        raise SystemExit("Provide at least one of --hypersim-root or --tartanair-root.")

    hypersim_sequences: List[Dict[str, Any]] = []
    if args.hypersim_root is not None:
        seq_dirs = [p for p in sorted(args.hypersim_root.glob(args.hypersim_pattern)) if p.is_dir()]
        if not seq_dirs:
            raise SystemExit(f"No sequences found under {args.hypersim_root} matching {args.hypersim_pattern}")
        for d in seq_dirs:
            ent = _sequence_entry(d, "hypersim", args.baseline_hypersim_default, bool(args.include_incomplete))
            if ent is not None:
                hypersim_sequences.append(ent)

    tartanair_sequences: List[Dict[str, Any]] = []
    if args.tartanair_root is not None:
        seq_dirs = [p for p in sorted(args.tartanair_root.glob(args.tartanair_pattern)) if p.is_dir()]
        if not seq_dirs:
            raise SystemExit(f"No sequences found under {args.tartanair_root} matching {args.tartanair_pattern}")
        for d in seq_dirs:
            ent = _sequence_entry(d, "tartanairv2", args.baseline_tartanair_default, bool(args.include_incomplete))
            if ent is not None:
                tartanair_sequences.append(ent)

    hyp_splits = _load_splits(args.hypersim_split_json, args.hypersim_split_dir)
    tan_splits = _load_splits(args.tartanair_split_json, args.tartanair_split_dir)

    split_names: List[str] = []
    if hyp_splits or tan_splits:
        names = set(hyp_splits.keys()) | set(tan_splits.keys())
        if not hyp_splits and hypersim_sequences and args.hypersim_split_default != "none":
            names.add(args.hypersim_split_default)
        if not tan_splits and tartanair_sequences and args.tartanair_split_default != "none":
            names.add(args.tartanair_split_default)
        split_names = _ordered_splits(list(names))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if split_names:
        for split_name in split_names:
            seqs = []
            seqs += _collect_hypersim_split(
                split_name,
                hyp_splits,
                hypersim_sequences,
                args.hypersim_split_default,
            )
            seqs += _collect_simple_split(
                split_name,
                tan_splits,
                tartanair_sequences,
                args.tartanair_split_default,
                "tartanairv2",
            )
            out_path = args.out_dir / f"{args.out_prefix}_{split_name}.json"
            out_path.write_text(json.dumps({"sequences": seqs}, indent=2))
            print(f"Wrote {len(seqs)} sequences to {out_path}")
    else:
        seqs = list(hypersim_sequences) + list(tartanair_sequences)
        out_path = args.out_dir / f"{args.out_prefix}.json"
        out_path.write_text(json.dumps({"sequences": seqs}, indent=2))
        print(f"Wrote {len(seqs)} sequences to {out_path}")


if __name__ == "__main__":
    main()
