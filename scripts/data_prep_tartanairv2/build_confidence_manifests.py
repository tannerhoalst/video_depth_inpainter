#!/usr/bin/env python3
"""Build TartanAir v2 manifests for ConfidenceNet training/eval."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from confidence.manifest_schema import build_manifest_payload


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build a TartanAir v2 manifest for ConfidenceNet.")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument(
        "--tartanair-root", type=Path, required=True, help="Prepared TartanAir v2 sequences root."
    )
    p.add_argument("--pattern", type=str, default="*", help="Glob for prepared sequences.")
    p.add_argument("--baseline-default", type=float, default=0.065)
    p.add_argument("--include-incomplete", action="store_true")
    p.add_argument("--split-json", type=Path, help='Optional split JSON with {"splits": {...}}.')
    p.add_argument(
        "--split-dir", type=Path, help="Optional dir containing train.txt/val.txt/test.txt."
    )
    p.add_argument(
        "--out-prefix", type=str, default="tartanairv2", help="Output manifest name prefix."
    )
    return p.parse_args()


def _sequence_entry(
    seq_dir: Path,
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
        "dataset": "tartanairv2",
        "name": seq_dir.name,
        "rgb_dir": str(rgb_dir),
        "depthpro_dir": str(depthpro_dir),
        "invdepth_dir": str(depthpro_dir / "invdepth"),
        "mgt_dir": str(depthpro_dir / "m_gt"),
        "labels_dir": str(labels_dir),
        "mcovis_dir": str(seq_dir / "geometry" / "masks"),
        "intrinsics_npy": str(intr),
        "baseline": float(baseline_default),
        "prefix": "mono",
    }


def _load_splits(args: argparse.Namespace) -> Dict[str, List[str]]:
    splits: Dict[str, List[str]] = {}
    if args.split_json:
        payload = json.loads(args.split_json.read_text())
        if not isinstance(payload, dict) or "splits" not in payload:
            raise SystemExit(f"Split JSON missing 'splits': {args.split_json}")
        splits = {k: list(v) for k, v in payload["splits"].items()}
    if args.split_dir:
        for key in ("train", "val", "test"):
            split_path = args.split_dir / f"{key}.txt"
            if not split_path.exists():
                raise SystemExit(f"Missing split file: {split_path}")
            splits[key] = [s.strip() for s in split_path.read_text().splitlines() if s.strip()]
    return splits


def main() -> None:
    args = parse_args()
    seq_dirs = [p for p in sorted(args.tartanair_root.glob(args.pattern)) if p.is_dir()]
    if not seq_dirs:
        raise SystemExit(f"No sequences found under {args.tartanair_root} matching {args.pattern}")

    sequences: List[Dict[str, Any]] = []
    for d in seq_dirs:
        ent = _sequence_entry(d, args.baseline_default, bool(args.include_incomplete))
        if ent is not None:
            sequences.append(ent)

    by_name = {str(s.get("name", "")): s for s in sequences if s.get("name")}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    splits = _load_splits(args)
    if splits:
        for split_name, seq_names in splits.items():
            seqs: List[Dict[str, Any]] = []
            missing: List[str] = []
            for s in seq_names:
                if s in by_name:
                    seqs.append(by_name[s])
                else:
                    missing.append(s)
            if missing:
                print(f"[warn] {split_name}: missing {len(missing)} sequences in prepared root.")
            out_path = args.out_dir / f"{args.out_prefix}_{split_name}.json"
            payload = build_manifest_payload(
                seqs,
                meta={
                    "dataset": "tartanairv2",
                    "split": split_name,
                    "split_json": str(args.split_json) if args.split_json else None,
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
                "split_json": str(args.split_json) if args.split_json else None,
            },
        )
        out_path.write_text(json.dumps(payload, indent=2))
        print(f"Wrote {len(sequences)} sequences to {out_path}")


if __name__ == "__main__":
    main()
