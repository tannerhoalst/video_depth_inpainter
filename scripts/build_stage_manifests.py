"""Build a Hypersim-only manifest for ConfidenceNet training.

This script scans prepared sequences and emits a single manifest JSON in the
format accepted by scripts/train_confidence_net.py.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build a Hypersim manifest for ConfidenceNet.")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--hypersim-root", type=Path, required=True, help="Prepared Hypersim sequences root.")
    p.add_argument("--hypersim-pattern", type=str, default="*", help="Glob for hypersim sequences.")
    p.add_argument("--baseline-hypersim-default", type=float, default=0.065)
    p.add_argument("--include-incomplete", action="store_true")
    p.add_argument("--split-json", type=Path, help="Optional split JSON from improved_hypersim_download.py.")
    p.add_argument("--split-dir", type=Path, help="Optional dir containing train.txt/val.txt/test.txt.")
    p.add_argument("--out-prefix", type=str, default="hypersim", help="Output manifest name prefix.")
    return p.parse_args()


def _read_baseline(seq_dir: Path, default: float) -> float:
    p = seq_dir / "baseline.txt"
    if p.exists():
        return float(p.read_text().strip().split()[0])
    return float(default)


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
        "dataset": "hypersim",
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


def main() -> None:
    args = parse_args()
    seq_dirs = [p for p in sorted(args.hypersim_root.glob(args.hypersim_pattern)) if p.is_dir()]
    if not seq_dirs:
        raise SystemExit(f"No sequences found under {args.hypersim_root} matching {args.hypersim_pattern}")

    sequences: List[Dict[str, Any]] = []
    for d in seq_dirs:
        ent = _sequence_entry(d, args.baseline_hypersim_default, bool(args.include_incomplete))
        if ent is not None:
            sequences.append(ent)
    by_name = {str(s.get("name", "")): s for s in sequences if s.get("name")}
    by_base: Dict[str, List[Dict[str, Any]]] = {}
    for s in sequences:
        name = str(s.get("name", ""))
        base = re.sub(r"_cam_\d+$", "", name)
        by_base.setdefault(base, []).append(s)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.split_json or args.split_dir:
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

        for split_name, scene_names in splits.items():
            seqs: List[Dict[str, Any]] = []
            missing: List[str] = []
            for s in scene_names:
                if s in by_name:
                    seqs.append(by_name[s])
                elif s in by_base:
                    seqs.extend(by_base[s])
                    if len(by_base[s]) > 1:
                        print(f"[warn] {split_name}: scene {s} matches multiple cameras; including all.")
                else:
                    missing.append(s)
            if missing:
                print(f"[warn] {split_name}: missing {len(missing)} scenes in prepared root.")
            out_path = args.out_dir / f"{args.out_prefix}_{split_name}.json"
            out_path.write_text(json.dumps({"sequences": seqs}, indent=2))
            print(f"Wrote {len(seqs)} sequences to {out_path}")
    else:
        out_path = args.out_dir / f"{args.out_prefix}.json"
        out_path.write_text(json.dumps({"sequences": sequences}, indent=2))
        print(f"Wrote {len(sequences)} sequences to {out_path}")


if __name__ == "__main__":
    main()
