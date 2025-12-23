"""Build a Hypersim-only manifest for ConfidenceNet training.

This script scans prepared sequences and emits a single manifest JSON in the
format accepted by scripts/train_confidence_net.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build a Hypersim manifest for ConfidenceNet.")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--hypersim-root", type=Path, required=True, help="Prepared Hypersim sequences root.")
    p.add_argument("--hypersim-pattern", type=str, default="*", help="Glob for hypersim sequences.")
    p.add_argument("--baseline-hypersim-default", type=float, default=0.065)
    p.add_argument("--include-incomplete", action="store_true")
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
    rgb_dir = seq_dir / "image_left"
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
        "prefix": "left",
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

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "stage1_hypersim.json"
    out_path.write_text(json.dumps({"sequences": sequences}, indent=2))
    print(f"Wrote {len(sequences)} sequences to {out_path}")


if __name__ == "__main__":
    main()
