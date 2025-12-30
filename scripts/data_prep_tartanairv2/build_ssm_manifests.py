#!/usr/bin/env python3
"""Build TartanAir v2 manifests for SSM refiner training/eval."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build a TartanAir v2 manifest for SSM refiner training.")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--tartanair-root", type=Path, required=True, help="Prepared TartanAir v2 sequences root.")
    p.add_argument("--pattern", type=str, default="*", help="Glob for prepared sequences.")
    p.add_argument("--include-incomplete", action="store_true")
    p.add_argument("--out-prefix", type=str, default="tartanairv2_ssm", help="Output manifest name prefix.")
    return p.parse_args()


def _sequence_entry(seq_dir: Path, include_incomplete: bool) -> Optional[Dict[str, Any]]:
    rgb_dir = seq_dir / "image"
    if not rgb_dir.exists():
        return None
    intr = seq_dir / "K.npy"
    if not intr.exists():
        raise SystemExit(f"Missing K.npy in {seq_dir}")

    depthpro_dir = seq_dir / "depthpro"
    confidence_dir = seq_dir / "confidence"
    depth_gt_dir = seq_dir / "depth"
    if not include_incomplete:
        if not depthpro_dir.exists():
            return None
        if not confidence_dir.exists():
            return None
        if not depth_gt_dir.exists():
            return None

    return {
        "dataset": "tartanairv2",
        "name": seq_dir.name,
        "rgb_dir": str(rgb_dir),
        "depthpro_dir": str(depthpro_dir),
        "confidence_dir": str(confidence_dir),
        "geometry_dir": str(seq_dir / "geometry"),
        "ssm_dir": str(seq_dir / "ssm"),
        "depth_gt_dir": str(depth_gt_dir),
        "K_path": str(intr),
        "poses_path": str(seq_dir / "poses.npy"),
        "prefix": "mono",
    }


def main() -> None:
    args = parse_args()
    seq_dirs = [p for p in sorted(args.tartanair_root.glob(args.pattern)) if p.is_dir()]
    if not seq_dirs:
        raise SystemExit(f"No sequences found under {args.tartanair_root} matching {args.pattern}")

    sequences: List[Dict[str, Any]] = []
    for d in seq_dirs:
        ent = _sequence_entry(d, bool(args.include_incomplete))
        if ent is not None:
            sequences.append(ent)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"{args.out_prefix}.json"
    out_path.write_text(json.dumps({"sequences": sequences}, indent=2))
    print(f"Wrote {len(sequences)} sequences to {out_path}")


if __name__ == "__main__":
    main()
