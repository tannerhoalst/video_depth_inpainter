"""Build Stage 1 / Stage 2 manifest files for ConfidenceNet training.

Stage 1: Hypersim only
Stage 2: TartanAir + (optional) Hypersim sequences

This script assumes *prepared* sequences and the repo's conventional per-sequence layout.
Use scripts/make_confidence_manifest.py for single-dataset manifests; this script is a
small convenience wrapper to produce stage manifests in one go.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build stage manifests for ConfidenceNet.")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--hypersim-root", type=Path, help="Prepared Hypersim sequences root.")
    p.add_argument("--tartanair-root", type=Path, help="Prepared TartanAir sequences root.")
    p.add_argument("--hypersim-pattern", type=str, default="*", help="Glob for hypersim sequences.")
    p.add_argument("--tartanair-pattern", type=str, default="*", help="Glob for tartanair sequences.")
    p.add_argument("--baseline-hypersim-default", type=float, default=0.065)
    p.add_argument("--baseline-tartanair-default", type=float, default=0.25)
    p.add_argument("--include-incomplete", action="store_true")
    p.add_argument("--stage1", action="store_true", help="Write stage1_hypersim.json")
    p.add_argument("--stage2", action="store_true", help="Write stage2_mix.json")
    p.add_argument("--stage2-include-hypersim", action="store_true", help="Include Hypersim sequences in Stage 2.")
    return p.parse_args()


def _read_baseline(seq_dir: Path, default: float) -> float:
    p = seq_dir / "baseline.txt"
    if p.exists():
        return float(p.read_text().strip().split()[0])
    return float(default)


def _sequence_entry(seq_dir: Path, dataset: str, baseline_default: float, include_incomplete: bool) -> Optional[Dict[str, Any]]:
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
        "prefix": "left",
    }


def _collect(root: Path, pattern: str, dataset: str, baseline_default: float, include_incomplete: bool) -> List[Dict[str, Any]]:
    seq_dirs = [p for p in sorted(root.glob(pattern)) if p.is_dir()]
    out: List[Dict[str, Any]] = []
    for d in seq_dirs:
        ent = _sequence_entry(d, dataset, baseline_default, include_incomplete)
        if ent is not None:
            out.append(ent)
    return out


def _write(path: Path, sequences: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"sequences": sequences}, indent=2))
    print(f"Wrote {len(sequences)} sequences to {path}")


def main() -> None:
    args = parse_args()
    if not args.stage1 and not args.stage2:
        # default: write both if possible
        args.stage1 = True
        args.stage2 = True

    args.out_dir.mkdir(parents=True, exist_ok=True)

    hypersim_sequences: List[Dict[str, Any]] = []
    if args.hypersim_root is not None:
        hypersim_sequences = _collect(
            args.hypersim_root,
            args.hypersim_pattern,
            dataset="hypersim",
            baseline_default=args.baseline_hypersim_default,
            include_incomplete=bool(args.include_incomplete),
        )

    tartanair_sequences: List[Dict[str, Any]] = []
    if args.tartanair_root is not None:
        tartanair_sequences = _collect(
            args.tartanair_root,
            args.tartanair_pattern,
            dataset="tartanair",
            baseline_default=args.baseline_tartanair_default,
            include_incomplete=bool(args.include_incomplete),
        )

    if args.stage1:
        if not hypersim_sequences:
            print("[warn] Stage 1 requested but no Hypersim sequences found.")
        _write(args.out_dir / "stage1_hypersim.json", hypersim_sequences)

    if args.stage2:
        sequences = list(tartanair_sequences)
        if args.stage2_include_hypersim:
            sequences += hypersim_sequences
        if not sequences:
            print("[warn] Stage 2 requested but no sequences found.")
        _write(args.out_dir / "stage2_mix.json", sequences)


if __name__ == "__main__":
    main()

