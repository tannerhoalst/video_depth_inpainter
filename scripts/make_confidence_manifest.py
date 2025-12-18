"""Generate a multi-sequence manifest.json for ConfidenceNet training.

The training script `scripts/train_confidence_net.py` supports `--manifest` with a
list (or {"sequences":[...]}) of per-sequence configs.

This utility scans a processed dataset root and emits a manifest with conventional
subfolders per sequence.

Expected per-sequence directory structure (you can create this via preprocessing):
  <root>/<sequence_name>/
    image_left/                # RGB frames
    K.npy
    baseline.txt               # optional, float in meters
    depthpro/                  # DepthPro outputs (left_depth_*.npy, invdepth/, m_gt/)
    geometry/masks/            # optional, left_m_covis_prev_*.npy
    confidence/labels/         # label npys
    confidence/meta/           # optional, left_sigma_rho.npy
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build a manifest.json for ConfidenceNet multi-sequence training.")
    p.add_argument("--root", type=Path, required=True, help="Root directory containing per-sequence folders.")
    p.add_argument("--dataset", type=str, required=True, help="Dataset key, e.g. hypersim or tartanair.")
    p.add_argument("--out", type=Path, required=True, help="Output manifest JSON path.")
    p.add_argument("--baseline-default", type=float, help="Fallback baseline if baseline.txt missing.")
    p.add_argument("--pattern", type=str, default="*", help="Glob pattern for selecting sequence dirs.")
    p.add_argument(
        "--include-incomplete",
        action="store_true",
        help="Include sequences even if depthpro/labels folders are missing (not trainable yet).",
    )
    return p.parse_args()


def _read_baseline(seq_dir: Path, default: Optional[float]) -> float:
    p = seq_dir / "baseline.txt"
    if p.exists():
        return float(p.read_text().strip().split()[0])
    if default is None:
        raise ValueError(f"Missing baseline.txt in {seq_dir} and no --baseline-default provided.")
    return float(default)


def main() -> None:
    args = parse_args()
    seq_dirs = [p for p in sorted(args.root.glob(args.pattern)) if p.is_dir()]
    if not seq_dirs:
        raise SystemExit(f"No sequence dirs under {args.root} matching {args.pattern}")

    sequences: List[Dict[str, Any]] = []
    for seq_dir in seq_dirs:
        rgb_dir = seq_dir / "image_left"
        if not rgb_dir.exists():
            continue

        intrinsics = seq_dir / "K.npy"
        if not intrinsics.exists():
            raise SystemExit(f"Missing K.npy in {seq_dir}")

        depthpro_dir = seq_dir / "depthpro"
        labels_dir = seq_dir / "confidence" / "labels"
        if not args.include_incomplete:
            if not depthpro_dir.exists():
                print(f"[skip] missing depthpro/ in {seq_dir}")
                continue
            if not labels_dir.exists():
                print(f"[skip] missing confidence/labels/ in {seq_dir}")
                continue

        seq: Dict[str, Any] = {
            "dataset": args.dataset,
            "name": seq_dir.name,
            "rgb_dir": str(rgb_dir),
            "depthpro_dir": str(depthpro_dir),
            "invdepth_dir": str(depthpro_dir / "invdepth"),
            "mgt_dir": str(depthpro_dir / "m_gt"),
            "labels_dir": str(labels_dir),
            "mcovis_dir": str(seq_dir / "geometry" / "masks"),
            "intrinsics_npy": str(intrinsics),
            "baseline": _read_baseline(seq_dir, args.baseline_default),
            "prefix": "left",
        }
        sequences.append(seq)

    payload = {"sequences": sequences}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2))
    print(f"Wrote {len(sequences)} sequences to {args.out}")


if __name__ == "__main__":
    main()
