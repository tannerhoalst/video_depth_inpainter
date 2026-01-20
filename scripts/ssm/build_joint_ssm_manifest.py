#!/usr/bin/env python3
"""Build SSM manifests from prepared TartanAir v2 sequences and split JSON."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List

from confidence.config_io import load_config


def _apply_config_defaults(parser: argparse.ArgumentParser, defaults: Dict[str, object]) -> None:
    if not defaults:
        return
    valid = {action.dest for action in parser._actions}
    unknown = sorted(set(defaults) - valid)
    if unknown:
        raise SystemExit(f"Unknown config keys: {', '.join(unknown)}")
    parser.set_defaults(**defaults)


def _parse_splits(value: object) -> List[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(s).strip() for s in value if str(s).strip()]
    if isinstance(value, str):
        return [s.strip() for s in value.split(",") if s.strip()]
    raise SystemExit(f"Expected string or list for splits, got {type(value).__name__}")


def _load_splits(path: Path) -> Dict[str, List[str]]:
    payload = json.loads(path.read_text())
    splits = payload.get("splits", {})
    if not isinstance(splits, dict):
        raise SystemExit(f"Split JSON missing 'splits': {path}")
    out: Dict[str, List[str]] = {}
    for name, items in splits.items():
        if isinstance(items, list):
            out[str(name)] = [str(v) for v in items]
    return out


def _tartanair_entries(root: Path) -> List[Dict[str, Any]]:
    seqs: List[Dict[str, Any]] = []
    for seq_dir in sorted(root.iterdir()):
        if not seq_dir.is_dir():
            continue
        rgb_dir = seq_dir / "image"
        if not rgb_dir.exists():
            continue
        intr = seq_dir / "K.npy"
        if not intr.exists():
            print(f"[error] Missing K.npy in {seq_dir}")
            continue
        depthpro_dir = seq_dir / "depthpro"
        confidence_dir = seq_dir / "confidence"
        depth_gt_dir = seq_dir / "depth"
        if not (depthpro_dir.exists() and confidence_dir.exists() and depth_gt_dir.exists()):
            print(f"[warn] Skipping incomplete sequence: {seq_dir}")
            continue
        seqs.append(
            {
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
        )
    return seqs


def parse_args() -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, help="Optional YAML/JSON config.")
    pre_args, _ = pre.parse_known_args()
    defaults = load_config(pre_args.config)

    p = argparse.ArgumentParser(description="Build SSM manifests from prepared TartanAir v2 sequences.")
    p.add_argument("--config", type=Path, help="Optional YAML/JSON config.")
    p.add_argument("--out", type=Path, help="Output manifest path (use {split} when using --splits).")
    p.add_argument("--tartanair-root", type=Path, help="Prepared TartanAir v2 sequences root.")
    p.add_argument("--tartanair-split-json", type=Path, help="Split JSON for TartanAir v2.")
    p.add_argument("--splits", type=str, default="train,val,test", help="Comma-separated split names.")
    p.add_argument("--seed", type=int, default=0, help="Shuffle seed for deterministic ordering.")
    _apply_config_defaults(p, defaults)
    return p.parse_args()


def _shuffle_in_place(seqs: List[Dict[str, Any]], seed: int, salt: str) -> None:
    rng = random.Random(int(seed) + sum(ord(ch) for ch in salt))
    rng.shuffle(seqs)


def main() -> None:
    args = parse_args()
    if args.out is None:
        raise SystemExit("Provide --out (or set out in --config).")
    if args.tartanair_root is None:
        raise SystemExit("Provide --tartanair-root (or set tartanair_root in --config).")
    if args.tartanair_split_json is None:
        raise SystemExit("Provide --tartanair-split-json (or set tartanair_split_json in --config).")
    if args.out is not None and not isinstance(args.out, Path):
        args.out = Path(args.out)
    if args.tartanair_root is not None and not isinstance(args.tartanair_root, Path):
        args.tartanair_root = Path(args.tartanair_root)
    if args.tartanair_split_json is not None and not isinstance(args.tartanair_split_json, Path):
        args.tartanair_split_json = Path(args.tartanair_split_json)
    splits = _parse_splits(args.splits)
    if not splits:
        raise SystemExit("--splits must contain at least one split name.")

    out_template = str(args.out)
    if "{split}" not in out_template and len(splits) > 1:
        raise SystemExit("When using multiple splits, include {split} in --out.")

    split_map = _load_splits(args.tartanair_split_json)
    all_entries = _tartanair_entries(args.tartanair_root)
    by_name = {str(s["name"]): s for s in all_entries}

    for split in splits:
        names = split_map.get(split)
        if names is None:
            raise SystemExit(f"Split '{split}' not found in {args.tartanair_split_json}.")
        seqs: List[Dict[str, Any]] = []
        missing: List[str] = []
        for name in names:
            if name in by_name:
                seqs.append(by_name[name])
            else:
                missing.append(name)
        if missing:
            print(f"[warn] {len(missing)} sequences missing from prepared root for split '{split}'.")

        _shuffle_in_place(seqs, args.seed, split)
        out_path = Path(out_template.replace("{split}", split))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {
            "sequences": seqs,
            "meta": {
                "tartanair_split_json": str(args.tartanair_split_json),
                "tartanair_split": split,
                "seed": int(args.seed),
            },
        }
        out_path.write_text(json.dumps(payload, indent=2))
        print(f"Wrote {len(seqs)} sequences to {out_path}")


if __name__ == "__main__":
    main()
