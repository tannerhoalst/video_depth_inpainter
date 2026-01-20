#!/usr/bin/env python3
"""Create train/val/test splits for prepared TartanAir v2 sequences."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List

from confidence.config_io import load_config


def parse_args() -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, help="Optional YAML/JSON config.")
    pre_args, _ = pre.parse_known_args()
    defaults = load_config(pre_args.config)

    p = argparse.ArgumentParser(description="Build train/val/test splits for TartanAir v2 prepared sequences.")
    p.add_argument("--config", type=Path, help="Optional YAML/JSON config.")
    p.add_argument("--root", type=Path, help="Prepared TartanAir v2 sequences root.")
    p.add_argument("--pattern", type=str, default="*", help="Glob for sequence folders.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--test-fraction", type=float, default=0.1)
    p.add_argument("--val-count", type=int)
    p.add_argument("--test-count", type=int)
    p.add_argument(
        "--group-by",
        choices=["prefix", "none"],
        default="prefix",
        help="Group by prefix (env) or treat sequences independently.",
    )
    p.add_argument("--out", type=Path, help="Output JSON path.")
    p.add_argument("--out-dir", type=Path, help="Directory for train/val/test txt files.")
    if defaults:
        valid = {action.dest for action in p._actions}
        unknown = sorted(set(defaults) - valid)
        if unknown:
            raise SystemExit(f"Unknown config keys: {', '.join(unknown)}")
        p.set_defaults(**defaults)
    return p.parse_args()


def _group_key(name: str, mode: str) -> str:
    if mode == "prefix":
        return name.split("_", 1)[0]
    return name


def main() -> None:
    args = parse_args()
    if args.root is None:
        raise SystemExit("Provide --root (or set root in --config).")
    if args.root is not None and not isinstance(args.root, Path):
        args.root = Path(args.root)
    if args.out is not None and not isinstance(args.out, Path):
        args.out = Path(args.out)
    if args.out_dir is not None and not isinstance(args.out_dir, Path):
        args.out_dir = Path(args.out_dir)
    seq_dirs = [
        p
        for p in sorted(args.root.glob(args.pattern))
        if p.is_dir() and p.name not in {"splits"} and not p.name.startswith(".")
    ]
    if not seq_dirs:
        raise SystemExit(f"No sequences found under {args.root} matching {args.pattern}")

    names = [p.name for p in seq_dirs]
    groups: Dict[str, List[str]] = {}
    for name in names:
        key = _group_key(name, args.group_by)
        groups.setdefault(key, []).append(name)

    keys = sorted(groups.keys())
    rng = random.Random(args.seed)
    rng.shuffle(keys)

    n_total = len(keys)
    val_count = args.val_count if args.val_count is not None else int(round(n_total * args.val_fraction))
    test_count = args.test_count if args.test_count is not None else int(round(n_total * args.test_fraction))
    if val_count + test_count >= n_total:
        raise SystemExit("val_count + test_count must be less than total groups.")

    val_keys = set(keys[:val_count])
    test_keys = set(keys[val_count : val_count + test_count])
    train_keys = set(keys[val_count + test_count :])

    splits = {"train": [], "val": [], "test": []}
    for key, seqs in groups.items():
        if key in val_keys:
            splits["val"].extend(seqs)
        elif key in test_keys:
            splits["test"].extend(seqs)
        else:
            splits["train"].extend(seqs)

    payload = {
        "splits": splits,
        "group_by": args.group_by,
        "seed": args.seed,
        "counts": {k: len(v) for k, v in splits.items()},
    }

    out_path = args.out or (args.root / "splits" / "tartanairv2_splits.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))

    out_dir = args.out_dir or out_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    for key in ("train", "val", "test"):
        (out_dir / f"{key}.txt").write_text("\n".join(splits[key]) + "\n")

    print(f"Wrote splits to {out_path}")


if __name__ == "__main__":
    main()
