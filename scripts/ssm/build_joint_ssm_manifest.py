#!/usr/bin/env python3
"""Combine multiple SSM manifests into a single manifest."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


def _load_manifest(path: Path) -> List[Dict[str, Any]]:
    data = json.loads(path.read_text())
    seqs = data.get("sequences", data)
    if not isinstance(seqs, list):
        raise SystemExit(f"Manifest must contain a list or a dict with 'sequences': {path}")
    return seqs


def _tartanair_entry(seq_dir: Path, include_incomplete: bool) -> Optional[Dict[str, Any]]:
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


def _load_tartanair_root(root: Path, pattern: str, include_incomplete: bool) -> List[Dict[str, Any]]:
    seq_dirs = [p for p in sorted(root.glob(pattern)) if p.is_dir()]
    if not seq_dirs:
        raise SystemExit(f"No sequences found under {root} matching {pattern}")
    sequences: List[Dict[str, Any]] = []
    for d in seq_dirs:
        ent = _tartanair_entry(d, include_incomplete)
        if ent is not None:
            sequences.append(ent)
    return sequences


def _dedupe(seqs: Iterable[Dict[str, Any]], keys: Tuple[str, ...]) -> List[Dict[str, Any]]:
    if not keys:
        return list(seqs)
    seen = set()
    out = []
    for seq in seqs:
        key = tuple(str(seq.get(k, "")) for k in keys)
        if key in seen:
            continue
        seen.add(key)
        out.append(seq)
    return out


def _parse_dataset_weights(arg: Optional[str]) -> Dict[str, float]:
    if not arg:
        return {}
    weights: Dict[str, float] = {}
    for item in arg.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise SystemExit(f"Invalid dataset weight '{item}', expected name=value.")
        name, value = item.split("=", 1)
        name = name.strip()
        try:
            weight = float(value)
        except ValueError as exc:
            raise SystemExit(f"Invalid weight for {name}: {value}") from exc
        if weight <= 0:
            raise SystemExit(f"Weight for {name} must be > 0.")
        weights[name] = weight
    return weights


def _interleave_groups(groups: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    keys = sorted(groups)
    max_len = max((len(groups[k]) for k in keys), default=0)
    out: List[Dict[str, Any]] = []
    for i in range(max_len):
        for key in keys:
            if i < len(groups[key]):
                out.append(groups[key][i])
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Combine multiple SSM manifests into one.")
    p.add_argument("--out", type=Path, required=True, help="Output manifest path.")
    p.add_argument("--manifests", type=Path, nargs="+", help="Input manifest paths.")
    p.add_argument(
        "--splits",
        type=str,
        help="Comma-separated split names to expand {split} in --manifests/--out.",
    )
    p.add_argument("--tartanair-root", type=Path, help="Prepared TartanAir v2 sequences root.")
    p.add_argument("--tartanair-pattern", type=str, default="*", help="Glob for TartanAir v2 sequences.")
    p.add_argument("--tartanair-split-json", type=Path, help="Optional split JSON for TartanAir v2.")
    p.add_argument("--tartanair-split", type=str, help="Split name to select from the JSON.")
    p.add_argument("--include-incomplete", action="store_true")
    p.add_argument("--shuffle-seed", type=int, help="Shuffle sequence order with a fixed seed.")
    p.add_argument(
        "--dataset-weights",
        type=str,
        help="Comma-separated dataset=weight ratios for balancing (e.g., hypersim=1,tartanairv2=2).",
    )
    p.add_argument(
        "--dataset-weights-splits",
        type=str,
        help="Comma-separated split names to apply --dataset-weights to when using --splits.",
    )
    p.add_argument(
        "--dedupe-keys",
        type=str,
        default="dataset,name",
        help="Comma-separated keys to dedupe on (empty disables).",
    )
    return p.parse_args()


def _build_joint_manifest(
    args: argparse.Namespace,
    manifest_paths: Optional[List[Path]],
    out_path: Path,
    tartanair_split: Optional[str],
    dataset_weights_value: Optional[str],
) -> None:
    dataset_weights_arg = args.dataset_weights if dataset_weights_value is None else dataset_weights_value
    seqs: List[Dict[str, Any]] = []
    if manifest_paths:
        for path in manifest_paths:
            seqs.extend(_load_manifest(path))
    if args.tartanair_root:
        tartanair = _load_tartanair_root(
            args.tartanair_root, args.tartanair_pattern, bool(args.include_incomplete)
        )
        if args.tartanair_split_json:
            payload = json.loads(args.tartanair_split_json.read_text())
            splits = payload.get("splits", {})
            if not isinstance(splits, dict):
                raise SystemExit(f"Split JSON missing 'splits': {args.tartanair_split_json}")
            if not tartanair_split:
                raise SystemExit("Provide --tartanair-split when using --tartanair-split-json.")
            names = splits.get(tartanair_split)
            if not isinstance(names, list):
                raise SystemExit(f"Split '{tartanair_split}' not found in {args.tartanair_split_json}.")
            by_name = {str(s.get("name", "")): s for s in tartanair}
            filtered: List[Dict[str, Any]] = []
            missing: List[str] = []
            for name in names:
                if name in by_name:
                    filtered.append(by_name[name])
                else:
                    missing.append(name)
            if missing:
                print(f"[warn] missing {len(missing)} tartanair sequences in prepared root.")
            tartanair = filtered
        seqs.extend(tartanair)
    if not seqs:
        raise SystemExit("Provide --manifests and/or --tartanair-root.")

    keys = tuple(k.strip() for k in args.dedupe_keys.split(",") if k.strip())
    seqs = _dedupe(seqs, keys)

    weights = _parse_dataset_weights(dataset_weights_arg)
    if weights:
        groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for seq in seqs:
            groups[str(seq.get("dataset", "unknown"))].append(seq)
        if args.shuffle_seed is not None:
            for key, items in groups.items():
                seed = int(args.shuffle_seed) + sum(ord(ch) for ch in key)
                random.Random(seed).shuffle(items)
        base_weight = min(weights.values()) if weights else 1.0
        expanded: Dict[str, List[Dict[str, Any]]] = {}
        for key, items in groups.items():
            weight = weights.get(key, 1.0)
            repeat = max(1, int(round(weight / base_weight)))
            expanded[key] = items * repeat
        seqs = _interleave_groups(expanded)
    elif args.shuffle_seed is not None:
        random.Random(args.shuffle_seed).shuffle(seqs)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    meta: Dict[str, Any] = {}
    if dataset_weights_arg:
        meta["dataset_weights"] = weights
    if args.shuffle_seed is not None:
        meta["shuffle_seed"] = args.shuffle_seed
    if args.tartanair_split_json:
        meta["tartanair_split_json"] = str(args.tartanair_split_json)
        meta["tartanair_split"] = tartanair_split
    payload: Dict[str, Any] = {"sequences": seqs}
    if meta:
        payload["meta"] = meta
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"Wrote {len(seqs)} sequences to {out_path}")


def _parse_splits(value: Optional[str]) -> List[str]:
    if not value:
        return []
    return [s.strip() for s in value.split(",") if s.strip()]


def _expand_paths(paths: Optional[List[Path]], split: str) -> Optional[List[Path]]:
    if not paths:
        return None
    return [Path(str(p).replace("{split}", split)) for p in paths]


def _expand_value(value: Optional[str], split: str) -> Optional[str]:
    if value is None:
        return None
    return value.replace("{split}", split)


def main() -> None:
    args = parse_args()
    splits = _parse_splits(args.splits)
    weights_splits = _parse_splits(args.dataset_weights_splits)
    if splits:
        out_template = str(args.out)
        if "{split}" not in out_template and len(splits) > 1:
            raise SystemExit("When using --splits, include {split} in --out.")
        if args.manifests:
            manifest_templates = [str(p) for p in args.manifests]
            if len(splits) > 1 and not any("{split}" in p for p in manifest_templates):
                raise SystemExit("When using --splits, include {split} in --manifests.")
        for split in splits:
            manifest_paths = _expand_paths(args.manifests, split)
            out_path = Path(out_template.replace("{split}", split))
            tartanair_split = _expand_value(args.tartanair_split, split)
            if tartanair_split is None and args.tartanair_split_json:
                tartanair_split = split
            apply_weights = bool(args.dataset_weights) and (not weights_splits or split in weights_splits)
            dataset_weights_value = args.dataset_weights if apply_weights else ""
            _build_joint_manifest(args, manifest_paths, out_path, tartanair_split, dataset_weights_value)
    else:
        _build_joint_manifest(args, args.manifests, args.out, args.tartanair_split, None)


if __name__ == "__main__":
    main()
