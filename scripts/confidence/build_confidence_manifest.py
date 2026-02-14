#!/usr/bin/env python3
"""Build a TartanAir v2-only ConfidenceNet manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from confidence.config_io import load_config
from confidence.manifest_schema import build_manifest_payload


def _apply_config_defaults(parser: argparse.ArgumentParser, defaults: Dict[str, object]) -> None:
    if not defaults:
        return
    valid = {action.dest for action in parser._actions}
    unknown = sorted(set(defaults) - valid)
    if unknown:
        raise SystemExit(f"Unknown config keys: {', '.join(unknown)}")
    parser.set_defaults(**defaults)


def parse_args() -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, help="Optional YAML/JSON config.")
    pre_args, _ = pre.parse_known_args()
    defaults = load_config(pre_args.config)

    p = argparse.ArgumentParser(description="Build a TartanAir v2 ConfidenceNet manifest.")
    p.add_argument("--config", type=Path, help="Optional YAML/JSON config.")
    p.add_argument("--out-dir", type=Path)
    p.add_argument(
        "--out-prefix", type=str, default="tartanairv2", help="Output manifest name prefix."
    )
    p.add_argument("--include-incomplete", action="store_true")

    p.add_argument("--tartanair-root", type=Path, help="Prepared TartanAir v2 sequences root.")
    p.add_argument(
        "--tartanair-pattern", type=str, default="*", help="Glob for TartanAir v2 sequences."
    )
    p.add_argument("--baseline-tartanair-default", type=float, default=0.065)
    p.add_argument(
        "--tartanair-split-json", type=Path, help='Optional split JSON with {"splits": {...}}.'
    )
    p.add_argument(
        "--tartanair-split-dir",
        type=Path,
        help="Optional dir containing train.txt/val.txt/test.txt.",
    )
    p.add_argument(
        "--tartanair-split-default",
        type=str,
        default="train",
        choices=["train", "val", "test", "none"],
        help="Split name for TartanAir v2 when no splits are provided.",
    )
    _apply_config_defaults(p, defaults)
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
    poses = seq_dir / "poses.npy"

    depthpro_dir = seq_dir / "depthpro"
    invdepth_dir = depthpro_dir / "invdepth"
    mgt_dir = depthpro_dir / "m_gt"
    confidence_dir = seq_dir / "confidence"
    labels_dir = confidence_dir / "labels"
    mcovis_dir = seq_dir / "geometry" / "masks"
    meta_dir = confidence_dir / "meta"
    sigma_rho = meta_dir / "mono_sigma_rho.npy"
    u_scale = meta_dir / "mono_u_scale.npy"
    if not include_incomplete:
        if not depthpro_dir.exists():
            return None
        if not invdepth_dir.exists():
            return None
        if not mgt_dir.exists():
            return None
        if not labels_dir.exists():
            return None
        if not mcovis_dir.exists():
            return None
        if not u_scale.exists():
            return None
        if not poses.exists():
            return None
        required_patterns = [
            (depthpro_dir, "mono_depth_*.npy"),
            (depthpro_dir, "mono_g_invdepth_*.npy"),
            (invdepth_dir, "mono_invdepth_*.npy"),
            (mgt_dir, "mono_m_gt_*.npy"),
            (labels_dir, "mono_c_depth_*.npy"),
            (labels_dir, "mono_covis_boundary_*.npy"),
            (labels_dir, "mono_covis_dist_*.npy"),
            (labels_dir, "mono_e_u_*.npy"),
            (labels_dir, "mono_r_warp_teacher_*.npy"),
            (mcovis_dir, "mono_m_covis_prev_*.npy"),
        ]
        has_covis = any(labels_dir.glob("mono_c_covis_bi_*.npy")) or any(
            labels_dir.glob("mono_c_covis_*.npy")
        )
        if not has_covis:
            return None
        for base_dir, pattern in required_patterns:
            if not any(base_dir.glob(pattern)):
                return None
    baseline_path = seq_dir / "baseline.txt"
    baseline = float(baseline_default)
    if baseline_path.exists():
        raw = baseline_path.read_text().strip().split()
        if not raw:
            raise SystemExit(f"Baseline file is empty: {baseline_path}")
        try:
            baseline = float(raw[0])
        except ValueError as exc:
            raise SystemExit(f"Invalid baseline in {baseline_path}: {raw[0]!r}") from exc

    entry = {
        "dataset": "tartanairv2",
        "name": seq_dir.name,
        "rgb_dir": str(rgb_dir),
        "depthpro_dir": str(depthpro_dir),
        "invdepth_dir": str(invdepth_dir),
        "mgt_dir": str(mgt_dir),
        "confidence_dir": str(confidence_dir),
        "labels_dir": str(labels_dir),
        "mcovis_dir": str(mcovis_dir),
        "intrinsics_npy": str(intr),
        "poses_npy": str(poses),
        "baseline": baseline,
        "u_scale": str(u_scale),
        "prefix": "mono",
    }
    if sigma_rho.exists():
        entry["sigma_rho"] = str(sigma_rho)
    return entry


def _load_splits(split_json: Optional[Path], split_dir: Optional[Path]) -> Dict[str, List[str]]:
    def _normalize_split_entries(
        split_name: str,
        items: object,
        *,
        source: Path,
    ) -> List[str]:
        if not isinstance(items, list):
            raise SystemExit(
                f"Split '{split_name}' in {source} must be a list of sequence names."
            )
        names: List[str] = []
        for idx, item in enumerate(items):
            if not isinstance(item, str) or not item.strip():
                raise SystemExit(
                    f"Split '{split_name}' in {source} has invalid entry at index {idx}: {item!r}"
                )
            names.append(item.strip())
        dup = sorted({name for name in names if names.count(name) > 1})
        if dup:
            raise SystemExit(
                f"Split '{split_name}' in {source} has duplicate sequence names: {dup}"
            )
        return names

    splits: Dict[str, List[str]] = {}
    if split_json:
        payload = json.loads(split_json.read_text())
        if not isinstance(payload, dict) or "splits" not in payload:
            raise SystemExit(f"Split JSON missing 'splits': {split_json}")
        raw_splits = payload["splits"]
        if not isinstance(raw_splits, dict):
            raise SystemExit(f"Split JSON field 'splits' must be an object: {split_json}")
        for split_name, items in raw_splits.items():
            if not isinstance(split_name, str) or not split_name.strip():
                raise SystemExit(f"Invalid split name in {split_json}: {split_name!r}")
            splits[split_name] = _normalize_split_entries(
                split_name,
                items,
                source=split_json,
            )
    if split_dir:
        for key in ("train", "val", "test"):
            split_path = split_dir / f"{key}.txt"
            if not split_path.exists():
                raise SystemExit(f"Missing split file: {split_path}")
            splits[key] = _normalize_split_entries(
                key,
                [s.strip() for s in split_path.read_text().splitlines() if s.strip()],
                source=split_path,
            )

    seen: Dict[str, str] = {}
    overlaps: Dict[str, List[str]] = {}
    for split_name, names in splits.items():
        for name in names:
            prev = seen.get(name)
            if prev is not None and prev != split_name:
                key = f"{prev},{split_name}"
                overlaps.setdefault(key, []).append(name)
            else:
                seen[name] = split_name
    if overlaps:
        detail = "; ".join(
            f"{pair}: {sorted(set(names))}" for pair, names in sorted(overlaps.items())
        )
        raise SystemExit(f"Split leakage detected (sequence appears in multiple splits): {detail}")
    return splits


def _collect_split(
    split_name: str,
    splits: Dict[str, List[str]],
    sequences: List[Dict[str, Any]],
    split_default: str,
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
            raise SystemExit(
                "Split references sequences missing from prepared root or required artifacts.\n"
                f"split={split_name}, missing={sorted(set(missing))}"
            )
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
    if args.tartanair_root is None:
        raise SystemExit("Provide --tartanair-root (or set tartanair_root in --config).")

    seq_dirs = [p for p in sorted(args.tartanair_root.glob(args.tartanair_pattern)) if p.is_dir()]
    if not seq_dirs:
        raise SystemExit(
            f"No sequences found under {args.tartanair_root} matching {args.tartanair_pattern}"
        )

    sequences: List[Dict[str, Any]] = []
    for d in seq_dirs:
        ent = _sequence_entry(d, args.baseline_tartanair_default, bool(args.include_incomplete))
        if ent is not None:
            sequences.append(ent)
    if not sequences:
        raise SystemExit(
            "No complete sequences found for manifest construction. "
            "Run precompute steps or pass --include-incomplete explicitly."
        )

    splits = _load_splits(args.tartanair_split_json, args.tartanair_split_dir)
    split_names: List[str] = []
    if splits:
        names = set(splits.keys())
        split_names = _ordered_splits(list(names))
    elif args.tartanair_split_default != "none":
        split_names = [args.tartanair_split_default]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if split_names:
        for split_name in split_names:
            seqs = _collect_split(split_name, splits, sequences, args.tartanair_split_default)
            out_path = args.out_dir / f"{args.out_prefix}_{split_name}.json"
            payload = build_manifest_payload(
                seqs,
                meta={
                    "dataset": "tartanairv2",
                    "split": split_name,
                    "tartanair_split_json": (
                        str(args.tartanair_split_json) if args.tartanair_split_json else None
                    ),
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
                "tartanair_split_json": (
                    str(args.tartanair_split_json) if args.tartanair_split_json else None
                ),
            },
        )
        out_path.write_text(json.dumps(payload, indent=2))
        print(f"Wrote {len(sequences)} sequences to {out_path}")


if __name__ == "__main__":
    main()
