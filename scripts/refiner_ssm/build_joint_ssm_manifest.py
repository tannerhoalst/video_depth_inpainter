#!/usr/bin/env python3
"""Build SSM manifests from prepared TartanAir v2 sequences and split JSON."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

from confidence.config_io import load_config
from refiner_ssm.manifest import SSM_MANIFEST_SCHEMA_VERSION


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

    def _normalize_split_entries(split_name: str, items: object) -> List[str]:
        if not isinstance(items, list):
            raise SystemExit(f"Split '{split_name}' in {path} must be a list of sequence names.")
        names: List[str] = []
        for idx, item in enumerate(items):
            if not isinstance(item, str) or not item.strip():
                raise SystemExit(
                    f"Split '{split_name}' in {path} has invalid entry at index {idx}: {item!r}"
                )
            names.append(item.strip())
        dup = sorted({name for name in names if names.count(name) > 1})
        if dup:
            raise SystemExit(f"Split '{split_name}' in {path} has duplicate sequence names: {dup}")
        return names

    out: Dict[str, List[str]] = {}
    for name, items in splits.items():
        if not isinstance(name, str) or not name.strip():
            raise SystemExit(f"Invalid split name in {path}: {name!r}")
        out[name] = _normalize_split_entries(name, items)

    seen: Dict[str, str] = {}
    overlaps: Dict[str, List[str]] = {}
    for split_name, names in out.items():
        for seq_name in names:
            prev = seen.get(seq_name)
            if prev is not None and prev != split_name:
                key = f"{prev},{split_name}"
                overlaps.setdefault(key, []).append(seq_name)
            else:
                seen[seq_name] = split_name
    if overlaps:
        detail = "; ".join(
            f"{pair}: {sorted(set(names))}" for pair, names in sorted(overlaps.items())
        )
        raise SystemExit(f"Split leakage detected (sequence appears in multiple splits): {detail}")
    return out


def _rgb_frame_count(rgb_dir: Path) -> int:
    exts = {".png", ".jpg", ".jpeg"}
    return sum(1 for p in rgb_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)


def _missing_indexed_files(
    base_dir: Path,
    template: str,
    *,
    frame_count: int,
    preview_limit: int = 3,
) -> Tuple[int, List[str]]:
    missing_count = 0
    preview: List[str] = []
    for idx in range(frame_count):
        path = base_dir / template.format(idx=idx)
        if path.exists():
            continue
        missing_count += 1
        if len(preview) < preview_limit:
            preview.append(path.name)
    return missing_count, preview


def _tartanair_entries(
    root: Path,
    geometry_artifact_id: str = "geometry-v2",
    *,
    include_names: set[str] | None = None,
    confidence_subdir: str = "pred",
    ssm_subdir: str = "refiner_ssm",
) -> Tuple[List[Dict[str, Any]], Dict[str, List[str]]]:
    seqs: List[Dict[str, Any]] = []
    incomplete: Dict[str, List[str]] = {}
    for seq_dir in sorted(root.iterdir()):
        if not seq_dir.is_dir():
            continue
        if include_names is not None and seq_dir.name not in include_names:
            continue
        rgb_dir = seq_dir / "image"
        if not rgb_dir.exists():
            continue
        intr = seq_dir / "K.npy"
        depthpro_dir = seq_dir / "depthpro"
        depthpro_m_gt_dir = depthpro_dir / "m_gt"
        confidence_dir = seq_dir / "confidence"
        confidence_pred_dir = confidence_dir / confidence_subdir
        confidence_meta_dir = confidence_dir / "meta"
        u_scale_path = confidence_meta_dir / "mono_u_scale.npy"
        depth_gt_dir = seq_dir / "depth"
        geometry_dir = seq_dir / "geometry"
        geometry_pairs_dir = geometry_dir / "pairs"
        poses_path = seq_dir / "poses.npy"

        missing: List[str] = []
        if not intr.exists():
            missing.append("K.npy")
        if not depthpro_dir.exists():
            missing.append("depthpro/")
        if not depthpro_m_gt_dir.exists():
            missing.append("depthpro/m_gt/")
        if not confidence_dir.exists():
            missing.append("confidence/")
        if not confidence_pred_dir.exists():
            missing.append("confidence/pred/")
        if not confidence_meta_dir.exists():
            missing.append("confidence/meta/")
        if confidence_meta_dir.exists() and not u_scale_path.exists():
            missing.append("confidence/meta/mono_u_scale.npy")
        if not depth_gt_dir.exists():
            missing.append("depth/")
        if not geometry_dir.exists():
            missing.append("geometry/")
        if not poses_path.exists():
            missing.append("poses.npy")
        frame_count = _rgb_frame_count(rgb_dir)
        if frame_count == 0:
            missing.append("image/*.png|*.jpg|*.jpeg")
        if not missing:
            per_frame_specs = [
                ("depth/", depth_gt_dir, "{idx:06d}.npy"),
                ("depthpro/", depthpro_dir, "mono_g_invdepth_{idx:06d}.npy"),
                ("depthpro/invdepth/", depthpro_dir / "invdepth", "mono_invdepth_{idx:06d}.npy"),
                ("depthpro/m_gt/", depthpro_m_gt_dir, "mono_m_gt_{idx:06d}.npy"),
                ("confidence/pred/", confidence_pred_dir, "mono_p_metric_safe_{idx:06d}.npy"),
                ("confidence/pred/", confidence_pred_dir, "mono_b_covis_{idx:06d}.npy"),
                ("confidence/pred/", confidence_pred_dir, "mono_c_covis_sharp_bi_{idx:06d}.npy"),
                ("confidence/pred/", confidence_pred_dir, "mono_e_u_med_prev_{idx:06d}.npy"),
                ("confidence/pred/", confidence_pred_dir, "mono_e_u_med_next_{idx:06d}.npy"),
                ("confidence/pred/", confidence_pred_dir, "mono_support_prev_{idx:06d}.npy"),
                ("confidence/pred/", confidence_pred_dir, "mono_support_next_{idx:06d}.npy"),
                ("confidence/pred/", confidence_pred_dir, "mono_rigid_valid_prev_{idx:06d}.npy"),
                ("confidence/pred/", confidence_pred_dir, "mono_rigid_valid_next_{idx:06d}.npy"),
                ("confidence/pred/", confidence_pred_dir, "mono_dynamic_probability_{idx:06d}.npy"),
            ]
            for label, base_dir, template in per_frame_specs:
                missing_count, preview = _missing_indexed_files(
                    base_dir,
                    template,
                    frame_count=frame_count,
                )
                if missing_count <= 0:
                    continue
                preview_text = ", ".join(preview) if preview else template.format(idx=0)
                suffix = " ..." if missing_count > len(preview) else ""
                missing.append(
                    f"{label} missing {missing_count}/{frame_count} indexed files "
                    f"(e.g. {preview_text}{suffix})"
                )
            for idx in range(max(0, frame_count - 1)):
                stem = f"{idx:06d}_{idx + 1:06d}_{geometry_artifact_id}"
                arrays = geometry_pairs_dir / f"{stem}.npz"
                metadata = geometry_pairs_dir / f"{stem}.json"
                if not arrays.exists() or not metadata.exists():
                    missing.append(f"geometry/pairs/ missing {stem}.npz/.json")
                    break
        if missing:
            incomplete[str(seq_dir)] = missing
            continue
        seqs.append(
            {
                "dataset": "tartanairv2",
                "name": seq_dir.name,
                "rgb_dir": str(rgb_dir),
                "depthpro_dir": str(depthpro_dir),
                "confidence_dir": str(confidence_dir),
                "geometry_dir": str(geometry_dir),
                "ssm_dir": str(seq_dir / ssm_subdir),
                "depth_gt_dir": str(depth_gt_dir),
                "K_path": str(intr),
                "poses_path": str(poses_path),
                "prefix": "mono",
                "geometry_artifact_id": geometry_artifact_id,
            }
        )
    return seqs, incomplete


def parse_args() -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, help="Optional YAML/JSON config.")
    pre_args, _ = pre.parse_known_args()
    defaults = load_config(pre_args.config)

    p = argparse.ArgumentParser(
        description="Build SSM manifests from prepared TartanAir v2 sequences."
    )
    p.add_argument("--config", type=Path, help="Optional YAML/JSON config.")
    p.add_argument(
        "--out", type=Path, help="Output manifest path (use {split} when using --splits)."
    )
    p.add_argument("--tartanair-root", type=Path, help="Prepared TartanAir v2 sequences root.")
    p.add_argument("--tartanair-split-json", type=Path, help="Split JSON for TartanAir v2.")
    p.add_argument(
        "--splits", type=str, default="train,val,test", help="Comma-separated split names."
    )
    p.add_argument("--seed", type=int, default=0, help="Shuffle seed for deterministic ordering.")
    p.add_argument("--geometry-artifact-id", default="geometry-v2-production")
    p.add_argument("--confidence-subdir", default="pred")
    p.add_argument("--ssm-subdir", default="refiner_ssm")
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
        raise SystemExit(
            "Provide --tartanair-split-json (or set tartanair_split_json in --config)."
        )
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
    selected_names = {name for split in splits for name in split_map.get(split, [])}
    all_entries, incomplete = _tartanair_entries(
        args.tartanair_root,
        str(getattr(args, "geometry_artifact_id", "geometry-v2-production")),
        include_names=selected_names,
        confidence_subdir=str(getattr(args, "confidence_subdir", "pred")),
        ssm_subdir=str(getattr(args, "ssm_subdir", "refiner_ssm")),
    )
    if incomplete:
        details = "\n".join(
            f"- {seq}: missing {', '.join(missing)}" for seq, missing in sorted(incomplete.items())
        )
        raise SystemExit(
            "Prepared root contains incomplete sequences referenced by SSM manifests.\n"
            "Fix the missing artifacts before building manifests:\n"
            f"{details}"
        )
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
            raise SystemExit(
                "Split references sequences missing from prepared root.\n"
                f"split={split}, missing={sorted(set(missing))}"
            )

        _shuffle_in_place(seqs, args.seed, split)
        out_path = Path(out_template.replace("{split}", split))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {
            "sequences": seqs,
            "meta": {
                "schema_version": SSM_MANIFEST_SCHEMA_VERSION,
                "tartanair_split_json": str(args.tartanair_split_json),
                "tartanair_split": split,
                "seed": int(args.seed),
            },
        }
        out_path.write_text(json.dumps(payload, indent=2))
        print(f"Wrote {len(seqs)} sequences to {out_path}")


if __name__ == "__main__":
    main()
