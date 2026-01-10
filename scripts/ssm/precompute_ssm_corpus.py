#!/usr/bin/env python3
"""Precompute SSM inputs for all sequences under one or more roots or a manifest."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
from dataclasses import replace
from pathlib import Path
from typing import Iterable, List, Optional

from tqdm import tqdm

from ssm.config_io import load_config
from ssm.precompute_inputs import PrecomputeSSMInputsConfig, precompute_sequence


def _cfg_for_dataset(
    base: PrecomputeSSMInputsConfig, dataset: Optional[str]
) -> PrecomputeSSMInputsConfig:
    name = (dataset or "").lower()
    if not name:
        return base
    if name != "hypersim" and base.hypersim_convention:
        return replace(base, hypersim_convention=False)
    return base


def _load_manifest(path: Path) -> List[tuple[Path, Optional[str]]]:
    payload = json.loads(path.read_text())
    seqs = payload.get("sequences", payload)
    if not isinstance(seqs, list):
        raise SystemExit("Manifest must contain a list or a dict with 'sequences'.")
    out: List[tuple[Path, Optional[str]]] = []
    for entry in seqs:
        rgb_dir = Path(entry["rgb_dir"])
        out.append((rgb_dir.parent, entry.get("dataset")))
    return out


def _collect_roots(roots: Iterable[Path], pattern: str) -> List[tuple[Path, Optional[str]]]:
    seqs: List[tuple[Path, Optional[str]]] = []
    for root in roots:
        root = Path(root)
        for seq in sorted(root.glob(pattern)):
            if not seq.is_dir():
                continue
            if not (seq / "image").exists():
                continue
            seqs.append((seq, None))
    return seqs


def _parse_args() -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, help="Optional YAML/JSON config.")
    pre_args, _ = pre.parse_known_args()
    defaults = load_config(pre_args.config)

    p = argparse.ArgumentParser(description="Precompute SSM inputs for multiple sequences.")
    p.add_argument("--config", type=Path, help="Optional YAML/JSON config.")
    p.add_argument("--root", type=Path, nargs="+", help="Prepared sequence roots.")
    p.add_argument("--pattern", type=str, default="*", help="Glob for sequences under each root.")
    p.add_argument("--manifest", type=Path, help="Manifest JSON listing sequences.")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--prefix", default="mono")
    p.add_argument("--confidence-subdir", default="labels", help="Subdir under confidence/ with c_depth/c_covis/e_u.")
    p.add_argument("--out-dir", type=Path, help="Output dir (default: <seq>/ssm).")
    p.add_argument("--rho-diff-scale", type=float, default=0.1)
    p.add_argument("--compute-r-warp", action="store_true")
    p.add_argument("--compute-f-flicker", action="store_true")
    p.add_argument("--compute-c-final", action="store_true")
    p.add_argument("--save-r-warp-raw", action="store_true")
    p.add_argument("--occlusion-tol", type=float, default=0.01)
    p.add_argument("--min-depth", type=float, default=1e-4)
    p.add_argument(
        "--hypersim-convention",
        action="store_true",
        help="Apply Hypersim camera convention (only when dataset == hypersim in manifest).",
    )
    p.add_argument(
        "--camera-forward-neg-z",
        action="store_true",
        help="Convert camera coords from +Z backward/+Y up to +Z forward/+Y down.",
    )
    p.add_argument("--fail-fast", action="store_true")
    if defaults:
        p.set_defaults(**defaults)
    return p.parse_args()


def _run_one(seq_dir: Path, cfg: PrecomputeSSMInputsConfig) -> Path:
    return precompute_sequence(seq_dir, cfg)


def main() -> None:
    args = _parse_args()
    if args.root and isinstance(args.root, (str, Path)):
        args.root = [args.root]
    seq_items: List[tuple[Path, Optional[str]]] = []
    if args.manifest:
        seq_items.extend(_load_manifest(args.manifest))
    if args.root:
        seq_items.extend(_collect_roots(args.root, args.pattern))
    if not seq_items:
        raise SystemExit("Provide --root and/or --manifest with sequences.")

    seen = set()
    uniq: List[tuple[Path, Optional[str]]] = []
    for seq, dataset in seq_items:
        seq = seq.resolve()
        if seq in seen:
            continue
        seen.add(seq)
        uniq.append((seq, dataset))
    seq_items = uniq

    base_cfg = PrecomputeSSMInputsConfig(
        prefix=args.prefix,
        confidence_subdir=args.confidence_subdir,
        out_dir=args.out_dir,
        rho_diff_scale=args.rho_diff_scale,
        compute_r_warp=bool(args.compute_r_warp),
        compute_f_flicker=bool(args.compute_f_flicker),
        compute_c_final=bool(args.compute_c_final),
        save_r_warp_raw=bool(args.save_r_warp_raw),
        occlusion_tol=args.occlusion_tol,
        min_depth=args.min_depth,
        camera_forward_neg_z=bool(args.camera_forward_neg_z),
        hypersim_convention=bool(args.hypersim_convention),
    )

    if args.workers <= 1:
        for seq, dataset in tqdm(seq_items, desc="Precompute SSM inputs"):
            cfg = _cfg_for_dataset(base_cfg, dataset)
            _run_one(seq, cfg)
        return

    failures: List[Path] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = {}
        for seq, dataset in seq_items:
            cfg = _cfg_for_dataset(base_cfg, dataset)
            futures[ex.submit(_run_one, seq, cfg)] = seq
        for fut in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc="Precompute SSM inputs"):
            seq = futures[fut]
            try:
                fut.result()
            except Exception:
                failures.append(seq)
                if args.fail_fast:
                    raise
    if failures:
        raise SystemExit(f"Precompute failed for {len(failures)} sequences.")


if __name__ == "__main__":
    main()
