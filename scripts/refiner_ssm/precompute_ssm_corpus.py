#!/usr/bin/env python3
"""Precompute SSM inputs for all sequences under a root."""

from __future__ import annotations

import argparse
from pathlib import Path

from refiner_ssm.config_io import load_config
from refiner_ssm.precompute_inputs import PrecomputeSSMInputsConfig, precompute_sequence
from tqdm import tqdm

_DEFAULTS = {
    "root": "",
    "prefix": "mono",
    "confidence_subdir": "pred",
    "rho_diff_scale": 0.1,
    "rho_diff_scale_per_second": 1.0,
    "input_fps": 10.0,
    "compute_r_warp": True,
    "compute_f_flicker": True,
    "compute_c_final": False,
    "save_r_warp_raw": True,
    "allow_r_warp_hat_fallback": False,
    "require_pose_rel_on_fallback": True,
    "occlusion_tol": 0.01,
    "min_depth": 1e-4,
    "camera_forward_neg_z": False,
}


def _merge_strict_defaults(overrides: dict) -> dict:
    unknown = sorted(set(overrides) - set(_DEFAULTS))
    if unknown:
        raise SystemExit(f"Unknown config keys: {', '.join(unknown)}")
    merged = dict(_DEFAULTS)
    merged.update(overrides)
    return merged


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Precompute SSM inputs for multiple sequences.")
    p.add_argument(
        "--config", type=Path, required=True, help="YAML/JSON config with root and options."
    )
    args = p.parse_args()
    cfg = _merge_strict_defaults(load_config(args.config))
    root = cfg.get("root") or ""
    if isinstance(root, (list, tuple)):
        if len(root) != 1:
            raise SystemExit("Provide a single root path in the config.")
        root = root[0]
    cfg["root"] = Path(root) if root else None
    return argparse.Namespace(**cfg)


def _run_one(seq_dir: Path, cfg: PrecomputeSSMInputsConfig) -> Path:
    return precompute_sequence(seq_dir, cfg)


def main() -> None:
    args = _parse_args()
    root: Path | None = args.root
    if root is None:
        raise SystemExit("Provide root in the config.")
    seq_items = []
    for seq in sorted(root.iterdir()):
        if not seq.is_dir():
            continue
        if not (seq / "image").exists():
            continue
        seq_items.append(seq.resolve())
    if not seq_items:
        raise SystemExit("No sequences found under configured root.")

    seq_items = sorted({p for p in seq_items})

    base_cfg = PrecomputeSSMInputsConfig(
        prefix=args.prefix,
        confidence_subdir=args.confidence_subdir,
        rho_diff_scale=args.rho_diff_scale,
        rho_diff_scale_per_second=args.rho_diff_scale_per_second,
        input_fps=args.input_fps,
        compute_r_warp=bool(args.compute_r_warp),
        compute_f_flicker=bool(args.compute_f_flicker),
        compute_c_final=bool(args.compute_c_final),
        save_r_warp_raw=bool(args.save_r_warp_raw),
        allow_r_warp_hat_fallback=bool(args.allow_r_warp_hat_fallback),
        require_pose_rel_on_fallback=bool(args.require_pose_rel_on_fallback),
        occlusion_tol=args.occlusion_tol,
        min_depth=args.min_depth,
        camera_forward_neg_z=bool(args.camera_forward_neg_z),
    )

    for seq in tqdm(seq_items, desc="Precompute SSM inputs"):
        _run_one(seq, base_cfg)


if __name__ == "__main__":
    main()
