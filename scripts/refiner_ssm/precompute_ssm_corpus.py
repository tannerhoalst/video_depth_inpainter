#!/usr/bin/env python3
"""Precompute SSM inputs for all sequences under a root."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from refiner_ssm.config_io import load_config
from refiner_ssm.manifest import load_manifest_entries
from refiner_ssm.precompute_inputs import PrecomputeSSMInputsConfig, precompute_sequence
from tqdm import tqdm

_DEFAULTS = {
    "root": "",
    "manifests": [],
    "out_subdir": None,
    "prefix": "mono",
    "confidence_subdir": "pred",
    "rho_diff_scale": 0.1,
    "rho_diff_scale_per_second": 1.0,
    "input_fps": 10.0,
    "compute_r_warp": True,
    "compute_f_flicker": True,
    "compute_c_final": False,
    "compute_m_dyn": True,
    "compute_rho_pro_median": False,
    "rho_median_half_window": 5,
    "save_r_warp_raw": True,
    "m_dyn_tau": 1.0,
    "m_dyn_k": 8.0,
    "m_dyn_quantile": 0.95,
    "pose_scale_align": False,
    "pose_scale_align_on_external": False,
    "pose_scale_conf_depth_min": 0.7,
    "pose_scale_covis_min": 0.7,
    "pose_scale_static_quantile": 0.5,
    "pose_scale_min_static_pixels": 128,
    "pose_scale_min": 0.25,
    "pose_scale_max": 4.0,
    "pose_scale_search_radius_log": 0.7,
    "pose_scale_num_candidates": 9,
    "save_pose_scale": True,
    "occlusion_tol": 0.01,
    "min_depth": 1e-4,
    "camera_forward_neg_z": False,
    "motion_source": "auto",
    "geometry_artifact_id": "geometry-v2",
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
    manifests = cfg.get("manifests") or []
    if isinstance(manifests, (str, Path)):
        manifests = [manifests]
    cfg["manifests"] = [Path(path) for path in manifests]
    return argparse.Namespace(**cfg)


def _run_one(seq_dir: Path, cfg: PrecomputeSSMInputsConfig) -> Path:
    return precompute_sequence(seq_dir, cfg)


def main() -> None:
    args = _parse_args()
    root: Path | None = args.root
    seq_items: list[Path] = []
    if args.manifests:
        for manifest in args.manifests:
            for entry in load_manifest_entries(manifest):
                seq_items.append(Path(str(entry["rgb_dir"])).parent.resolve())
    elif root is not None:
        for seq in sorted(root.iterdir()):
            if not seq.is_dir():
                continue
            if not (seq / "image").exists():
                continue
            seq_items.append(seq.resolve())
    else:
        raise SystemExit("Provide root or manifests in the config.")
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
        compute_m_dyn=bool(args.compute_m_dyn),
        compute_rho_pro_median=bool(args.compute_rho_pro_median),
        rho_median_half_window=int(args.rho_median_half_window),
        save_r_warp_raw=bool(args.save_r_warp_raw),
        m_dyn_tau=float(args.m_dyn_tau),
        m_dyn_k=float(args.m_dyn_k),
        m_dyn_quantile=float(args.m_dyn_quantile),
        pose_scale_align=bool(args.pose_scale_align),
        pose_scale_align_on_external=bool(args.pose_scale_align_on_external),
        pose_scale_conf_depth_min=float(args.pose_scale_conf_depth_min),
        pose_scale_covis_min=float(args.pose_scale_covis_min),
        pose_scale_static_quantile=float(args.pose_scale_static_quantile),
        pose_scale_min_static_pixels=int(args.pose_scale_min_static_pixels),
        pose_scale_min=float(args.pose_scale_min),
        pose_scale_max=float(args.pose_scale_max),
        pose_scale_search_radius_log=float(args.pose_scale_search_radius_log),
        pose_scale_num_candidates=int(args.pose_scale_num_candidates),
        save_pose_scale=bool(args.save_pose_scale),
        occlusion_tol=args.occlusion_tol,
        min_depth=args.min_depth,
        camera_forward_neg_z=bool(args.camera_forward_neg_z),
        motion_source=str(args.motion_source),
        geometry_artifact_id=str(args.geometry_artifact_id),
    )

    for seq in tqdm(seq_items, desc="Precompute SSM inputs"):
        sequence_cfg = base_cfg
        if args.out_subdir:
            sequence_cfg = replace(base_cfg, out_dir=seq / str(args.out_subdir))
        _run_one(seq, sequence_cfg)


if __name__ == "__main__":
    main()
