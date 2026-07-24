"""Precompute geometry + confidence labels for many prepared sequences under a root.

Requires precomputed DepthPro outputs in <seq>/depthpro.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Tuple

import precompute_dataset_confidence_labels as labels_precompute
import precompute_dataset_geometry as geometry_precompute
import precompute_dataset_mc_features as mc_precompute
import torch
from confidence.config_io import load_config
from confidence.utils.u_scale import resolve_u_scale_value
from tqdm import tqdm

_DEFAULTS = {
    "roots": [],
    "prefix": "mono",
    "delta_u_tol": 1.5,
    "delta_rel_tol": 0.1,
    "covis_band_px": 8.0,
    "covis_smooth_eps": 0.02,
    "covis_depth_edge_quantile": 0.9,
    "u_scale": None,
    "u_scale_path": None,
    "m_scale": None,
    "mc_pose_source": "mixed",
    "mc_pose_mix_probs": "0.4,0.3,0.3",
    "mc_pose_noise_rot_deg": 0.5,
    "mc_pose_noise_trans": 0.01,
    "mc_pose_seed": 0,
    "geometry_artifact_id": "geometry-v2-production",
    "split_json": None,
    "splits": None,
    "occlusion_tol": 0.01,
    "min_depth": 1e-4,
    "eps": 1e-8,
    "eps_u": 1e-2,
    "eps_m": 1e-3,
    "eps_d": 1e-6,
    "e_u_cap": 35.0,
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Precompute geometry + labels for all sequences under a root."
    )
    p.add_argument("--config", type=Path, required=True, help="YAML/JSON config with corpus roots.")
    args = p.parse_args()
    cfg_raw = load_config(args.config)
    if cfg_raw:
        unknown = sorted(set(cfg_raw) - set(_DEFAULTS))
        if unknown:
            raise SystemExit(f"Unknown config keys: {', '.join(unknown)}")
    cfg = dict(_DEFAULTS)
    cfg.update(cfg_raw)
    roots = cfg.get("roots") or []
    if isinstance(roots, (str, Path)):
        roots = [roots]
    cfg["roots"] = [Path(r) for r in roots]
    if cfg.get("u_scale_path"):
        cfg["u_scale_path"] = Path(cfg["u_scale_path"])
    if cfg.get("split_json"):
        cfg["split_json"] = Path(cfg["split_json"])
    return argparse.Namespace(**cfg)


def _selected_sequence_names(split_json: Path | None, splits: object) -> set[str] | None:
    if split_json is None:
        return None
    payload = json.loads(split_json.read_text(encoding="utf-8"))
    split_map = payload.get("splits")
    if not isinstance(split_map, dict):
        raise ValueError(f"Split JSON is missing a 'splits' mapping: {split_json}")
    if isinstance(splits, str):
        requested = [item.strip() for item in splits.split(",") if item.strip()]
    elif isinstance(splits, (list, tuple)):
        requested = [str(item).strip() for item in splits if str(item).strip()]
    elif splits is None:
        requested = list(split_map)
    else:
        raise ValueError("splits must be a comma-separated string or list.")
    selected: set[str] = set()
    for split in requested:
        names = split_map.get(split)
        if not isinstance(names, list):
            raise ValueError(f"Split {split!r} is missing or invalid in {split_json}.")
        for name in names:
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"Split {split!r} contains an invalid sequence name.")
            selected.add(name.strip())
    if not selected:
        raise ValueError("Split selection contains no sequences.")
    return selected


def _collect_sequence_dirs(roots: List[Path], selected_names: set[str] | None = None) -> List[Path]:
    seqs: List[Path] = []
    for root in roots:
        if not root.exists():
            raise FileNotFoundError(f"Prepared dataset root not found: {root}")
        if (root / "image").is_dir():
            if selected_names is None or root.name in selected_names:
                seqs.append(root)
            continue
        for child in sorted(root.iterdir()):
            if not child.is_dir() or child.name == "splits":
                continue
            if (child / "image").is_dir() and (
                selected_names is None or child.name in selected_names
            ):
                seqs.append(child)
    return seqs


def main() -> None:
    args = parse_args()
    if not args.roots:
        raise SystemExit("Provide roots in --config.")
    u_scale_value = resolve_u_scale_value(args.u_scale, args.u_scale_path)
    if u_scale_value is None:
        raise SystemExit("u_scale is required; set u_scale or u_scale_path in the config.")
    failures: List[Tuple[str, str]] = []
    total_sequences = 0

    selected_names = _selected_sequence_names(args.split_json, args.splits)
    seq_dirs = _collect_sequence_dirs(args.roots, selected_names)
    if not seq_dirs:
        raise SystemExit("No sequence dirs found under roots.")
    if selected_names is not None:
        found = {path.name for path in seq_dirs}
        missing = sorted(selected_names - found)
        if missing:
            raise SystemExit(f"Selected pilot sequences were not found: {missing}")

    macro = tqdm(
        total=len(seq_dirs),
        desc="Sequences",
        unit="seq",
        position=0,
        leave=True,
        dynamic_ncols=True,
    )
    micro = tqdm(total=0, desc="Frames", unit="frame", position=1, leave=False, dynamic_ncols=True)
    try:
        for d in seq_dirs:
            try:
                missing = []
                if not (d / "image").exists():
                    missing.append("image/")
                if not (d / "depth").exists():
                    missing.append("depth/")
                if not (d / "K.npy").exists():
                    missing.append("K.npy")
                if not (d / "poses.npy").exists():
                    missing.append("poses.npy")
                depthpro_dir = d / "depthpro"
                sentinel = depthpro_dir / f"{args.prefix}_depth_000000.npy"
                inv_sentinel = depthpro_dir / "invdepth" / f"{args.prefix}_invdepth_000000.npy"
                if not sentinel.exists():
                    missing.append(f"depthpro/{sentinel.name}")
                if not inv_sentinel.exists():
                    missing.append(f"depthpro/invdepth/{inv_sentinel.name}")
                if missing:
                    msg = f"Missing {', '.join(missing)}"
                    failures.append((str(d), msg))
                    tqdm.write(f"[error] {d}: {msg}")
                    continue

                total_sequences += 1

                depth_dir = d / "depth"
                geometry_out = d / "geometry"
                K = geometry_precompute.load_intrinsics_file(d / "K.npy")
                poses = geometry_precompute.load_poses_file(d / "poses.npy")
                geometry_precompute.precompute_geometry(
                    depth_dir=depth_dir,
                    poses=poses,
                    K=K,
                    out_dir=geometry_out,
                    prefix=args.prefix,
                    occlusion_tol=float(args.occlusion_tol),
                    min_depth=float(args.min_depth),
                    progress=micro,
                    progress_desc=f"{d.name}: geometry",
                )
                if not torch.cuda.is_available():
                    raise RuntimeError("CUDA is required for confidence MC feature precompute.")
                mc_device = torch.device("cuda")
                mc_precompute.precompute_mc_features_for_sequence(
                    seq_dir=d,
                    prefix=args.prefix,
                    invalid_fill=1.0,
                    device=mc_device,
                    dtype=torch.float32,
                    occlusion_tol=float(args.occlusion_tol),
                    min_depth=float(args.min_depth),
                    pose_source=str(args.mc_pose_source),
                    pose_mix_probs=mc_precompute._parse_pose_mix_probs(str(args.mc_pose_mix_probs)),
                    pose_noise_rot_deg=float(args.mc_pose_noise_rot_deg),
                    pose_noise_trans=float(args.mc_pose_noise_trans),
                    pose_seed=int(args.mc_pose_seed),
                    geometry_artifact_id=str(args.geometry_artifact_id),
                )

                labels_precompute.precompute_labels_for_sequence(
                    seq_dir=d,
                    prefix=args.prefix,
                    eps=float(args.eps),
                    eps_u=float(args.eps_u),
                    eps_m=float(args.eps_m),
                    eps_d=float(args.eps_d),
                    e_u_cap=float(args.e_u_cap),
                    delta_u_tol=float(args.delta_u_tol),
                    delta_rel_tol=float(args.delta_rel_tol),
                    covis_band_px=float(args.covis_band_px),
                    covis_smooth_eps=float(args.covis_smooth_eps),
                    covis_depth_edge_quantile=float(args.covis_depth_edge_quantile),
                    fixed_u_scale=float(u_scale_value),
                    fixed_m_scale=float(args.m_scale) if args.m_scale is not None else None,
                )
                macro.update(1)
            except Exception as exc:  # noqa: BLE001
                failures.append((str(d), repr(exc)))
                tqdm.write(f"[error] {d}: {exc}")
    finally:
        micro.close()
        macro.close()

    if failures:
        print(f"Finished with {len(failures)} failures (showing up to 20):")
        for name, err in failures[:20]:
            print(f"  - {name}: {err}")
        raise SystemExit(1)

    print(f"Finished preprocessing {total_sequences} sequences under {len(args.roots)} root(s)")


if __name__ == "__main__":
    main()
