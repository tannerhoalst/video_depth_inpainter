"""Precompute geometry + confidence labels for many prepared sequences under a root.

Requires precomputed DepthPro outputs in <seq>/depthpro.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import precompute_dataset_confidence_labels as labels_precompute
import precompute_dataset_geometry as geometry_precompute
from confidence.config_io import load_config
from confidence.utils.u_scale import resolve_u_scale_value
from tqdm import tqdm

_DEFAULTS = {
    "roots": [],
    "prefix": "mono",
    "baseline_default": 0.065,
    "delta_u_tol": 1.5,
    "lowres_factor": 1.0,
    "strictness_scale": 1.0,
    "covis_band_px": -1.0,
    "covis_smooth_eps": 0.02,
    "covis_depth_edge_quantile": 0.9,
    "u_scale": None,
    "u_scale_path": None,
    "occlusion_tol": 0.01,
    "min_depth": 1e-4,
    "eps": 1e-8,
    "eu_clip_pct": None,
    "eu_clip_max_samples": 500000,
    "eu_clip_global": False,
    "eu_clip_manifest": None,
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
    return argparse.Namespace(**cfg)


def _collect_sequence_dirs(roots: List[Path]) -> List[Path]:
    seqs: List[Path] = []
    for root in roots:
        if not root.exists():
            raise FileNotFoundError(f"Prepared dataset root not found: {root}")
        if (root / "image").is_dir():
            seqs.append(root)
            continue
        for child in sorted(root.iterdir()):
            if not child.is_dir() or child.name == "splits":
                continue
            if (child / "image").is_dir():
                seqs.append(child)
    return seqs


def main() -> None:
    args = parse_args()
    if not args.roots:
        raise SystemExit("Provide roots in --config.")
    u_scale_value = resolve_u_scale_value(args.u_scale, args.u_scale_path)
    if u_scale_value is None:
        raise SystemExit("u_scale is required; set u_scale or u_scale_path in the config.")
    eu_clip_value_global = None
    if args.eu_clip_global and args.eu_clip_pct is not None:
        if not args.eu_clip_manifest:
            raise SystemExit(
                "eu_clip_global requires eu_clip_manifest in the config. "
                "Run a bootstrap label pass with eu_clip_global=false, build manifests, "
                "then rerun with eu_clip_global=true."
            )
        manifest_path = Path(args.eu_clip_manifest)
        if not manifest_path.exists():
            raise SystemExit(
                f"eu_clip_manifest not found: {manifest_path}. "
                "Run a bootstrap label pass with eu_clip_global=false, build manifests, "
                "then rerun with eu_clip_global=true."
            )
        eu_clip_value_global = labels_precompute.estimate_eu_clip_from_manifest(
            manifest_path,
            prefix=str(args.prefix),
            pct=float(args.eu_clip_pct),
            max_samples=int(args.eu_clip_max_samples),
            baseline_default=float(args.baseline_default),
            eps=float(args.eps),
        )
        if eu_clip_value_global is None:
            raise SystemExit("Failed to estimate global E_u clip value (no valid samples).")

    failures: List[Tuple[str, str]] = []
    total_sequences = 0

    seq_dirs = _collect_sequence_dirs(args.roots)
    if not seq_dirs:
        raise SystemExit("No sequence dirs found under roots.")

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
                if not sentinel.exists():
                    missing.append(f"depthpro/{sentinel.name}")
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

                baseline = labels_precompute.load_baseline(
                    d / "baseline.txt", args.baseline_default
                )
                labels_precompute.precompute_labels(
                    rgb_dir=d / "image",
                    depth_pro_dir=depthpro_dir,
                    gt_depth_dir=depth_dir,
                    mcovis_dir=geometry_out / "masks",
                    mprev_dir=geometry_out / "maps",
                    mnext_dir=geometry_out / "maps",
                    poses=poses,
                    out_dir=d / "confidence",
                    baseline=baseline,
                    prefix=args.prefix,
                    mgt_dir=depthpro_dir / "m_gt",
                    K=K,
                    delta_u_tol=float(args.delta_u_tol),
                    lowres_factor=float(args.lowres_factor),
                    strictness_scale=float(args.strictness_scale),
                    eps=float(args.eps),
                    covis_band_px=float(args.covis_band_px),
                    covis_smooth_eps=float(args.covis_smooth_eps),
                    covis_depth_edge_quantile=float(args.covis_depth_edge_quantile),
                    u_scale=float(u_scale_value),
                    eu_clip_pct=None if eu_clip_value_global is not None else args.eu_clip_pct,
                    eu_clip_max_samples=int(args.eu_clip_max_samples),
                    eu_clip_value=eu_clip_value_global,
                    progress=micro,
                    progress_desc=f"{d.name}: labels",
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
