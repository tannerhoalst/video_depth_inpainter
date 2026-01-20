"""Run ConfidenceNet preprocessing for many prepared sequences under a root.

This is a convenience wrapper around scripts/confidence/precompute_confidence_sequence.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

from confidence.config_io import load_config
from tqdm import tqdm
import precompute_confidence_sequence as seq_precompute


_DEFAULTS = {
    "roots": [],
    "prefix": "mono",
    "gpu_id": 0,
    "precision": "auto",
    "compile": False,
    "no_save_invdepth": False,
    "skip_depthpro": False,
    "baseline_default": 0.065,
    "delta_u_tol": 1.5,
    "lowres_factor": 1.0,
    "strictness_scale": 1.0,
    "covis_band_px": -1.0,
    "covis_smooth_eps": 0.02,
    "covis_depth_edge_quantile": 0.9,
    "u_scale": None,
    "occlusion_tol": 0.01,
    "min_depth": 1e-4,
    "eps": 1e-8,
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Precompute ConfidenceNet data for all sequences under a root.")
    p.add_argument("--config", type=Path, required=True, help="YAML/JSON config with corpus roots.")
    args = p.parse_args()
    cfg = dict(_DEFAULTS)
    cfg.update(load_config(args.config))
    roots = cfg.get("roots") or []
    if isinstance(roots, (str, Path)):
        roots = [roots]
    cfg["roots"] = [Path(r) for r in roots]
    return argparse.Namespace(**cfg)


def main() -> None:
    args = parse_args()
    if not args.roots:
        raise SystemExit("Provide roots in --config.")
    if args.u_scale is None:
        raise SystemExit("u_scale is required; compute it once from training data and set it in the config.")
    depthpro_ctx = seq_precompute.DepthProContext(
        gpu_id=int(args.gpu_id),
        precision=str(args.precision),
        compile=bool(args.compile),
    )

    failures: List[Tuple[str, str]] = []
    total_sequences = 0

    for root in args.roots:
        seq_dirs = [p for p in sorted(root.iterdir()) if p.is_dir()]
        if not seq_dirs:
            failures.append((str(root), f"No sequence dirs under {root}"))
            print(f"[error] No sequence dirs under {root}")
            continue

        seq_iter = tqdm(seq_dirs, desc=str(root), unit="seq", position=0, leave=True, dynamic_ncols=True)
        for d in seq_iter:
            seq_progress = tqdm(total=0, desc=d.name, unit="frame", position=1, leave=False, dynamic_ncols=True)
            try:
                missing = []
                if not (d / "image").exists():
                    missing.append("image/")
                if not (d / "depth").exists():
                    missing.append("depth/")
                if not (d / "K.npy").exists():
                    missing.append("K.npy")
                if missing:
                    msg = f"Missing {', '.join(missing)}"
                    failures.append((str(d), msg))
                    print(f"[error] {d}: {msg}")
                    continue
                total_sequences += 1
                cfg = seq_precompute.SequenceConfig(
                    seq_dir=d,
                    prefix=args.prefix,
                    baseline_default=float(args.baseline_default),
                    delta_u_tol=float(args.delta_u_tol),
                    lowres_factor=float(args.lowres_factor),
                    strictness_scale=float(args.strictness_scale),
                    gpu_id=args.gpu_id,
                    precision=args.precision,
                    compile=args.compile,
                    no_save_invdepth=args.no_save_invdepth,
                    skip_depthpro=args.skip_depthpro,
                    occlusion_tol=float(args.occlusion_tol),
                    min_depth=float(args.min_depth),
                    eps=float(args.eps),
                    covis_band_px=float(args.covis_band_px),
                    covis_smooth_eps=float(args.covis_smooth_eps),
                    covis_depth_edge_quantile=float(args.covis_depth_edge_quantile),
                    u_scale=args.u_scale,
                )
                seq_precompute.precompute_sequence(cfg, progress=seq_progress, depthpro_ctx=depthpro_ctx)
            except Exception as exc:  # noqa: BLE001
                failures.append((str(d), repr(exc)))
                print(f"[error] {d}: {exc}")
            finally:
                seq_progress.close()

    if failures:
        print(f"Finished with {len(failures)} failures (showing up to 20):")
        for name, err in failures[:20]:
            print(f"  - {name}: {err}")
        raise SystemExit(1)

    print(f"Finished preprocessing {total_sequences} sequences under {len(args.roots)} root(s)")


if __name__ == "__main__":
    main()
