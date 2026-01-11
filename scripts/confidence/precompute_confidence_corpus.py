"""Run ConfidenceNet preprocessing for many prepared sequences under a root.

This is a convenience wrapper around scripts/confidence/precompute_confidence_sequence.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import json

from confidence.config_io import load_config
from tqdm import tqdm
import precompute_confidence_sequence as seq_precompute


def parse_args() -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, help="Optional YAML/JSON config.")
    pre_args, _ = pre.parse_known_args()
    defaults = load_config(pre_args.config)

    p = argparse.ArgumentParser(description="Precompute ConfidenceNet data for all sequences under a root.")
    p.add_argument("--config", type=Path, help="Optional YAML/JSON config.")
    p.add_argument(
        "--root",
        "--roots",
        dest="roots",
        type=Path,
        nargs="+",
        help="One or more directories containing per-sequence folders.",
    )
    p.add_argument("--pattern", type=str, default="*", help="Glob pattern to select sequences.")
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--fail-fast", action="store_true")
    p.add_argument("--prefix", default="mono")
    p.add_argument("--delta-u-tol", type=float, default=1.5)
    p.add_argument("--lowres-factor", type=float, default=1.0)
    p.add_argument(
        "--strictness-scale",
        type=float,
        default=1.0,
        help="Scales delta-u-tol and covis-band-px for ablations.",
    )
    p.add_argument("--covis-band-px", type=float, default=-1.0)
    p.add_argument("--covis-smooth-eps", type=float, default=0.02)
    p.add_argument("--covis-depth-edge-quantile", type=float, default=0.9)
    p.add_argument("--u-scale-percentile", type=float, default=95.0)
    p.add_argument("--u-scale-max-samples", type=int, default=2_000_000)
    p.add_argument("--u-scale", type=float, help="Optional fixed u_scale (skips percentile estimation).")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--also-next", action="store_true")
    p.add_argument("--no-depthpro", action="store_true")
    p.add_argument("--no-geometry", action="store_true")
    p.add_argument("--no-labels", action="store_true")
    p.add_argument(
        "--baseline-default",
        type=float,
        default=0.065,
        help="Baseline (meters) used for confidence label scaling.",
    )
    p.add_argument(
        "--baseline-by-root",
        type=str,
        help="Optional JSON or config mapping of root path -> baseline.",
    )
    p.add_argument(
        "--hypersim-convention-by-root",
        type=str,
        help="Optional JSON or config mapping of root path -> bool for Hypersim conventions.",
    )
    p.add_argument("--gpu-id", type=int, default=0)
    p.add_argument(
        "--precision",
        default="auto",
        choices=["auto", "float32", "bfloat16", "float16"],
    )
    p.add_argument("--compile", action="store_true")
    p.add_argument("--no-save-invdepth", action="store_true")
    p.add_argument("--occlusion-tol", type=float, default=0.01)
    p.add_argument("--min-depth", type=float, default=1e-4)
    p.add_argument(
        "--hypersim-convention",
        action="store_true",
        help="Apply Hypersim camera/depth conventions for geometry masks.",
    )
    p.add_argument(
        "--camera-forward-neg-z",
        action="store_true",
        help="Convert camera coords from +Z backward/+Y up to +Z forward/+Y down for geometry.",
    )
    p.add_argument(
        "--depth-is-euclidean",
        action="store_true",
        help="Treat GT depth as Euclidean range when building geometry masks.",
    )
    p.add_argument("--eps", type=float, default=1e-8)
    if defaults:
        p.set_defaults(**defaults)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not args.roots:
        raise SystemExit("Provide --root/--roots (or set roots in --config).")
    if isinstance(args.roots, (str, Path)):
        args.roots = [args.roots]
    args.roots = [Path(r) for r in args.roots]
    depthpro_ctx = None
    if not args.no_depthpro:
        depthpro_ctx = seq_precompute.DepthProContext(
            gpu_id=int(args.gpu_id),
            precision=str(args.precision),
            compile=bool(args.compile),
        )

    failures: List[Tuple[str, str]] = []
    total_sequences = 0

    baseline_by_root = {}
    if args.baseline_by_root:
        if isinstance(args.baseline_by_root, str):
            baseline_by_root = json.loads(args.baseline_by_root)
        elif isinstance(args.baseline_by_root, dict):
            baseline_by_root = dict(args.baseline_by_root)
        else:
            raise SystemExit("baseline_by_root must be a JSON string or mapping.")

    hypersim_by_root = {}
    if args.hypersim_convention_by_root:
        if isinstance(args.hypersim_convention_by_root, str):
            hypersim_by_root = json.loads(args.hypersim_convention_by_root)
        elif isinstance(args.hypersim_convention_by_root, dict):
            hypersim_by_root = dict(args.hypersim_convention_by_root)
        else:
            raise SystemExit("hypersim_convention_by_root must be a JSON string or mapping.")

    def baseline_for_root(root: Path) -> float:
        key = str(root)
        if key in baseline_by_root:
            return float(baseline_by_root[key])
        resolved = str(root.resolve())
        if resolved in baseline_by_root:
            return float(baseline_by_root[resolved])
        return float(args.baseline_default)

    def hypersim_convention_for_root(root: Path) -> bool:
        key = str(root)
        if key in hypersim_by_root:
            return bool(hypersim_by_root[key])
        resolved = str(root.resolve())
        if resolved in hypersim_by_root:
            return bool(hypersim_by_root[resolved])
        return bool(args.hypersim_convention)

    for root in args.roots:
        seq_dirs = [p for p in sorted(root.glob(args.pattern)) if p.is_dir()]
        if not seq_dirs:
            failures.append((str(root), f"No sequence dirs under {root} matching {args.pattern}"))
            print(f"[error] No sequence dirs under {root} matching {args.pattern}")
            if args.fail_fast:
                break
            continue

        total = len(seq_dirs)
        total_sequences += total
        baseline_default = baseline_for_root(root)
        hypersim_convention = hypersim_convention_for_root(root)
        seq_iter = tqdm(seq_dirs, desc=str(root), unit="seq", position=0, leave=True, dynamic_ncols=True)
        for d in seq_iter:
            seq_progress = tqdm(total=0, desc=d.name, unit="frame", position=1, leave=False, dynamic_ncols=True)
            try:
                cfg = seq_precompute.SequenceConfig(
                    seq_dir=d,
                    prefix=args.prefix,
                    baseline_default=baseline_default,
                    delta_u_tol=args.delta_u_tol,
                    lowres_factor=args.lowres_factor,
                    strictness_scale=args.strictness_scale,
                    also_next=args.also_next,
                    skip_existing=args.skip_existing,
                    dry_run=args.dry_run,
                    no_depthpro=args.no_depthpro,
                    no_geometry=args.no_geometry,
                    no_labels=args.no_labels,
                    gpu_id=args.gpu_id,
                    precision=args.precision,
                    compile=args.compile,
                    no_save_invdepth=args.no_save_invdepth,
                    occlusion_tol=args.occlusion_tol,
                    min_depth=args.min_depth,
                    hypersim_convention=hypersim_convention,
                    camera_forward_neg_z=args.camera_forward_neg_z,
                    depth_is_euclidean=args.depth_is_euclidean,
                    eps=args.eps,
                    covis_band_px=args.covis_band_px,
                    covis_smooth_eps=args.covis_smooth_eps,
                    covis_depth_edge_quantile=args.covis_depth_edge_quantile,
                    u_scale_percentile=args.u_scale_percentile,
                    u_scale_max_samples=args.u_scale_max_samples,
                    u_scale=args.u_scale,
                    seed=args.seed,
                )
                seq_precompute.precompute_sequence(cfg, progress=seq_progress, depthpro_ctx=depthpro_ctx)
            except Exception as exc:  # noqa: BLE001
                failures.append((str(d), repr(exc)))
                print(f"[error] {d}: {exc}")
                if args.fail_fast:
                    break
            finally:
                seq_progress.close()

        if args.fail_fast and failures:
            break

    if failures:
        print(f"Finished with {len(failures)} failures (showing up to 20):")
        for name, err in failures[:20]:
            print(f"  - {name}: {err}")
        raise SystemExit(1)

    print(f"Finished preprocessing {total_sequences} sequences under {len(args.roots)} root(s)")


if __name__ == "__main__":
    main()
