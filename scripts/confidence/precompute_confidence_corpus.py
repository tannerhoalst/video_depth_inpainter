"""Run ConfidenceNet preprocessing for many prepared sequences under a root.

This is a convenience wrapper around scripts/confidence/precompute_confidence_sequence.py.
"""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

import json

from confidence.config_io import load_config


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
    p.add_argument("--workers", type=int, default=4)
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
    repo_root = Path(__file__).resolve().parents[2]
    seq_script = repo_root / "scripts" / "confidence" / "precompute_confidence_sequence.py"
    py = sys.executable

    def run_one(seq_dir: Path, baseline_default: float) -> None:
        cmd: List[str] = [
            py,
            str(seq_script),
            "--seq-dir",
            str(seq_dir),
            "--prefix",
            str(args.prefix),
            "--baseline-default",
            str(baseline_default),
            "--delta-u-tol",
            str(args.delta_u_tol),
            "--lowres-factor",
            str(args.lowres_factor),
            "--strictness-scale",
            str(args.strictness_scale),
            "--covis-band-px",
            str(args.covis_band_px),
            "--covis-smooth-eps",
            str(args.covis_smooth_eps),
            "--covis-depth-edge-quantile",
            str(args.covis_depth_edge_quantile),
            "--u-scale-percentile",
            str(args.u_scale_percentile),
            "--u-scale-max-samples",
            str(args.u_scale_max_samples),
            "--seed",
            str(args.seed),
            "--gpu-id",
            str(args.gpu_id),
            "--precision",
            str(args.precision),
            "--occlusion-tol",
            str(args.occlusion_tol),
            "--min-depth",
            str(args.min_depth),
            "--eps",
            str(args.eps),
        ]
        if args.also_next:
            cmd.append("--also-next")
        if args.skip_existing:
            cmd.append("--skip-existing")
        if args.dry_run:
            cmd.append("--dry-run")
        if args.no_depthpro:
            cmd.append("--no-depthpro")
        if args.no_geometry:
            cmd.append("--no-geometry")
        if args.no_labels:
            cmd.append("--no-labels")
        if args.compile:
            cmd.append("--compile")
        if args.no_save_invdepth:
            cmd.append("--no-save-invdepth")
        if args.hypersim_convention:
            cmd.append("--hypersim-convention")
        if args.camera_forward_neg_z:
            cmd.append("--camera-forward-neg-z")
        if args.depth_is_euclidean:
            cmd.append("--depth-is-euclidean")
        if args.u_scale is not None:
            cmd += ["--u-scale", str(args.u_scale)]
        subprocess.run(cmd, check=True)

    failures: List[Tuple[str, str]] = []
    total_sequences = 0

    baseline_by_root = {}
    if args.baseline_by_root:
        if isinstance(args.baseline_by_root, str):
            baseline_by_root = json.loads(args.baseline_by_root)
        elif isinstance(args.baseline_by_root, dict):
            baseline_by_root = dict(args.baseline_by_root)

    def baseline_for_root(root: Path) -> float:
        key = str(root)
        if key in baseline_by_root:
            return float(baseline_by_root[key])
        resolved = str(root.resolve())
        if resolved in baseline_by_root:
            return float(baseline_by_root[resolved])
        return float(args.baseline_default)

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
        print(f"Processing {total} sequences under {root}")

        baseline_default = baseline_for_root(root)
        with futures.ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
            fut_map = {ex.submit(run_one, d, baseline_default): d for d in seq_dirs}
            done = 0
            for fut in futures.as_completed(fut_map):
                done += 1
                d = fut_map[fut]
                try:
                    fut.result()
                except Exception as exc:  # noqa: BLE001
                    failures.append((str(d), repr(exc)))
                    print(f"[error] {d}: {exc}")
                    if args.fail_fast:
                        break
                if done % 10 == 0 or done == total:
                    print(f"Progress ({root}): {done}/{total}")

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
