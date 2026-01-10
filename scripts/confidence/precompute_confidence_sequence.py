"""Run the full ConfidenceNet preprocessing pipeline for one prepared sequence.

Prepared sequence layout (as produced by scripts/data_prep_hypersim/prepare_hypersim.py or your own prep):
  <seq>/
    image/                     # RGB frames
    depth/                     # GT depth (npy/npz/png)
    K.npy                      # 3x3 intrinsics
    poses.npy                  # optional (N,4,4) camera-to-world (T_wc)

This script writes into the same <seq>/ tree:
  depthpro/                    # DepthPro predictions + invdepth/ + m_gt/
  geometry/masks/              # covisibility masks
  confidence/labels + meta/    # confidence supervision labels

It shells out to the existing per-step scripts so behavior stays consistent.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import List, Optional


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Precompute ConfidenceNet data for a single sequence.")
    p.add_argument("--seq-dir", type=Path, required=True, help="Prepared sequence root directory.")
    p.add_argument("--prefix", default="mono")
    p.add_argument(
        "--baseline-default",
        type=float,
        default=0.065,
        help="Baseline (meters) used for confidence label scaling.",
    )
    p.add_argument("--delta-u-tol", type=float, default=1.5)
    p.add_argument("--lowres-factor", type=float, default=1.0)
    p.add_argument(
        "--strictness-scale",
        type=float,
        default=1.0,
        help="Scales delta-u-tol and covis-band-px for ablations.",
    )
    p.add_argument("--also-next", action="store_true", help="Also compute m_covis_next (t -> t+1).")
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--no-depthpro", action="store_true", help="Skip DepthPro precompute.")
    p.add_argument("--no-geometry", action="store_true", help="Skip geometry mask precompute.")
    p.add_argument("--no-labels", action="store_true", help="Skip label precompute.")
    p.add_argument("--gpu-id", type=int, default=0, help="CUDA GPU id for DepthPro.")
    p.add_argument(
        "--precision",
        default="auto",
        choices=["auto", "float32", "bfloat16", "float16"],
        help="Autocast precision for DepthPro inference.",
    )
    p.add_argument("--compile", action="store_true", help="Enable torch.compile for DepthPro.")
    p.add_argument("--no-save-invdepth", action="store_true", help="Disable invdepth saving in DepthPro step.")
    p.add_argument("--occlusion-tol", type=float, default=0.01, help="Occlusion tolerance for geometry masks.")
    p.add_argument("--min-depth", type=float, default=1e-4, help="Min depth clamp for geometry masks.")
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
    p.add_argument("--eps", type=float, default=1e-8, help="Epsilon for label computation.")
    p.add_argument("--covis-band-px", type=float, default=-1.0)
    p.add_argument("--covis-smooth-eps", type=float, default=0.02)
    p.add_argument("--covis-depth-edge-quantile", type=float, default=0.9)
    p.add_argument("--u-scale-percentile", type=float, default=95.0)
    p.add_argument("--u-scale-max-samples", type=int, default=2_000_000)
    p.add_argument("--u-scale", type=float, help="Optional fixed u_scale (skips percentile estimation).")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def _run(cmd: List[str], dry_run: bool) -> None:
    if dry_run:
        print("DRY_RUN:", " ".join(cmd))
        return
    subprocess.run(cmd, check=True)


def main() -> None:
    args = parse_args()
    seq_dir = args.seq_dir
    if not seq_dir.exists():
        raise SystemExit(f"seq-dir not found: {seq_dir}")

    rgb_dir = seq_dir / "image"
    gt_depth_dir = seq_dir / "depth"
    intrinsics = seq_dir / "K.npy"
    poses = seq_dir / "poses.npy"

    if not rgb_dir.exists():
        raise SystemExit(f"Missing {rgb_dir}")
    if not gt_depth_dir.exists():
        raise SystemExit(f"Missing {gt_depth_dir}")
    if not intrinsics.exists():
        raise SystemExit(f"Missing {intrinsics}")

    baseline = float(args.baseline_default)

    depthpro_dir = seq_dir / "depthpro"
    geometry_out = seq_dir / "geometry"
    mcovis_dir = geometry_out / "masks"
    labels_out = seq_dir / "confidence"

    repo_root = Path(__file__).resolve().parents[2]
    py = sys.executable

    # 1) DepthPro predictions + invdepth + m_gt
    if not args.no_depthpro:
        depth_exists = depthpro_dir.exists() and any(depthpro_dir.glob(f"{args.prefix}_depth_*.npy"))
        if (not args.skip_existing) or (not depth_exists):
            cmd = [
                py,
                str(repo_root / "scripts" / "confidence" / "precompute_dataset_depthpro.py"),
                "--rgb-dir",
                str(rgb_dir),
                "--out-dir",
                str(depthpro_dir),
                "--format",
                "npy",
                "--prefix",
                str(args.prefix),
                "--gt-dir",
                str(gt_depth_dir),
                "--gpu-id",
                str(args.gpu_id),
                "--precision",
                str(args.precision),
            ]
            if not args.no_save_invdepth:
                cmd.append("--save-invdepth")
            if args.compile:
                cmd.append("--compile")
            _run(cmd, args.dry_run)
        else:
            print(f"[skip] depthpro already exists in {depthpro_dir}")

    # 2) Covisibility masks
    if not args.no_geometry:
        if not poses.exists():
            raise SystemExit(f"Missing poses.npy for covisibility masks: {poses} (use --no-geometry to skip).")
        covis_exists = mcovis_dir.exists() and any(mcovis_dir.glob(f"{args.prefix}_m_covis_prev_*.npy"))
        if (not args.skip_existing) or (not covis_exists):
            cmd = [
                py,
                str(repo_root / "scripts" / "confidence" / "precompute_dataset_geometry.py"),
                "--depth-dir",
                str(gt_depth_dir),
                "--intrinsics-npy",
                str(intrinsics),
                "--out-dir",
                str(geometry_out),
                "--prefix",
                str(args.prefix),
                "--occlusion-tol",
                str(args.occlusion_tol),
                "--min-depth",
                str(args.min_depth),
            ]
            if poses.exists():
                cmd += ["--poses-npz", str(poses)]
            if args.also_next:
                cmd += ["--also-next"]
            if args.hypersim_convention:
                cmd.append("--hypersim-convention")
            if args.camera_forward_neg_z:
                cmd.append("--camera-forward-neg-z")
            if args.depth_is_euclidean:
                cmd.append("--depth-is-euclidean")
            _run(cmd, args.dry_run)
        else:
            print(f"[skip] geometry masks already exist in {mcovis_dir}")

    # 3) Confidence labels
    if not args.no_labels:
        labels_dir = labels_out / "labels"
        label_exists = labels_dir.exists() and any(labels_dir.glob(f"{args.prefix}_c_depth_*.npy"))
        if (not args.skip_existing) or (not label_exists):
            if not mcovis_dir.exists():
                raise SystemExit(
                    f"Missing covisibility masks in {mcovis_dir} (run geometry precompute or use --no-labels)."
                )
            cmd = [
                py,
                str(repo_root / "scripts" / "confidence" / "precompute_dataset_confidence_labels.py"),
                "--rgb-dir",
                str(rgb_dir),
                "--depth-pro-dir",
                str(depthpro_dir),
                "--gt-depth-dir",
                str(gt_depth_dir),
                "--mgt-dir",
                str(depthpro_dir / "m_gt"),
                "--out-dir",
                str(labels_out),
                "--intrinsics-npy",
                str(intrinsics),
                "--baseline",
                str(baseline),
                "--delta-u-tol",
                str(args.delta_u_tol),
                "--lowres-factor",
                str(args.lowres_factor),
                "--strictness-scale",
                str(args.strictness_scale),
                "--prefix",
                str(args.prefix),
                "--mcovis-dir",
                str(mcovis_dir),
                "--eps",
                str(args.eps),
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
            ]
            if args.u_scale is not None:
                cmd += ["--u-scale", str(args.u_scale)]
            _run(cmd, args.dry_run)
        else:
            print(f"[skip] labels already exist in {labels_dir}")

    print(f"Done: {seq_dir}")


if __name__ == "__main__":
    main()
