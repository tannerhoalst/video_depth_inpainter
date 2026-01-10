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

It calls the per-step implementations in-process so behavior stays consistent.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from tqdm import tqdm

import precompute_dataset_confidence_labels as label_precompute
import precompute_dataset_depthpro as depthpro_precompute
import precompute_dataset_geometry as geometry_precompute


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


@dataclass
class SequenceConfig:
    seq_dir: Path
    prefix: str = "mono"
    baseline_default: float = 0.065
    delta_u_tol: float = 1.5
    lowres_factor: float = 1.0
    strictness_scale: float = 1.0
    also_next: bool = False
    skip_existing: bool = False
    dry_run: bool = False
    no_depthpro: bool = False
    no_geometry: bool = False
    no_labels: bool = False
    gpu_id: int = 0
    precision: str = "auto"
    compile: bool = False
    no_save_invdepth: bool = False
    occlusion_tol: float = 0.01
    min_depth: float = 1e-4
    hypersim_convention: bool = False
    camera_forward_neg_z: bool = False
    depth_is_euclidean: bool = False
    eps: float = 1e-8
    covis_band_px: float = -1.0
    covis_smooth_eps: float = 0.02
    covis_depth_edge_quantile: float = 0.9
    u_scale_percentile: float = 95.0
    u_scale_max_samples: int = 2_000_000
    u_scale: Optional[float] = None
    seed: int = 0


@dataclass
class DepthProContext:
    gpu_id: int
    precision: str
    compile: bool
    model: Optional[object] = None
    device: Optional[object] = None
    autocast_dtype: Optional[object] = None

    def ensure(self) -> Tuple[object, object, object]:
        if self.model is not None:
            return self.model, self.autocast_dtype, self.device
        import torch
        import depth_pro

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device required for DepthPro inference.")
        device = torch.device(f"cuda:{self.gpu_id}")
        prec_map = {
            "float32": torch.float32,
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
        }
        if self.precision == "auto":
            autocast_dtype = torch.bfloat16
        else:
            autocast_dtype = prec_map[self.precision]
        model, _ = depth_pro.create_model_and_transforms(
            device=device,
            precision=None,
            autocast_dtype=autocast_dtype,
            compile_model=self.compile and device.type == "cuda",
        )
        model = model.to(device).eval()
        self.model = model
        self.device = device
        self.autocast_dtype = autocast_dtype
        return model, autocast_dtype, device


def _list_rgb_paths(rgb_dir: Path) -> List[Path]:
    exts = {".png", ".jpg", ".jpeg"}
    files = sorted([p for p in rgb_dir.iterdir() if p.suffix.lower() in exts])
    if not files:
        raise ValueError(f"No RGB frames in {rgb_dir}")
    return files


def _reset_progress(progress: tqdm, total: int, desc: str) -> None:
    progress.set_description(desc)
    progress.reset(total=total)


def precompute_sequence(
    cfg: SequenceConfig,
    *,
    progress: Optional[tqdm] = None,
    depthpro_ctx: Optional[DepthProContext] = None,
) -> None:
    seq_dir = cfg.seq_dir
    if not seq_dir.exists():
        raise SystemExit(f"seq-dir not found: {seq_dir}")

    rgb_dir = seq_dir / "image"
    gt_depth_dir = seq_dir / "depth"
    intrinsics = seq_dir / "K.npy"
    poses_path = seq_dir / "poses.npy"

    if not rgb_dir.exists():
        raise SystemExit(f"Missing {rgb_dir}")
    if not gt_depth_dir.exists():
        raise SystemExit(f"Missing {gt_depth_dir}")
    if not intrinsics.exists():
        raise SystemExit(f"Missing {intrinsics}")

    rgb_paths = _list_rgb_paths(rgb_dir)
    n_frames = len(rgb_paths)

    depthpro_dir = seq_dir / "depthpro"
    geometry_out = seq_dir / "geometry"
    mcovis_dir = geometry_out / "masks"
    labels_out = seq_dir / "confidence"
    K: Optional[np.ndarray] = None

    owns_progress = False
    if progress is None:
        progress = tqdm(total=0, desc=str(seq_dir.name), unit="frame", position=0, leave=True, dynamic_ncols=True)
        owns_progress = True

    try:
        did_any = False
        if not cfg.no_depthpro:
            depth_exists = depthpro_dir.exists() and any(depthpro_dir.glob(f"{cfg.prefix}_depth_*.npy"))
            if (not cfg.skip_existing) or (not depth_exists):
                did_any = True
                if cfg.dry_run:
                    print(f"DRY_RUN: depthpro {seq_dir}")
                else:
                    _reset_progress(progress, n_frames, f"{seq_dir.name}: depthpro")
                    if depthpro_ctx is None:
                        depthpro_ctx = DepthProContext(
                            gpu_id=cfg.gpu_id,
                            precision=cfg.precision,
                            compile=cfg.compile,
                        )
                    model, autocast_dtype, device = depthpro_ctx.ensure()
                    args = argparse.Namespace(
                        format="npy",
                        rgb_dir=rgb_dir,
                        out_dir=depthpro_dir,
                        prefix=cfg.prefix,
                        save_invdepth=not cfg.no_save_invdepth,
                        gt_dir=gt_depth_dir,
                        gt_scale=1.0,
                        gpu_id=cfg.gpu_id,
                        precision=cfg.precision,
                        compile=cfg.compile,
                    )
                    depthpro_precompute.process_dataset_dir(
                        args,
                        model,
                        autocast_dtype,
                        device,
                        progress=progress,
                    )
            elif owns_progress:
                progress.set_description(f"{seq_dir.name}: depthpro [skip]")

        if not cfg.no_geometry:
            if not poses_path.exists():
                raise SystemExit(f"Missing poses.npy for covisibility masks: {poses_path} (use --no-geometry to skip).")
            covis_exists = mcovis_dir.exists() and any(mcovis_dir.glob(f"{cfg.prefix}_m_covis_prev_*.npy"))
            if (not cfg.skip_existing) or (not covis_exists):
                did_any = True
                if cfg.dry_run:
                    print(f"DRY_RUN: geometry {seq_dir}")
                else:
                    if K is None:
                        K = np.load(intrinsics).astype(np.float32)
                    poses = np.load(poses_path).astype(np.float32)
                    geometry_precompute.precompute_geometry(
                        depth_dir=gt_depth_dir,
                        poses=poses,
                        K=K,
                        out_dir=geometry_out,
                        prefix=cfg.prefix,
                        also_next=cfg.also_next,
                        occlusion_tol=cfg.occlusion_tol,
                        min_depth=cfg.min_depth,
                        hypersim_convention=cfg.hypersim_convention,
                        camera_forward_neg_z=cfg.camera_forward_neg_z,
                        depth_is_euclidean=cfg.depth_is_euclidean,
                        save_vis=True,
                        progress=progress,
                        progress_desc=f"{seq_dir.name}: geometry",
                    )
            elif owns_progress:
                progress.set_description(f"{seq_dir.name}: geometry [skip]")

        if not cfg.no_labels:
            labels_dir = labels_out / "labels"
            label_exists = labels_dir.exists() and any(labels_dir.glob(f"{cfg.prefix}_c_depth_*.npy"))
            if (not cfg.skip_existing) or (not label_exists):
                did_any = True
                if not mcovis_dir.exists():
                    raise SystemExit(
                        f"Missing covisibility masks in {mcovis_dir} (run geometry precompute or use --no-labels)."
                    )
                if cfg.dry_run:
                    print(f"DRY_RUN: labels {seq_dir}")
                else:
                    if K is None:
                        K = np.load(intrinsics).astype(np.float32)
                    label_precompute.precompute_labels(
                        rgb_dir=rgb_dir,
                        depth_pro_dir=depthpro_dir,
                        gt_depth_dir=gt_depth_dir,
                        mgt_dir=depthpro_dir / "m_gt",
                        mcovis_dir=mcovis_dir,
                        out_dir=labels_out,
                        prefix=cfg.prefix,
                        baseline=cfg.baseline_default,
                        K=K,
                        delta_u_tol=cfg.delta_u_tol,
                        lowres_factor=cfg.lowres_factor,
                        strictness_scale=cfg.strictness_scale,
                        eps=cfg.eps,
                        covis_band_px=cfg.covis_band_px,
                        covis_smooth_eps=cfg.covis_smooth_eps,
                        covis_depth_edge_quantile=cfg.covis_depth_edge_quantile,
                        u_scale_percentile=cfg.u_scale_percentile,
                        u_scale_max_samples=cfg.u_scale_max_samples,
                        u_scale=cfg.u_scale,
                        seed=cfg.seed,
                        progress=progress,
                        progress_desc=f"{seq_dir.name}: labels",
                    )
            elif owns_progress:
                progress.set_description(f"{seq_dir.name}: labels [skip]")
        if not did_any and progress is not None:
            _reset_progress(progress, 0, f"{seq_dir.name}: skip")
    finally:
        if owns_progress:
            progress.close()


def main() -> None:
    args = parse_args()
    cfg = SequenceConfig(
        seq_dir=args.seq_dir,
        prefix=args.prefix,
        baseline_default=args.baseline_default,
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
        hypersim_convention=args.hypersim_convention,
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
    precompute_sequence(cfg)


if __name__ == "__main__":
    main()
