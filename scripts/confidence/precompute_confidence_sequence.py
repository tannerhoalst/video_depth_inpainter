"""Run the full ConfidenceNet preprocessing pipeline for one prepared sequence.

Prepared sequence layout:
  <seq>/
    image/                     # RGB frames
    depth/                     # GT depth (npy/npz/png)
    K.npy                      # 3x3 intrinsics
    poses.npy                  # optional (N,4,4) camera-to-world (T_wc)

This script writes into the same <seq>/ tree:
  depthpro/                    # DepthPro predictions + invdepth/ + m_gt/
  geometry/maps/               # dense prev-frame correspondence
  geometry/masks/              # covisibility masks (from vflag)
  confidence/labels + meta/    # confidence supervision labels

It calls the per-step implementations in-process so behavior stays consistent.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Tuple, cast

import numpy as np
import precompute_dataset_confidence_labels as label_precompute
import precompute_dataset_depthpro as depthpro_precompute
import precompute_dataset_geometry as geometry_precompute
from tqdm import tqdm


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
    p.add_argument("--gpu-id", type=int, default=0, help="CUDA GPU id for DepthPro.")
    p.add_argument(
        "--precision",
        default="auto",
        choices=["auto", "float32", "bfloat16", "float16"],
        help="Autocast precision for DepthPro inference.",
    )
    p.add_argument("--compile", action="store_true", help="Enable torch.compile for DepthPro.")
    p.add_argument(
        "--no-save-invdepth", action="store_true", help="Disable invdepth saving in DepthPro step."
    )
    p.add_argument(
        "--skip-depthpro",
        action="store_true",
        help="Skip DepthPro precompute (requires existing depthpro outputs).",
    )
    p.add_argument(
        "--occlusion-tol", type=float, default=0.01, help="Occlusion tolerance for geometry masks."
    )
    p.add_argument(
        "--min-depth", type=float, default=1e-4, help="Min depth clamp for geometry masks."
    )
    p.add_argument("--eps", type=float, default=1e-8, help="Epsilon for label computation.")
    p.add_argument("--covis-band-px", type=float, default=-1.0)
    p.add_argument("--covis-smooth-eps", type=float, default=0.02)
    p.add_argument("--covis-depth-edge-quantile", type=float, default=0.9)
    p.add_argument("--u-scale", type=float, help="Fixed u_scale value (required).")
    return p.parse_args()


@dataclass
class SequenceConfig:
    seq_dir: Path
    prefix: str = "mono"
    baseline_default: float = 0.065
    delta_u_tol: float = 1.5
    lowres_factor: float = 1.0
    strictness_scale: float = 1.0
    gpu_id: int = 0
    precision: str = "auto"
    compile: bool = False
    no_save_invdepth: bool = False
    skip_depthpro: bool = False
    occlusion_tol: float = 0.01
    min_depth: float = 1e-4
    eps: float = 1e-8
    covis_band_px: float = -1.0
    covis_smooth_eps: float = 0.02
    covis_depth_edge_quantile: float = 0.9
    u_scale: Optional[float] = None


@dataclass
class DepthProContext:
    gpu_id: int
    precision: str
    compile: bool
    model: Optional[object] = None
    device: Optional[object] = None
    autocast_dtype: Optional[object] = None

    def ensure(self) -> Tuple[object, object, object]:
        if self.model is not None and self.autocast_dtype is not None and self.device is not None:
            return self.model, self.autocast_dtype, self.device
        import depth_pro
        import torch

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


def _resolve_sequence_baseline(seq_dir: Path, fallback: float) -> float:
    """Load per-sequence baseline when available, otherwise use fallback."""
    return float(label_precompute.load_baseline(seq_dir / "baseline.txt", fallback))


def precompute_sequence(
    cfg: SequenceConfig,
    *,
    progress: Optional[tqdm] = None,
    depthpro_ctx: Optional[DepthProContext] = None,
) -> None:
    if cfg.u_scale is None:
        raise ValueError("u_scale is required; compute it once from training data and reuse it.")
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
    if hasattr(label_precompute, "load_intrinsics_file"):
        K = label_precompute.load_intrinsics_file(intrinsics)
    else:
        K = np.load(intrinsics).astype(np.float32)
        if K.ndim == 3 and K.shape[0] == 1:
            K = K[0]
        if K.shape != (3, 3):
            raise ValueError(f"Expected intrinsics 3x3, got {K.shape}")
    baseline = _resolve_sequence_baseline(seq_dir, cfg.baseline_default)

    owns_progress = False
    if progress is None:
        progress = tqdm(
            total=0,
            desc=str(seq_dir.name),
            unit="frame",
            position=0,
            leave=True,
            dynamic_ncols=True,
        )
        owns_progress = True

    try:
        if cfg.skip_depthpro:
            depth_path = depthpro_dir / f"{cfg.prefix}_depth_000000.npy"
            if not depth_path.exists():
                raise SystemExit(f"Missing DepthPro outputs at {depth_path}")
            if not cfg.no_save_invdepth:
                inv_path = depthpro_dir / "invdepth" / f"{cfg.prefix}_invdepth_000000.npy"
                if not inv_path.exists():
                    raise SystemExit(f"Missing DepthPro invdepth at {inv_path}")
        else:
            _reset_progress(progress, n_frames, f"{seq_dir.name}: depthpro")
            if depthpro_ctx is None:
                depthpro_ctx = DepthProContext(
                    gpu_id=cfg.gpu_id,
                    precision=cfg.precision,
                    compile=cfg.compile,
                )
            model, autocast_dtype, device = depthpro_ctx.ensure()
            depthpro_precompute.process_dataset_dir(
                rgb_dir,
                depthpro_dir,
                gt_depth_dir,
                prefix=cfg.prefix,
                save_invdepth=not cfg.no_save_invdepth,
                gt_scale=1.0,
                output_format="npy",
                model=cast(Any, model),
                autocast_dtype=cast(Any, autocast_dtype),
                device=cast(Any, device),
                f_px=float(K[0, 0]),
                progress=progress,
                progress_label=f"{seq_dir.name}: depthpro",
            )

        if not poses_path.exists():
            raise SystemExit(f"Missing poses.npy for covisibility masks: {poses_path}")
        poses = np.load(poses_path).astype(np.float32)
        geometry_precompute.precompute_geometry(
            depth_dir=gt_depth_dir,
            poses=poses,
            K=K,
            out_dir=geometry_out,
            prefix=cfg.prefix,
            occlusion_tol=cfg.occlusion_tol,
            min_depth=cfg.min_depth,
            progress=progress,
            progress_desc=f"{seq_dir.name}: geometry",
        )

        if not mcovis_dir.exists():
            raise SystemExit(
                f"Missing covisibility masks in {mcovis_dir} (run geometry precompute first)."
            )
        label_precompute.precompute_labels(
            rgb_dir=rgb_dir,
            depth_pro_dir=depthpro_dir,
            gt_depth_dir=gt_depth_dir,
            mgt_dir=depthpro_dir / "m_gt",
            mcovis_dir=mcovis_dir,
            mprev_dir=geometry_out / "maps",
            mnext_dir=geometry_out / "maps",
            poses=poses,
            out_dir=labels_out,
            prefix=cfg.prefix,
            baseline=baseline,
            K=K,
            delta_u_tol=cfg.delta_u_tol,
            lowres_factor=cfg.lowres_factor,
            strictness_scale=cfg.strictness_scale,
            eps=cfg.eps,
            covis_band_px=cfg.covis_band_px,
            covis_smooth_eps=cfg.covis_smooth_eps,
            covis_depth_edge_quantile=cfg.covis_depth_edge_quantile,
            u_scale=cfg.u_scale,
            progress=progress,
            progress_desc=f"{seq_dir.name}: labels",
        )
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
        gpu_id=args.gpu_id,
        precision=args.precision,
        compile=args.compile,
        no_save_invdepth=args.no_save_invdepth,
        skip_depthpro=args.skip_depthpro,
        occlusion_tol=args.occlusion_tol,
        min_depth=args.min_depth,
        eps=args.eps,
        covis_band_px=args.covis_band_px,
        covis_smooth_eps=args.covis_smooth_eps,
        covis_depth_edge_quantile=args.covis_depth_edge_quantile,
        u_scale=args.u_scale,
    )
    precompute_sequence(cfg)


if __name__ == "__main__":
    main()
