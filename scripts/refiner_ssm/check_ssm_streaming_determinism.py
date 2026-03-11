"""Compare one-shot vs overlap-window offline SSM inference outputs."""

from __future__ import annotations

import argparse
import inspect
import json
import pathlib
from dataclasses import replace
from pathlib import Path
from typing import Tuple

import torch
from refiner_ssm.runtime import SSMRuntimeConfig, refine_sequence
from refiner_ssm.training import build_inputs_from_batch

from refiner_ssm import (
    SSMClipDataset,
    SSMClipDatasetConfig,
    SSMRefiner,
    SSMRefinerConfig,
    SSMSequence,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Check one-shot vs overlap-window offline determinism."
    )
    p.add_argument("--seq-dir", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--confidence-subdir", default="pred")
    p.add_argument(
        "--use-precomputed-ssm",
        action="store_true",
        help="Load canonical precomputed SSM artifacts from seq/refiner_ssm.",
    )
    p.add_argument(
        "--r-warp-downsample",
        choices=["bilinear", "max_pool", "percentile", "multiscale"],
        default="bilinear",
        help="Downsample mode for r_warp when computing low-res inputs.",
    )
    p.add_argument(
        "--r-warp-percentile",
        type=float,
        default=0.9,
        help="Percentile for r_warp pooling when using percentile modes.",
    )
    p.add_argument(
        "--r-warp-multiscale-pool",
        choices=["max_pool", "percentile"],
        default="max_pool",
        help="Pooling mode used for full-res r_warp in multiscale mode.",
    )
    p.add_argument("--scene-cut-rho-threshold", type=float, default=0.0)
    p.add_argument("--scene-cut-luma-threshold", type=float, default=0.0)
    p.add_argument(
        "--streaming-chunk-len",
        type=int,
        default=0,
        help="Deprecated alias. When >0 and --offline-window-len <= 0, used as offline window len.",
    )
    p.add_argument(
        "--offline-window-len",
        type=int,
        default=0,
        help="Overlap inference window length (0 auto-resolves from sequence length).",
    )
    p.add_argument(
        "--offline-window-overlap",
        type=int,
        default=0,
        help="Overlap between neighboring windows (0 auto-resolves to 25%% of window length).",
    )
    p.add_argument(
        "--center-trim",
        type=int,
        default=-1,
        help=(
            "Frames trimmed on both sequence boundaries for center-valid comparison "
            "(-1 resolves to overlap//2)."
        ),
    )
    p.add_argument("--max-abs-tol", type=float, default=1e-3)
    p.add_argument("--mean-abs-tol", type=float, default=1e-4)
    p.add_argument("--out", type=Path, help="Write JSON to this path.")
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("reports/refiner_ssm"),
        help="Directory to write determinism.json when --out is not set.",
    )
    return p.parse_args()


def _resolve_cuda_device(device_arg: str) -> torch.device:
    device = torch.device(device_arg)
    if device.type != "cuda":
        raise SystemExit(
            "SSM determinism checks require CUDA for production performance. "
            f"Got --device={device_arg!r}."
        )
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required but not available in this environment.")
    return device


def _load_batch(
    seq_dir: Path,
    confidence_subdir: str,
    use_precomputed_ssm: bool,
    r_warp_downsample: str,
    r_warp_percentile: float,
    r_warp_multiscale_pool: str,
    device: torch.device,
    low_res_factor: int,
):
    if not bool(use_precomputed_ssm):
        raise ValueError(
            "Determinism check requires use_precomputed_ssm=True under the canonical "
            "offline overlap contract."
        )
    depth_gt_dir = seq_dir / "depth"
    geometry_dir = seq_dir / "geometry"
    ssm_dir = seq_dir / "refiner_ssm"
    K_path = seq_dir / "K.npy"
    poses_path = seq_dir / "poses.npy"
    seq = SSMSequence(
        name=seq_dir.name,
        rgb_dir=seq_dir / "image",
        depthpro_dir=seq_dir / "depthpro",
        confidence_dir=seq_dir / "confidence",
        ssm_dir=ssm_dir if ssm_dir.exists() else None,
        geometry_dir=geometry_dir if geometry_dir.exists() else None,
        depth_gt_dir=depth_gt_dir if depth_gt_dir.exists() else None,
        K_path=K_path if K_path.exists() else None,
        poses_path=poses_path if poses_path.exists() else None,
        prefix="mono",
    )
    if seq.ssm_dir is None:
        raise FileNotFoundError(
            "Determinism check with --use-precomputed-ssm requires seq/refiner_ssm to exist."
        )
    cfg = SSMClipDatasetConfig(
        clip_len=1_000_000,
        stride=1,
        random_start=False,
        confidence_subdir=confidence_subdir,
        use_precomputed_ssm=use_precomputed_ssm,
        strict_refiner_pack=True,
        recompute_f_flicker_with_runtime_covis=False,
        include_depth_gt=False,
        include_masks=False,
        compute_r_warp=True,
        compute_f_flicker=True,
        r_warp_lowres_factor=low_res_factor,
        r_warp_downsample=r_warp_downsample,
        r_warp_pool_percentile=r_warp_percentile,
        r_warp_multiscale_pool=r_warp_multiscale_pool,
    )
    dataset = SSMClipDataset(seq, cfg)
    batch = dataset[0]
    batch = {k: (v.unsqueeze(0) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
    batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
    return batch


def _safe_load_checkpoint(path: Path) -> dict:
    def _load() -> dict:
        if "weights_only" in inspect.signature(torch.load).parameters:
            return torch.load(path, map_location="cpu", weights_only=False)
        return torch.load(path, map_location="cpu")

    if hasattr(torch.serialization, "safe_globals"):
        with torch.serialization.safe_globals(
            [SSMRefinerConfig, pathlib.PosixPath, pathlib.WindowsPath]
        ):
            return _load()
    return _load()


def _model_config_from_checkpoint(ckpt: dict) -> SSMRefinerConfig:
    cfg_obj = ckpt.get("config")
    if isinstance(cfg_obj, SSMRefinerConfig):
        return replace(cfg_obj)
    if isinstance(cfg_obj, dict):
        return SSMRefinerConfig(**cfg_obj)
    return SSMRefinerConfig()


def _resolve_offline_window(time: int, args: argparse.Namespace) -> Tuple[int, int]:
    if time <= 0:
        return 1, 0
    window_len = int(args.offline_window_len)
    if window_len <= 0 and int(args.streaming_chunk_len) > 0:
        window_len = int(args.streaming_chunk_len)
    if window_len <= 0:
        window_len = min(time, 128)
    window_len = max(1, min(window_len, time))
    overlap = int(args.offline_window_overlap)
    if window_len > 1 and overlap <= 0:
        overlap = max(1, int(round(window_len * 0.25)))
    overlap = max(0, min(overlap, max(0, window_len - 1)))
    if window_len > 1 and overlap <= 0:
        raise ValueError("offline_window_overlap must resolve to > 0 when window_len > 1.")
    return window_len, overlap


def _resolve_center_slice(time: int, *, overlap: int, center_trim: int) -> Tuple[int, int]:
    if time <= 0:
        return 0, 0
    trim = int(center_trim)
    if trim < 0:
        trim = max(0, overlap // 2)
    if trim == 0:
        return 0, time
    start = min(trim, time)
    end = max(start, time - trim)
    return start, end


def main() -> None:
    args = parse_args()
    device = _resolve_cuda_device(args.device)

    ckpt = _safe_load_checkpoint(args.checkpoint)
    model_cfg = _model_config_from_checkpoint(ckpt)
    batch = _load_batch(
        args.seq_dir,
        args.confidence_subdir,
        args.use_precomputed_ssm,
        args.r_warp_downsample,
        args.r_warp_percentile,
        args.r_warp_multiscale_pool,
        device,
        model_cfg.low_res_factor,
    )
    inputs = build_inputs_from_batch(batch)

    model = SSMRefiner(model_cfg).to(device)
    load_result = model.load_state_dict(ckpt["model"], strict=False)
    if load_result.missing_keys or load_result.unexpected_keys:
        raise RuntimeError(
            "Checkpoint/model parameter mismatch for determinism run: "
            f"missing={load_result.missing_keys[:8]}, "
            f"unexpected={load_result.unexpected_keys[:8]}"
        )
    model.eval()

    time = int(inputs.rho_pro.shape[1])
    window_len, overlap = _resolve_offline_window(time, args)
    center_start, center_end = _resolve_center_slice(
        time,
        overlap=overlap,
        center_trim=int(args.center_trim),
    )

    runtime_cfg_base = SSMRuntimeConfig(
        offline_enable=True,
        offline_window_len=max(1, time),
        offline_window_overlap=0,
        offline_blend_mode="linear",
        scene_cut_rho_threshold=float(args.scene_cut_rho_threshold),
        scene_cut_luma_threshold=float(args.scene_cut_luma_threshold),
    )
    runtime_cfg_test = SSMRuntimeConfig(
        offline_enable=True,
        offline_window_len=window_len,
        offline_window_overlap=overlap,
        offline_blend_mode="linear",
        scene_cut_rho_threshold=float(args.scene_cut_rho_threshold),
        scene_cut_luma_threshold=float(args.scene_cut_luma_threshold),
    )
    rho_base, _ = refine_sequence(model, inputs, runtime_cfg_base)
    rho_test, _ = refine_sequence(model, inputs, runtime_cfg_test)

    diff_full = (rho_base - rho_test).abs()
    mean_abs_full = float(diff_full.mean().item()) if diff_full.numel() > 0 else 0.0
    max_abs_full = float(diff_full.max().item()) if diff_full.numel() > 0 else 0.0
    p99_abs_full = float(torch.quantile(diff_full, 0.99).item()) if diff_full.numel() > 0 else 0.0

    diff_center = diff_full[:, center_start:center_end]
    mean_abs_center = float(diff_center.mean().item()) if diff_center.numel() > 0 else 0.0
    max_abs_center = float(diff_center.max().item()) if diff_center.numel() > 0 else 0.0
    p99_abs_center = (
        float(torch.quantile(diff_center, 0.99).item()) if diff_center.numel() > 0 else 0.0
    )

    passed = mean_abs_center <= args.mean_abs_tol and max_abs_center <= args.max_abs_tol
    result = {
        "sequence": str(args.seq_dir),
        "checkpoint": str(args.checkpoint),
        "device": str(device),
        "use_precomputed_ssm": bool(args.use_precomputed_ssm),
        "runtime": {
            "scene_cut_rho_threshold": float(args.scene_cut_rho_threshold),
            "scene_cut_luma_threshold": float(args.scene_cut_luma_threshold),
            "base_offline_window_len": int(max(1, time)),
            "base_offline_window_overlap": 0,
            "offline_window_len": int(window_len),
            "offline_window_overlap": int(overlap),
            "center_trim": int(max(0, center_start)),
            "center_valid_range": [int(center_start), int(center_end)],
        },
        "tolerances": {
            "mean_abs": args.mean_abs_tol,
            "max_abs": args.max_abs_tol,
        },
        "diff_full": {
            "mean_abs": mean_abs_full,
            "max_abs": max_abs_full,
            "p99_abs": p99_abs_full,
        },
        "diff_center_valid": {
            "mean_abs": mean_abs_center,
            "max_abs": max_abs_center,
            "p99_abs": p99_abs_center,
            "numel": int(diff_center.numel()),
        },
        "passed": passed,
    }

    out_path = args.out or (args.out_dir / "determinism.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True))

    status = "PASS" if passed else "FAIL"
    print(
        f"{status}: center_mean_abs={mean_abs_center:.6g} center_max_abs={max_abs_center:.6g} "
        f"center_p99_abs={p99_abs_center:.6g} "
        f"(full_mean_abs={mean_abs_full:.6g}, full_max_abs={max_abs_full:.6g})"
    )
    print(f"Wrote report to {out_path}")


if __name__ == "__main__":
    main()
