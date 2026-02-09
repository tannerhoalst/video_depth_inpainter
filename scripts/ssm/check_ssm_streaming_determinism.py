"""Compare full-sequence vs streaming SSM inference outputs."""

from __future__ import annotations

import argparse
import inspect
import json
import pathlib
from dataclasses import replace
from pathlib import Path

import torch
from ssm.runtime import SSMRuntimeConfig, refine_sequence_streaming
from ssm.training import build_inputs_from_batch

from ssm import SSMClipDataset, SSMClipDatasetConfig, SSMRefiner, SSMRefinerConfig, SSMSequence


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Check streaming vs full-sequence determinism.")
    p.add_argument("--seq-dir", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--confidence-subdir", default="pred")
    p.add_argument(
        "--use-precomputed-ssm", action="store_true", help="Load r_warp/f_flicker from seq/ssm."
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
    p.add_argument("--keyframe-interval", type=int, default=120)
    p.add_argument("--keyframe-weight", type=float, default=0.8)
    p.add_argument("--state-reset-on-keyframe", action="store_true")
    p.add_argument("--scene-cut-rho-threshold", type=float, default=0.0)
    p.add_argument("--scene-cut-luma-threshold", type=float, default=0.0)
    p.add_argument(
        "--streaming-chunk-len",
        type=int,
        default=0,
        help="Chunk length for streaming inference (0 uses full sequence chunks).",
    )
    p.add_argument("--max-abs-tol", type=float, default=1e-3)
    p.add_argument("--mean-abs-tol", type=float, default=1e-4)
    p.add_argument("--out", type=Path, help="Write JSON to this path.")
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("reports/ssm"),
        help="Directory to write determinism.json when --out is not set.",
    )
    return p.parse_args()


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
    depth_gt_dir = seq_dir / "depth"
    geometry_dir = seq_dir / "geometry"
    ssm_dir = seq_dir / "ssm"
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
    if use_precomputed_ssm:
        if seq.ssm_dir is None:
            raise FileNotFoundError(
                "Determinism check with --use-precomputed-ssm requires seq/ssm to exist."
            )
    elif seq.K_path is None or seq.poses_path is None:
        proxy_dir = seq.confidence_dir / confidence_subdir
        proxy_glob = f"{seq.prefix}_r_warp_proxy_*.npy"
        has_proxy = proxy_dir.exists() and any(proxy_dir.glob(proxy_glob))
        if not has_proxy:
            raise FileNotFoundError(
                "Determinism check requires either geometry (K.npy + poses.npy) or "
                f"confidence proxy maps ({proxy_dir / proxy_glob})."
            )
    cfg = SSMClipDatasetConfig(
        clip_len=1_000_000,
        stride=1,
        random_start=False,
        confidence_subdir=confidence_subdir,
        use_precomputed_ssm=use_precomputed_ssm,
        recompute_f_flicker_with_runtime_covis=not bool(use_precomputed_ssm),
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


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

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

    runtime_cfg_base = SSMRuntimeConfig(
        keyframe_interval=args.keyframe_interval,
        keyframe_weight=args.keyframe_weight,
        state_reset_on_keyframe=bool(args.state_reset_on_keyframe),
        scene_cut_rho_threshold=float(args.scene_cut_rho_threshold),
        scene_cut_luma_threshold=float(args.scene_cut_luma_threshold),
        streaming_chunk_len=0,
    )
    runtime_cfg_test = SSMRuntimeConfig(
        keyframe_interval=args.keyframe_interval,
        keyframe_weight=args.keyframe_weight,
        state_reset_on_keyframe=bool(args.state_reset_on_keyframe),
        scene_cut_rho_threshold=float(args.scene_cut_rho_threshold),
        scene_cut_luma_threshold=float(args.scene_cut_luma_threshold),
        streaming_chunk_len=args.streaming_chunk_len,
    )
    rho_base, _ = refine_sequence_streaming(model, inputs, runtime_cfg_base)
    rho_test, _ = refine_sequence_streaming(model, inputs, runtime_cfg_test)

    diff = (rho_base - rho_test).abs()
    mean_abs = float(diff.mean().item()) if diff.numel() > 0 else 0.0
    max_abs = float(diff.max().item()) if diff.numel() > 0 else 0.0
    p99_abs = float(torch.quantile(diff, 0.99).item()) if diff.numel() > 0 else 0.0

    passed = mean_abs <= args.mean_abs_tol and max_abs <= args.max_abs_tol
    result = {
        "sequence": str(args.seq_dir),
        "checkpoint": str(args.checkpoint),
        "device": str(device),
        "use_precomputed_ssm": bool(args.use_precomputed_ssm),
        "runtime": {
            "keyframe_interval": args.keyframe_interval,
            "keyframe_weight": args.keyframe_weight,
            "state_reset_on_keyframe": bool(args.state_reset_on_keyframe),
            "scene_cut_rho_threshold": float(args.scene_cut_rho_threshold),
            "scene_cut_luma_threshold": float(args.scene_cut_luma_threshold),
            "base_streaming_chunk_len": 0,
            "streaming_chunk_len": args.streaming_chunk_len,
        },
        "tolerances": {
            "mean_abs": args.mean_abs_tol,
            "max_abs": args.max_abs_tol,
        },
        "diff": {
            "mean_abs": mean_abs,
            "max_abs": max_abs,
            "p99_abs": p99_abs,
        },
        "passed": passed,
    }

    out_path = args.out or (args.out_dir / "determinism.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True))

    status = "PASS" if passed else "FAIL"
    print(f"{status}: mean_abs={mean_abs:.6g} max_abs={max_abs:.6g} p99_abs={p99_abs:.6g}")
    print(f"Wrote report to {out_path}")


if __name__ == "__main__":
    main()
