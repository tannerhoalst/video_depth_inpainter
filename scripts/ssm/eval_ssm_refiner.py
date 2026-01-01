"""Evaluate SSM refiner metrics on a prepared sequence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from ssm import SSMClipDataset, SSMClipDatasetConfig, SSMRefiner, SSMRefinerConfig, SSMSequence
from ssm.metrics import (
    compute_metrics,
    per_frame_edge_boiling,
    per_frame_mae_rho,
    per_frame_motion_compensated_stability,
    per_frame_temporal_stability,
)
from ssm.runtime import SSMRuntimeConfig, refine_sequence, refine_sequence_streaming
from ssm.training import build_inputs_from_batch


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate the SSM refiner on one sequence.")
    p.add_argument("--seq-dir", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--confidence-subdir", default="labels")
    p.add_argument("--use-precomputed-ssm", action="store_true", help="Load r_warp/f_flicker from seq/ssm.")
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
    p.add_argument("--streaming", action="store_true", help="Use frame-by-frame streaming inference.")
    p.add_argument("--out", type=Path, help="Write metrics JSON to this path.")
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("reports/ssm"),
        help="Directory to write metrics.json when --out is not set.",
    )
    p.add_argument(
        "--ema-alpha",
        type=float,
        default=0.9,
        help="EMA smoothing factor for rho_pro baseline (0 disables EMA).",
    )
    p.add_argument("--keyframe-interval", type=int, default=120)
    p.add_argument("--keyframe-weight", type=float, default=0.8)
    p.add_argument(
        "--streaming-chunk-len",
        type=int,
        default=0,
        help="Chunk length for streaming inference (0 uses full sequence chunks).",
    )
    p.add_argument(
        "--state-decay",
        type=float,
        default=0.0,
        help="Decay factor for streaming state (0 disables).",
    )
    p.add_argument(
        "--state-decay-interval",
        type=int,
        default=0,
        help="Apply state decay every N frames (0 disables).",
    )
    p.add_argument(
        "--state-reset-interval",
        type=int,
        default=0,
        help="Reset streaming state every N frames (0 disables).",
    )
    p.add_argument(
        "--curves-out",
        type=Path,
        help="Optional NPZ output for per-frame curves (MAE/stability/edge boil).",
    )
    return p.parse_args()


def temporal_ema(rho: torch.Tensor, alpha: float) -> torch.Tensor:
    if rho.shape[1] == 0:
        return rho
    ema = torch.zeros_like(rho)
    ema[:, 0] = rho[:, 0]
    for t in range(1, rho.shape[1]):
        ema[:, t] = alpha * ema[:, t - 1] + (1.0 - alpha) * rho[:, t]
    return ema


def _metrics_to_floats(metrics: dict) -> dict:
    return {k: float(v) for k, v in metrics.items()}


def _collect_curves(
    name: str,
    rho_pred: torch.Tensor,
    *,
    rho_gt: torch.Tensor | None,
    mask: torch.Tensor | None,
    rgb: torch.Tensor | None,
    poses: torch.Tensor | None,
    K: torch.Tensor | None,
    depth_ref: torch.Tensor | None,
    m_covis_prev: torch.Tensor | None,
) -> dict:
    curves = {}
    if rho_gt is not None:
        curves[f"{name}_mae_rho"] = per_frame_mae_rho(rho_pred, rho_gt, mask)
    curves[f"{name}_temporal_stability"] = per_frame_temporal_stability(rho_pred, mask)
    if poses is not None and K is not None and depth_ref is not None:
        curves[f"{name}_temporal_stability_mc"] = per_frame_motion_compensated_stability(
            rho_pred,
            depth_ref,
            poses,
            K,
            mask=mask,
            m_covis_prev=m_covis_prev,
        )
    if rgb is not None:
        curves[f"{name}_edge_boiling"] = per_frame_edge_boiling(rho_pred, rgb)
    return curves


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    base = args.seq_dir

    depth_gt_dir = (base / "depth") if (base / "depth").exists() else None
    geometry_dir = (base / "geometry") if (base / "geometry").exists() else None
    ssm_dir = (base / "ssm") if (base / "ssm").exists() else None
    K_path = (base / "K.npy") if (base / "K.npy").exists() else None
    poses_path = (base / "poses.npy") if (base / "poses.npy").exists() else None

    seq = SSMSequence(
        name=base.name,
        rgb_dir=base / "image",
        depthpro_dir=base / "depthpro",
        confidence_dir=base / "confidence",
        ssm_dir=ssm_dir,
        geometry_dir=geometry_dir,
        depth_gt_dir=depth_gt_dir,
        K_path=K_path,
        poses_path=poses_path,
        prefix="mono",
    )

    model_cfg = SSMRefinerConfig()
    cfg = SSMClipDatasetConfig(
        clip_len=1_000_000,
        stride=1,
        random_start=False,
        confidence_subdir=args.confidence_subdir,
        use_precomputed_ssm=args.use_precomputed_ssm,
        include_depth_gt=depth_gt_dir is not None,
        r_warp_lowres_factor=model_cfg.low_res_factor,
        r_warp_downsample=args.r_warp_downsample,
        r_warp_pool_percentile=args.r_warp_percentile,
        r_warp_multiscale_pool=args.r_warp_multiscale_pool,
    )
    dataset = SSMClipDataset(seq, cfg)
    for _ in tqdm(range(1), desc="Loading clip"):
        batch = dataset[0]
    batch = {k: (v.unsqueeze(0) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
    batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}

    model = SSMRefiner(model_cfg).to(device)
    if hasattr(torch.serialization, "safe_globals"):
        with torch.serialization.safe_globals([SSMRefinerConfig]):
            ckpt = torch.load(args.checkpoint, map_location="cpu")
    else:
        ckpt = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(ckpt["model"], strict=False)
    model.eval()

    inputs = build_inputs_from_batch(batch)
    runtime_cfg = SSMRuntimeConfig(
        keyframe_interval=args.keyframe_interval,
        keyframe_weight=args.keyframe_weight,
        state_decay=args.state_decay,
        state_decay_interval=args.state_decay_interval,
        state_reset_interval=args.state_reset_interval,
        streaming_chunk_len=args.streaming_chunk_len,
    )
    c_final = batch["conf_depth"] * batch["conf_covis"]
    if args.streaming:
        rho_final, _ = refine_sequence_streaming(model, inputs, runtime_cfg, c_final=c_final)
    else:
        rho_final, _ = refine_sequence(model, inputs, runtime_cfg, c_final=c_final)

    depth_gt = batch.get("depth_gt")
    rho_gt = None
    if depth_gt is not None:
        rho_gt = torch.zeros_like(depth_gt)
        valid = depth_gt > 0
        rho_gt[valid] = 1.0 / (depth_gt[valid] + 1e-8)

    metrics_refined = compute_metrics(
        rho_pred=rho_final,
        rho_gt=rho_gt,
        mask=batch.get("m_gt"),
        rgb=batch.get("rgb"),
        poses=batch.get("poses"),
        K=batch.get("K"),
        depth_ref=depth_gt,
        m_covis_prev=batch.get("m_covis_prev"),
    )

    rho_pro = batch["rho_pro"]
    if rho_pro.dim() == 5:
        rho_pro = rho_pro[:, :, 0]
    metrics_depthpro = compute_metrics(
        rho_pred=rho_pro,
        rho_gt=rho_gt,
        mask=batch.get("m_gt"),
        rgb=batch.get("rgb"),
        poses=batch.get("poses"),
        K=batch.get("K"),
        depth_ref=depth_gt,
        m_covis_prev=batch.get("m_covis_prev"),
    )

    metrics_ema = None
    rho_ema = None
    if 0.0 < args.ema_alpha < 1.0:
        rho_ema = temporal_ema(rho_pro, args.ema_alpha)
        metrics_ema = compute_metrics(
            rho_pred=rho_ema,
            rho_gt=rho_gt,
            mask=batch.get("m_gt"),
            rgb=batch.get("rgb"),
            poses=batch.get("poses"),
            K=batch.get("K"),
            depth_ref=depth_gt,
            m_covis_prev=batch.get("m_covis_prev"),
        )

    refined_out = _metrics_to_floats(metrics_refined)
    print(refined_out)

    out_path = args.out or (args.out_dir / "metrics.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "sequence": str(base),
        "checkpoint": str(args.checkpoint),
        "use_precomputed_ssm": bool(args.use_precomputed_ssm),
        "streaming": bool(args.streaming),
        "device": str(device),
        "runtime": {
            "keyframe_interval": args.keyframe_interval,
            "keyframe_weight": args.keyframe_weight,
            "state_decay": args.state_decay,
            "state_decay_interval": args.state_decay_interval,
            "state_reset_interval": args.state_reset_interval,
            "streaming_chunk_len": args.streaming_chunk_len,
        },
        "baselines": {
            "ema_alpha": args.ema_alpha,
        },
        "metrics": {
            "refined": refined_out,
            "depthpro": _metrics_to_floats(metrics_depthpro),
        },
    }
    if metrics_ema is not None:
        payload["metrics"]["ema_rho_pro"] = _metrics_to_floats(metrics_ema)
    payload["improvement_over_depthpro"] = {
        key: payload["metrics"]["depthpro"][key] - refined_out[key]
        for key in refined_out
        if key in payload["metrics"]["depthpro"]
    }

    if args.curves_out:
        curves: dict = {"frame_index": np.arange(rho_final.shape[1])}
        curves.update(
            _collect_curves(
                "refined",
                rho_final,
                rho_gt=rho_gt,
                mask=batch.get("m_gt"),
                rgb=batch.get("rgb"),
                poses=batch.get("poses"),
                K=batch.get("K"),
                depth_ref=depth_gt,
                m_covis_prev=batch.get("m_covis_prev"),
            )
        )
        curves.update(
            _collect_curves(
                "depthpro",
                rho_pro,
                rho_gt=rho_gt,
                mask=batch.get("m_gt"),
                rgb=batch.get("rgb"),
                poses=batch.get("poses"),
                K=batch.get("K"),
                depth_ref=depth_gt,
                m_covis_prev=batch.get("m_covis_prev"),
            )
        )
        if rho_ema is not None:
            curves.update(
                _collect_curves(
                    "ema",
                    rho_ema,
                    rho_gt=rho_gt,
                    mask=batch.get("m_gt"),
                    rgb=batch.get("rgb"),
                    poses=batch.get("poses"),
                    K=batch.get("K"),
                    depth_ref=depth_gt,
                    m_covis_prev=batch.get("m_covis_prev"),
                )
            )
        curves_out = {
            k: (v.detach().cpu().numpy() if torch.is_tensor(v) else v) for k, v in curves.items()
        }
        args.curves_out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.curves_out, **curves_out)
        print(f"Wrote per-frame curves to {args.curves_out}")

    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True))
    print(f"Wrote metrics to {out_path}")


if __name__ == "__main__":
    main()
