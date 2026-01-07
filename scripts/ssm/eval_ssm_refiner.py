"""Evaluate SSM refiner metrics on a prepared sequence."""

from __future__ import annotations

import argparse
import json
import pathlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
from ssm.config_io import load_config


def parse_args() -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, help="Optional YAML/JSON config.")
    pre_args, _ = pre.parse_known_args()
    defaults = load_config(pre_args.config)

    p = argparse.ArgumentParser(description="Evaluate the SSM refiner on one or more sequences.")
    p.add_argument("--config", type=Path, help="Optional YAML/JSON config.")
    p.add_argument("--seq-dir", type=Path, help="Prepared sequence directory.")
    p.add_argument("--manifest", type=Path, help="Manifest JSON listing sequences.")
    p.add_argument("--checkpoint", type=Path)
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
    p.add_argument("--per-seq-out", type=Path, help="Optional JSON output for per-sequence metrics.")
    p.add_argument(
        "--weight-by",
        choices=["frames", "none"],
        default="frames",
        help="Weight summary metrics by frame count or treat sequences equally.",
    )
    if defaults:
        p.set_defaults(**defaults)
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


def _load_manifest(path: Path) -> List[Dict[str, str]]:
    payload = json.loads(path.read_text())
    seqs = payload.get("sequences", payload)
    if not isinstance(seqs, list):
        raise ValueError("Manifest must contain a list or a dict with 'sequences'.")
    return seqs


def _maybe_path(value: Optional[str]) -> Optional[Path]:
    if not value:
        return None
    path = Path(value)
    return path if path.exists() else None


def _sequence_from_entry(entry: Dict[str, str]) -> SSMSequence:
    depthpro_dir = Path(entry["depthpro_dir"])
    return SSMSequence(
        name=entry.get("name", depthpro_dir.parent.name),
        rgb_dir=Path(entry["rgb_dir"]),
        depthpro_dir=depthpro_dir,
        confidence_dir=Path(entry.get("confidence_dir", depthpro_dir.parent / "confidence")),
        ssm_dir=_maybe_path(entry.get("ssm_dir")),
        geometry_dir=_maybe_path(entry.get("geometry_dir")),
        depth_gt_dir=_maybe_path(entry.get("depth_gt_dir")),
        K_path=_maybe_path(entry.get("K_path")),
        poses_path=_maybe_path(entry.get("poses_path")),
        prefix=entry.get("prefix", "mono"),
    )


def _evaluate_sequence(
    seq: SSMSequence,
    args: argparse.Namespace,
    device: torch.device,
    model: SSMRefiner,
    model_cfg: SSMRefinerConfig,
) -> Tuple[Dict[str, object], int]:
    depth_gt_dir = seq.depth_gt_dir if (seq.depth_gt_dir and seq.depth_gt_dir.exists()) else None
    geometry_dir = seq.geometry_dir if (seq.geometry_dir and seq.geometry_dir.exists()) else None
    ssm_dir = seq.ssm_dir if (seq.ssm_dir and seq.ssm_dir.exists()) else None
    K_path = seq.K_path if (seq.K_path and seq.K_path.exists()) else None
    poses_path = seq.poses_path if (seq.poses_path and seq.poses_path.exists()) else None

    seq = SSMSequence(
        name=seq.name,
        rgb_dir=seq.rgb_dir,
        depthpro_dir=seq.depthpro_dir,
        confidence_dir=seq.confidence_dir,
        ssm_dir=ssm_dir,
        geometry_dir=geometry_dir,
        depth_gt_dir=depth_gt_dir,
        K_path=K_path,
        poses_path=poses_path,
        prefix=seq.prefix,
    )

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
    for _ in tqdm(range(1), desc=f"Loading clip {seq.name}"):
        batch = dataset[0]
    batch = {k: (v.unsqueeze(0) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
    batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}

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
    payload: Dict[str, object] = {
        "sequence": seq.name,
        "metrics": {
            "refined": refined_out,
            "depthpro": _metrics_to_floats(metrics_depthpro),
        },
        "improvement_over_depthpro": {
            key: _metrics_to_floats(metrics_depthpro)[key] - refined_out[key]
            for key in refined_out
            if key in _metrics_to_floats(metrics_depthpro)
        },
        "frames": int(dataset.n_frames),
    }
    if metrics_ema is not None:
        payload["metrics"]["ema_rho_pro"] = _metrics_to_floats(metrics_ema)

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

    return payload, int(dataset.n_frames)


def main() -> None:
    args = parse_args()
    if args.checkpoint is None:
        raise SystemExit("Provide --checkpoint (or set checkpoint in --config).")
    if not args.seq_dir and not args.manifest:
        raise SystemExit("Provide --seq-dir or --manifest.")
    if args.manifest and args.curves_out:
        raise SystemExit("--curves-out is only supported for single-sequence eval.")

    device = torch.device(args.device)
    model_cfg = SSMRefinerConfig()
    model = SSMRefiner(model_cfg).to(device)
    if hasattr(torch.serialization, "safe_globals"):
        with torch.serialization.safe_globals(
            [SSMRefinerConfig, pathlib.PosixPath, pathlib.WindowsPath]
        ):
            ckpt = torch.load(args.checkpoint, map_location="cpu")
    else:
        ckpt = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(ckpt["model"], strict=False)
    model.eval()

    sequences: List[Tuple[SSMSequence, Optional[str]]] = []
    if args.manifest:
        for entry in _load_manifest(args.manifest):
            sequences.append((_sequence_from_entry(entry), entry.get("dataset")))
    else:
        base = args.seq_dir
        seq = SSMSequence(
            name=base.name,
            rgb_dir=base / "image",
            depthpro_dir=base / "depthpro",
            confidence_dir=base / "confidence",
            ssm_dir=(base / "ssm") if (base / "ssm").exists() else None,
            geometry_dir=(base / "geometry") if (base / "geometry").exists() else None,
            depth_gt_dir=(base / "depth") if (base / "depth").exists() else None,
            K_path=(base / "K.npy") if (base / "K.npy").exists() else None,
            poses_path=(base / "poses.npy") if (base / "poses.npy").exists() else None,
            prefix="mono",
        )
        sequences.append((seq, None))

    per_seq: List[Dict[str, object]] = []
    weights: List[float] = []
    for seq, dataset in tqdm(sequences, desc="Evaluating sequences"):
        payload, frames = _evaluate_sequence(seq, args, device, model, model_cfg)
        if dataset:
            payload["dataset"] = dataset
        per_seq.append(payload)
        weights.append(float(frames) if args.weight_by == "frames" else 1.0)

    summary: Dict[str, Dict[str, float]] = {}
    if per_seq:
        weight_sum = sum(weights)
        keys = set()
        for item in per_seq:
            keys.update(item["metrics"].keys())
        for group in keys:
            metrics_list = []
            for item in per_seq:
                if group in item["metrics"]:
                    metrics_list.append(item["metrics"][group])
                else:
                    metrics_list.append(None)
            group_summary: Dict[str, float] = {}
            metric_keys = set()
            for metrics in metrics_list:
                if isinstance(metrics, dict):
                    metric_keys.update(metrics.keys())
            for key in metric_keys:
                accum = 0.0
                denom = 0.0
                for metrics, weight in zip(metrics_list, weights):
                    if not isinstance(metrics, dict) or key not in metrics:
                        continue
                    accum += float(metrics[key]) * weight
                    denom += weight
                if denom > 0:
                    group_summary[key] = accum / denom
            if group_summary:
                summary[group] = group_summary

    out_path = args.out or (args.out_dir / "metrics.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "checkpoint": str(args.checkpoint),
        "manifest": str(args.manifest) if args.manifest else None,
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
        "summary": summary,
    }
    if args.manifest:
        payload["sequences"] = per_seq
    else:
        payload["sequence"] = per_seq[0]["sequence"] if per_seq else None
        payload["metrics"] = per_seq[0]["metrics"] if per_seq else None
        payload["improvement_over_depthpro"] = per_seq[0].get("improvement_over_depthpro") if per_seq else None

    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True))
    print(f"Wrote metrics to {out_path}")
    if args.per_seq_out:
        args.per_seq_out.parent.mkdir(parents=True, exist_ok=True)
        args.per_seq_out.write_text(json.dumps(per_seq, indent=2, sort_keys=True))
        print(f"Wrote per-sequence metrics to {args.per_seq_out}")


if __name__ == "__main__":
    main()
