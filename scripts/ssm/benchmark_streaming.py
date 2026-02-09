"""Benchmark and verify streaming behavior for the SSM refiner."""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, cast

import numpy as np
import torch
from ssm.checkpoint_io import safe_load_checkpoint
from ssm.manifest import load_manifest_entries, load_train_sequences
from ssm.metrics import (
    compute_metrics,
    per_frame_edge_boiling,
    per_frame_mae_rho,
    per_frame_motion_compensated_stability,
    per_frame_temporal_stability,
)
from ssm.runtime import SSMRuntimeConfig, refine_sequence, refine_sequence_streaming
from ssm.streaming_common import apply_state_decay, keyframe_mix_weight, next_boundary
from ssm.training import (
    build_inputs_from_batch,
    compute_c_final_for_gating,
    resolve_conf_covis_sharp_for_gating,
)

from ssm import (
    SSMClipDataset,
    SSMClipDatasetConfig,
    SSMRefiner,
    SSMRefinerConfig,
    SSMSequence,
)


def _save_npz(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    np.savez(path, **cast(dict[str, Any], dict(arrays)))


def _safe_load_checkpoint(path: Path) -> dict:
    return safe_load_checkpoint(path, trusted_types=[SSMRefinerConfig])


def _model_config_from_checkpoint(ckpt: dict) -> SSMRefinerConfig:
    cfg_obj = ckpt.get("config")
    if isinstance(cfg_obj, SSMRefinerConfig):
        return replace(cfg_obj)
    if isinstance(cfg_obj, dict):
        return SSMRefinerConfig(**cfg_obj)
    return SSMRefinerConfig()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark SSM streaming determinism and throughput.")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--manifest", type=Path, help="JSON manifest with sequences.")
    p.add_argument("--seq-dirs", type=Path, nargs="*", help="Sequence directories.")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--confidence-subdir", default="pred")
    p.add_argument("--confidence-prefix", default="mono")
    p.add_argument("--use-precomputed-ssm", action="store_true")
    p.add_argument(
        "--r-warp-downsample",
        choices=["bilinear", "max_pool", "percentile", "multiscale"],
        default="bilinear",
    )
    p.add_argument("--r-warp-percentile", type=float, default=0.9)
    p.add_argument(
        "--r-warp-multiscale-pool",
        choices=["max_pool", "percentile"],
        default="max_pool",
    )
    p.add_argument("--max-frames", type=int, default=0, help="Truncate sequences to this length.")
    p.add_argument("--determinism-chunks", default="1,4,16,64,0")
    p.add_argument("--throughput-chunks", default="1,4,16,64,0")
    p.add_argument("--warmup-iters", type=int, default=1)
    p.add_argument("--repeat-iters", type=int, default=5)
    p.add_argument("--keyframe-interval", type=int, default=120)
    p.add_argument("--keyframe-weight", type=float, default=0.8)
    p.add_argument("--use-keyframe-weight-floor", action="store_true")
    p.add_argument("--state-reset-on-keyframe", action="store_true")
    p.add_argument("--state-decay", type=float, default=0.05)
    p.add_argument("--state-decay-interval", type=int, default=256)
    p.add_argument("--state-reset-interval", type=int, default=0)
    p.add_argument("--scene-cut-rho-threshold", type=float, default=0.0)
    p.add_argument("--scene-cut-luma-threshold", type=float, default=0.0)
    p.add_argument("--state-hygiene-window", type=int, default=8)
    p.add_argument("--output-dir", type=Path, default=Path("reports/ssm/benchmarks"))
    p.add_argument("--curves-out-dir", type=Path, help="Write per-sequence curves NPZ here.")
    p.add_argument("--plots-dir", type=Path, help="Write state hygiene plots here (optional).")
    p.add_argument("--skip-determinism", action="store_true")
    p.add_argument("--skip-throughput", action="store_true")
    p.add_argument("--skip-memory", action="store_true")
    p.add_argument("--skip-quality", action="store_true")
    p.add_argument("--skip-hygiene", action="store_true")
    p.add_argument("--skip-train-infer", action="store_true")
    p.add_argument("--benchmark-all", action="store_true")
    return p.parse_args()


def _load_manifest(path: Path) -> List[Dict[str, str]]:
    return load_manifest_entries(path)


def _sequence_from_dir(base: Path) -> SSMSequence:
    depth_gt_dir = base / "depth"
    geometry_dir = base / "geometry"
    ssm_dir = base / "ssm"
    K_path = base / "K.npy"
    poses_path = base / "poses.npy"
    return SSMSequence(
        name=base.name,
        rgb_dir=base / "image",
        depthpro_dir=base / "depthpro",
        confidence_dir=base / "confidence",
        dataset=None,
        ssm_dir=ssm_dir if ssm_dir.exists() else None,
        geometry_dir=geometry_dir if geometry_dir.exists() else None,
        depth_gt_dir=depth_gt_dir if depth_gt_dir.exists() else None,
        K_path=K_path if K_path.exists() else None,
        poses_path=poses_path if poses_path.exists() else None,
        prefix="mono",
    )


def _load_sequences(args: argparse.Namespace) -> List[SSMSequence]:
    sequences: List[SSMSequence] = []
    if args.manifest:
        sequences.extend(load_train_sequences(args.manifest))
    if args.seq_dirs:
        for seq_dir in args.seq_dirs:
            sequences.append(_sequence_from_dir(seq_dir))
    if not sequences:
        raise SystemExit("Provide --manifest and/or --seq-dirs.")
    return sequences


def _require_existing_path(seq: SSMSequence, field: str) -> None:
    value = getattr(seq, field)
    if value is None:
        raise SystemExit(f"Sequence '{seq.name}' is missing required field '{field}'.")
    path = Path(value)
    if not path.exists():
        raise SystemExit(f"Sequence '{seq.name}' has non-existent '{field}': {path}")


def _has_proxy_contract(seq: SSMSequence, confidence_subdir: str) -> bool:
    proxy_dir = seq.confidence_dir / confidence_subdir
    proxy_glob = f"{seq.prefix}_r_warp_proxy_*.npy"
    return proxy_dir.exists() and any(proxy_dir.glob(proxy_glob))


def _validate_sequence_contract(
    seq: SSMSequence,
    *,
    use_precomputed_ssm: bool,
    confidence_subdir: str,
    require_quality_targets: bool,
) -> None:
    if use_precomputed_ssm:
        _require_existing_path(seq, "ssm_dir")
    else:
        has_geometry = seq.K_path is not None and seq.poses_path is not None
        if has_geometry:
            _require_existing_path(seq, "K_path")
            _require_existing_path(seq, "poses_path")
        elif not _has_proxy_contract(seq, confidence_subdir):
            proxy_dir = seq.confidence_dir / confidence_subdir
            proxy_glob = f"{seq.prefix}_r_warp_proxy_*.npy"
            raise SystemExit(
                "Non-precomputed benchmark mode requires either geometry (K_path + poses_path) "
                f"or confidence proxy maps ({proxy_dir / proxy_glob})."
            )
    if require_quality_targets:
        _require_existing_path(seq, "depth_gt_dir")
        _require_existing_path(seq, "geometry_dir")


def _load_batch(
    seq: SSMSequence,
    cfg: SSMClipDatasetConfig,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    dataset = SSMClipDataset(seq, cfg)
    batch = dataset[0]
    batch = {k: (v.unsqueeze(0) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
    return {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}


def _slice_batch(batch: Dict[str, torch.Tensor], end: int) -> Dict[str, torch.Tensor]:
    if end <= 0:
        return batch
    time = batch["rho_pro"].shape[1]
    end = min(end, time)
    out: Dict[str, torch.Tensor] = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor) and value.dim() >= 2 and value.shape[1] == time:
            out[key] = value[:, :end]
        else:
            out[key] = value
    return out


def _parse_chunks(value: str) -> List[int]:
    chunks = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        chunks.append(int(part))
    return chunks


def _to_numpy(value: torch.Tensor) -> np.ndarray:
    return value.detach().cpu().numpy()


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
) -> Dict[str, np.ndarray]:
    curves: Dict[str, np.ndarray] = {}
    if rho_gt is not None:
        curves[f"{name}_mae_rho"] = _to_numpy(per_frame_mae_rho(rho_pred, rho_gt, mask))
    curves[f"{name}_temporal_stability"] = _to_numpy(per_frame_temporal_stability(rho_pred, mask))
    if poses is not None and K is not None and depth_ref is not None:
        curves[f"{name}_temporal_stability_mc"] = _to_numpy(
            per_frame_motion_compensated_stability(
                rho_pred,
                depth_ref,
                poses,
                K,
                mask=mask,
                m_covis_prev=m_covis_prev,
            )
        )
    if rgb is not None:
        curves[f"{name}_edge_boiling"] = _to_numpy(per_frame_edge_boiling(rho_pred, rgb))
    return curves


def _low_res_shape(model: SSMRefiner, inputs) -> Tuple[int, int]:
    height, width = inputs.rho_pro.shape[-2:]
    height_low = max(1, int(np.ceil(height / model.config.low_res_factor)))
    width_low = max(1, int(np.ceil(width / model.config.low_res_factor)))
    return height_low, width_low


def _init_streaming_state(model: SSMRefiner, inputs) -> Sequence[torch.Tensor]:
    low_res_shape = _low_res_shape(model, inputs)
    return model.init_ssm_state(
        inputs.rho_pro.shape[0],
        low_res_shape,
        device=inputs.rho_pro.device,
        dtype=inputs.rho_pro.dtype,
    )


def _compute_c_final_for_gating(
    batch: Dict[str, torch.Tensor],
    *,
    floor: float,
) -> torch.Tensor:
    return compute_c_final_for_gating(
        batch["conf_depth"],
        resolve_conf_covis_sharp_for_gating(batch),
        floor=floor,
    )


def _run_streaming_manual(
    model: SSMRefiner,
    inputs,
    cfg: SSMRuntimeConfig,
    *,
    train_mode: bool,
    c_final: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    prev_mode = model.training
    model.train(train_mode)
    rho_pro = inputs.rho_pro
    if rho_pro.dim() == 5:
        rho_pro = rho_pro[:, :, 0]
    if c_final is not None and c_final.dim() == 5:
        c_final = c_final[:, :, 0]
    time_len = rho_pro.shape[1]
    state = _init_streaming_state(model, inputs)
    scene_cut_boundaries: list[int] = []
    rho_threshold = float(cfg.scene_cut_rho_threshold)
    luma_threshold = float(cfg.scene_cut_luma_threshold)
    if rho_threshold < 0.0:
        raise ValueError(f"scene_cut_rho_threshold must be >= 0, got {rho_threshold}.")
    if luma_threshold < 0.0:
        raise ValueError(f"scene_cut_luma_threshold must be >= 0, got {luma_threshold}.")
    if time_len > 1 and (rho_threshold > 0.0 or luma_threshold > 0.0):
        cut_mask = torch.zeros((time_len - 1,), dtype=torch.bool, device=rho_pro.device)
        if rho_threshold > 0.0:
            rho_delta = (rho_pro[:, 1:] - rho_pro[:, :-1]).abs().mean(dim=(0, 2, 3))
            cut_mask |= rho_delta > rho_threshold
        if luma_threshold > 0.0:
            luma = inputs.luma
            if luma is None and inputs.rgb is not None:
                rgb = inputs.rgb
                if rgb.dim() == 5 and rgb.shape[2] == 3:
                    rgb = rgb.to(dtype=torch.float32)
                    luma = 0.2989 * rgb[:, :, 0] + 0.5870 * rgb[:, :, 1] + 0.1140 * rgb[:, :, 2]
            if luma is None:
                raise ValueError(
                    "scene_cut_luma_threshold > 0 requires luma or rgb in SSMInputs; "
                    "received neither."
                )
            if luma.dim() == 5:
                luma = luma[:, :, 0]
            luma_delta = (luma[:, 1:] - luma[:, :-1]).abs().mean(dim=(0, 2, 3))
            cut_mask |= luma_delta > luma_threshold
        if bool(cut_mask.any()):
            scene_cut_boundaries = (
                torch.nonzero(cut_mask, as_tuple=False).flatten().add(1).to("cpu").tolist()
            )
    scene_cut_ptr = 0
    outputs = []
    chunk_len = cfg.streaming_chunk_len if cfg.streaming_chunk_len > 0 else time_len
    frame_idx = 0
    with torch.no_grad():
        while frame_idx < time_len:
            end_idx = min(frame_idx + chunk_len, time_len)
            end_idx = next_boundary(frame_idx, end_idx, cfg.state_decay_interval)
            end_idx = next_boundary(frame_idx, end_idx, cfg.state_reset_interval)
            end_idx = next_boundary(frame_idx, end_idx, cfg.keyframe_interval)
            while (
                scene_cut_ptr < len(scene_cut_boundaries)
                and scene_cut_boundaries[scene_cut_ptr] <= frame_idx
            ):
                scene_cut_ptr += 1
            if scene_cut_ptr < len(scene_cut_boundaries):
                cut_boundary = int(scene_cut_boundaries[scene_cut_ptr])
                if cut_boundary < end_idx:
                    end_idx = cut_boundary
            chunk_inputs = inputs.slice_time(frame_idx, end_idx)
            out, state = model.forward_streaming(chunk_inputs, state)
            rho_chunk = out.rho_final
            if cfg.keyframe_interval > 0:
                first_k = (
                    (frame_idx + cfg.keyframe_interval - 1) // cfg.keyframe_interval
                ) * cfg.keyframe_interval
                for k in range(first_k, end_idx, cfg.keyframe_interval):
                    rel = k - frame_idx
                    c_value = c_final[:, k] if c_final is not None else None
                    w = keyframe_mix_weight(
                        keyframe_weight=cfg.keyframe_weight,
                        use_keyframe_weight_floor=cfg.use_keyframe_weight_floor,
                        rho_ref=rho_chunk[:, rel],
                        c_value=c_value,
                    )
                    rho_chunk[:, rel] = rho_chunk[:, rel] * (1.0 - w) + rho_pro[:, k] * w
            outputs.append(rho_chunk)
            frame_idx = end_idx
            hit_reset = cfg.state_reset_interval > 0 and frame_idx % cfg.state_reset_interval == 0
            hit_keyframe = (
                cfg.state_reset_on_keyframe
                and cfg.keyframe_interval > 0
                and frame_idx % cfg.keyframe_interval == 0
            )
            hit_scene_cut = (
                scene_cut_ptr < len(scene_cut_boundaries)
                and frame_idx == scene_cut_boundaries[scene_cut_ptr]
            )
            if hit_reset or hit_keyframe or hit_scene_cut:
                state = _init_streaming_state(model, inputs)
                if hit_scene_cut:
                    scene_cut_ptr += 1
            elif cfg.state_decay_interval > 0 and frame_idx % cfg.state_decay_interval == 0:
                apply_state_decay(state, 1.0 - cfg.state_decay)
    model.train(prev_mode)
    return torch.cat(outputs, dim=1)


def _measure_throughput(
    fn,
    *,
    warmup: int,
    repeat: int,
    device: torch.device,
    frames: int,
) -> float:
    for _ in range(warmup):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    for _ in range(repeat):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    return (frames * repeat) / max(elapsed, 1e-8)


def _maybe_plot_series(
    plot_dir: Path,
    name: str,
    series: Dict[str, np.ndarray],
):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    plot_dir.mkdir(parents=True, exist_ok=True)
    for key, values in series.items():
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(values, linewidth=1.5)
        ax.set_title(f"{name} · {key}")
        ax.set_xlabel("frame")
        ax.set_ylabel(key)
        fig.tight_layout()
        fig.savefig(plot_dir / f"{name}_{key}.png", dpi=150)
        plt.close(fig)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    sequences = _load_sequences(args)
    ckpt = _safe_load_checkpoint(args.checkpoint)
    model_cfg = _model_config_from_checkpoint(ckpt)
    model = SSMRefiner(model_cfg).to(device)
    load_result = model.load_state_dict(ckpt["model"], strict=False)
    if load_result.missing_keys or load_result.unexpected_keys:
        raise RuntimeError(
            "Checkpoint/model parameter mismatch for benchmark run: "
            f"missing={load_result.missing_keys[:8]}, "
            f"unexpected={load_result.unexpected_keys[:8]}"
        )
    model.eval()

    results: Dict[str, object] = {"checkpoint": str(args.checkpoint), "device": str(device)}

    needs_quality_targets = not args.skip_quality
    for seq in sequences:
        _validate_sequence_contract(
            seq,
            use_precomputed_ssm=bool(args.use_precomputed_ssm),
            confidence_subdir=str(args.confidence_subdir),
            require_quality_targets=needs_quality_targets,
        )
    dataset_cfg = SSMClipDatasetConfig(
        clip_len=1_000_000,
        stride=1,
        random_start=False,
        confidence_subdir=args.confidence_subdir,
        confidence_prefix=args.confidence_prefix,
        use_precomputed_ssm=args.use_precomputed_ssm,
        recompute_f_flicker_with_runtime_covis=not bool(args.use_precomputed_ssm),
        include_depth_gt=needs_quality_targets,
        include_masks=needs_quality_targets,
        compute_r_warp=True,
        r_warp_lowres_factor=model_cfg.low_res_factor,
        r_warp_downsample=args.r_warp_downsample,
        r_warp_pool_percentile=args.r_warp_percentile,
        r_warp_multiscale_pool=args.r_warp_multiscale_pool,
    )

    batches = []
    for seq in sequences:
        batch = _load_batch(seq, dataset_cfg, device)
        if args.max_frames > 0:
            batch = _slice_batch(batch, args.max_frames)
        batches.append((seq, batch))

    bench_batches = batches if args.benchmark_all else batches[:1]

    if not args.skip_determinism:
        determinism = []
        chunk_list = _parse_chunks(args.determinism_chunks)
        for seq, batch in bench_batches:
            inputs = build_inputs_from_batch(batch)
            runtime_cfg = SSMRuntimeConfig(
                keyframe_interval=args.keyframe_interval,
                keyframe_weight=args.keyframe_weight,
                use_keyframe_weight_floor=args.use_keyframe_weight_floor,
                state_reset_on_keyframe=bool(args.state_reset_on_keyframe),
                scene_cut_rho_threshold=args.scene_cut_rho_threshold,
                scene_cut_luma_threshold=args.scene_cut_luma_threshold,
            )
            with torch.no_grad():
                rho_full, _ = refine_sequence(model, inputs, runtime_cfg)
            for chunk_len in chunk_list:
                runtime_cfg.streaming_chunk_len = chunk_len
                with torch.no_grad():
                    rho_stream, _ = refine_sequence_streaming(model, inputs, runtime_cfg)
                diff = (rho_full - rho_stream).abs()
                determinism.append(
                    {
                        "sequence": seq.name,
                        "chunk_len": chunk_len,
                        "mean_abs": float(diff.mean().item()) if diff.numel() else 0.0,
                        "max_abs": float(diff.max().item()) if diff.numel() else 0.0,
                        "p99_abs": float(torch.quantile(diff, 0.99).item())
                        if diff.numel()
                        else 0.0,
                    }
                )
        results["determinism"] = determinism

    if not args.skip_throughput:
        throughput = []
        chunk_list = _parse_chunks(args.throughput_chunks)
        for seq, batch in bench_batches:
            inputs = build_inputs_from_batch(batch)
            frames = int(inputs.rho_pro.shape[1])
            runtime_cfg = SSMRuntimeConfig(
                keyframe_interval=args.keyframe_interval,
                keyframe_weight=args.keyframe_weight,
                use_keyframe_weight_floor=args.use_keyframe_weight_floor,
                state_reset_on_keyframe=bool(args.state_reset_on_keyframe),
                scene_cut_rho_threshold=args.scene_cut_rho_threshold,
                scene_cut_luma_threshold=args.scene_cut_luma_threshold,
            )

            def run_full():
                with torch.no_grad():
                    refine_sequence(model, inputs, runtime_cfg)

            fps_full = _measure_throughput(
                run_full,
                warmup=args.warmup_iters,
                repeat=args.repeat_iters,
                device=device,
                frames=frames,
            )
            throughput.append(
                {
                    "sequence": seq.name,
                    "mode": "full",
                    "chunk_len": 0,
                    "fps": fps_full,
                }
            )
            for chunk_len in chunk_list:
                runtime_cfg.streaming_chunk_len = chunk_len

                def run_streaming():
                    with torch.no_grad():
                        refine_sequence_streaming(model, inputs, runtime_cfg)

                fps_stream = _measure_throughput(
                    run_streaming,
                    warmup=args.warmup_iters,
                    repeat=args.repeat_iters,
                    device=device,
                    frames=frames,
                )
                throughput.append(
                    {
                        "sequence": seq.name,
                        "mode": "streaming",
                        "chunk_len": chunk_len,
                        "fps": fps_stream,
                    }
                )
        results["throughput"] = throughput

    if not args.skip_memory and device.type == "cuda":
        memory_profile = []
        chunk_list = _parse_chunks(args.throughput_chunks)
        for seq, batch in bench_batches:
            inputs = build_inputs_from_batch(batch)
            runtime_cfg = SSMRuntimeConfig(
                keyframe_interval=args.keyframe_interval,
                keyframe_weight=args.keyframe_weight,
                use_keyframe_weight_floor=args.use_keyframe_weight_floor,
                state_reset_on_keyframe=bool(args.state_reset_on_keyframe),
                scene_cut_rho_threshold=args.scene_cut_rho_threshold,
                scene_cut_luma_threshold=args.scene_cut_luma_threshold,
            )
            torch.cuda.reset_peak_memory_stats(device)
            with torch.no_grad():
                refine_sequence(model, inputs, runtime_cfg)
            torch.cuda.synchronize(device)
            memory_profile.append(
                {
                    "sequence": seq.name,
                    "mode": "full",
                    "chunk_len": 0,
                    "peak_bytes": int(torch.cuda.max_memory_allocated(device)),
                }
            )
            for chunk_len in chunk_list:
                runtime_cfg.streaming_chunk_len = chunk_len
                torch.cuda.reset_peak_memory_stats(device)
                with torch.no_grad():
                    refine_sequence_streaming(model, inputs, runtime_cfg)
                torch.cuda.synchronize(device)
                memory_profile.append(
                    {
                        "sequence": seq.name,
                        "mode": "streaming",
                        "chunk_len": chunk_len,
                        "peak_bytes": int(torch.cuda.max_memory_allocated(device)),
                    }
                )
        results["memory_profile"] = memory_profile

    if not args.skip_quality:
        quality = []
        curves_dir = args.curves_out_dir
        if curves_dir:
            curves_dir.mkdir(parents=True, exist_ok=True)
        runtime_cfg = SSMRuntimeConfig(
            keyframe_interval=args.keyframe_interval,
            keyframe_weight=args.keyframe_weight,
            use_keyframe_weight_floor=args.use_keyframe_weight_floor,
            state_reset_on_keyframe=bool(args.state_reset_on_keyframe),
            state_decay=args.state_decay,
            state_decay_interval=args.state_decay_interval,
            state_reset_interval=args.state_reset_interval,
            scene_cut_rho_threshold=args.scene_cut_rho_threshold,
            scene_cut_luma_threshold=args.scene_cut_luma_threshold,
            streaming_chunk_len=0,
        )
        for seq, batch in batches:
            inputs = build_inputs_from_batch(batch)
            with torch.no_grad():
                rho_stream, _ = refine_sequence_streaming(model, inputs, runtime_cfg)
            rho_pro = batch["rho_pro"]
            if rho_pro.dim() == 5:
                rho_pro = rho_pro[:, :, 0]
            depth_gt = batch.get("depth_gt")
            rho_gt = None
            if depth_gt is not None:
                rho_gt = torch.zeros_like(depth_gt)
                valid = depth_gt > 0
                rho_gt[valid] = 1.0 / (depth_gt[valid] + 1e-8)
            metrics_refined = compute_metrics(
                rho_pred=rho_stream,
                rho_gt=rho_gt,
                mask=batch.get("m_gt"),
                rgb=batch.get("rgb"),
                poses=batch.get("poses"),
                K=batch.get("K"),
                depth_ref=depth_gt,
                m_covis_prev=batch.get("m_covis_prev"),
            )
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
            quality.append(
                {
                    "sequence": seq.name,
                    "refined": {k: float(v) for k, v in metrics_refined.items()},
                    "depthpro": {k: float(v) for k, v in metrics_depthpro.items()},
                }
            )
            if curves_dir is not None:
                curves = {"frame_index": np.arange(rho_stream.shape[1])}
                curves.update(
                    _collect_curves(
                        "refined",
                        rho_stream,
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
                _save_npz(curves_dir / f"{seq.name}_curves.npz", curves)
        results["quality"] = quality

        csv_path = output_dir / "quality_metrics.csv"
        rows = []
        for entry in quality:
            row = {"sequence": entry["sequence"]}
            for key, value in entry["refined"].items():
                row[f"refined_{key}"] = value
            for key, value in entry["depthpro"].items():
                row[f"depthpro_{key}"] = value
            rows.append(row)
        if rows:
            with csv_path.open("w", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=sorted(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
        results["quality_csv"] = str(csv_path)

    if not args.skip_hygiene:
        hygiene = []
        for seq, batch in bench_batches:
            inputs = build_inputs_from_batch(batch)
            base_cfg = SSMRuntimeConfig(
                keyframe_interval=args.keyframe_interval,
                keyframe_weight=args.keyframe_weight,
                use_keyframe_weight_floor=args.use_keyframe_weight_floor,
                state_reset_on_keyframe=bool(args.state_reset_on_keyframe),
                scene_cut_rho_threshold=args.scene_cut_rho_threshold,
                scene_cut_luma_threshold=args.scene_cut_luma_threshold,
                streaming_chunk_len=0,
            )
            test_cfg = SSMRuntimeConfig(
                keyframe_interval=args.keyframe_interval,
                keyframe_weight=args.keyframe_weight,
                use_keyframe_weight_floor=args.use_keyframe_weight_floor,
                state_reset_on_keyframe=bool(args.state_reset_on_keyframe),
                state_decay=args.state_decay,
                state_decay_interval=args.state_decay_interval,
                state_reset_interval=args.state_reset_interval,
                scene_cut_rho_threshold=args.scene_cut_rho_threshold,
                scene_cut_luma_threshold=args.scene_cut_luma_threshold,
                streaming_chunk_len=0,
            )
            with torch.no_grad():
                rho_base, _ = refine_sequence_streaming(model, inputs, base_cfg)
                rho_test, _ = refine_sequence_streaming(model, inputs, test_cfg)
            diff = (rho_test - rho_base).abs().mean(dim=(0, 2, 3))
            stability = per_frame_temporal_stability(rho_test, batch.get("m_gt"))

            boundaries = []
            if args.state_reset_interval > 0:
                boundaries.extend(
                    range(args.state_reset_interval, diff.shape[0], args.state_reset_interval)
                )
            if args.keyframe_interval > 0:
                boundaries.extend(
                    range(args.keyframe_interval, diff.shape[0], args.keyframe_interval)
                )
            if args.state_decay_interval > 0:
                boundaries.extend(
                    range(args.state_decay_interval, diff.shape[0], args.state_decay_interval)
                )
            boundaries = sorted(set(boundaries))

            windows = {}
            window = max(1, args.state_hygiene_window)
            for b in boundaries:
                start = max(0, b - window)
                end = min(diff.shape[0], b + window + 1)
                windows[f"boundary_{b}_diff"] = _to_numpy(diff[start:end])
                windows[f"boundary_{b}_stability"] = _to_numpy(stability[start:end])
                windows[f"boundary_{b}_frames"] = np.arange(start, end)

            hygiene.append(
                {
                    "sequence": seq.name,
                    "boundaries": boundaries,
                }
            )
            out_path = output_dir / f"{seq.name}_state_hygiene.npz"
            payload = {
                "diff": _to_numpy(diff),
                "stability": _to_numpy(stability),
                **windows,
            }
            _save_npz(out_path, payload)
            if args.plots_dir:
                _maybe_plot_series(args.plots_dir, f"{seq.name}_hygiene", {"diff": _to_numpy(diff)})
        results["state_hygiene"] = hygiene

    if not args.skip_train_infer:
        parity = []
        for seq, batch in bench_batches:
            inputs = build_inputs_from_batch(batch)
            c_final = _compute_c_final_for_gating(batch, floor=float(model.config.c_final_floor))
            runtime_cfg = SSMRuntimeConfig(
                keyframe_interval=args.keyframe_interval,
                keyframe_weight=args.keyframe_weight,
                use_keyframe_weight_floor=args.use_keyframe_weight_floor,
                state_reset_on_keyframe=bool(args.state_reset_on_keyframe),
                scene_cut_rho_threshold=args.scene_cut_rho_threshold,
                scene_cut_luma_threshold=args.scene_cut_luma_threshold,
                streaming_chunk_len=16,
            )
            torch.manual_seed(0)
            rho_train = _run_streaming_manual(
                model, inputs, runtime_cfg, train_mode=True, c_final=c_final
            )
            torch.manual_seed(0)
            rho_eval = _run_streaming_manual(
                model, inputs, runtime_cfg, train_mode=False, c_final=c_final
            )
            diff = (rho_train - rho_eval).abs()
            parity.append(
                {
                    "sequence": seq.name,
                    "mean_abs": float(diff.mean().item()) if diff.numel() else 0.0,
                    "max_abs": float(diff.max().item()) if diff.numel() else 0.0,
                }
            )
        results["train_infer_parity"] = parity

    report_path = output_dir / "benchmark_report.json"
    report_path.write_text(json.dumps(results, indent=2, sort_keys=True))
    print(f"Wrote benchmark report to {report_path}")


if __name__ == "__main__":
    main()
