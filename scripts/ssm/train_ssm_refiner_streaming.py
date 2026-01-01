"""Train the SSM refiner with streaming windows and state carry."""

from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path
from typing import Dict, List, Optional

import torch
from torch.utils.data import ConcatDataset, DataLoader
from tqdm import tqdm

from ssm import (
    SSMRefiner,
    SSMRefinerConfig,
    SSMLossConfig,
    SSMSequence,
    SSMStreamingDataset,
    SSMStreamingDatasetConfig,
)
from ssm.corruption import SSMCorruptionConfig
from ssm.losses import compute_supervised_losses
from ssm.runtime import init_inference_params
from ssm.training import build_inputs_from_batch, _detach_state

try:  # optional dependency for conv-state streaming
    from mamba_ssm.utils.generation import InferenceParams
except ImportError:  # pragma: no cover - handled by runtime configuration
    InferenceParams = None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the VideoMamba SSM refiner (streaming).")
    p.add_argument("--manifest", type=Path, help="JSON manifest with per-sequence entries.")
    p.add_argument("--seq-dir", type=Path, help="Single sequence root (alternative to manifest).")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument(
        "--chunk-len",
        type=int,
        default=0,
        help="Chunk length for truncated BPTT inside each window (0 disables).",
    )
    p.add_argument("--amp", action="store_true", help="Enable automatic mixed precision.")
    p.add_argument(
        "--amp-dtype",
        choices=["fp16", "bf16"],
        default="bf16",
        help="AMP dtype to use when --amp is set.",
    )
    p.add_argument("--save-dir", type=Path, default=Path("checkpoints/ssm"))
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--no-checkpoint-temporal",
        action="store_true",
        help="Disable temporal-core checkpointing (enabled by default).",
    )
    p.add_argument("--confidence-subdir", default="labels")
    p.add_argument("--confidence-prefix", default="mono")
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
    p.add_argument("--corrupt-inputs", action="store_true")
    p.add_argument("--corruption-seed", type=int)
    p.add_argument("--corrupt-scale-std", type=float, default=0.05)
    p.add_argument("--corrupt-bias-std", type=float, default=0.02)
    p.add_argument("--corrupt-edge-std", type=float, default=0.02)
    p.add_argument("--corrupt-breathing-std", type=float, default=0.02)
    p.add_argument("--state-dropout-prob", type=float, default=0.0)
    p.add_argument(
        "--no-inference-params",
        action="store_true",
        help="Disable inference_params streaming (conv-state carry).",
    )
    return p.parse_args()


def _load_manifest(path: Path) -> List[Dict[str, str]]:
    data = json.loads(path.read_text())
    seqs = data.get("sequences", data)
    if not isinstance(seqs, list):
        raise ValueError("Manifest must contain a list or a dict with 'sequences'.")
    return seqs


def _build_sequences(args: argparse.Namespace) -> List[SSMSequence]:
    if args.manifest:
        seqs = []
        for entry in _load_manifest(args.manifest):
            seqs.append(
                SSMSequence(
                    name=entry["name"],
                    rgb_dir=Path(entry["rgb_dir"]),
                    depthpro_dir=Path(entry["depthpro_dir"]),
                    confidence_dir=Path(
                        entry.get("confidence_dir", Path(entry["depthpro_dir"]).parent / "confidence")
                    ),
                    ssm_dir=Path(entry["ssm_dir"]) if entry.get("ssm_dir") else None,
                    geometry_dir=Path(
                        entry.get("geometry_dir", Path(entry["depthpro_dir"]).parent / "geometry")
                    ),
                    depth_gt_dir=Path(entry.get("depth_gt_dir", Path(entry["depthpro_dir"]).parent / "depth")),
                    K_path=Path(entry.get("K_path", Path(entry["depthpro_dir"]).parent / "K.npy")),
                    poses_path=Path(entry.get("poses_path", Path(entry["depthpro_dir"]).parent / "poses.npy")),
                    prefix=entry.get("prefix", "mono"),
                )
            )
        return seqs
    if args.seq_dir:
        base = args.seq_dir
        return [
            SSMSequence(
                name=base.name,
                rgb_dir=base / "image",
                depthpro_dir=base / "depthpro",
                confidence_dir=base / "confidence",
                ssm_dir=base / "ssm",
                geometry_dir=base / "geometry",
                depth_gt_dir=base / "depth",
                K_path=base / "K.npy",
                poses_path=base / "poses.npy",
                prefix="mono",
            )
        ]
    raise SystemExit("Provide --manifest or --seq-dir.")


def _slice_batch_time(batch: Dict[str, torch.Tensor], start: int, end: int) -> Dict[str, torch.Tensor]:
    time = batch["rho_pro"].shape[1]
    out: Dict[str, torch.Tensor] = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor) and value.dim() >= 2 and value.shape[1] == time:
            out[key] = value[:, start:end]
        else:
            out[key] = value
    return out


def _move_batch_to_device(
    batch: Dict[str, torch.Tensor], device: Optional[torch.device]
) -> Dict[str, torch.Tensor]:
    if device is None:
        return batch
    return {
        key: (value.to(device) if isinstance(value, torch.Tensor) else value)
        for key, value in batch.items()
    }


def _add_batch_dim(sample: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for key, value in sample.items():
        if isinstance(value, torch.Tensor):
            out[key] = value.unsqueeze(0)
        else:
            out[key] = value
    return out


def _extract_sequence_id(seq_value) -> Optional[str]:
    if seq_value is None:
        return None
    if isinstance(seq_value, (list, tuple)):
        return seq_value[0]
    return seq_value


def _extract_is_start(is_start_value) -> bool:
    if is_start_value is None:
        return False
    if isinstance(is_start_value, torch.Tensor):
        if is_start_value.numel() == 0:
            return False
        return bool(is_start_value.view(-1)[0].item())
    if isinstance(is_start_value, (list, tuple)):
        return bool(is_start_value[0])
    return bool(is_start_value)


def _maybe_state_dropout(state, prob: float):
    if prob <= 0.0:
        return state
    if torch.rand(1).item() < prob:
        return None
    return state


def _zero_inference_state(inference_params: "InferenceParams") -> None:
    if inference_params is None:
        return
    kv = getattr(inference_params, "key_value_memory_dict", None)
    if not kv:
        return
    for value in kv.values():
        if isinstance(value, (list, tuple)) and len(value) == 2:
            conv_state, ssm_state = value
            if torch.is_tensor(conv_state):
                conv_state.zero_()
            if torch.is_tensor(ssm_state):
                ssm_state.zero_()
        elif torch.is_tensor(value):
            value.zero_()


def _maybe_inference_dropout(inference_params: "InferenceParams", prob: float) -> "InferenceParams":
    if prob <= 0.0 or inference_params is None:
        return inference_params
    if torch.rand(1).item() < prob:
        _zero_inference_state(inference_params)
    return inference_params


def _detach_inference_state(inference_params: "InferenceParams") -> "InferenceParams":
    if inference_params is None:
        return inference_params
    kv = getattr(inference_params, "key_value_memory_dict", None)
    if not kv:
        return inference_params
    for value in kv.values():
        if isinstance(value, (list, tuple)) and len(value) == 2:
            conv_state, ssm_state = value
            if torch.is_tensor(conv_state):
                conv_state.detach_()
            if torch.is_tensor(ssm_state):
                ssm_state.detach_()
        elif torch.is_tensor(value):
            value.detach_()
    return inference_params


def _init_inference_state(
    model: SSMRefiner, batch: Dict[str, torch.Tensor], max_seqlen: int
) -> "InferenceParams":
    inputs = build_inputs_from_batch(batch)
    return init_inference_params(model, inputs, max_seqlen=max_seqlen)


def _forward_streaming_frames(
    model: SSMRefiner,
    inputs,
    inference_params: "InferenceParams",
) -> tuple[torch.Tensor, torch.Tensor, "InferenceParams"]:
    time = inputs.rho_pro.shape[1]
    rho_frames = []
    delta_frames = []
    for t in range(time):
        frame_inputs = inputs.slice_time(t, t + 1)
        out = model(frame_inputs, inference_params=inference_params)
        rho_frames.append(out.rho_final)
        delta_frames.append(out.delta_rho_up)
        inference_params.seqlen_offset += 1
    rho_final = torch.cat(rho_frames, dim=1)
    delta_rho_up = torch.cat(delta_frames, dim=1)
    return rho_final, delta_rho_up, inference_params


def _make_streaming_cfg(
    args: argparse.Namespace,
    *,
    window_len: int,
    corruption: Optional[SSMCorruptionConfig],
    low_res_factor: int,
) -> SSMStreamingDatasetConfig:
    return SSMStreamingDatasetConfig(
        window_len=window_len,
        stride=max(1, window_len),
        include_depth_gt=True,
        confidence_subdir=args.confidence_subdir,
        confidence_prefix=args.confidence_prefix,
        use_precomputed_ssm=args.use_precomputed_ssm,
        corruption=corruption,
        corruption_seed=args.corruption_seed,
        r_warp_lowres_factor=low_res_factor,
        r_warp_downsample=args.r_warp_downsample,
        r_warp_pool_percentile=args.r_warp_percentile,
        r_warp_multiscale_pool=args.r_warp_multiscale_pool,
    )


def _pick_probe_lengths(n_frames: int) -> tuple[int, int]:
    if n_frames <= 1:
        return n_frames, n_frames
    l1 = min(4, n_frames)
    l2 = min(8, n_frames)
    if l2 == l1:
        l1 = max(1, n_frames // 2)
        l2 = n_frames
    return l1, l2


def _probe_peak_memory(
    seq: SSMSequence,
    args: argparse.Namespace,
    *,
    window_len: int,
    model: SSMRefiner,
    optimizer: torch.optim.Optimizer,
    loss_fn,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    scaler: Optional[torch.amp.GradScaler],
    use_inference_params: bool,
) -> int:
    cfg = _make_streaming_cfg(
        args,
        window_len=window_len,
        corruption=None,
        low_res_factor=model.config.low_res_factor,
    )
    dataset = SSMStreamingDataset(seq, cfg)
    sample = _add_batch_dim(dataset[0])
    batch = _move_batch_to_device(sample, device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    autocast_ctx = (
        torch.autocast(device_type="cuda", dtype=amp_dtype)
        if use_amp and device.type == "cuda"
        else contextlib.nullcontext()
    )
    with autocast_ctx:
        inputs = build_inputs_from_batch(batch)
        if use_inference_params:
            inference_params = init_inference_params(model, inputs, max_seqlen=window_len)
            rho_final, delta_rho_up, _ = _forward_streaming_frames(
                model, inputs, inference_params
            )
        else:
            out, _ = model(inputs, ssm_state=None, return_state=True)
            rho_final = out.rho_final
            delta_rho_up = out.delta_rho_up
        losses = loss_fn(rho_final=rho_final, delta_rho_up=delta_rho_up, batch=batch)
        total = losses["total"]
    if scaler is not None and use_amp and amp_dtype == torch.float16:
        scaler.scale(total).backward()
    else:
        total.backward()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak = int(torch.cuda.max_memory_allocated(device))
    else:
        peak = 0
    optimizer.zero_grad(set_to_none=True)
    del batch, sample, inputs, out, losses, total
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return peak


def _auto_window_len(
    seq: SSMSequence,
    args: argparse.Namespace,
    *,
    model: SSMRefiner,
    optimizer: torch.optim.Optimizer,
    loss_fn,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    scaler: Optional[torch.amp.GradScaler],
    use_inference_params: bool,
) -> int:
    base_cfg = _make_streaming_cfg(
        args,
        window_len=1,
        corruption=None,
        low_res_factor=model.config.low_res_factor,
    )
    base_dataset = SSMStreamingDataset(seq, base_cfg)
    n_frames = base_dataset.n_frames
    if device.type != "cuda":
        raise SystemExit("Streaming auto window sizing requires CUDA.")
    if n_frames <= 1:
        return n_frames

    l1, l2 = _pick_probe_lengths(n_frames)
    peak1 = _probe_peak_memory(
        seq,
        args,
        window_len=l1,
        model=model,
        optimizer=optimizer,
        loss_fn=loss_fn,
        device=device,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
        scaler=scaler,
        use_inference_params=use_inference_params,
    )
    if l2 == l1:
        return l1
    peak2 = _probe_peak_memory(
        seq,
        args,
        window_len=l2,
        model=model,
        optimizer=optimizer,
        loss_fn=loss_fn,
        device=device,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
        scaler=scaler,
        use_inference_params=use_inference_params,
    )
    if peak2 <= peak1:
        return min(n_frames, max(l2, args.chunk_len if args.chunk_len > 0 else l2))
    slope = (peak2 - peak1) / float(l2 - l1)
    if slope <= 0:
        return min(n_frames, max(l2, args.chunk_len if args.chunk_len > 0 else l2))
    base = peak1 - slope * l1
    free_mem, _ = torch.cuda.mem_get_info(device)
    current_alloc = torch.cuda.memory_allocated(device)
    budget = current_alloc + int(free_mem * 0.9)
    max_len = int((budget - base) / slope)
    if max_len < 1:
        max_len = l1
    return max(1, min(max_len, n_frames))


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

    sequences = _build_sequences(args)

    model_cfg = SSMRefinerConfig(temporal_checkpoint=not args.no_checkpoint_temporal)
    model = SSMRefiner(model_cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loss_cfg = SSMLossConfig()
    use_amp = args.amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    autocast_ctx = (
        torch.autocast(device_type="cuda", dtype=amp_dtype)
        if use_amp
        else contextlib.nullcontext()
    )
    use_inference_params = not args.no_inference_params
    if use_inference_params and InferenceParams is None:
        print("InferenceParams unavailable; falling back to SSM-state streaming.")
        use_inference_params = False

    def loss_fn(*, rho_final, delta_rho_up, batch):
        conf_depth = batch["conf_depth"]
        conf_covis = batch["conf_covis"]
        c_final = conf_depth * conf_covis
        depth_gt = batch["depth_gt"]
        rho_gt = torch.zeros_like(depth_gt)
        valid = depth_gt > 0
        rho_gt[valid] = 1.0 / (depth_gt[valid] + 1e-8)
        losses = compute_supervised_losses(
            rho_final=rho_final,
            rho_pro=batch["rho_pro"],
            rho_gt=rho_gt,
            depth_gt=depth_gt,
            delta_rho_up=delta_rho_up,
            rgb=batch["rgb"],
            c_final=c_final,
            m_gt=batch.get("m_gt"),
            m_covis_prev=batch.get("m_covis_prev"),
            f_flicker=batch.get("f_flicker"),
            r_warp=batch.get("r_warp"),
            poses=batch.get("poses"),
            K=batch.get("K"),
            cfg=loss_cfg,
        )

        return losses

    window_len = _auto_window_len(
        sequences[0],
        args,
        model=model,
        optimizer=optimizer,
        loss_fn=loss_fn,
        device=device,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
        scaler=scaler,
        use_inference_params=use_inference_params,
    )
    print(f"Auto window_len={window_len}")

    datasets = []
    for seq in sequences:
        corruption = None
        if args.corrupt_inputs:
            corruption = SSMCorruptionConfig(
                enable=True,
                scale_jitter_std=args.corrupt_scale_std,
                bias_field_std=args.corrupt_bias_std,
                edge_jitter_std=args.corrupt_edge_std,
                breathing_std=args.corrupt_breathing_std,
            )
        cfg = _make_streaming_cfg(
            args,
            window_len=window_len,
            corruption=corruption,
            low_res_factor=model_cfg.low_res_factor,
        )
        datasets.append(SSMStreamingDataset(seq, cfg))

    dataset = datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)
    batch_size = args.batch_size
    if batch_size != 1:
        print("Streaming training expects batch_size=1; overriding to 1.")
        batch_size = 1
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    args.save_dir.mkdir(parents=True, exist_ok=True)

    def train_window_ssm_state(batch: Dict[str, torch.Tensor], state):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        state = _maybe_state_dropout(state, args.state_dropout_prob)
        if not args.chunk_len or args.chunk_len <= 0:
            batch = _move_batch_to_device(batch, device)
            with autocast_ctx:
                inputs = build_inputs_from_batch(batch)
                out, state = model(inputs, ssm_state=state, return_state=True)
                losses = loss_fn(
                    rho_final=out.rho_final,
                    delta_rho_up=out.delta_rho_up,
                    batch=batch,
                )
                total = losses["total"]
            if scaler is not None and use_amp and amp_dtype == torch.float16:
                scaler.scale(total).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                total.backward()
                optimizer.step()
            state = _detach_state(state)
            return {k: v.detach() for k, v in losses.items()}, state

        time = batch["rho_pro"].shape[1]
        total_losses: Dict[str, torch.Tensor] = {}
        for start in range(0, time, args.chunk_len):
            end = min(time, start + args.chunk_len)
            weight = float(end - start) / max(1, time)
            state = _maybe_state_dropout(state, args.state_dropout_prob)
            chunk = _slice_batch_time(batch, start, end)
            chunk = _move_batch_to_device(chunk, device)
            with autocast_ctx:
                inputs = build_inputs_from_batch(chunk)
                out, state = model(inputs, ssm_state=state, return_state=True)
                losses = loss_fn(
                    rho_final=out.rho_final,
                    delta_rho_up=out.delta_rho_up,
                    batch=chunk,
                )
                total = losses["total"] * weight
            if scaler is not None and use_amp and amp_dtype == torch.float16:
                scaler.scale(total).backward()
            else:
                total.backward()
            state = _detach_state(state)
            for key, value in losses.items():
                if key in total_losses:
                    total_losses[key] = total_losses[key] + value.detach() * weight
                else:
                    total_losses[key] = value.detach() * weight

        if scaler is not None and use_amp and amp_dtype == torch.float16:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        return total_losses, state

    def train_window_inference(batch: Dict[str, torch.Tensor], state):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        time = batch["rho_pro"].shape[1]
        if state is None:
            state = _init_inference_state(model, batch, max_seqlen=time)

        if not args.chunk_len or args.chunk_len <= 0:
            state = _maybe_inference_dropout(state, args.state_dropout_prob)
            batch = _move_batch_to_device(batch, device)
            with autocast_ctx:
                inputs = build_inputs_from_batch(batch)
                rho_final, delta_rho_up, state = _forward_streaming_frames(
                    model, inputs, state
                )
                losses = loss_fn(
                    rho_final=rho_final,
                    delta_rho_up=delta_rho_up,
                    batch=batch,
                )
                total = losses["total"]
            if scaler is not None and use_amp and amp_dtype == torch.float16:
                scaler.scale(total).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                total.backward()
                optimizer.step()
            state = _detach_inference_state(state)
            return {k: v.detach() for k, v in losses.items()}, state

        total_losses: Dict[str, torch.Tensor] = {}
        for start in range(0, time, args.chunk_len):
            end = min(time, start + args.chunk_len)
            weight = float(end - start) / max(1, time)
            state = _maybe_inference_dropout(state, args.state_dropout_prob)
            chunk = _slice_batch_time(batch, start, end)
            chunk = _move_batch_to_device(chunk, device)
            with autocast_ctx:
                inputs = build_inputs_from_batch(chunk)
                rho_final, delta_rho_up, state = _forward_streaming_frames(
                    model, inputs, state
                )
                losses = loss_fn(
                    rho_final=rho_final,
                    delta_rho_up=delta_rho_up,
                    batch=chunk,
                )
                total = losses["total"] * weight
            if scaler is not None and use_amp and amp_dtype == torch.float16:
                scaler.scale(total).backward()
            else:
                total.backward()
            state = _detach_inference_state(state)
            for key, value in losses.items():
                if key in total_losses:
                    total_losses[key] = total_losses[key] + value.detach() * weight
                else:
                    total_losses[key] = value.detach() * weight

        if scaler is not None and use_amp and amp_dtype == torch.float16:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        return total_losses, state

    def train_window(batch: Dict[str, torch.Tensor], state):
        if use_inference_params:
            return train_window_inference(batch, state)
        return train_window_ssm_state(batch, state)

    for epoch in range(args.epochs):
        running: Dict[str, float] = {}
        state = None
        last_seq_id = None
        loader_iter = tqdm(loader, total=len(loader), desc=f"Epoch {epoch+1}/{args.epochs}")
        for step, batch in enumerate(loader_iter, start=1):
            seq_id = _extract_sequence_id(batch.get("sequence_id"))
            is_start = _extract_is_start(batch.get("is_start"))
            if last_seq_id is None or seq_id != last_seq_id or is_start:
                state = None
            last_seq_id = seq_id

            losses, state = train_window(batch, state)
            for k, v in losses.items():
                running[k] = running.get(k, 0.0) + float(v.detach().cpu())
            if step % 5 == 0 or step == len(loader):
                denom = max(1, step)
                summary = {k: v / denom for k, v in running.items()}
                loader_iter.set_postfix({k: f"{v:.4f}" for k, v in summary.items()})
        denom = max(1, len(loader))
        summary = {k: v / denom for k, v in running.items()}
        print(f"Epoch {epoch+1}/{args.epochs}: {summary}")

        ckpt = {
            "model": model.state_dict(),
            "epoch": epoch + 1,
            "config": model_cfg,
        }
        torch.save(ckpt, args.save_dir / f"ssm_refiner_epoch_{epoch+1:03d}.pt")


if __name__ == "__main__":
    main()
