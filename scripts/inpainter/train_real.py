#!/usr/bin/env python3
"""Train the Mamba-guided SVD inpainting model on real stereo footage."""

from __future__ import annotations

import argparse
import json
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from inpainter import (
    DepthProLossConfig,
    DepthProLossProvider,
    MaskedLPIPS,
    RealStereoClipDataset,
    RealStereoDatasetConfig,
    StereoSequence,
    SVDInpaintConfig,
    SVDInpaintWrapper,
    VideoMambaAdapterConfig,
    VideoMambaEncoder,
    WarpConfig,
    build_context_tensor,
    build_warped_inputs,
    masked_l1_loss,
)
from torch.utils.data import ConcatDataset, DataLoader
from tqdm import tqdm
from video_depth_impainter.progress import progress_layout


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the stereo inpainting pipeline.")
    p.add_argument("--manifest", type=Path, help="JSON manifest with stereo sequences.")
    p.add_argument("--left-dir", type=Path, help="Left-eye sequence root (single-seq mode).")
    p.add_argument("--right-dir", type=Path, help="Right-eye sequence root (single-seq mode).")
    p.add_argument("--name", default="stereo_seq")
    p.add_argument("--baseline-m", type=float, default=0.065)
    p.add_argument("--intrinsics", type=Path, help="K.npy intrinsics (for fx).")
    p.add_argument("--focal-length-px", type=float, help="Override focal length.")
    p.add_argument("--prefix", default="mono")
    p.add_argument("--depth-source", choices=["refiner_ssm", "depthpro"], default="refiner_ssm")
    p.add_argument("--clip-len", type=int, default=8)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--no-random-start", action="store_true")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int)
    p.add_argument("--phase", choices=["1", "2"], default="1")
    p.add_argument("--svd-model", required=True, help="Diffusers SVD inpainting model id/path.")
    p.add_argument("--local-files-only", action="store_true")
    p.add_argument("--noise-std", type=float, default=0.05)
    p.add_argument("--lora-rank", type=int, default=128)
    p.add_argument("--lora-alpha", type=int, default=128)
    p.add_argument("--lora-dropout", type=float, default=0.0)
    p.add_argument("--lambda-lpips", type=float, default=0.5)
    p.add_argument("--lambda-distill", type=float, default=0.1)
    p.add_argument("--depth-chunk", type=int, default=4)
    p.add_argument("--reproj-tau", type=float, default=0.2)
    p.add_argument("--mask-dilate", type=int, default=5)
    p.add_argument("--mask-block-prob", type=float, default=0.3)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--amp-dtype", choices=["fp16", "bf16"], default="bf16")
    p.add_argument("--save-dir", type=Path, default=Path("checkpoints/inpainter"))
    p.add_argument("--log-every", type=int, default=10)
    return p.parse_args()


def _load_manifest(path: Path) -> List[Dict[str, object]]:
    payload = json.loads(path.read_text())
    seqs = payload.get("sequences", payload)
    if not isinstance(seqs, list):
        raise ValueError("Manifest must be a list or dict with 'sequences'.")
    return seqs


def _required_path(entry: Dict[str, object], key: str) -> Path:
    value = entry.get(key)
    if value is None:
        raise ValueError(f"Manifest entry is missing required key '{key}'.")
    return Path(str(value))


def _optional_path(entry: Dict[str, object], key: str) -> Path | None:
    value = entry.get(key)
    if value is None:
        return None
    text = str(value).strip()
    return Path(text) if text else None


def _optional_float(entry: Dict[str, object], key: str) -> float | None:
    value = entry.get(key)
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        return float(text) if text else None
    raise ValueError(f"Manifest field '{key}' must be numeric, got {type(value).__name__}.")


def _build_sequences(args: argparse.Namespace) -> List[StereoSequence]:
    if args.manifest:
        seqs = []
        for entry in _load_manifest(args.manifest):
            seqs.append(
                StereoSequence(
                    name=str(entry.get("name", "stereo_seq")),
                    left_dir=_required_path(entry, "left_dir"),
                    right_dir=_required_path(entry, "right_dir"),
                    baseline_m=_optional_float(entry, "baseline_m") or float(args.baseline_m),
                    intrinsics_path=_optional_path(entry, "intrinsics_path"),
                    focal_length_px=_optional_float(entry, "focal_length_px"),
                    prefix=str(entry.get("prefix", args.prefix)),
                )
            )
        return seqs
    if args.left_dir and args.right_dir:
        return [
            StereoSequence(
                name=args.name,
                left_dir=args.left_dir,
                right_dir=args.right_dir,
                baseline_m=args.baseline_m,
                intrinsics_path=args.intrinsics,
                focal_length_px=args.focal_length_px,
                prefix=args.prefix,
            )
        ]
    raise SystemExit("Provide --manifest or both --left-dir/--right-dir.")


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def _build_dataloader(seqs: List[StereoSequence], args: argparse.Namespace) -> DataLoader:
    cfg = RealStereoDatasetConfig(
        clip_len=args.clip_len,
        stride=args.stride,
        random_start=not args.no_random_start,
        depth_source=args.depth_source,
        depth_subdir="refiner_ssm",
        depthpro_subdir="depthpro",
        confidence_subdir="confidence/labels",
        confidence_prefix=args.prefix,
        seed=args.seed,
    )
    datasets = [RealStereoClipDataset(seq, cfg) for seq in seqs]
    dataset = datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )


def main() -> None:
    args = parse_args()
    if args.seed is not None:
        _set_seed(args.seed)

    if not torch.cuda.is_available():
        raise SystemExit("Real inpainter training requires CUDA for production performance.")
    device = torch.device("cuda")
    seqs = _build_sequences(args)
    loader = _build_dataloader(seqs, args)

    adapter_cfg = VideoMambaAdapterConfig(in_channels=7)
    adapter = VideoMambaEncoder(adapter_cfg).to(device)

    svd_cfg = SVDInpaintConfig(
        model_id=args.svd_model,
        torch_dtype=torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16,
        local_files_only=args.local_files_only,
        noise_std=args.noise_std,
        use_lora=(args.phase == "2"),
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    )
    svd = SVDInpaintWrapper(svd_cfg, device=device)
    svd.freeze_vae()
    if args.phase == "1":
        svd.freeze_unet()
    else:
        svd.freeze_unet()
        svd.enable_lora()

    warp_cfg = WarpConfig(
        reproj_error_tau=args.reproj_tau,
        dilate_px=args.mask_dilate,
        random_block_prob=args.mask_block_prob,
    )

    lpips_loss = MaskedLPIPS().to(device) if args.lambda_lpips > 0 else None
    depth_loss = None
    if args.phase == "2" and args.lambda_distill > 0:
        depth_loss = DepthProLossProvider(DepthProLossConfig(chunk_size=args.depth_chunk)).to(
            device
        )

    params = [p for p in adapter.parameters() if p.requires_grad]
    if args.phase == "2":
        params += [p for p in svd.unet.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)

    use_amp = args.amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp and amp_dtype == torch.float16)
    autocast_ctx = torch.autocast(device_type="cuda", dtype=amp_dtype) if use_amp else nullcontext()

    svd.unet.train(args.phase == "2")
    adapter.train()

    args.save_dir.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        running: Dict[str, float] = {}
        loader_iter = tqdm(
            loader,
            desc=f"Epoch {epoch + 1}/{args.epochs}",
            unit="batch",
            **progress_layout(),
        )
        for step, batch in enumerate(loader_iter, start=1):
            optimizer.zero_grad(set_to_none=True)
            rng = np.random.default_rng(args.seed + step if args.seed is not None else None)
            warped = build_warped_inputs(batch, warp_cfg, device=device, rng=rng)
            context = build_context_tensor(warped, warp_cfg)

            if use_amp:
                torch.set_float32_matmul_precision("high")

            with autocast_ctx:
                context_feat = adapter(context)
                context_tokens = adapter.flatten_for_cross_attention(context_feat)
                latents = svd.encode_frames(warped["warp_rgb"])
                mask_lat = svd.prepare_mask(warped["mask"], latents)
                masked_lat = latents * (1.0 - mask_lat)
                noise = torch.randn_like(latents)
                timesteps = torch.randint(
                    0, svd.scheduler.config.num_train_timesteps, (latents.shape[0],), device=device
                ).long()
                noisy_latents = svd.scheduler.add_noise(latents, noise, timesteps)
                model_input = svd.build_model_input(noisy_latents, mask_lat, masked_lat)
                pred_latents = svd.predict_x0(
                    noisy_latents, timesteps, model_input, encoder_hidden_states=context_tokens
                )
                pred_frames = svd.decode_latents(pred_latents)

                rec_loss = masked_l1_loss(pred_frames, warped["tgt_rgb"], warped["mask"])
                total = rec_loss
                lpips_val = torch.tensor(0.0, device=device)
                if lpips_loss is not None:
                    lpips_val = lpips_loss(pred_frames, warped["tgt_rgb"], warped["mask"])
                    total = total + args.lambda_lpips * lpips_val
                distill_val = torch.tensor(0.0, device=device)
                if depth_loss is not None:
                    distill_val = depth_loss(pred_frames, warped["tgt_depth_pro"], warped["mask"])
                    total = total + args.lambda_distill * distill_val

            if scaler.is_enabled():
                scaler.scale(total).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                total.backward()
                optimizer.step()

            running["rec"] = running.get("rec", 0.0) + float(rec_loss.detach().cpu())
            running["lpips"] = running.get("lpips", 0.0) + float(lpips_val.detach().cpu())
            running["distill"] = running.get("distill", 0.0) + float(distill_val.detach().cpu())
            if step % args.log_every == 0:
                denom = max(1, step)
                summary = {k: v / denom for k, v in running.items()}
                loader_iter.set_postfix(
                    {k: f"{v:.4f}" for k, v in summary.items()},
                    refresh=False,
                )

        ckpt = {
            "adapter": adapter.state_dict(),
            "unet": svd.unet.state_dict(),
            "epoch": epoch + 1,
            "args": vars(args),
        }
        torch.save(ckpt, args.save_dir / f"inpainter_epoch_{epoch + 1:03d}.pt")


if __name__ == "__main__":
    main()
