"""Train the SSM refiner on prepared sequences (supervised or real-video)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import torch
from torch.utils.data import ConcatDataset, DataLoader

from ssm import (
    SSMClipDataset,
    SSMClipDatasetConfig,
    SSMRefiner,
    SSMRefinerConfig,
    SSMLossConfig,
    SSMSequence,
)
from ssm.corruption import SSMCorruptionConfig
from ssm.losses import compute_real_video_losses, compute_supervised_losses, loss_overlap
from ssm.training import SSMTrainingConfig, train_step


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the VideoMamba SSM refiner.")
    p.add_argument("--manifest", type=Path, help="JSON manifest with per-sequence entries.")
    p.add_argument("--seq-dir", type=Path, help="Single sequence root (alternative to manifest).")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--clip-len", type=int, default=8)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--no-random-start", action="store_true")
    p.add_argument("--streaming", action="store_true")
    p.add_argument("--chunk-size", type=int, default=16)
    p.add_argument("--overlap", type=int, default=8)
    p.add_argument("--save-dir", type=Path, default=Path("checkpoints/ssm"))
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--real-video", action="store_true", help="Use real-video losses (no GT).")
    p.add_argument("--confidence-subdir", default="labels")
    p.add_argument("--confidence-prefix", default="mono")
    p.add_argument("--use-precomputed-ssm", action="store_true", help="Load r_warp/f_flicker from seq/ssm.")
    p.add_argument("--corrupt-inputs", action="store_true")
    p.add_argument("--corruption-seed", type=int)
    p.add_argument("--corrupt-scale-std", type=float, default=0.05)
    p.add_argument("--corrupt-bias-std", type=float, default=0.02)
    p.add_argument("--corrupt-edge-std", type=float, default=0.02)
    p.add_argument("--corrupt-breathing-std", type=float, default=0.02)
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
                    confidence_dir=Path(entry.get("confidence_dir", Path(entry["depthpro_dir"]).parent / "confidence")),
                    ssm_dir=Path(entry["ssm_dir"]) if entry.get("ssm_dir") else None,
                    geometry_dir=Path(entry.get("geometry_dir", Path(entry["depthpro_dir"]).parent / "geometry")),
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


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

    sequences = _build_sequences(args)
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
        cfg = SSMClipDatasetConfig(
            clip_len=args.clip_len,
            stride=args.stride,
            random_start=not args.no_random_start,
            include_depth_gt=not args.real_video,
            confidence_subdir=args.confidence_subdir,
            confidence_prefix=args.confidence_prefix,
            use_precomputed_ssm=args.use_precomputed_ssm,
            corruption=corruption,
            corruption_seed=args.corruption_seed,
        )
        datasets.append(SSMClipDataset(seq, cfg))

    dataset = datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)

    model = SSMRefiner(SSMRefinerConfig()).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loss_cfg = SSMLossConfig()
    train_cfg = SSMTrainingConfig(chunk_size=args.chunk_size, overlap=args.overlap, device=device)

    def loss_fn(*, rho_final, delta_rho_guided, batch, overlap_pairs):
        conf_depth = batch["conf_depth"]
        conf_covis = batch["conf_covis"]
        c_final = conf_depth * conf_covis
        if args.real_video:
            return compute_real_video_losses(
                rho_final=rho_final,
                rho_pro=batch["rho_pro"],
                delta_rho_guided=delta_rho_guided,
                rgb=batch["rgb"],
                c_final=c_final,
                cfg=loss_cfg,
            )
        depth_gt = batch["depth_gt"]
        rho_gt = torch.zeros_like(depth_gt)
        valid = depth_gt > 0
        rho_gt[valid] = 1.0 / (depth_gt[valid] + 1e-8)
        losses = compute_supervised_losses(
            rho_final=rho_final,
            rho_pro=batch["rho_pro"],
            rho_gt=rho_gt,
            depth_gt=depth_gt,
            delta_rho_guided=delta_rho_guided,
            rgb=batch["rgb"],
            c_final=c_final,
            m_gt=batch.get("m_gt"),
            m_covis_prev=batch.get("m_covis_prev"),
            f_flicker=batch.get("f_flicker"),
            poses=batch.get("poses"),
            K=batch.get("K"),
            cfg=loss_cfg,
        )
        if overlap_pairs and batch.get("m_gt") is not None:
            overlap_losses = []
            for a, b, (s, e) in overlap_pairs:
                m_gt = batch["m_gt"][:, s:e]
                overlap_losses.append(loss_overlap(a, b, m_gt))
            losses["overlap"] = torch.stack(overlap_losses).mean()
            losses["total"] = losses["total"] + loss_cfg.lambda_overlap * losses["overlap"]
        return losses

    args.save_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(args.epochs):
        running = {}
        for batch in loader:
            batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
            losses = train_step(
                model,
                batch,
                loss_fn,
                optimizer,
                train_cfg,
                use_chunked=args.streaming,
            )
            for k, v in losses.items():
                running[k] = running.get(k, 0.0) + float(v.detach().cpu())
        denom = max(1, len(loader))
        summary = {k: v / denom for k, v in running.items()}
        print(f"Epoch {epoch+1}/{args.epochs}: {summary}")

        ckpt = {
            "model": model.state_dict(),
            "epoch": epoch + 1,
            "config": SSMRefinerConfig(),
        }
        torch.save(ckpt, args.save_dir / f"ssm_refiner_epoch_{epoch+1:03d}.pt")


if __name__ == "__main__":
    main()
