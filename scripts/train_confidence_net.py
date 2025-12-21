"""Train ConfidenceNet with precomputed DepthPro features and labels.

Requirements (run the precompute steps first):
- DepthPro inverse depth (or depth) per frame
- Confidence labels (c_depth, c_stereo, c_covis, w_text, w_disp, e_u)
- m_gt masks (optional; derived from GT depth in preprocessing)
- m_covis_prev masks (optional; defaults to ones)

See docs/confidence_todo.md (Phase 7) for loss definitions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from confidence.dataset_confidence import ConfidenceDataset, ConfidenceDatasetConfig
from confidence.data.multi_sampler import (
    MultiDatasetSequenceBatchSampler,
    MultiSequenceConfidenceDataset,
    SequenceMeta,
)
from confidence.network.confidence_net import ConfidenceNet, ConfidenceNetConfig
from confidence.utils.appearance_augment import AppearanceAugmentConfig, ConfidenceAppearanceAugment


# ----------------- losses ----------------- #


def masked_l1(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.float()
    if mask.dim() == 3:
        mask = mask.unsqueeze(1)
    denom = mask.sum().clamp_min(1.0)
    return (mask * (pred - target).abs()).sum() / denom


def masked_huber(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, delta: float = 1.0) -> torch.Tensor:
    mask = mask.float()
    if mask.dim() == 3:
        mask = mask.unsqueeze(1)
    diff = pred - target
    abs_diff = diff.abs()
    quad = torch.minimum(abs_diff, torch.tensor(delta, device=pred.device))
    lin = abs_diff - quad
    loss = 0.5 * quad * quad + delta * lin
    denom = mask.sum().clamp_min(1.0)
    return (mask * loss).sum() / denom


def edge_aware_smoothness(pred: torch.Tensor, guide_g: torch.Tensor, alpha: float = 10.0) -> torch.Tensor:
    """pred: Bx1xHxW, guide_g: Bx1xHxW gradient magnitude of Y."""
    gx = pred[..., :, :, 1:] - pred[..., :, :, :-1]
    gy = pred[..., :, 1:, :] - pred[..., :, :-1, :]
    gx = F.pad(gx, (0, 1, 0, 0))
    gy = F.pad(gy, (0, 0, 0, 1))
    weight = torch.exp(-alpha * guide_g)
    loss = (weight * gx.abs()).mean() + (weight * gy.abs()).mean()
    return loss


def prior_reg(pred: torch.Tensor, target_val: float, mask: torch.Tensor, weight_map: torch.Tensor) -> torch.Tensor:
    mask = mask.float()
    if mask.dim() == 3:
        mask = mask.unsqueeze(1)
    if weight_map.dim() == 3:
        weight_map = weight_map.unsqueeze(1)
    denom = mask.sum().clamp_min(1.0)
    return (mask * weight_map * (pred - target_val).abs()).sum() / denom


# ----------------- training step ----------------- #


def forward_loss(batch: Dict[str, torch.Tensor], model: ConfidenceNet, args: argparse.Namespace) -> Dict[str, torch.Tensor]:
    feats = batch["features"]
    out = model(feats)

    m_gt = batch["m_gt"]
    w_text = batch["labels_w_text"]

    lambda_stereo = float(args.lambda_stereo)
    if "dataset_id" in batch and getattr(args, "stereo_dataset_ids", None) is not None:
        dataset_ids = batch["dataset_id"]
        if dataset_ids.ndim != 1:
            dataset_ids = dataset_ids.reshape(-1)
        if not torch.all(dataset_ids == dataset_ids[0]):
            raise RuntimeError(
                "Batch mixes datasets but per-dataset loss gating is enabled; "
                "use MultiDatasetSequenceBatchSampler to keep batches homogeneous."
            )
        if int(dataset_ids[0].item()) not in set(args.stereo_dataset_ids):
            lambda_stereo = 0.0

    # luminance gradient for edge-aware smoothness (center frame)
    center_rgb = batch["rgb_seq"][:, 1]  # Bx3xHxW
    guide_Y = 0.299 * center_rgb[:, 0] + 0.587 * center_rgb[:, 1] + 0.114 * center_rgb[:, 2]  # BxHxW
    guide_gx = guide_Y[..., :, 1:] - guide_Y[..., :, :-1]
    guide_gy = guide_Y[..., 1:, :] - guide_Y[..., :-1, :]
    guide_gx = F.pad(guide_gx, (0, 1, 0, 0))
    guide_gy = F.pad(guide_gy, (0, 0, 0, 1))
    guide_g = torch.sqrt(guide_gx.pow(2) + guide_gy.pow(2) + 1e-12).unsqueeze(1)  # Bx1xHxW

    labels_covis = batch["labels_c_covis"]
    if labels_covis.dim() == 3:
        labels_covis = labels_covis.unsqueeze(1)

    loss_depth = masked_l1(out["c_depth"], batch["labels_c_depth"], m_gt)
    loss_stereo = masked_l1(out["c_stereo"], batch["labels_c_stereo"], m_gt)
    loss_covis = F.binary_cross_entropy(out["c_covis"], labels_covis)
    loss_eu = masked_huber(out["e_u"], batch["labels_e_u"], m_gt, delta=1.0)

    loss_smooth = (
        edge_aware_smoothness(out["c_depth"], guide_g, alpha=args.alpha_smooth)
        + edge_aware_smoothness(out["c_stereo"], guide_g, alpha=args.alpha_smooth)
        + edge_aware_smoothness(out["c_covis"], guide_g, alpha=args.alpha_smooth)
    )

    loss_prior = prior_reg(out["c_depth"], args.p0_depth, m_gt, (1 - w_text)) + prior_reg(
        out["c_stereo"], args.p0_stereo, m_gt, (1 - w_text)
    )

    total = (
        loss_depth
        + lambda_stereo * loss_stereo
        + args.lambda_covis * loss_covis
        + args.lambda_eu * loss_eu
        + args.lambda_smooth * loss_smooth
        + args.lambda_prior * loss_prior
    )

    return {
        "total": total,
        "depth": loss_depth,
        "stereo": loss_stereo,
        "covis": loss_covis,
        "eu": loss_eu,
        "smooth": loss_smooth,
        "prior": loss_prior,
    }


# ----------------- main ----------------- #


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train ConfidenceNet.")
    p.add_argument("--manifest", type=Path, help="JSON manifest for multi-sequence/multi-dataset training.")
    p.add_argument("--rgb-dir", type=Path)
    p.add_argument("--rgb-right-dir", type=Path, help="Optional right RGB directory (for stereo supervision tooling).")
    p.add_argument(
        "--include-rgb-right-seq",
        action="store_true",
        help="If set, include rgb_right_seq in each sample (requires --rgb-right-dir or manifest rgb_right_dir).",
    )
    p.add_argument("--depthpro-dir", type=Path)
    p.add_argument("--labels-dir", type=Path)
    p.add_argument("--invdepth-dir", type=Path)
    p.add_argument("--mgt-dir", type=Path)
    p.add_argument("--mcovis-dir", type=Path)
    p.add_argument("--gt-depth-right-dir", type=Path, help="Optional right GT depth directory (center frame only).")
    p.add_argument("--intrinsics-npy", type=Path)
    p.add_argument("--fx", type=float)
    p.add_argument("--fy", type=float)
    p.add_argument("--cx", type=float)
    p.add_argument("--cy", type=float)
    p.add_argument("--baseline", type=float)
    p.add_argument("--sigma-rho", type=Path, help="Optional explicit sigma_rho path; otherwise meta lookup.")
    p.add_argument("--rho-scale", type=float, default=2.0)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--batches-per-epoch", type=int, help="When using --manifest, number of batches per epoch.")
    p.add_argument(
        "--dataset-weights",
        type=str,
        help="When using --manifest, dataset sampling weights: 'tartanair=0.8,hypersim=0.2'.",
    )
    p.add_argument(
        "--stereo-datasets",
        type=str,
        default="tartanair",
        help="Comma-separated dataset keys to apply stereo loss to (Stage 2: usually 'tartanair').",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", default="cuda")
    p.add_argument("--log-interval", type=int, default=50)
    p.add_argument("--save-dir", type=Path, default=Path("checkpoints/confidence"))
    p.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="fp32")
    p.add_argument("--alpha-smooth", type=float, default=10.0)
    p.add_argument("--p0-depth", type=float, default=0.5)
    p.add_argument("--p0-stereo", type=float, default=0.2)
    p.add_argument("--lambda-stereo", type=float, default=1.0)
    p.add_argument("--lambda-covis", type=float, default=1.0)
    p.add_argument("--lambda-eu", type=float, default=0.5)
    p.add_argument("--lambda-smooth", type=float, default=0.05)
    p.add_argument("--lambda-prior", type=float, default=0.1)
    p.add_argument("--ckpt", type=Path, help="Resume from checkpoint.")
    p.add_argument("--augment", action="store_true", help="Enable RGB appearance augmentations.")
    p.add_argument(
        "--augment-config",
        type=Path,
        help="Optional JSON file to override AppearanceAugmentConfig fields.",
    )
    return p.parse_args()


def _build_appearance_augment(args: argparse.Namespace) -> Optional[ConfidenceAppearanceAugment]:
    if not args.augment and args.augment_config is None:
        return None
    cfg = AppearanceAugmentConfig()
    if args.augment_config is not None:
        data = json.loads(args.augment_config.read_text())
        cfg = AppearanceAugmentConfig(**data)
    return ConfidenceAppearanceAugment(cfg)


def _validate_single_dataset_args(args: argparse.Namespace) -> None:
    missing = []
    for name in ("rgb_dir", "depthpro_dir", "labels_dir", "baseline"):
        if getattr(args, name) is None:
            missing.append("--" + name.replace("_", "-"))
    if missing:
        raise SystemExit(
            "Missing required args for single-dataset training: "
            + ", ".join(missing)
            + " (or provide --manifest for multi-sequence training)."
        )


def create_dataset(args: argparse.Namespace) -> ConfidenceDataset:
    _validate_single_dataset_args(args)
    intrinsics = None
    if args.intrinsics_npy is None:
        intrinsics = (args.fx, args.fy, args.cx, args.cy)

    appearance_augment = _build_appearance_augment(args)

    cfg = ConfidenceDatasetConfig(
        rgb_dir=args.rgb_dir,
        rgb_right_dir=args.rgb_right_dir,
        depthpro_dir=args.depthpro_dir,
        labels_dir=args.labels_dir,
        baseline=args.baseline,
        intrinsics=intrinsics,
        intrinsics_path=args.intrinsics_npy,
        invdepth_dir=args.invdepth_dir,
        mgt_dir=args.mgt_dir,
        mcovis_dir=args.mcovis_dir,
        gt_depth_right_dir=args.gt_depth_right_dir,
        prefix="left",
        rho_scale=args.rho_scale,
        include_rgb_seq=True,
        include_rgb_right_seq=bool(args.include_rgb_right_seq),
        include_inv_seq=True,
        sigma_rho_path=args.sigma_rho,
        appearance_augment=appearance_augment,
    )
    return ConfidenceDataset(cfg)


def _load_manifest_sequences(path: Path) -> List[dict]:
    data = json.loads(path.read_text())
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and "sequences" in data and isinstance(data["sequences"], list):
        return data["sequences"]
    raise ValueError("Manifest must be a list of sequences or a dict with a 'sequences' list.")


def create_multi_dataset_and_sampler(
    args: argparse.Namespace,
) -> Tuple[MultiSequenceConfidenceDataset, MultiDatasetSequenceBatchSampler]:
    if args.manifest is None:
        raise ValueError("manifest is required")
    sequences = _load_manifest_sequences(args.manifest)
    if not sequences:
        raise ValueError("Manifest contains no sequences.")

    wrapped: List[Tuple[ConfidenceDataset, SequenceMeta]] = []
    appearance_augment = _build_appearance_augment(args)
    for s in sequences:
        dataset_key = str(s.get("dataset", "dataset"))
        sequence_key = str(s.get("name") or s.get("env") or s.get("sequence") or "seq")

        cfg = ConfidenceDatasetConfig(
            rgb_dir=Path(s["rgb_dir"]),
            rgb_right_dir=Path(s["rgb_right_dir"]) if s.get("rgb_right_dir") else None,
            depthpro_dir=Path(s["depthpro_dir"]),
            labels_dir=Path(s["labels_dir"]),
            baseline=float(s["baseline"]),
            intrinsics_path=Path(s["intrinsics_npy"]) if s.get("intrinsics_npy") else None,
            intrinsics=tuple(s["intrinsics"]) if s.get("intrinsics") else None,
            invdepth_dir=Path(s["invdepth_dir"]) if s.get("invdepth_dir") else None,
            mgt_dir=Path(s["mgt_dir"]) if s.get("mgt_dir") else None,
            mcovis_dir=Path(s["mcovis_dir"]) if s.get("mcovis_dir") else None,
            gt_depth_right_dir=Path(s["gt_depth_right_dir"]) if s.get("gt_depth_right_dir") else None,
            prefix=str(s.get("prefix", "left")),
            rho_scale=float(s.get("rho_scale", args.rho_scale)),
            include_rgb_seq=True,
            include_rgb_right_seq=bool(s.get("include_rgb_right_seq", args.include_rgb_right_seq)),
            include_inv_seq=True,
            sigma_rho_path=Path(s["sigma_rho"]) if s.get("sigma_rho") else None,
            delta_u_tol=float(s["delta_u_tol"]) if s.get("delta_u_tol") is not None else None,
            appearance_augment=appearance_augment,
        )
        if cfg.intrinsics_path is None and cfg.intrinsics is None:
            raise ValueError(
                f"Sequence {dataset_key}/{sequence_key} must provide 'intrinsics_npy' or 'intrinsics' (fx,fy,cx,cy)."
            )
        wrapped.append((ConfidenceDataset(cfg), SequenceMeta(dataset_key=dataset_key, sequence_key=sequence_key)))

    multi_ds = MultiSequenceConfidenceDataset(wrapped)

    weights = MultiDatasetSequenceBatchSampler.parse_dataset_weights(args.dataset_weights)
    total_len = len(multi_ds)
    default_batches = max(1, total_len // max(1, int(args.batch_size)))
    num_batches = int(args.batches_per_epoch) if args.batches_per_epoch is not None else default_batches

    sampler = MultiDatasetSequenceBatchSampler(
        dataset=multi_ds,
        batch_size=int(args.batch_size),
        num_batches=num_batches,
        dataset_weights=weights,
        seed=int(args.seed),
    )

    stereo_keys = [k.strip() for k in str(args.stereo_datasets).split(",") if k.strip()]
    args.dataset_keys = list(multi_ds.dataset_keys)
    args.stereo_dataset_ids = [args.dataset_keys.index(k) for k in stereo_keys if k in args.dataset_keys]

    return multi_ds, sampler


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    batch_sampler = None
    if args.manifest:
        dataset, batch_sampler = create_multi_dataset_and_sampler(args)
        loader = DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            num_workers=args.num_workers,
            pin_memory=True,
        )
    else:
        dataset = create_dataset(args)
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=True,
        )

    model = ConfidenceNet(ConfidenceNetConfig(in_channels=10)).to(device)

    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    amp_device = "cuda" if device.type == "cuda" else "cpu"
    amp_enabled = args.precision != "fp32" and amp_device == "cuda"
    scaler = torch.amp.GradScaler(amp_device, enabled=amp_enabled)

    if args.ckpt and args.ckpt.exists():
        with torch.serialization.safe_globals([ConfidenceNetConfig]):
            ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optim.load_state_dict(ckpt["optim"])
        scaler.load_state_dict(ckpt["scaler"])
        print(f"Resumed from {args.ckpt}")

    args.save_dir.mkdir(parents=True, exist_ok=True)

    dtype_map = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
    amp_dtype = dtype_map[args.precision]

    global_step = 0
    for epoch in range(args.epochs):
        if batch_sampler is not None:
            batch_sampler.set_epoch(epoch)
        model.train()
        for batch_idx, batch in enumerate(loader):
            batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}

            with torch.amp.autocast(device_type=amp_device, enabled=amp_enabled, dtype=amp_dtype):
                losses = forward_loss(batch, model, args)
                total = losses["total"]

            optim.zero_grad(set_to_none=True)
            scaler.scale(total).backward()
            scaler.step(optim)
            scaler.update()

            if global_step % args.log_interval == 0:
                msg = (
                    f"epoch {epoch} step {global_step} "
                    f"total {losses['total'].item():.4f} "
                    f"d {losses['depth'].item():.4f} "
                    f"s {losses['stereo'].item():.4f} "
                    f"c {losses['covis'].item():.4f} "
                    f"eu {losses['eu'].item():.4f} "
                    f"sm {losses['smooth'].item():.4f} "
                    f"pr {losses['prior'].item():.4f}"
                )
                print(msg)
            global_step += 1

        # checkpoint per epoch
        ckpt_path = args.save_dir / f"confnet_epoch{epoch:03d}.pt"
        torch.save(
            {
                "model": model.state_dict(),
                "optim": optim.state_dict(),
                "scaler": scaler.state_dict(),
                "epoch": epoch,
                "global_step": global_step,
                "config": model.cfg,
            },
            ckpt_path,
        )
        print(f"Saved checkpoint to {ckpt_path}")


if __name__ == "__main__":
    main()
