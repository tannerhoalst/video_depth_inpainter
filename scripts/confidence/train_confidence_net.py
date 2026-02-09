"""Train ConfidenceNet with precomputed DepthPro features and labels.

Requirements (run the precompute steps first):
- DepthPro inverse depth (or depth) per frame
- Confidence labels (c_depth, c_covis, e_u)
- m_gt masks (optional; derived from GT depth in preprocessing)
- m_covis_prev masks (optional; defaults to ones)
- poses.npy for relative pose supervision (RGB-D pose branch)

See docs/confidence_todo.md (Phase 7) for loss definitions.
"""

from __future__ import annotations

import argparse
import json
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from confidence.config_io import load_config
from confidence.data.multi_sampler import (
    MultiDatasetSequenceBatchSampler,
    MultiSequenceConfidenceDataset,
    SequenceMeta,
)
from confidence.dataset_confidence import ConfidenceDataset, ConfidenceDatasetConfig
from confidence.manifest_schema import load_manifest_sequences
from confidence.network.confidence_net import ConfidenceNet, ConfidenceNetConfig
from confidence.network.mamba_rgbd_pose import MambaRGBDPoseConfig
from confidence.utils.appearance_augment import AppearanceAugmentConfig, ConfidenceAppearanceAugment
from confidence.utils.u_scale import parse_u_scale_spec, resolve_u_scale
from torch.utils.data import DataLoader
from tqdm import tqdm

# ----------------- losses ----------------- #


def _apply_config_defaults(parser: argparse.ArgumentParser, defaults: Dict[str, object]) -> None:
    if not defaults:
        return
    valid = {action.dest for action in parser._actions}
    unknown = sorted(set(defaults) - valid)
    if unknown:
        raise SystemExit(f"Unknown config keys: {', '.join(unknown)}")
    parser.set_defaults(**defaults)


def masked_l1(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.float()
    if target.dim() == 3:
        target = target.unsqueeze(1)
    if mask.dim() == 3:
        mask = mask.unsqueeze(1)
    denom = mask.sum().clamp_min(1.0)
    return (mask * (pred - target).abs()).sum() / denom


def masked_bce(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    mask = mask.float()
    if mask.dim() == 3:
        mask = mask.unsqueeze(1)
    if target.dim() == 3:
        target = target.unsqueeze(1)
    pred = torch.clamp(pred, eps, 1.0 - eps)
    loss = F.binary_cross_entropy(pred, target, reduction="none")
    denom = mask.sum().clamp_min(1.0)
    return (mask * loss).sum() / denom


def weighted_covis_bce(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    m_covis_prev: torch.Tensor,
    d_covis: torch.Tensor,
    w_pos: float,
    lambda_bnd: float,
    sigma_bnd: float,
    eps: float = 1e-6,
) -> torch.Tensor:
    mask = mask.float()
    if mask.dim() == 3:
        mask = mask.unsqueeze(1)
    if target.dim() == 3:
        target = target.unsqueeze(1)
    if m_covis_prev.dim() == 3:
        m_covis_prev = m_covis_prev.unsqueeze(1)
    if d_covis.dim() == 3:
        d_covis = d_covis.unsqueeze(1)

    m_occ = 1.0 - m_covis_prev.float()
    w_class = 1.0 + (float(w_pos) - 1.0) * m_occ
    sigma = max(float(sigma_bnd), 1e-6)
    w_bnd = 1.0 + float(lambda_bnd) * torch.exp(-d_covis.float() / sigma)
    weight = w_class * w_bnd

    pred = torch.clamp(pred, eps, 1.0 - eps)
    loss = F.binary_cross_entropy(pred, target, reduction="none")
    denom = (mask * weight).sum().clamp_min(1.0)
    return (mask * weight * loss).sum() / denom


def masked_huber(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, delta: float = 1.0
) -> torch.Tensor:
    mask = mask.float()
    if target.dim() == 3:
        target = target.unsqueeze(1)
    if mask.dim() == 3:
        mask = mask.unsqueeze(1)
    diff = pred - target
    abs_diff = diff.abs()
    quad = torch.minimum(abs_diff, torch.tensor(delta, device=pred.device))
    lin = abs_diff - quad
    loss = 0.5 * quad * quad + delta * lin
    denom = mask.sum().clamp_min(1.0)
    return (mask * loss).sum() / denom


def edge_aware_smoothness(
    pred: torch.Tensor, guide_g: torch.Tensor, alpha: float = 10.0
) -> torch.Tensor:
    """pred: Bx1xHxW, guide_g: Bx1xHxW gradient magnitude of Y."""
    gx = pred[..., :, :, 1:] - pred[..., :, :, :-1]
    gy = pred[..., :, 1:, :] - pred[..., :, :-1, :]
    gx = F.pad(gx, (0, 1, 0, 0))
    gy = F.pad(gy, (0, 0, 0, 1))
    weight = torch.exp(-alpha * guide_g)
    loss = (weight * gx.abs()).mean() + (weight * gy.abs()).mean()
    return loss


def spatial_grad_norm(pred: torch.Tensor) -> torch.Tensor:
    """Mean gradient magnitude of a confidence map."""
    gx = pred[..., :, 1:] - pred[..., :, :-1]
    gy = pred[..., 1:, :] - pred[..., :-1, :]
    gx = F.pad(gx, (0, 1, 0, 0))
    gy = F.pad(gy, (0, 0, 0, 1))
    grad = torch.sqrt(gx * gx + gy * gy + 1e-12)
    return grad.mean()


def prior_reg(
    pred: torch.Tensor, target_val: float, mask: torch.Tensor, weight_map: torch.Tensor
) -> torch.Tensor:
    mask = mask.float()
    if mask.dim() == 3:
        mask = mask.unsqueeze(1)
    if weight_map.dim() == 3:
        weight_map = weight_map.unsqueeze(1)
    denom = mask.sum().clamp_min(1.0)
    return (mask * weight_map * (pred - target_val).abs()).sum() / denom


def prior_anneal_weight(epoch: int, anneal_epochs: int) -> float:
    if anneal_epochs <= 0:
        return 1.0
    if anneal_epochs == 1:
        return 0.0
    progress = min(1.0, float(epoch) / float(max(1, anneal_epochs - 1)))
    return max(0.0, 1.0 - progress)


# ----------------- training step ----------------- #


def forward_loss(
    batch: Dict[str, torch.Tensor],
    model: ConfidenceNet,
    args: argparse.Namespace,
    prior_weight: float,
) -> Dict[str, torch.Tensor]:
    feats = batch["features"]
    out = model(feats)

    m_gt = batch["m_gt"]

    # luminance gradient for edge-aware smoothness (center frame)
    center_rgb = batch["rgb_seq"][:, 1]  # Bx3xHxW
    guide_Y = (
        0.299 * center_rgb[:, 0] + 0.587 * center_rgb[:, 1] + 0.114 * center_rgb[:, 2]
    )  # BxHxW
    guide_gx = guide_Y[..., :, 1:] - guide_Y[..., :, :-1]
    guide_gy = guide_Y[..., 1:, :] - guide_Y[..., :-1, :]
    guide_gx = F.pad(guide_gx, (0, 1, 0, 0))
    guide_gy = F.pad(guide_gy, (0, 0, 0, 1))
    guide_g = torch.sqrt(guide_gx.pow(2) + guide_gy.pow(2) + 1e-12).unsqueeze(1)  # Bx1xHxW

    labels_covis = batch["labels_c_covis"]
    labels_b_covis = batch["labels_b_covis"]
    labels_covis_dist = batch["labels_covis_dist"]
    labels_depth = batch["labels_c_depth"]

    if args.depth_loss == "bce":
        loss_depth = masked_bce(out["c_depth"], labels_depth, m_gt)
    elif args.depth_loss == "huber":
        loss_depth = masked_huber(out["c_depth"], labels_depth, m_gt, delta=args.depth_huber_delta)
    else:
        loss_depth = masked_l1(out["c_depth"], labels_depth, m_gt)

    loss_covis = weighted_covis_bce(
        out["c_covis"],
        labels_covis,
        m_gt,
        batch["m_covis_prev"],
        labels_covis_dist,
        w_pos=args.w_pos,
        lambda_bnd=args.lambda_bnd,
        sigma_bnd=args.sigma_bnd,
    )
    loss_boundary = masked_bce(out["b_covis"], labels_b_covis, m_gt)
    labels_eu = batch["labels_e_u"]
    pred_eu = out["e_u"]
    target_eu = torch.log(labels_eu + args.eu_log_eps)
    loss_eu = masked_huber(pred_eu, target_eu, m_gt, delta=1.0)

    rgb_prev = batch["rgb_seq"][:, 0]
    rgb_curr = batch["rgb_seq"][:, 1]
    inv_prev = batch["invdepth_seq"][:, 0].unsqueeze(1)
    inv_curr = batch["invdepth_seq"][:, 1].unsqueeze(1)
    pred_pose = model.predict_pose(rgb_prev, inv_prev, rgb_curr, inv_curr)
    target_pose = batch["pose_prev_to_curr"]
    loss_pose_t = F.smooth_l1_loss(
        pred_pose[:, :3],
        target_pose[:, :3],
        reduction="mean",
    )
    loss_pose_r = F.smooth_l1_loss(
        pred_pose[:, 3:],
        target_pose[:, 3:],
        reduction="mean",
    )
    loss_pose = loss_pose_t + float(args.pose_rot_weight) * loss_pose_r

    loss_smooth = edge_aware_smoothness(
        out["c_depth"], guide_g, alpha=args.alpha_smooth
    ) + edge_aware_smoothness(out["c_covis"], guide_g, alpha=args.alpha_smooth)

    loss_prior = prior_reg(out["c_depth"], args.p0_depth, m_gt, torch.ones_like(m_gt))

    total = (
        loss_depth
        + args.lambda_covis * loss_covis
        + args.lambda_boundary * loss_boundary
        + args.lambda_eu * loss_eu
        + args.lambda_pose * loss_pose
        + args.lambda_smooth * loss_smooth
        + (args.lambda_prior * prior_weight) * loss_prior
    )
    with torch.no_grad():
        grad_norm_depth = spatial_grad_norm(out["c_depth"].detach())

    return {
        "total": total,
        "depth": loss_depth,
        "covis": loss_covis,
        "eu": loss_eu,
        "pose": loss_pose,
        "boundary": loss_boundary,
        "smooth": loss_smooth,
        "prior": loss_prior,
        "grad_norm_depth": grad_norm_depth,
    }


# ----------------- main ----------------- #


def parse_args() -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, help="Optional YAML/JSON config.")
    pre_args, _ = pre.parse_known_args()
    defaults = load_config(pre_args.config)

    p = argparse.ArgumentParser(description="Train ConfidenceNet.")
    p.add_argument("--config", type=Path, help="Optional YAML/JSON config.")
    p.add_argument(
        "--manifest", type=Path, help="JSON manifest for multi-sequence/multi-dataset training."
    )
    p.add_argument("--rgb-dir", type=Path)
    p.add_argument("--depthpro-dir", type=Path)
    p.add_argument("--labels-dir", type=Path)
    p.add_argument("--invdepth-dir", type=Path)
    p.add_argument("--mgt-dir", type=Path)
    p.add_argument("--mcovis-dir", type=Path)
    p.add_argument("--poses-npy", type=Path)
    p.add_argument("--intrinsics-npy", type=Path)
    p.add_argument("--fx", type=float)
    p.add_argument("--fy", type=float)
    p.add_argument("--cx", type=float)
    p.add_argument("--cy", type=float)
    p.add_argument("--baseline", type=float)
    p.add_argument(
        "--sigma-rho", type=Path, help="Optional explicit sigma_rho path; otherwise meta lookup."
    )
    p.add_argument(
        "--u-scale-path", type=Path, help="Optional u_scale path (overrides labels/meta)."
    )
    p.add_argument(
        "--u-scale", type=float, help="Optional fixed u_scale value (overrides labels/meta)."
    )
    p.add_argument("--rho-scale", type=float, default=2.0)
    p.add_argument("--lowres-factor", type=float, default=1.0)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument(
        "--batches-per-epoch", type=int, help="When using --manifest, number of batches per epoch."
    )
    p.add_argument(
        "--dataset-weights",
        type=str,
        help="When using --manifest, dataset sampling weights: 'hypersim=1.0'.",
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
    p.add_argument("--depth-loss", choices=["bce", "huber", "l1"], default="bce")
    p.add_argument("--depth-huber-delta", type=float, default=1.0)
    p.add_argument("--eu-log-eps", type=float, default=1e-3, help="Epsilon for log(E_u + eps).")
    p.add_argument("--lambda-covis", type=float, default=1.0)
    p.add_argument("--lambda-boundary", type=float, default=0.25)
    p.add_argument("--lambda-eu", type=float, default=1.0)
    p.add_argument("--lambda-pose", type=float, default=1.0)
    p.add_argument("--lambda-smooth", type=float, default=0.02)
    p.add_argument("--lambda-prior", type=float, default=0.01)
    p.add_argument("--pose-rot-weight", type=float, default=2.0)
    p.add_argument("--w-pos", type=float, default=3.0)
    p.add_argument("--lambda-bnd", type=float, default=2.0)
    p.add_argument("--sigma-bnd", type=float, default=4.0)
    p.add_argument("--prior-anneal-epochs", type=int)
    p.add_argument("--ckpt", type=Path, help="Resume from checkpoint.")
    p.add_argument("--augment", action="store_true", help="Enable RGB appearance augmentations.")
    p.add_argument(
        "--augment-config",
        type=Path,
        help="Optional JSON file to override AppearanceAugmentConfig fields.",
    )
    _apply_config_defaults(p, defaults)
    return p.parse_args()


def _build_appearance_augment(args: argparse.Namespace) -> Optional[ConfidenceAppearanceAugment]:
    if not args.augment and args.augment_config is None:
        return None
    cfg = AppearanceAugmentConfig()
    if args.augment_config is not None:
        data = json.loads(args.augment_config.read_text())
        cfg = AppearanceAugmentConfig(**data)
    return ConfidenceAppearanceAugment(cfg)


def _load_confidence_state_dict(
    model: ConfidenceNet,
    state_dict: Dict[str, torch.Tensor],
) -> None:
    result = model.load_state_dict(state_dict, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(
            "Confidence checkpoint/model mismatch: "
            f"missing={result.missing_keys[:8]}, unexpected={result.unexpected_keys[:8]}"
        )


def _validate_single_dataset_args(args: argparse.Namespace) -> None:
    missing = []
    for name in ("rgb_dir", "depthpro_dir", "labels_dir", "baseline"):
        if getattr(args, name) is None:
            missing.append("--" + name.replace("_", "-"))
    if args.poses_npy is None:
        inferred = args.rgb_dir.parent / "poses.npy" if args.rgb_dir is not None else None
        if inferred is None or not inferred.exists():
            missing.append("--poses-npy (or <rgb-dir>/../poses.npy)")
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

    u_scale_value, u_scale_path = resolve_u_scale(args.u_scale, args.u_scale_path)
    cfg = ConfidenceDatasetConfig(
        rgb_dir=args.rgb_dir,
        depthpro_dir=args.depthpro_dir,
        labels_dir=args.labels_dir,
        baseline=args.baseline,
        intrinsics=intrinsics,
        intrinsics_path=args.intrinsics_npy,
        invdepth_dir=args.invdepth_dir,
        mgt_dir=args.mgt_dir,
        mcovis_dir=args.mcovis_dir,
        prefix="mono",
        rho_scale=args.rho_scale,
        lowres_factor=args.lowres_factor,
        include_rgb_seq=True,
        include_inv_seq=True,
        sigma_rho_path=args.sigma_rho,
        u_scale_path=u_scale_path,
        u_scale_value=u_scale_value,
        appearance_augment=appearance_augment,
        poses_path=args.poses_npy,
        include_pose_labels=True,
    )
    return ConfidenceDataset(cfg)


def _load_manifest_sequences(path: Path) -> List[dict]:
    return load_manifest_sequences(path)


def _require_manifest_str(
    entry: Dict[str, Any],
    key: str,
    *,
    dataset_key: str,
    sequence_key: str,
) -> str:
    raw = entry.get(key)
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(
            f"Sequence {dataset_key}/{sequence_key} is missing required manifest field '{key}'."
        )
    return raw.strip()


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
    override_u_scale_value, override_u_scale_path = resolve_u_scale(args.u_scale, args.u_scale_path)
    for s in sequences:
        dataset_key = str(s.get("dataset", "dataset"))
        sequence_key = str(s.get("name") or s.get("env") or s.get("sequence") or "seq")
        prefix = _require_manifest_str(
            s,
            "prefix",
            dataset_key=dataset_key,
            sequence_key=sequence_key,
        )
        if override_u_scale_value is not None or override_u_scale_path is not None:
            u_scale_value, u_scale_path = override_u_scale_value, override_u_scale_path
        else:
            u_scale_value, u_scale_path = parse_u_scale_spec(s.get("u_scale"))
            u_scale_value, u_scale_path = resolve_u_scale(u_scale_value, u_scale_path)
        sigma_rho_raw = s.get("sigma_rho")
        if not isinstance(sigma_rho_raw, str) or not sigma_rho_raw.strip():
            raise ValueError(
                f"Sequence {dataset_key}/{sequence_key} is missing required manifest field "
                "'sigma_rho'. Inferred sigma_rho path fallback is disabled."
            )
        sigma_rho_path = Path(sigma_rho_raw.strip())
        if not sigma_rho_path.exists():
            raise FileNotFoundError(
                f"Sequence {dataset_key}/{sequence_key} has non-existent sigma_rho path: "
                f"{sigma_rho_path}"
            )

        cfg = ConfidenceDatasetConfig(
            rgb_dir=Path(s["rgb_dir"]),
            depthpro_dir=Path(s["depthpro_dir"]),
            labels_dir=Path(s["labels_dir"]),
            baseline=float(s["baseline"]),
            intrinsics_path=Path(s["intrinsics_npy"]) if s.get("intrinsics_npy") else None,
            intrinsics=tuple(s["intrinsics"]) if s.get("intrinsics") else None,
            invdepth_dir=Path(s["invdepth_dir"]) if s.get("invdepth_dir") else None,
            mgt_dir=Path(s["mgt_dir"]) if s.get("mgt_dir") else None,
            mcovis_dir=Path(s["mcovis_dir"]) if s.get("mcovis_dir") else None,
            prefix=prefix,
            rho_scale=float(s.get("rho_scale", args.rho_scale)),
            lowres_factor=float(s.get("lowres_factor", 1.0)),
            include_rgb_seq=True,
            include_inv_seq=True,
            sigma_rho_path=sigma_rho_path,
            delta_u_tol=float(s["delta_u_tol"]) if s.get("delta_u_tol") is not None else None,
            u_scale_path=u_scale_path,
            u_scale_value=u_scale_value,
            appearance_augment=appearance_augment,
            poses_path=(
                Path(s["poses_npy"])
                if s.get("poses_npy")
                else (Path(s["rgb_dir"]).parent / "poses.npy")
            ),
            include_pose_labels=True,
        )
        if cfg.intrinsics_path is None and cfg.intrinsics is None:
            raise ValueError(
                f"Sequence {dataset_key}/{sequence_key} must provide "
                "'intrinsics_npy' or 'intrinsics' (fx,fy,cx,cy)."
            )
        wrapped.append(
            (
                ConfidenceDataset(cfg),
                SequenceMeta(dataset_key=dataset_key, sequence_key=sequence_key),
            )
        )

    multi_ds = MultiSequenceConfidenceDataset(wrapped)

    weights = MultiDatasetSequenceBatchSampler.parse_dataset_weights(args.dataset_weights)
    total_len = len(multi_ds)
    default_batches = max(1, total_len // max(1, int(args.batch_size)))
    num_batches = (
        int(args.batches_per_epoch) if args.batches_per_epoch is not None else default_batches
    )

    sampler = MultiDatasetSequenceBatchSampler(
        dataset=multi_ds,
        batch_size=int(args.batch_size),
        num_batches=num_batches,
        dataset_weights=weights,
        seed=int(args.seed),
    )

    args.dataset_keys = list(multi_ds.dataset_keys)

    return multi_ds, sampler


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if args.prior_anneal_epochs is None:
        args.prior_anneal_epochs = int(args.epochs)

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
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    if args.ckpt and args.ckpt.exists():
        with torch.serialization.safe_globals([ConfidenceNetConfig, MambaRGBDPoseConfig]):
            ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
        _load_confidence_state_dict(model, ckpt["model"])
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
        prior_weight = prior_anneal_weight(epoch, int(args.prior_anneal_epochs))
        model.train()
        epoch_desc = f"Epoch {epoch + 1}/{args.epochs}"
        progress = tqdm(loader, desc=epoch_desc, unit="batch", dynamic_ncols=True)
        for batch_idx, batch in enumerate(progress):
            batch = {
                k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()
            }

            autocast_ctx = (
                torch.autocast(device_type=amp_device, enabled=True, dtype=amp_dtype)
                if amp_enabled
                else nullcontext()
            )
            with autocast_ctx:
                losses = forward_loss(batch, model, args, prior_weight=prior_weight)
                total = losses["total"]

            optim.zero_grad(set_to_none=True)
            scaler.scale(total).backward()
            scaler.step(optim)
            scaler.update()

            if global_step % args.log_interval == 0:
                progress.set_postfix(
                    total=f"{losses['total'].item():.4f}",
                    d=f"{losses['depth'].item():.4f}",
                    c=f"{losses['covis'].item():.4f}",
                    b=f"{losses['boundary'].item():.4f}",
                    eu=f"{losses['eu'].item():.4f}",
                    ps=f"{losses['pose'].item():.4f}",
                    sm=f"{losses['smooth'].item():.4f}",
                    pr=f"{losses['prior'].item():.4f}",
                    gn=f"{losses['grad_norm_depth'].item():.4f}",
                )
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
                "train_args": vars(args),
            },
            ckpt_path,
        )
        print(f"Saved checkpoint to {ckpt_path}")


if __name__ == "__main__":
    main()
