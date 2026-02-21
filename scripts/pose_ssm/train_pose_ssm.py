"""Train PoseSSM (Mamba RGB-D pose estimator)."""

from __future__ import annotations

import argparse
import json
import math
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from confidence.config_io import load_config
from pose_ssm.checkpoint_io import (
    load_pose_checkpoint,
    save_pose_checkpoint,
)
from torch.utils.data import DataLoader

from pose_ssm import (
    MambaRGBDPose,
    MambaRGBDPoseConfig,
    PoseCheckpointMetadata,
    PoseLossConfig,
    PosePairDataset,
    PosePairDatasetConfig,
    compute_pose_losses,
)

_DEFAULTS = {
    "manifest": None,
    "val_manifest": None,
    "save_dir": Path("checkpoints/pose_ssm"),
    "resume": None,
    "epochs": 20,
    "warmup_epochs": 5,
    "batch_size": 8,
    "num_workers": 4,
    "lr": 2e-4,
    "weight_decay": 1e-4,
    "device": "cuda",
    "precision": "bf16",
    "seed": 0,
    "lambda_trans": 1.0,
    "lambda_rot": 2.0,
    "lambda_warp": 2.0,
    "lambda_feat": 1.0,
    "lambda_photo": 0.0,
    "lambda_pose_nll": 1.0,
    "translation_scale": 10.0,
    "huber_delta": 1.0,
    "min_depth": 1e-4,
    "occlusion_tol": 0.01,
    "tukey_c": 4.685,
    "pose_nu": 3.0,
    "pose_eps": 1e-2,
    "pose_v_min": 2.0 * math.log(0.05),
    "pose_v_max": 2.0 * math.log(2.0),
    "pose_tau": 0.25,
    "pose_t_quantile": 1.637744,
    "d_model": 128,
    "d_state": 16,
    "d_conv": 4,
    "expand": 2,
    "invdepth_scale": 10.0,
    "invdepth_max": 10.0,
    "use_coord_channels": True,
}


def _parse_bool(value: str) -> bool:
    text = str(value).strip().lower()
    if text in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value!r}")


def _merge_strict_defaults(overrides: Dict[str, Any]) -> Dict[str, Any]:
    unknown = sorted(set(overrides) - set(_DEFAULTS))
    if unknown:
        raise SystemExit(f"Unknown config keys: {', '.join(unknown)}")
    merged = dict(_DEFAULTS)
    merged.update(overrides)
    return merged


def parse_args() -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path)
    pre_args, _ = pre.parse_known_args()
    defaults = _merge_strict_defaults(load_config(pre_args.config))

    p = argparse.ArgumentParser(description="Train PoseSSM.")
    p.add_argument("--config", type=Path)
    p.add_argument("--manifest", type=Path, required=defaults["manifest"] is None)
    p.add_argument("--val-manifest", type=Path)
    p.add_argument("--save-dir", type=Path)
    p.add_argument("--resume", type=Path)
    p.add_argument("--epochs", type=int)
    p.add_argument("--warmup-epochs", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--num-workers", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--weight-decay", type=float)
    p.add_argument("--device", type=str)
    p.add_argument("--precision", choices=["fp32", "bf16", "fp16"])
    p.add_argument("--seed", type=int)
    p.add_argument("--lambda-trans", type=float)
    p.add_argument("--lambda-rot", type=float)
    p.add_argument("--lambda-warp", type=float)
    p.add_argument("--lambda-feat", type=float)
    p.add_argument("--lambda-photo", type=float)
    p.add_argument("--lambda-pose-nll", type=float)
    p.add_argument("--translation-scale", type=float)
    p.add_argument("--huber-delta", type=float)
    p.add_argument("--min-depth", type=float)
    p.add_argument("--occlusion-tol", type=float)
    p.add_argument("--tukey-c", type=float)
    p.add_argument("--pose-nu", type=float)
    p.add_argument("--pose-eps", type=float)
    p.add_argument("--pose-v-min", type=float)
    p.add_argument("--pose-v-max", type=float)
    p.add_argument("--pose-tau", type=float)
    p.add_argument("--pose-t-quantile", type=float)
    p.add_argument("--d-model", type=int)
    p.add_argument("--d-state", type=int)
    p.add_argument("--d-conv", type=int)
    p.add_argument("--expand", type=int)
    p.add_argument("--invdepth-scale", type=float)
    p.add_argument("--invdepth-max", type=float)
    p.add_argument("--use-coord-channels", type=_parse_bool)
    p.set_defaults(**defaults)
    args = p.parse_args()
    if args.manifest is None:
        raise SystemExit("manifest is required")
    if not bool(args.use_coord_channels):
        raise SystemExit(
            "PoseSSM requires coordinate channels for rotation-vs-translation disambiguation."
        )
    return args


def _make_model_cfg(args: argparse.Namespace) -> MambaRGBDPoseConfig:
    return MambaRGBDPoseConfig(
        d_model=int(args.d_model),
        d_state=int(args.d_state),
        d_conv=int(args.d_conv),
        expand=int(args.expand),
        invdepth_scale=float(args.invdepth_scale),
        invdepth_max=float(args.invdepth_max),
        use_coord_channels=bool(args.use_coord_channels),
        pose_v_min=float(args.pose_v_min),
        pose_v_max=float(args.pose_v_max),
        pose_eps=float(args.pose_eps),
        pose_tau=float(args.pose_tau),
        pose_t_quantile=float(args.pose_t_quantile),
    )


def _resolve_cuda_device(device_arg: str) -> torch.device:
    device = torch.device(device_arg)
    if device.type != "cuda":
        raise SystemExit(
            "PoseSSM training requires CUDA for production performance. "
            f"Got --device={device_arg!r}."
        )
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required but not available in this environment.")
    return device


def _make_loss_cfg(args: argparse.Namespace, mode: str) -> PoseLossConfig:
    warp_weight = float(args.lambda_warp)
    if mode == "short_clip_warmup":
        warp_weight *= 0.5
    return PoseLossConfig(
        lambda_trans=float(args.lambda_trans),
        lambda_rot=float(args.lambda_rot),
        lambda_warp=warp_weight,
        lambda_feat=float(args.lambda_feat),
        lambda_photo=float(args.lambda_photo),
        lambda_pose_nll=float(args.lambda_pose_nll),
        translation_scale=float(args.translation_scale),
        huber_delta=float(args.huber_delta),
        min_depth=float(args.min_depth),
        occlusion_tol=float(args.occlusion_tol),
        tukey_c=float(args.tukey_c),
        pose_nu=float(args.pose_nu),
        pose_eps=float(args.pose_eps),
        pose_v_min=float(args.pose_v_min),
        pose_v_max=float(args.pose_v_max),
    )


def _run_epoch(
    *,
    model: MambaRGBDPose,
    loader: DataLoader,
    optimizer: Optional[torch.optim.Optimizer],
    loss_cfg: PoseLossConfig,
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
    train: bool,
) -> Dict[str, float]:
    if train:
        model.train()
    else:
        model.eval()

    totals = {
        "total": 0.0,
        "trans": 0.0,
        "rot": 0.0,
        "warp": 0.0,
        "feat_warp": 0.0,
        "photo": 0.0,
        "pose_nll": 0.0,
    }
    count = 0
    autocast_ctx = (
        torch.autocast(device_type=device.type, dtype=amp_dtype)
        if (amp_dtype is not None and device.type == "cuda")
        else nullcontext()
    )

    for batch in loader:
        batch = {
            k: (v.to(device) if isinstance(v, torch.Tensor) else v)
            for k, v in batch.items()
        }

        with torch.set_grad_enabled(train):
            with autocast_ctx:
                pred = model(
                    batch["rgb_prev"],
                    batch["invdepth_prev"].unsqueeze(1),
                    batch["rgb_curr"],
                    batch["invdepth_curr"].unsqueeze(1),
                )
                losses = compute_pose_losses(
                    pred_pose_rel=pred.pose_rel,
                    pred_pose_mu=pred.pose_mu,
                    pred_pose_logvar=pred.pose_logvar,
                    target_pose_rel=batch["pose_prev_to_curr"],
                    rho_prev=batch["invdepth_prev"].unsqueeze(1),
                    rho_curr=batch["invdepth_curr"].unsqueeze(1),
                    K=batch["K"],
                    warp_teacher=batch["r_warp_teacher"],
                    cfg=loss_cfg,
                    rgb_prev=batch["rgb_prev"],
                    rgb_curr=batch["rgb_curr"],
                )

            if train and optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                losses["total"].backward()
                optimizer.step()

        for key in totals:
            totals[key] += float(losses[key].detach().cpu().item())
        count += 1

    if count == 0:
        raise RuntimeError("No batches were produced from the pose dataset.")
    return {k: v / float(count) for k, v in totals.items()}


def main() -> None:
    args = parse_args()
    torch.manual_seed(int(args.seed))
    device = _resolve_cuda_device(args.device)

    train_ds = PosePairDataset(
        PosePairDatasetConfig(manifest=Path(args.manifest), require_warp_teacher=True)
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=int(args.batch_size),
        shuffle=True,
        num_workers=int(args.num_workers),
        pin_memory=True,
        drop_last=True,
    )

    val_loader = None
    if args.val_manifest:
        val_ds = PosePairDataset(
            PosePairDatasetConfig(manifest=Path(args.val_manifest), require_warp_teacher=True)
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=int(args.batch_size),
            shuffle=False,
            num_workers=int(args.num_workers),
            pin_memory=True,
            drop_last=False,
        )

    model_cfg = _make_model_cfg(args)
    model = MambaRGBDPose(model_cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
    )

    start_epoch = 0
    if args.resume is not None and Path(args.resume).exists():
        ckpt = load_pose_checkpoint(Path(args.resume), require_optimizer=True)
        model.load_state_dict(ckpt["model"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = int(ckpt.get("epoch", -1)) + 1

    dtype_map = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}
    amp_dtype = dtype_map[str(args.precision)]

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(start_epoch, int(args.epochs)):
        mode = "short_clip_warmup" if epoch < int(args.warmup_epochs) else "long_clip_stability"
        loss_cfg = _make_loss_cfg(args, mode)

        train_metrics = _run_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            loss_cfg=loss_cfg,
            device=device,
            amp_dtype=amp_dtype,
            train=True,
        )
        msg = (
            f"epoch={epoch:03d} mode={mode} "
            f"train_total={train_metrics['total']:.5f} "
            f"train_trans={train_metrics['trans']:.5f} "
            f"train_rot={train_metrics['rot']:.5f} "
            f"train_warp={train_metrics['warp']:.5f} "
            f"train_pose_nll={train_metrics['pose_nll']:.5f}"
        )

        if val_loader is not None:
            val_metrics = _run_epoch(
                model=model,
                loader=val_loader,
                optimizer=None,
                loss_cfg=loss_cfg,
                device=device,
                amp_dtype=amp_dtype,
                train=False,
            )
            msg += (
                f" val_total={val_metrics['total']:.5f} "
                f"val_trans={val_metrics['trans']:.5f} "
                f"val_rot={val_metrics['rot']:.5f} "
                f"val_warp={val_metrics['warp']:.5f} "
                f"val_pose_nll={val_metrics['pose_nll']:.5f}"
            )
        print(msg)

        checkpoint_path = save_dir / f"pose_ssm_epoch{epoch:03d}.pt"
        save_pose_checkpoint(
            checkpoint_path,
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            config=dict(vars(model_cfg)),
            metadata=dict(vars(PoseCheckpointMetadata())),
        )

        (save_dir / "last_train_metrics.json").write_text(
            json.dumps({"epoch": epoch, "mode": mode, "metrics": train_metrics}, indent=2)
        )


if __name__ == "__main__":
    main()
