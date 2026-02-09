"""Evaluate PoseSSM translation/rotation errors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import torch
from pose_ssm.checkpoint_io import load_pose_checkpoint, resolve_pose_model_config
from tqdm import tqdm

from pose_ssm import MambaRGBDPose, PosePairDataset, PosePairDatasetConfig


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate PoseSSM.")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--out", type=Path, default=Path("reports/pose_ssm/eval_pose_ssm.json"))
    return p.parse_args()


def _resolve_cuda_device(device_arg: str) -> torch.device:
    device = torch.device(device_arg)
    if device.type != "cuda":
        raise SystemExit(
            "PoseSSM evaluation requires CUDA for production performance. "
            f"Got --device={device_arg!r}."
        )
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required but not available in this environment.")
    return device


def _load_model(path: Path, device: torch.device) -> MambaRGBDPose:
    ckpt = load_pose_checkpoint(path, require_optimizer=False)
    cfg = resolve_pose_model_config(ckpt)
    model = MambaRGBDPose(cfg).to(device)
    load_result = model.load_state_dict(ckpt["model"], strict=True)
    if load_result.missing_keys or load_result.unexpected_keys:
        raise RuntimeError(
            "Pose checkpoint/model mismatch: "
            f"missing={load_result.missing_keys[:8]}, "
            f"unexpected={load_result.unexpected_keys[:8]}"
        )
    model.eval()
    return model


def main() -> None:
    args = parse_args()
    device = _resolve_cuda_device(args.device)

    ds = PosePairDataset(PosePairDatasetConfig(manifest=args.manifest, require_warp_teacher=False))
    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=True,
        drop_last=False,
    )
    model = _load_model(args.ckpt, device)

    totals: Dict[str, float] = {
        "trans_abs_sum": 0.0,
        "trans_sq_sum": 0.0,
        "rot_abs_sum": 0.0,
        "rot_sq_sum": 0.0,
        "n": 0.0,
    }

    with torch.inference_mode():
        for batch in tqdm(loader, desc="Eval pose_ssm"):
            rgb_prev = batch["rgb_prev"].to(device)
            rgb_curr = batch["rgb_curr"].to(device)
            inv_prev = batch["invdepth_prev"].to(device).unsqueeze(1)
            inv_curr = batch["invdepth_curr"].to(device).unsqueeze(1)
            target = batch["pose_prev_to_curr"].to(device)
            pred = model(rgb_prev, inv_prev, rgb_curr, inv_curr)

            trans_err = (pred[:, :3] - target[:, :3]).norm(dim=-1)
            rot_err = (pred[:, 3:] - target[:, 3:]).norm(dim=-1)

            totals["trans_abs_sum"] += float(trans_err.sum().item())
            totals["trans_sq_sum"] += float((trans_err * trans_err).sum().item())
            totals["rot_abs_sum"] += float(rot_err.sum().item())
            totals["rot_sq_sum"] += float((rot_err * rot_err).sum().item())
            totals["n"] += float(trans_err.numel())

    if totals["n"] <= 0:
        raise RuntimeError("No samples were evaluated.")

    n = totals["n"]
    metrics = {
        "translation_mae": totals["trans_abs_sum"] / n,
        "translation_rmse": (totals["trans_sq_sum"] / n) ** 0.5,
        "rotation_mae": totals["rot_abs_sum"] / n,
        "rotation_rmse": (totals["rot_sq_sum"] / n) ** 0.5,
        "num_pairs": int(n),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
