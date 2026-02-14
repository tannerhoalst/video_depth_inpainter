"""Evaluate PoseSSM translation/rotation errors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from pose_ssm.checkpoint_io import load_pose_checkpoint, resolve_pose_model_config
from pose_ssm.geometry import compute_r_warp_hat
from tqdm import tqdm

from pose_ssm import MambaRGBDPose, PosePairDataset, PosePairDatasetConfig, PoseSequenceSpec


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
    load_result = model.load_state_dict(ckpt["model"], strict=False)
    missing = [k for k in load_result.missing_keys if not k.startswith("q_head.")]
    if missing or load_result.unexpected_keys:
        raise RuntimeError(
            "Pose checkpoint/model mismatch: "
            f"missing={missing[:8]}, "
            f"unexpected={load_result.unexpected_keys[:8]}"
        )
    model.eval()
    return model


def _load_optional_confidence_map(
    seq: PoseSequenceSpec,
    *,
    frame_idx: int,
    name: str,
) -> Optional[torch.Tensor]:
    if seq.confidence_dir is None:
        return None
    for subdir in ("labels", "pred"):
        path = seq.confidence_dir / subdir / f"{seq.prefix}_{name}_{frame_idx:06d}.npy"
        if not path.exists():
            continue
        arr = np.load(path).astype(np.float32)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim != 2:
            raise ValueError(
                f"Expected {name} shape (H,W), got {arr.shape} at {path}."
            )
        return torch.from_numpy(arr)
    return None


def _pearson_corr(x: torch.Tensor, y: torch.Tensor) -> Optional[float]:
    if x.numel() == 0 or y.numel() == 0:
        return None
    x0 = x - x.mean()
    y0 = y - y.mean()
    denom = torch.sqrt((x0 * x0).sum()) * torch.sqrt((y0 * y0).sum())
    if float(denom.item()) < 1e-8:
        return None
    return float(((x0 * y0).sum() / denom).item())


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
    static_corr_sum = 0.0
    static_corr_count = 0.0
    dynamic_spike_hits = 0.0
    dynamic_spike_count = 0.0
    dynamic_ratio_sum = 0.0

    with torch.inference_mode():
        for batch in tqdm(loader, desc="Eval pose_ssm"):
            rgb_prev = batch["rgb_prev"].to(device)
            rgb_curr = batch["rgb_curr"].to(device)
            inv_prev = batch["invdepth_prev"].to(device).unsqueeze(1)
            inv_curr = batch["invdepth_curr"].to(device).unsqueeze(1)
            K = batch["K"].to(device)
            target = batch["pose_prev_to_curr"].to(device)
            pred_out = model(rgb_prev, inv_prev, rgb_curr, inv_curr)
            pred = pred_out[0] if isinstance(pred_out, tuple) else pred_out
            r_warp_hat, _ = compute_r_warp_hat(inv_prev, inv_curr, pred, K)

            trans_err = (pred[:, :3] - target[:, :3]).norm(dim=-1)
            rot_err = (pred[:, 3:] - target[:, 3:]).norm(dim=-1)

            totals["trans_abs_sum"] += float(trans_err.sum().item())
            totals["trans_sq_sum"] += float((trans_err * trans_err).sum().item())
            totals["rot_abs_sum"] += float(rot_err.sum().item())
            totals["rot_sq_sum"] += float((rot_err * rot_err).sum().item())
            totals["n"] += float(trans_err.numel())

            seq_idx = batch["sequence_idx"].tolist()
            frame_idx = batch["frame_idx"].tolist()
            for i in range(pred.shape[0]):
                seq = ds.sequences[int(seq_idx[i])]
                frame = int(frame_idx[i])
                teacher = _load_optional_confidence_map(
                    seq,
                    frame_idx=frame,
                    name="r_warp_teacher",
                )
                dynamic = _load_optional_confidence_map(
                    seq,
                    frame_idx=frame,
                    name="m_dyn",
                )

                if dynamic is not None:
                    dynamic = dynamic.to(device=device, dtype=torch.float32)
                    if tuple(dynamic.shape) != tuple(r_warp_hat[i].shape):
                        raise ValueError(
                            "m_dyn shape mismatch: "
                            f"expected {tuple(r_warp_hat[i].shape)}, got {tuple(dynamic.shape)}."
                        )
                    dynamic_mask = dynamic > 0.5
                    static_mask = ~dynamic_mask
                    if dynamic_mask.any() and static_mask.any():
                        dyn_mean = float(r_warp_hat[i][dynamic_mask].mean().item())
                        sta_mean = float(r_warp_hat[i][static_mask].mean().item())
                        dynamic_spike_hits += float(dyn_mean > sta_mean)
                        dynamic_spike_count += 1.0
                        dynamic_ratio_sum += dyn_mean / max(sta_mean, 1e-6)
                else:
                    static_mask = torch.ones_like(r_warp_hat[i], dtype=torch.bool)

                if teacher is not None and static_mask.any():
                    teacher = teacher.to(device=device, dtype=torch.float32)
                    if tuple(teacher.shape) != tuple(r_warp_hat[i].shape):
                        raise ValueError(
                            "r_warp_teacher shape mismatch: "
                            f"expected {tuple(r_warp_hat[i].shape)}, got {tuple(teacher.shape)}."
                        )
                    corr = _pearson_corr(r_warp_hat[i][static_mask], teacher[static_mask])
                    if corr is not None:
                        static_corr_sum += corr
                        static_corr_count += 1.0

    if totals["n"] <= 0:
        raise RuntimeError("No samples were evaluated.")

    n = totals["n"]
    metrics = {
        "translation_mae": totals["trans_abs_sum"] / n,
        "translation_rmse": (totals["trans_sq_sum"] / n) ** 0.5,
        "rotation_mae": totals["rot_abs_sum"] / n,
        "rotation_rmse": (totals["rot_sq_sum"] / n) ** 0.5,
        "r_warp_static_corr_mean": (
            static_corr_sum / static_corr_count if static_corr_count > 0.0 else None
        ),
        "dynamic_spike_rate": (
            dynamic_spike_hits / dynamic_spike_count if dynamic_spike_count > 0.0 else None
        ),
        "dynamic_spike_ratio_mean": (
            dynamic_ratio_sum / dynamic_spike_count if dynamic_spike_count > 0.0 else None
        ),
        "num_pairs": int(n),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
