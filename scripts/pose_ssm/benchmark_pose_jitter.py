"""Benchmark long-run PoseSSM trajectory jitter."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from PIL import Image
from pose_ssm.checkpoint_io import load_pose_checkpoint, resolve_pose_model_config
from tqdm import tqdm

from pose_ssm import MambaRGBDPose, load_pose_manifest


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark pose trajectory jitter.")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("reports/pose_ssm/pose_jitter.json"))
    return p.parse_args()


def _resolve_cuda_device(device_arg: str) -> torch.device:
    device = torch.device(device_arg)
    if device.type != "cuda":
        raise SystemExit(
            "PoseSSM jitter benchmark requires CUDA for production performance. "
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


def _load_rgb(path: Path, device: torch.device) -> torch.Tensor:
    arr = np.array(Image.open(path).convert("RGB"), copy=True)
    return torch.from_numpy(arr).permute(2, 0, 1).float().div_(255.0).to(device)


def _load_invdepth(depthpro_dir: Path, prefix: str, idx: int, device: torch.device) -> torch.Tensor:
    path = depthpro_dir / "invdepth" / f"{prefix}_invdepth_{idx:06d}.npy"
    return torch.from_numpy(np.load(path).astype(np.float32)).to(device)


def _trajectory_metrics(pose_seq: np.ndarray) -> Dict[str, float]:
    if pose_seq.shape[0] < 3:
        return {"translation_accel_mean": 0.0, "rotation_accel_mean": 0.0}
    trans = pose_seq[:, :3]
    rot = pose_seq[:, 3:]
    trans_acc = np.diff(trans, n=2, axis=0)
    rot_acc = np.diff(rot, n=2, axis=0)
    return {
        "translation_accel_mean": float(np.linalg.norm(trans_acc, axis=1).mean()),
        "rotation_accel_mean": float(np.linalg.norm(rot_acc, axis=1).mean()),
    }


def main() -> None:
    args = parse_args()
    device = _resolve_cuda_device(args.device)
    model = _load_model(args.ckpt, device)
    sequences = load_pose_manifest(args.manifest)

    per_sequence: Dict[str, Dict[str, float]] = {}
    for seq in tqdm(sequences, desc="Benchmark pose_ssm"):
        rgb_paths = sorted(
            [p for p in seq.rgb_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
        )
        n_frames = len(rgb_paths)
        if args.max_frames > 0:
            n_frames = min(n_frames, int(args.max_frames))
        if n_frames < 2:
            per_sequence[seq.name] = {"translation_accel_mean": 0.0, "rotation_accel_mean": 0.0}
            continue

        preds: List[np.ndarray] = []
        prev_rgb = _load_rgb(rgb_paths[0], device)
        prev_inv = _load_invdepth(seq.depthpro_dir, seq.prefix, 0, device)
        for idx in range(1, n_frames):
            curr_rgb = _load_rgb(rgb_paths[idx], device)
            curr_inv = _load_invdepth(seq.depthpro_dir, seq.prefix, idx, device)
            with torch.inference_mode():
                pose_rel = model(
                    prev_rgb.unsqueeze(0),
                    prev_inv.unsqueeze(0).unsqueeze(0),
                    curr_rgb.unsqueeze(0),
                    curr_inv.unsqueeze(0).unsqueeze(0),
                )
            pose_rel_t = pose_rel[0] if isinstance(pose_rel, tuple) else pose_rel
            preds.append(pose_rel_t[0].detach().cpu().numpy().astype(np.float32))
            prev_rgb, prev_inv = curr_rgb, curr_inv

        pose_seq = np.stack(preds, axis=0) if preds else np.zeros((0, 6), dtype=np.float32)
        per_sequence[seq.name] = _trajectory_metrics(pose_seq)

    if per_sequence:
        trans_vals = [m["translation_accel_mean"] for m in per_sequence.values()]
        rot_vals = [m["rotation_accel_mean"] for m in per_sequence.values()]
        aggregate = {
            "translation_accel_mean": float(np.mean(trans_vals)),
            "rotation_accel_mean": float(np.mean(rot_vals)),
        }
    else:
        aggregate = {"translation_accel_mean": 0.0, "rotation_accel_mean": 0.0}

    payload = {"aggregate": aggregate, "per_sequence": per_sequence}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
