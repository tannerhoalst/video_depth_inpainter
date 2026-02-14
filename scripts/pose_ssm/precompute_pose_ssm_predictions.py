"""Precompute PoseSSM artifacts (pose_rel, q_pose, r_warp_hat) for prepared sequences."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from pose_ssm.checkpoint_io import load_pose_checkpoint, resolve_pose_model_config
from tqdm import tqdm

from pose_ssm import MambaRGBDPose, infer_pose_pair, load_pose_manifest


def _load_rgb(path: Path, device: torch.device) -> torch.Tensor:
    import PIL.Image

    arr = np.array(PIL.Image.open(path).convert("RGB"), copy=True)
    return torch.from_numpy(arr).permute(2, 0, 1).float().div_(255.0).to(device)


def _load_invdepth(depthpro_dir: Path, prefix: str, idx: int, device: torch.device) -> torch.Tensor:
    path = depthpro_dir / "invdepth" / f"{prefix}_invdepth_{idx:06d}.npy"
    if not path.exists():
        raise FileNotFoundError(f"Missing invdepth artifact: {path}")
    return torch.from_numpy(np.load(path).astype(np.float32)).to(device)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Precompute pose_rel, q_pose and r_warp_hat with PoseSSM."
    )
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--out-subdir", type=str, default="pred")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--precision", choices=["auto", "fp32", "bf16", "fp16"], default="auto")
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--occlusion-tol", type=float, default=0.01)
    p.add_argument("--min-depth", type=float, default=1e-4)
    return p.parse_args()


def _resolve_cuda_device(device_arg: str) -> torch.device:
    device = torch.device(device_arg)
    if device.type != "cuda":
        raise SystemExit(
            "PoseSSM precompute requires CUDA for production performance. "
            f"Got --device={device_arg!r}."
        )
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required but not available in this environment.")
    return device


def _load_pose_model(ckpt_path: Path, device: torch.device) -> MambaRGBDPose:
    ckpt = load_pose_checkpoint(ckpt_path, require_optimizer=False)
    cfg = resolve_pose_model_config(ckpt)

    model = MambaRGBDPose(cfg).to(device)
    state = dict(ckpt["model"])
    load_result = model.load_state_dict(state, strict=False)
    unexpected = list(load_result.unexpected_keys)
    missing = [k for k in load_result.missing_keys if not k.startswith("q_head.")]
    if missing or unexpected:
        raise RuntimeError(
            "Pose checkpoint/model mismatch: "
            f"missing={missing[:8]}, "
            f"unexpected={unexpected[:8]}"
        )
    model.eval()
    return model


def _save_artifacts(
    out_dir: Path,
    *,
    prefix: str,
    frame_idx: int,
    pose_rel: np.ndarray,
    q_pose: np.ndarray,
    r_warp_hat: np.ndarray,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / f"{prefix}_pose_rel_{frame_idx:06d}.npy", pose_rel.astype(np.float32))
    np.save(out_dir / f"{prefix}_q_pose_{frame_idx:06d}.npy", q_pose.astype(np.float32))
    np.save(out_dir / f"{prefix}_r_warp_hat_{frame_idx:06d}.npy", r_warp_hat.astype(np.float32))


def _process_sequence(
    *,
    model: MambaRGBDPose,
    seq,
    device: torch.device,
    max_frames: int,
    out_subdir: str,
    occlusion_tol: float,
    min_depth: float,
) -> None:
    rgb_paths = sorted(
        [p for p in seq.rgb_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
    )
    if not rgb_paths:
        raise ValueError(f"No RGB frames in {seq.rgb_dir}")

    n_frames = len(rgb_paths)
    if max_frames > 0:
        n_frames = min(n_frames, int(max_frames))

    K = torch.from_numpy(seq.intrinsics.copy()).float().unsqueeze(0).to(device)
    out_dir = (seq.confidence_dir or (seq.rgb_dir.parent / "confidence")) / out_subdir

    prev_rgb: Optional[torch.Tensor] = None
    prev_inv: Optional[torch.Tensor] = None
    for idx in tqdm(range(n_frames), desc=f"Pose precompute {seq.name}", leave=False):
        curr_rgb = _load_rgb(rgb_paths[idx], device)
        curr_inv = _load_invdepth(seq.depthpro_dir, seq.prefix, idx, device)

        if idx == 0:
            h, w = int(curr_inv.shape[-2]), int(curr_inv.shape[-1])
            _save_artifacts(
                out_dir,
                prefix=seq.prefix,
                frame_idx=idx,
                pose_rel=np.zeros((6,), dtype=np.float32),
                q_pose=np.ones((h, w), dtype=np.float32),
                r_warp_hat=np.zeros((h, w), dtype=np.float32),
            )
        else:
            if prev_rgb is None or prev_inv is None:
                raise RuntimeError(
                    "Internal state error: missing previous frame for pose precompute."
                )
            output = infer_pose_pair(
                model,
                rgb_prev=prev_rgb.unsqueeze(0),
                invdepth_prev=prev_inv.unsqueeze(0).unsqueeze(0),
                rgb_curr=curr_rgb.unsqueeze(0),
                invdepth_curr=curr_inv.unsqueeze(0).unsqueeze(0),
                K=K,
                occlusion_tol=occlusion_tol,
                min_depth=min_depth,
            )
            pose_rel = output.pose_rel[0].detach().float().cpu().numpy().astype(np.float32)
            q_pose_scalar = float(output.q_pose[0].detach().float().cpu().item())
            r_warp_hat = output.r_warp_hat[0].detach().float().cpu().numpy().astype(np.float32)
            _save_artifacts(
                out_dir,
                prefix=seq.prefix,
                frame_idx=idx,
                pose_rel=pose_rel,
                q_pose=np.full_like(r_warp_hat, q_pose_scalar, dtype=np.float32),
                r_warp_hat=r_warp_hat,
            )

        prev_rgb = curr_rgb
        prev_inv = curr_inv


def main() -> None:
    args = parse_args()
    device = _resolve_cuda_device(args.device)
    _ = args.precision  # reserved for parity with other precompute scripts

    sequences = load_pose_manifest(args.manifest)
    if not sequences:
        raise SystemExit("No sequences found in manifest.")

    model = _load_pose_model(args.ckpt, device)
    for seq in tqdm(sequences, desc="Sequences"):
        _process_sequence(
            model=model,
            seq=seq,
            device=device,
            max_frames=int(args.max_frames),
            out_subdir=str(args.out_subdir),
            occlusion_tol=float(args.occlusion_tol),
            min_depth=float(args.min_depth),
        )


if __name__ == "__main__":
    main()
