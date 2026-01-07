#!/usr/bin/env python3
"""Precompute DepthPro (and optional SSM) outputs for stereo sequences."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from ssm import (
    SSMRefiner,
    SSMRefinerConfig,
    SSMSequence,
    SSMStreamingDataset,
    SSMStreamingDatasetConfig,
)
from ssm.training import build_inputs_from_batch


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Precompute inpainter data for stereo sequences.")
    p.add_argument("--manifest", type=Path, help="JSON manifest listing stereo sequences.")
    p.add_argument("--left-dir", type=Path, help="Left-eye sequence root (single-seq mode).")
    p.add_argument("--right-dir", type=Path, help="Right-eye sequence root (single-seq mode).")
    p.add_argument("--prefix", default="mono")
    p.add_argument("--gpu-id", type=int, default=0)
    p.add_argument("--precision", choices=["float32", "bfloat16", "float16"], default="bfloat16")
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--no-depthpro", action="store_true")
    p.add_argument("--run-ssm", action="store_true")
    p.add_argument("--ssm-checkpoint", type=Path, help="SSM refiner checkpoint (.pt).")
    p.add_argument("--ssm-window-len", type=int, default=16)
    p.add_argument("--ssm-stride", type=int, default=16)
    p.add_argument("--ssm-confidence-subdir", default="labels")
    p.add_argument("--ssm-confidence-prefix", default="mono")
    p.add_argument("--ssm-compute-f-flicker", action="store_true")
    p.add_argument("--ssm-compute-r-warp", action="store_true")
    return p.parse_args()


def _sequences_from_args(args: argparse.Namespace) -> List[Dict[str, Path]]:
    if args.manifest:
        seqs: List[Dict[str, Path]] = []
        payload = json.loads(args.manifest.read_text())
        entries = payload.get("sequences", payload)
        if not isinstance(entries, list):
            raise ValueError("Manifest must be a list or dict with 'sequences'.")
        for entry in entries:
            seqs.append(
                {
                    "left_dir": Path(entry["left_dir"]),
                    "right_dir": Path(entry["right_dir"]),
                }
            )
        return seqs
    if args.left_dir and args.right_dir:
        return [{"left_dir": args.left_dir, "right_dir": args.right_dir}]
    raise SystemExit("Provide --manifest or both --left-dir/--right-dir.")


def _run_depthpro(seq_dir: Path, args: argparse.Namespace) -> None:
    depthpro_dir = seq_dir / "depthpro"
    depth_exists = depthpro_dir.exists() and any(depthpro_dir.glob(f"{args.prefix}_depth_*.npy"))
    if args.skip_existing and depth_exists:
        print(f"[skip] DepthPro exists in {depthpro_dir}")
        return
    cmd = [
        sys.executable,
        str(Path(__file__).resolve().parents[2] / "scripts" / "confidence" / "precompute_dataset_depthpro.py"),
        "--rgb-dir",
        str(seq_dir / "image"),
        "--out-dir",
        str(depthpro_dir),
        "--format",
        "npy",
        "--prefix",
        str(args.prefix),
        "--gpu-id",
        str(args.gpu_id),
        "--precision",
        str(args.precision),
    ]
    subprocess.run(cmd, check=True)


def _load_ssm_model(checkpoint: Path, device: torch.device) -> SSMRefiner:
    ckpt = torch.load(checkpoint, map_location="cpu")
    cfg = ckpt.get("config", SSMRefinerConfig())
    model = SSMRefiner(cfg)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()
    return model


def _run_ssm(seq_dir: Path, args: argparse.Namespace) -> None:
    if args.ssm_checkpoint is None:
        raise SystemExit("--run-ssm requires --ssm-checkpoint")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_ssm_model(args.ssm_checkpoint, device)

    seq = SSMSequence(
        name=seq_dir.name,
        rgb_dir=seq_dir / "image",
        depthpro_dir=seq_dir / "depthpro",
        confidence_dir=seq_dir / "confidence",
        ssm_dir=None,
        geometry_dir=None,
        depth_gt_dir=None,
        K_path=seq_dir / "K.npy",
        poses_path=seq_dir / "poses.npy",
        prefix=args.prefix,
    )
    cfg = SSMStreamingDatasetConfig(
        window_len=args.ssm_window_len,
        stride=args.ssm_stride,
        confidence_subdir=args.ssm_confidence_subdir,
        confidence_prefix=args.ssm_confidence_prefix,
        include_rgb=True,
        include_depth_gt=False,
        include_masks=False,
        compute_r_warp=args.ssm_compute_r_warp,
        compute_f_flicker=args.ssm_compute_f_flicker,
        use_precomputed_ssm=False,
        device=None,
    )
    dataset = SSMStreamingDataset(seq, cfg)
    if dataset.starts:
        last_start = dataset.starts[-1]
        if last_start + cfg.window_len < dataset.n_frames:
            dataset.starts.append(max(0, dataset.n_frames - cfg.window_len))

    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    out_dir = seq_dir / "ssm"
    out_dir.mkdir(parents=True, exist_ok=True)
    state = None
    for batch in tqdm(loader, desc=f"SSM {seq_dir.name}"):
        batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        inputs = build_inputs_from_batch(batch)
        out, state = model.forward_streaming(inputs, state)
        rho = out.rho_final[0].detach().cpu()
        start = int(batch["index_start"].item())
        for i in range(rho.shape[0]):
            idx = start + i
            path = out_dir / f"{args.prefix}_depth_{idx:06d}.npy"
            if args.skip_existing and path.exists():
                continue
            npy = rho[i].numpy().astype("float32")
            np.save(path, npy)


def main() -> None:
    args = parse_args()
    seqs = _sequences_from_args(args)

    for seq in seqs:
        for eye_dir in (seq["left_dir"], seq["right_dir"]):
            if not args.no_depthpro:
                _run_depthpro(eye_dir, args)
            if args.run_ssm:
                _run_ssm(eye_dir, args)


if __name__ == "__main__":
    main()
