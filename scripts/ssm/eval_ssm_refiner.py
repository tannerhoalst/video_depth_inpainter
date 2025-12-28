"""Evaluate SSM refiner metrics on a prepared sequence."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from tqdm import tqdm

from ssm import SSMClipDataset, SSMClipDatasetConfig, SSMRefiner, SSMRefinerConfig, SSMSequence
from ssm.metrics import compute_metrics
from ssm.runtime import SSMRuntimeConfig, refine_sequence
from ssm.training import build_inputs_from_batch


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate the SSM refiner on one sequence.")
    p.add_argument("--seq-dir", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--confidence-subdir", default="labels")
    p.add_argument("--use-precomputed-ssm", action="store_true", help="Load r_warp/f_flicker from seq/ssm.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    base = args.seq_dir

    seq = SSMSequence(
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

    cfg = SSMClipDatasetConfig(
        clip_len=1_000_000,
        stride=1,
        random_start=False,
        confidence_subdir=args.confidence_subdir,
        use_precomputed_ssm=args.use_precomputed_ssm,
    )
    dataset = SSMClipDataset(seq, cfg)
    for _ in tqdm(range(1), desc="Loading clip"):
        batch = dataset[0]
    batch = {k: (v.unsqueeze(0) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
    batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}

    model = SSMRefiner(SSMRefinerConfig()).to(device)
    if hasattr(torch.serialization, "safe_globals"):
        with torch.serialization.safe_globals([SSMRefinerConfig]):
            ckpt = torch.load(args.checkpoint, map_location="cpu")
    else:
        ckpt = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(ckpt["model"], strict=False)
    model.eval()

    inputs = build_inputs_from_batch(batch)
    runtime_cfg = SSMRuntimeConfig()
    rho_final, _ = refine_sequence(model, inputs, runtime_cfg, c_final=batch["conf_depth"] * batch["conf_covis"])

    depth_gt = batch.get("depth_gt")
    rho_gt = None
    if depth_gt is not None:
        rho_gt = torch.zeros_like(depth_gt)
        valid = depth_gt > 0
        rho_gt[valid] = 1.0 / (depth_gt[valid] + 1e-8)

    metrics = compute_metrics(
        rho_pred=rho_final,
        rho_gt=rho_gt,
        mask=batch.get("m_gt"),
        rgb=batch.get("rgb"),
        poses=batch.get("poses"),
        K=batch.get("K"),
    )
    print({k: float(v) for k, v in metrics.items()})


if __name__ == "__main__":
    main()
