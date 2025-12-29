"""Compare full-sequence vs streaming SSM inference outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from ssm import SSMClipDataset, SSMClipDatasetConfig, SSMRefiner, SSMRefinerConfig, SSMSequence
from ssm.runtime import SSMRuntimeConfig, refine_sequence, refine_sequence_streaming
from ssm.training import build_inputs_from_batch


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Check streaming vs full-sequence determinism.")
    p.add_argument("--seq-dir", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--confidence-subdir", default="labels")
    p.add_argument("--use-precomputed-ssm", action="store_true", help="Load r_warp/f_flicker from seq/ssm.")
    p.add_argument("--keyframe-interval", type=int, default=0)
    p.add_argument("--keyframe-weight", type=float, default=0.8)
    p.add_argument("--max-abs-tol", type=float, default=1e-3)
    p.add_argument("--mean-abs-tol", type=float, default=1e-4)
    p.add_argument("--out", type=Path, help="Write JSON to this path.")
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("reports/ssm"),
        help="Directory to write determinism.json when --out is not set.",
    )
    return p.parse_args()


def _load_batch(seq_dir: Path, confidence_subdir: str, use_precomputed_ssm: bool, device: torch.device):
    seq = SSMSequence(
        name=seq_dir.name,
        rgb_dir=seq_dir / "image",
        depthpro_dir=seq_dir / "depthpro",
        confidence_dir=seq_dir / "confidence",
        ssm_dir=seq_dir / "ssm",
        geometry_dir=seq_dir / "geometry",
        depth_gt_dir=seq_dir / "depth",
        K_path=seq_dir / "K.npy",
        poses_path=seq_dir / "poses.npy",
        prefix="mono",
    )
    cfg = SSMClipDatasetConfig(
        clip_len=1_000_000,
        stride=1,
        random_start=False,
        confidence_subdir=confidence_subdir,
        use_precomputed_ssm=use_precomputed_ssm,
    )
    dataset = SSMClipDataset(seq, cfg)
    batch = dataset[0]
    batch = {k: (v.unsqueeze(0) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
    batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
    return batch


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

    batch = _load_batch(args.seq_dir, args.confidence_subdir, args.use_precomputed_ssm, device)
    inputs = build_inputs_from_batch(batch)
    c_final = batch["conf_depth"] * batch["conf_covis"]

    model = SSMRefiner(SSMRefinerConfig()).to(device)
    if hasattr(torch.serialization, "safe_globals"):
        with torch.serialization.safe_globals([SSMRefinerConfig]):
            ckpt = torch.load(args.checkpoint, map_location="cpu")
    else:
        ckpt = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(ckpt["model"], strict=False)
    model.eval()

    runtime_cfg = SSMRuntimeConfig(
        keyframe_interval=args.keyframe_interval,
        keyframe_weight=args.keyframe_weight,
    )
    rho_full, _ = refine_sequence(model, inputs, runtime_cfg, c_final=c_final)
    rho_stream, _ = refine_sequence_streaming(model, inputs, runtime_cfg, c_final=c_final)

    diff = (rho_full - rho_stream).abs()
    mean_abs = float(diff.mean().item()) if diff.numel() > 0 else 0.0
    max_abs = float(diff.max().item()) if diff.numel() > 0 else 0.0
    p99_abs = float(torch.quantile(diff, 0.99).item()) if diff.numel() > 0 else 0.0

    passed = mean_abs <= args.mean_abs_tol and max_abs <= args.max_abs_tol
    result = {
        "sequence": str(args.seq_dir),
        "checkpoint": str(args.checkpoint),
        "device": str(device),
        "use_precomputed_ssm": bool(args.use_precomputed_ssm),
        "runtime": {
            "keyframe_interval": args.keyframe_interval,
            "keyframe_weight": args.keyframe_weight,
        },
        "tolerances": {
            "mean_abs": args.mean_abs_tol,
            "max_abs": args.max_abs_tol,
        },
        "diff": {
            "mean_abs": mean_abs,
            "max_abs": max_abs,
            "p99_abs": p99_abs,
        },
        "passed": passed,
    }

    out_path = args.out or (args.out_dir / "determinism.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True))

    status = "PASS" if passed else "FAIL"
    print(f"{status}: mean_abs={mean_abs:.6g} max_abs={max_abs:.6g} p99_abs={p99_abs:.6g}")
    print(f"Wrote report to {out_path}")


if __name__ == "__main__":
    main()
