"""Run pose_ssm precompute across manifest splits."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Iterable, List

from confidence.config_io import load_config
from tqdm import tqdm

_DEFAULTS = {
    "manifest": None,
    "manifest_template": "manifests/pose_ssm/tartanairv2_pose_ssm_{split}.json",
    "splits": "train,val,test",
    "ckpt": Path("checkpoints/pose_ssm/pose_ssm_epoch019.pt"),
    "out_subdir": "pred",
    "device": "cuda",
    "precision": "auto",
    "max_frames": 0,
    "occlusion_tol": 0.01,
    "min_depth": 1e-4,
}


def _merge_strict_defaults(overrides: dict) -> dict:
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

    p = argparse.ArgumentParser(description="Run pose_ssm precompute over split manifests.")
    p.add_argument("--config", type=Path)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--manifest-template", type=str)
    p.add_argument("--splits", type=str)
    p.add_argument("--ckpt", type=Path)
    p.add_argument("--out-subdir", type=str)
    p.add_argument("--device", type=str)
    p.add_argument("--precision", choices=["auto", "fp32", "bf16", "fp16"])
    p.add_argument("--max-frames", type=int)
    p.add_argument("--occlusion-tol", type=float)
    p.add_argument("--min-depth", type=float)
    p.set_defaults(**defaults)
    return p.parse_args()


def _iter_splits(raw: str) -> Iterable[str]:
    splits = [s.strip() for s in raw.split(",") if s.strip()]
    if not splits:
        raise SystemExit("splits must contain at least one value")
    return splits


def _build_command(script_path: Path, args: argparse.Namespace, manifest: Path) -> List[str]:
    return [
        sys.executable,
        str(script_path),
        "--manifest",
        str(manifest),
        "--ckpt",
        str(args.ckpt),
        "--out-subdir",
        str(args.out_subdir),
        "--device",
        str(args.device),
        "--precision",
        str(args.precision),
        "--max-frames",
        str(args.max_frames),
        "--occlusion-tol",
        str(args.occlusion_tol),
        "--min-depth",
        str(args.min_depth),
    ]


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[2]
    script_path = repo_root / "scripts" / "pose_ssm" / "precompute_pose_ssm_predictions.py"

    if args.manifest is not None:
        manifest = Path(args.manifest)
        if not manifest.exists():
            raise SystemExit(f"Manifest missing: {manifest}")
        cmd = _build_command(script_path, args, manifest)
        subprocess.run(cmd, check=True)
        return

    for split in tqdm(list(_iter_splits(args.splits)), desc="Pose splits"):
        manifest = Path(str(args.manifest_template).format(split=split))
        if not manifest.exists():
            raise SystemExit(f"Manifest missing: {manifest}")
        cmd = _build_command(script_path, args, manifest)
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
