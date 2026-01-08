"""Run ConfidenceNet prediction precompute across multiple manifest splits."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Iterable, List

from tqdm import tqdm

def _split_list(value: str) -> List[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _manifest_path(template: str, split: str) -> Path:
    return Path(template.format(split=split))


def _build_command(args: argparse.Namespace, manifest: Path, script_path: Path) -> List[str]:
    cmd = [args.python, str(script_path), "--manifest", str(manifest)]

    if args.out_subdir:
        cmd += ["--out-subdir", args.out_subdir]
    if args.ckpt:
        cmd += ["--ckpt", str(args.ckpt)]
    if args.calibration:
        cmd += ["--calibration", str(args.calibration)]
    if args.device:
        cmd += ["--device", args.device]
    if args.precision:
        cmd += ["--precision", args.precision]
    if args.rho_scale is not None:
        cmd += ["--rho-scale", str(args.rho_scale)]
    if args.local_norm_ksize is not None:
        cmd += ["--local-norm-ksize", str(args.local_norm_ksize)]
    if args.coordconv:
        cmd.append("--coordconv")
    if args.coordconv_r:
        cmd.append("--coordconv-r")
    if args.batch_size is not None:
        cmd += ["--batch-size", str(args.batch_size)]
    if args.max_frames is not None:
        cmd += ["--max-frames", str(args.max_frames)]
    if args.skip_existing:
        cmd.append("--skip-existing")
    if args.eu_log_eps is not None:
        cmd += ["--eu-log-eps", str(args.eu_log_eps)]

    return cmd


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Precompute ConfidenceNet predictions for train/val/test manifests."
    )
    p.add_argument(
        "--manifest-template",
        default="manifests/ssm/hypersim_tartanair_ssm_{split}.json",
        help="Manifest path template with {split} placeholder.",
    )
    p.add_argument("--splits", default="train,val,test", help="Comma-separated split names.")
    p.add_argument("--python", default=sys.executable, help="Python interpreter to use.")
    p.add_argument(
        "--script",
        type=Path,
        help="Path to precompute_confidence_predictions.py (auto-resolved if omitted).",
    )
    p.add_argument("--out-subdir", default="pred")
    p.add_argument(
        "--ckpt",
        type=Path,
        default=Path("checkpoints/confidence/confnet_epoch004.pt"),
        help="ConfidenceNet checkpoint.",
    )
    p.add_argument(
        "--calibration",
        type=Path,
        default=Path("calibrations/confidence.json"),
        help="Calibration JSON (set to empty to disable).",
    )
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--precision",
        default="auto",
        choices=["auto", "float32", "bfloat16", "float16"],
    )
    p.add_argument("--rho-scale", type=float, default=2.0)
    p.add_argument("--local-norm-ksize", type=int, default=5)
    p.add_argument("--coordconv", action="store_true")
    p.add_argument("--coordconv-r", action="store_true")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--eu-log-eps", type=float, default=1e-3)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def _iter_splits(splits: str) -> Iterable[str]:
    items = _split_list(splits)
    if not items:
        raise SystemExit("splits must contain at least one split name.")
    return items


def main() -> None:
    args = parse_args()
    script_path = args.script
    if script_path is None:
        repo_root = Path(__file__).resolve().parents[2]
        script_path = repo_root / "scripts" / "confidence" / "precompute_confidence_predictions.py"

    for split in tqdm(list(_iter_splits(args.splits)), desc="Splits"):
        manifest = _manifest_path(args.manifest_template, split)
        if not manifest.exists():
            raise SystemExit(f"Manifest not found: {manifest}")
        cmd = _build_command(args, manifest, script_path)
        if args.dry_run:
            print("DRY_RUN:", " ".join(cmd))
            continue
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
