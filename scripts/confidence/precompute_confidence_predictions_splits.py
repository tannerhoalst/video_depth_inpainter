"""Run ConfidenceNet prediction precompute across multiple manifest splits."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Iterable, List, Optional

from confidence.config_io import load_config
from tqdm import tqdm

_DEFAULT_OUT_SUBDIR = "pred"
_DEFAULT_CKPT = Path("checkpoints/confidence/confnet_epoch019.pt")
_DEFAULT_CALIBRATION = Path("calibrations/confidence.json")
_DEFAULT_DEVICE = "cuda"
_DEFAULT_PRECISION = "auto"
_DEFAULT_RHO_SCALE = 2.0
_DEFAULT_LOCAL_NORM_KSIZE = 5
_DEFAULT_BATCH_SIZE = 1
_DEFAULT_MAX_FRAMES = 0
_DEFAULT_EU_LOG_EPS = 1e-3
_DEFAULT_COVIS_SHARP_BETA = 0.2
_DEFAULT_OCCLUSION_TOL = 0.01
_DEFAULT_MIN_DEPTH = 1e-4


def _apply_config_defaults(parser: argparse.ArgumentParser, defaults: dict) -> None:
    if not defaults:
        return
    valid = {action.dest for action in parser._actions}
    unknown = sorted(set(defaults) - valid)
    if unknown:
        raise SystemExit(f"Unknown config keys: {', '.join(unknown)}")
    parser.set_defaults(**defaults)


def _ensure_path(value: object) -> Path:
    if isinstance(value, Path):
        return value
    if value is None:
        raise SystemExit("Missing required path value.")
    return Path(str(value))


def _ensure_optional_path(value: object) -> Optional[Path]:
    if value is None:
        return None
    if isinstance(value, Path):
        return value
    text = str(value).strip()
    if not text:
        return None
    return Path(text)


def _split_list(value: object) -> List[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    raise SystemExit(f"Expected string or list for splits, got {type(value).__name__}")


def _manifest_path(template: str, split: str) -> Path:
    return Path(template.format(split=split))


def _build_command(manifest: Path, script_path: Path, args: argparse.Namespace) -> List[str]:
    calibration_arg = str(args.calibration) if args.calibration is not None else ""
    return [
        sys.executable,
        str(script_path),
        "--manifest",
        str(manifest),
        "--out-subdir",
        str(args.out_subdir),
        "--ckpt",
        str(args.ckpt),
        "--calibration",
        calibration_arg,
        "--device",
        str(args.device),
        "--precision",
        str(args.precision),
        "--rho-scale",
        str(args.rho_scale),
        "--local-norm-ksize",
        str(args.local_norm_ksize),
        "--batch-size",
        str(args.batch_size),
        "--max-frames",
        str(args.max_frames),
        "--eu-log-eps",
        str(args.eu_log_eps),
        "--covis-sharp-beta",
        str(args.covis_sharp_beta),
        "--occlusion-tol",
        str(args.occlusion_tol),
        "--min-depth",
        str(args.min_depth),
    ]


def parse_args() -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, help="Optional YAML/JSON config.")
    pre_args, _ = pre.parse_known_args()
    defaults = load_config(pre_args.config)

    p = argparse.ArgumentParser(
        description="Precompute ConfidenceNet predictions for train/val/test manifests."
    )
    p.add_argument("--config", type=Path, help="Optional YAML/JSON config.")
    p.add_argument(
        "--manifest-template",
        default="manifests/confidence/tartanairv2_{split}.json",
        help="Manifest path template with {split} placeholder.",
    )
    p.add_argument("--splits", default="train,val,test", help="Comma-separated split names.")
    p.add_argument("--out-subdir", default=_DEFAULT_OUT_SUBDIR)
    p.add_argument("--ckpt", type=Path, default=_DEFAULT_CKPT)
    p.add_argument(
        "--calibration",
        type=str,
        default=str(_DEFAULT_CALIBRATION),
        help="Calibration JSON path; set to empty to disable calibration.",
    )
    p.add_argument("--device", default=_DEFAULT_DEVICE)
    p.add_argument("--precision", default=_DEFAULT_PRECISION)
    p.add_argument("--rho-scale", type=float, default=_DEFAULT_RHO_SCALE)
    p.add_argument("--local-norm-ksize", type=int, default=_DEFAULT_LOCAL_NORM_KSIZE)
    p.add_argument("--batch-size", type=int, default=_DEFAULT_BATCH_SIZE)
    p.add_argument("--max-frames", type=int, default=_DEFAULT_MAX_FRAMES)
    p.add_argument("--eu-log-eps", type=float, default=_DEFAULT_EU_LOG_EPS)
    p.add_argument("--covis-sharp-beta", type=float, default=_DEFAULT_COVIS_SHARP_BETA)
    p.add_argument("--occlusion-tol", type=float, default=_DEFAULT_OCCLUSION_TOL)
    p.add_argument("--min-depth", type=float, default=_DEFAULT_MIN_DEPTH)
    _apply_config_defaults(p, defaults)
    return p.parse_args()


def _iter_splits(splits: str) -> Iterable[str]:
    items = _split_list(splits)
    if not items:
        raise SystemExit("splits must contain at least one split name.")
    return items


def main() -> None:
    args = parse_args()
    args.ckpt = _ensure_path(args.ckpt)
    args.calibration = _ensure_optional_path(args.calibration)
    repo_root = Path(__file__).resolve().parents[2]
    script_path = repo_root / "scripts" / "confidence" / "precompute_confidence_predictions.py"

    for split in tqdm(list(_iter_splits(args.splits)), desc="Splits"):
        manifest = _manifest_path(args.manifest_template, split)
        if not manifest.exists():
            raise SystemExit(f"Manifest not found: {manifest}")
        cmd = _build_command(manifest, script_path, args)
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
