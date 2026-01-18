"""Precompute SSM-specific inputs (f_flicker, r_warp, c_final) for a sequence."""

from __future__ import annotations

import argparse
from pathlib import Path

from ssm.config_io import load_config
from ssm.precompute_inputs import PrecomputeSSMInputsConfig, precompute_sequence


def _parse_args() -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, help="Optional YAML/JSON config.")
    pre_args, _ = pre.parse_known_args()
    defaults = load_config(pre_args.config)

    p = argparse.ArgumentParser(description="Precompute SSM inputs for one prepared sequence.")
    p.add_argument("--config", type=Path, help="Optional YAML/JSON config.")
    p.add_argument("--seq-dir", type=Path, required=True)
    p.add_argument("--prefix", default="mono")
    p.add_argument(
        "--confidence-subdir",
        default="labels",
        help="Subdir under confidence/ with c_depth/c_covis_sharp/b_covis/e_u.",
    )
    p.add_argument("--out-dir", type=Path, help="Output dir (default: <seq>/ssm).")
    p.add_argument("--rho-diff-scale", type=float, default=0.1)
    p.add_argument("--compute-r-warp", action="store_true")
    p.add_argument("--compute-f-flicker", action="store_true")
    p.add_argument("--compute-c-final", action="store_true")
    p.add_argument(
        "--save-r-warp-raw",
        action="store_true",
        help="Also save unweighted r_warp_raw (before covis weighting).",
    )
    p.add_argument("--occlusion-tol", type=float, default=0.01)
    p.add_argument("--min-depth", type=float, default=1e-4)
    if defaults:
        p.set_defaults(**defaults)
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    cfg = PrecomputeSSMInputsConfig(
        prefix=args.prefix,
        confidence_subdir=args.confidence_subdir,
        out_dir=args.out_dir,
        rho_diff_scale=args.rho_diff_scale,
        compute_r_warp=bool(args.compute_r_warp),
        compute_f_flicker=bool(args.compute_f_flicker),
        compute_c_final=bool(args.compute_c_final),
        save_r_warp_raw=bool(args.save_r_warp_raw),
        occlusion_tol=args.occlusion_tol,
        min_depth=args.min_depth,
    )
    out_dir = precompute_sequence(args.seq_dir, cfg)
    print(f"Saved SSM inputs to {out_dir}")


if __name__ == "__main__":
    main()
