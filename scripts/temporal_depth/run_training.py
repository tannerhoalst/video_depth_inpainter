#!/usr/bin/env python3
"""Train the RGB-D window smoother."""

from __future__ import annotations

import argparse
from pathlib import Path

from temporal_depth.config import load_config
from temporal_depth.rgbd_training import RGBDTrainingConfig, train_rgbd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=(Path(__file__).resolve().parents[2] / "configs/temporal_depth/rgbd_pilot.yaml"),
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run two training steps and sample full-frame validation in a separate directory.",
    )
    args = parser.parse_args()
    settings = load_config(args.config)
    if settings.pop("architecture", "rgbd-window") != "rgbd-window":
        parser.error("This trainer supports the rgbd-window architecture.")
    for key in ("manifest", "prepared_root", "output_dir"):
        settings[key] = (args.config.parent / settings[key]).resolve()
    report = train_rgbd(RGBDTrainingConfig(**settings), resume=args.resume, smoke=args.smoke)
    directory = settings["output_dir"] / "smoke" if args.smoke else settings["output_dir"]
    report_path = directory / "training_report.json"
    print(f"Selected epoch {report['selected_epoch']}. Report: {report_path}")


if __name__ == "__main__":
    main()
