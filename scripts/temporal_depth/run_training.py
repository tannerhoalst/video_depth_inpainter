#!/usr/bin/env python3
"""Train the RGB-D window smoother or reproduce a flow-guided benchmark configuration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from temporal_depth.config import load_config
from temporal_depth.rgbd_training import RGBDTrainingConfig, train_rgbd

from temporal_depth import StabilizerTrainingConfig, train_stabilizer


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
    architecture = settings.pop("architecture", "flow-guided")
    if architecture == "rgbd-window":
        for key in ("manifest", "prepared_root", "output_dir"):
            settings[key] = (args.config.parent / settings[key]).resolve()
        report = train_rgbd(RGBDTrainingConfig(**settings), resume=args.resume, smoke=args.smoke)
        directory = settings["output_dir"] / "smoke" if args.smoke else settings["output_dir"]
        report_path = directory / "training_report.json"
        print(f"Selected epoch {report['selected_epoch']}. Report: {report_path}")
        return
    if architecture != "flow-guided" or args.smoke:
        parser.error("Expected rgbd-window or flow-guided. --smoke applies to rgbd-window.")
    config = StabilizerTrainingConfig.from_mapping(
        settings,
        base_dir=args.config.parent,
    )
    report = train_stabilizer(config, resume=args.resume)
    report_path = config.output_dir / "training_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote training report to {report_path}")


if __name__ == "__main__":
    main()
