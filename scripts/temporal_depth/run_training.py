#!/usr/bin/env python3
"""Train the canonical RGB-D temporal-depth stabilizer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from temporal_depth.config import load_config

from temporal_depth import StabilizerTrainingConfig, train_stabilizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = StabilizerTrainingConfig.from_mapping(
        load_config(args.config),
        base_dir=args.config.parent,
    )
    report = train_stabilizer(config, resume=args.resume)
    report_path = config.output_dir / "training_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote training report to {report_path}")


if __name__ == "__main__":
    main()
