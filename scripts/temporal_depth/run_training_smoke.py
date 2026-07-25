#!/usr/bin/env python3
"""Run a one-batch forward/backward/checkpoint/resume training smoke test."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from temporal_depth.config import load_config

from temporal_depth import StabilizerTrainingConfig, run_one_batch_resume_smoke


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    config = StabilizerTrainingConfig.from_mapping(
        load_config(args.config),
        base_dir=args.config.parent,
    )
    report = run_one_batch_resume_smoke(config)
    report_path = args.report or config.output_dir / "one_batch_smoke.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote smoke report to {report_path}")


if __name__ == "__main__":
    main()
