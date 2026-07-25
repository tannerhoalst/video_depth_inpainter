#!/usr/bin/env python3
"""Fit correction-confidence calibration from a calibration evaluation report."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from temporal_depth import fit_confidence_calibration


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evaluation = json.loads(args.evaluation.read_text(encoding="utf-8"))
    rows = evaluation["calibration_rows"]
    calibration = fit_confidence_calibration(
        torch.tensor(rows["confidence"], dtype=torch.float32),
        torch.tensor(rows["improved"], dtype=torch.float32),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(asdict(calibration), indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote calibration to {args.output}")


if __name__ == "__main__":
    main()
