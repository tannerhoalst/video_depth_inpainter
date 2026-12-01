#!/usr/bin/env python3
"""Apply fail-closed temporal-depth checkpoint promotion thresholds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from temporal_depth.analytic import SMOKE_REPORT_SCHEMA_VERSION
from temporal_depth.config import load_config

from temporal_depth import (
    ANALYTIC_REPORT_SCHEMA_VERSION,
    PromotionThresholds,
    check_checkpoint_promotion,
    load_calibration,
)


def _passed(path: Path, schema: str) -> bool:
    report = json.loads(path.read_text(encoding="utf-8"))
    return report.get("schema_version") == schema and report.get("passed") is True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--analytic", type=Path, required=True)
    parser.add_argument("--smoke", type=Path, required=True)
    parser.add_argument("--thresholds", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    thresholds = (
        PromotionThresholds(**load_config(args.thresholds))
        if args.thresholds is not None
        else PromotionThresholds()
    )
    report = check_checkpoint_promotion(
        json.loads(args.evaluation.read_text(encoding="utf-8")),
        load_calibration(args.calibration),
        thresholds=thresholds,
        analytic_passed=_passed(args.analytic, ANALYTIC_REPORT_SCHEMA_VERSION),
        smoke_passed=_passed(args.smoke, SMOKE_REPORT_SCHEMA_VERSION),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Temporal-depth promotion decision: {report['decision']}")
    if report["decision"] != "promote" and not args.report_only:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
