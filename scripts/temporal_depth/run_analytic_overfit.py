#!/usr/bin/env python3
"""Run the deterministic injected-flicker analytic overfit gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from temporal_depth.config import load_config

from temporal_depth import AnalyticOverfitConfig, run_analytic_overfit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    payload = load_config(args.config)
    model_payload = payload.pop("model", None)
    if model_payload is not None:
        from temporal_depth import TemporalDepthStabilizerConfig

        if "channels" in model_payload:
            model_payload["channels"] = tuple(model_payload["channels"])
        payload["model"] = TemporalDepthStabilizerConfig(**model_payload)
    config = AnalyticOverfitConfig(**payload)
    report = run_analytic_overfit(config)
    report_path = args.report or args.config.with_suffix(".report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote analytic report to {report_path}")


if __name__ == "__main__":
    main()
