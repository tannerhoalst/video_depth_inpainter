#!/usr/bin/env python3
"""Apply the locked Refiner release gates to an evaluation report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, cast

from refiner_ssm.promotion import PromotionPolicy, evaluate_refiner_promotion


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-relative-improvement", type=float, default=0.001)
    parser.add_argument("--max-mae-relative-regression", type=float, default=0.02)
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Write the decision without failing when the candidate is not promoted.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    payload = json.loads(args.evaluation.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("Evaluation report must contain a JSON object.")
    summary = payload.get("summary")
    if not isinstance(summary, Mapping):
        raise ValueError("Evaluation report is missing its summary object.")
    decision = evaluate_refiner_promotion(
        cast(Mapping[str, Any], summary),
        PromotionPolicy(
            min_relative_improvement=float(args.min_relative_improvement),
            max_mae_relative_regression=float(args.max_mae_relative_regression),
        ),
    )
    decision["evaluation"] = str(args.evaluation)
    checkpoint = payload.get("checkpoint")
    if checkpoint is not None:
        decision["checkpoint"] = str(checkpoint)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Refiner promotion decision: {decision['decision']}")
    print(f"Wrote promotion report to {args.out}")
    if not decision["promoted"] and not args.report_only:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
