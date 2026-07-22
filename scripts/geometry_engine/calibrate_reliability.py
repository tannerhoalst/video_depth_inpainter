"""Fit the held-out binary reliability calibrator used by the geometry engine."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import yaml
from geometry_engine.artifacts import GeometryDiagnostics
from geometry_engine.reliability import fit_reliability_calibrator, reliability_features


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="JSONL diagnostics + label file.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--l2", type=float, default=1e-3)
    parser.add_argument("--target-precision", type=float, default=0.95)
    parser.add_argument("--minimum-samples", type=int, default=1000)
    parser.add_argument("--allow-small-pilot", action="store_true")
    parser.add_argument("--base-config", type=Path)
    parser.add_argument("--config-output", type=Path)
    args = parser.parse_args()
    rows = [
        json.loads(line)
        for line in args.input.read_text(encoding="utf-8").splitlines()
        if line
    ]
    diagnostics = [GeometryDiagnostics(**row["diagnostics"]) for row in rows]
    features = np.stack([reliability_features(value) for value in diagnostics])
    labels = np.asarray([row["label"] for row in rows], dtype=np.float64)
    positive_count = int(labels.sum())
    negative_count = int(labels.size - positive_count)
    if len(rows) < args.minimum_samples and not args.allow_small_pilot:
        raise ValueError(
            f"Refusing to lock calibration from {len(rows)} rows; "
            f"at least {args.minimum_samples} are required."
        )
    if not 0 < args.target_precision <= 1:
        raise ValueError("--target-precision must lie in (0,1].")
    coefficients = fit_reliability_calibrator(features, labels, l2=float(args.l2))
    design = np.concatenate((np.ones((len(features), 1)), features), axis=1)
    logits = np.clip(design @ np.asarray(coefficients), -40.0, 40.0)
    probabilities = 1.0 / (1.0 + np.exp(-logits))
    candidates = np.unique(np.concatenate(([0.0, 1.0], probabilities)))
    selected: tuple[float, float, float] | None = None
    for threshold in candidates:
        prediction = probabilities >= threshold
        true_positive = int(np.sum(prediction & (labels == 1)))
        false_positive = int(np.sum(prediction & (labels == 0)))
        false_negative = int(np.sum(~prediction & (labels == 1)))
        precision = true_positive / max(true_positive + false_positive, 1)
        recall = true_positive / max(true_positive + false_negative, 1)
        if precision >= args.target_precision and (
            selected is None
            or recall > selected[2]
            or (recall == selected[2] and threshold < selected[0])
        ):
            selected = (float(threshold), float(precision), float(recall))
    if selected is None:
        raise RuntimeError("No reliability threshold satisfies the requested precision.")
    decision_threshold, precision, recall = selected
    brier = float(np.mean((probabilities - labels) ** 2))
    log_loss = float(
        -np.mean(
            labels * np.log(probabilities + 1e-12)
            + (1.0 - labels) * np.log(1.0 - probabilities + 1e-12)
        )
    )
    payload = {
        "schema": "geometry_reliability/v2",
        "calibration_coefficients": coefficients,
        "minimum_pair_reliability": decision_threshold,
        "sample_count": len(rows),
        "positive_count": positive_count,
        "negative_count": negative_count,
        "target_precision": float(args.target_precision),
        "precision": precision,
        "recall": recall,
        "brier_score": brier,
        "log_loss": log_loss,
        "locked": bool(len(rows) >= args.minimum_samples and math.isfinite(log_loss)),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if (args.base_config is None) != (args.config_output is None):
        raise ValueError("--base-config and --config-output must be supplied together.")
    if args.base_config is not None and args.config_output is not None:
        config = yaml.safe_load(args.base_config.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ValueError("Base geometry config must be a mapping.")
        reliability = dict(config.get("reliability", {}))
        reliability["calibration_coefficients"] = list(coefficients)
        reliability["minimum_pair_reliability"] = decision_threshold
        config["reliability"] = reliability
        args.config_output.parent.mkdir(parents=True, exist_ok=True)
        args.config_output.write_text(
            yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
