"""Fit the held-out binary reliability calibrator used by the geometry engine."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from geometry_engine.artifacts import GeometryDiagnostics
from geometry_engine.reliability import fit_reliability_calibrator, reliability_features


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="JSONL diagnostics + label file.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--l2", type=float, default=1e-3)
    args = parser.parse_args()
    rows = [
        json.loads(line)
        for line in args.input.read_text(encoding="utf-8").splitlines()
        if line
    ]
    diagnostics = [GeometryDiagnostics(**row["diagnostics"]) for row in rows]
    features = np.stack([reliability_features(value) for value in diagnostics])
    labels = np.asarray([row["label"] for row in rows], dtype=np.float64)
    coefficients = fit_reliability_calibrator(features, labels, l2=float(args.l2))
    payload = {
        "schema": "geometry_reliability/v1",
        "calibration_coefficients": coefficients,
        "sample_count": len(rows),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
