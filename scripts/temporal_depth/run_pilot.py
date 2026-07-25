#!/usr/bin/env python3
"""Run analytic, resume-smoke, pilot training, calibration, evaluation, and promotion."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch
from temporal_depth.config import load_config

from temporal_depth import (
    AnalyticOverfitConfig,
    PromotionThresholds,
    StabilizerTrainingConfig,
    TemporalDepthStabilizerConfig,
    TemporalWindowDataset,
    TemporalWindowDatasetConfig,
    check_checkpoint_promotion,
    evaluate_depth_methods,
    fit_confidence_calibration,
    load_stabilizer_checkpoint,
    load_training_manifest,
    run_analytic_overfit,
    run_one_batch_resume_smoke,
    train_stabilizer,
)


def _write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    payload = load_config(args.config)
    if "training" not in payload:
        raise ValueError("Pilot config must contain a training mapping.")
    training = StabilizerTrainingConfig.from_mapping(
        payload["training"],
        base_dir=args.config.parent,
    )
    report_dir_raw = Path(str(payload.get("report_dir", training.output_dir / "reports")))
    report_dir = (
        report_dir_raw
        if report_dir_raw.is_absolute()
        else (args.config.parent / report_dir_raw).resolve()
    )
    analytic_payload = dict(payload.get("analytic", {}))
    model_payload = analytic_payload.pop("model", None)
    if model_payload is None:
        analytic_payload["model"] = training.model
    else:
        model_values = dict(model_payload)
        if "channels" in model_values:
            model_values["channels"] = tuple(model_values["channels"])
        analytic_payload["model"] = TemporalDepthStabilizerConfig(**model_values)
    analytic_payload.setdefault("device", training.device)
    analytic_payload.setdefault("amp_dtype", training.amp_dtype)
    analytic = run_analytic_overfit(AnalyticOverfitConfig(**analytic_payload))
    smoke = run_one_batch_resume_smoke(training)
    _write(report_dir / "analytic.json", analytic)
    _write(report_dir / "one_batch_smoke.json", smoke)

    training_report = train_stabilizer(training, resume=args.resume)
    _write(report_dir / "training.json", training_report)
    checkpoint = Path(training_report["inference_checkpoint"])
    model, _ = load_stabilizer_checkpoint(
        checkpoint,
        device=training.device,
        expected_sha256=training_report["inference_checkpoint_sha256"],
    )
    manifest = load_training_manifest(training.manifest)
    dataset_config = TemporalWindowDatasetConfig(
        window_size=model.config.window_size,
        crop_height=training.crop_height,
        crop_width=training.crop_width,
        seed=training.seed,
    )
    calibration_dataset = TemporalWindowDataset(
        manifest,
        "calibration",
        dataset_config,
    )
    validation_dataset = TemporalWindowDataset(
        manifest,
        "validation",
        dataset_config,
    )
    calibration_evaluation = evaluate_depth_methods(
        model,
        calibration_dataset,
        device=torch.device(training.device),
        batch_size=1,
    )
    validation_evaluation = evaluate_depth_methods(
        model,
        validation_dataset,
        device=torch.device(training.device),
        batch_size=1,
    )
    for evaluation in (calibration_evaluation, validation_evaluation):
        evaluation["checkpoint_sha256"] = training_report[
            "inference_checkpoint_sha256"
        ]
    rows = calibration_evaluation["calibration_rows"]
    calibration = fit_confidence_calibration(
        torch.tensor(rows["confidence"]),
        torch.tensor(rows["improved"]),
    )
    thresholds = PromotionThresholds(**dict(payload.get("promotion_thresholds", {})))
    promotion = check_checkpoint_promotion(
        validation_evaluation,
        calibration,
        thresholds=thresholds,
        analytic_passed=bool(analytic["passed"]),
        smoke_passed=bool(smoke["passed"]),
    )
    _write(report_dir / "calibration_evaluation.json", calibration_evaluation)
    _write(report_dir / "validation_evaluation.json", validation_evaluation)
    _write(report_dir / "calibration.json", asdict(calibration))
    _write(report_dir / "promotion.json", promotion)
    print(f"Pilot promotion decision: {promotion['decision']}")


if __name__ == "__main__":
    main()
