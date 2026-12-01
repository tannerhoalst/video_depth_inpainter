#!/usr/bin/env python3
"""Run analytic, resume-smoke, pilot training, calibration, evaluation, and promotion."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import torch
from temporal_depth.config import load_config
from tqdm import tqdm

from temporal_depth import (
    AnalyticOverfitConfig,
    PromotionThresholds,
    StabilizerTrainingConfig,
    TemporalDepthStabilizerConfig,
    TemporalPriorSelectionConfig,
    TemporalWindowDataset,
    TemporalWindowDatasetConfig,
    calibrate_temporal_prior_blend,
    check_checkpoint_promotion,
    evaluate_depth_methods,
    fit_evaluation_calibration,
    load_compatible_analytic_report,
    load_stabilizer_checkpoint,
    load_training_manifest_snapshot,
    run_analytic_overfit,
    run_one_batch_resume_smoke,
    train_stabilizer,
    validate_locked_temporal_prior_blend,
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
    workflow = tqdm(
        total=9,
        desc="Pilot workflow",
        unit="stage",
        dynamic_ncols=True,
        position=0,
        leave=True,
    )
    manifest, manifest_sha256 = load_training_manifest_snapshot(training.manifest)
    prior_payload = dict(payload.get("temporal_prior", {}))
    if "blend_ratios" in prior_payload:
        prior_payload["blend_ratios"] = tuple(prior_payload["blend_ratios"])
    prior_config = TemporalPriorSelectionConfig(**prior_payload)
    prior_dataset_config = TemporalWindowDatasetConfig(
        window_size=training.model.window_size,
        crop_height=training.crop_height,
        crop_width=training.crop_width,
        minimum_depth_m=training.model.minimum_depth_m,
        maximum_depth_m=training.model.maximum_depth_m,
        crop_mode="center",
        seed=training.seed,
    )
    workflow.set_postfix(stage="temporal-prior-calibration")
    prior_calibration = calibrate_temporal_prior_blend(
        TemporalWindowDataset(manifest, "calibration", prior_dataset_config),
        device=torch.device(training.device),
        config=prior_config,
        batch_size=1,
        progress_position=1,
        leave_progress=False,
    )
    _write(report_dir / "temporal_prior_calibration.json", prior_calibration)
    workflow.update()
    workflow.set_postfix(stage="locked-temporal-prior-validation")
    prior_validation = validate_locked_temporal_prior_blend(
        TemporalWindowDataset(manifest, "validation", prior_dataset_config),
        prior_calibration,
        device=torch.device(training.device),
        config=prior_config,
        batch_size=1,
        progress_position=1,
        leave_progress=False,
    )
    _write(report_dir / "temporal_prior_validation.json", prior_validation)
    workflow.update()
    if prior_validation["decision"] != "pass":
        workflow.close()
        raise RuntimeError(
            "The calibration-selected temporal prior failed locked validation; "
            "attention-model training was not started."
        )
    selected_prior_ratio = float(prior_calibration["selected_blend_ratio"])
    training = replace(
        training,
        model=replace(
            training.model,
            temporal_prior_blend_ratio=selected_prior_ratio,
        ),
    )
    analytic_payload = dict(payload.get("analytic", {}))
    model_payload = analytic_payload.pop("model", None)
    if model_payload is None:
        analytic_payload["model"] = training.model
    else:
        model_values = dict(model_payload)
        if "channels" in model_values:
            model_values["channels"] = tuple(model_values["channels"])
        model_values["temporal_prior_blend_ratio"] = selected_prior_ratio
        analytic_payload["model"] = TemporalDepthStabilizerConfig(**model_values)
    analytic_payload.setdefault("device", training.device)
    analytic_payload.setdefault("amp_dtype", training.amp_dtype)
    analytic_config = AnalyticOverfitConfig(**analytic_payload)
    reusable_analytic_raw = payload.get("reuse_analytic_report")
    if reusable_analytic_raw is None:
        workflow.set_postfix(stage="analytic-overfit")
        analytic = run_analytic_overfit(
            analytic_config,
            progress_position=1,
            leave_progress=False,
        )
    else:
        reusable_analytic = Path(str(reusable_analytic_raw))
        if not reusable_analytic.is_absolute():
            reusable_analytic = (
                args.config.parent / reusable_analytic
            ).resolve()
        workflow.set_postfix(stage="analytic-identity-check")
        analytic = load_compatible_analytic_report(
            reusable_analytic,
            analytic_config,
        )
    workflow.update()
    workflow.set_postfix(stage="resume-smoke")
    smoke = run_one_batch_resume_smoke(
        training,
        progress_position=1,
        leave_progress=False,
    )
    _write(report_dir / "analytic.json", analytic)
    _write(report_dir / "one_batch_smoke.json", smoke)
    workflow.update()

    workflow.set_postfix(stage="pilot-training")
    training_report = train_stabilizer(
        training,
        expected_manifest_sha256=manifest_sha256,
        resume=args.resume,
        progress_position=1,
        leave_progress=False,
    )
    _write(report_dir / "training.json", training_report)
    workflow.update()
    workflow.set_postfix(stage="calibration-evaluation")
    checkpoint = Path(training_report["inference_checkpoint"])
    model, _ = load_stabilizer_checkpoint(
        checkpoint,
        device=training.device,
        expected_sha256=training_report["inference_checkpoint_sha256"],
    )
    dataset_config = TemporalWindowDatasetConfig(
        window_size=model.config.window_size,
        crop_height=training.crop_height,
        crop_width=training.crop_width,
        minimum_depth_m=model.config.minimum_depth_m,
        maximum_depth_m=model.config.maximum_depth_m,
        crop_mode="center",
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
        description="Calibration baseline matrix",
        progress_position=1,
        leave_progress=False,
    )
    workflow.update()
    workflow.set_postfix(stage="validation-evaluation")
    validation_evaluation = evaluate_depth_methods(
        model,
        validation_dataset,
        device=torch.device(training.device),
        batch_size=1,
        description="Validation baseline matrix",
        progress_position=1,
        leave_progress=False,
    )
    workflow.update()
    for evaluation in (calibration_evaluation, validation_evaluation):
        evaluation["manifest_sha256"] = manifest_sha256
        evaluation["checkpoint_sha256"] = training_report[
            "inference_checkpoint_sha256"
        ]
    workflow.set_postfix(stage="confidence-calibration")
    calibration = fit_evaluation_calibration(calibration_evaluation)
    workflow.update()
    workflow.set_postfix(stage="promotion-decision")
    thresholds = PromotionThresholds(**dict(payload.get("promotion_thresholds", {})))
    promotion = check_checkpoint_promotion(
        validation_evaluation,
        calibration,
        thresholds=thresholds,
        analytic_passed=bool(analytic["passed"]),
        smoke_passed=bool(smoke["passed"]),
    )
    learned_checkpoint_qualified = bool(training_report["best_validation"])
    promotion["checks"]["learned_checkpoint_selected"] = learned_checkpoint_qualified
    if not learned_checkpoint_qualified:
        promotion["decision"] = "reject"
    _write(report_dir / "calibration_evaluation.json", calibration_evaluation)
    _write(report_dir / "validation_evaluation.json", validation_evaluation)
    _write(report_dir / "calibration.json", asdict(calibration))
    _write(report_dir / "promotion.json", promotion)
    learned_promoted = promotion["decision"] == "promote"
    deployment_method = (
        "learned-stabilizer"
        if learned_promoted
        else "calibrated-temporal-prior"
    )
    deployment = {
        "schema_version": "temporal-depth-pilot-deployment-v2",
        "decision": "pass",
        "selected_method": deployment_method,
        "learned_checkpoint_qualified": learned_checkpoint_qualified,
        "learned_promotion_decision": promotion["decision"],
        "inference_checkpoint": (
            training_report["inference_checkpoint"]
            if learned_promoted
            else None
        ),
        "inference_checkpoint_sha256": (
            training_report["inference_checkpoint_sha256"]
            if learned_promoted
            else None
        ),
        "evaluation_fallback_checkpoint": training_report[
            "prior_fallback_checkpoint"
        ],
        "evaluation_fallback_checkpoint_sha256": training_report[
            "prior_fallback_checkpoint_sha256"
        ],
        "checkpoint_selection": training_report["checkpoint_selection"],
        "locked_temporal_prior_blend_ratio": selected_prior_ratio,
        "temporal_prior_validation_decision": prior_validation["decision"],
    }
    _write(report_dir / "deployment.json", deployment)
    workflow.update()
    workflow.close()
    print(f"Pilot deployment gate: {deployment['decision']}")
    print(f"Selected temporal-depth method: {deployment['selected_method']}")
    print(
        "Learned attention refiner gate: "
        f"{promotion['decision']} ({'deployed' if learned_promoted else 'not deployed'})"
    )
    print(f"Locked temporal-prior blend ratio: {selected_prior_ratio:.4f}")


if __name__ == "__main__":
    main()
    calibrate_temporal_prior_blend,
