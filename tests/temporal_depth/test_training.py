from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from temporal_depth.training import _checkpoint_selection_measurements
from torch import nn

from temporal_depth import (
    PRIOR_CALIBRATION_SCHEMA_VERSION,
    CalibratedTemporalDepthPriorConfig,
    CorrespondenceValidationConfig,
    FrozenBidirectionalRAFT,
    FrozenRAFTConfig,
    ProviderIdentity,
    StabilizerTrainingConfig,
    TemporalDepthStabilizerConfig,
    TemporalWindowDataset,
    TemporalWindowDatasetConfig,
    TrainingManifest,
    discover_prepared_sequence,
    evaluate_depth_methods,
    load_stabilizer_checkpoint,
    load_training_manifest,
    precompute_depth_sequence,
    precompute_flow_sequence,
    save_training_manifest,
    train_stabilizer,
)


class _Depth:
    def __call__(self, rgb: torch.Tensor) -> torch.Tensor:
        luminance = rgb.mean(dim=1)[0]
        return 1.8 + 0.2 * luminance


class _ZeroFlow(nn.Module):
    def forward(self, image1: torch.Tensor, image2: torch.Tensor) -> torch.Tensor:
        del image2
        return torch.zeros(
            (image1.shape[0], 2, image1.shape[-2], image1.shape[-1]),
            device=image1.device,
        )


def _identity(name: str) -> ProviderIdentity:
    digest = hashlib.sha256(name.encode()).hexdigest()
    return ProviderIdentity(name, "1", digest, digest)


def _training_manifest(tmp_path: Path) -> Path:
    sequence = tmp_path / "sequence"
    (sequence / "image").mkdir(parents=True)
    (sequence / "depth").mkdir()
    for index in range(8):
        rgb = np.full((32, 32, 3), 64 + 3 * index, dtype=np.uint8)
        Image.fromarray(rgb).save(sequence / "image" / f"{index:06d}.png")
        np.save(
            sequence / "depth" / f"{index:06d}.npy",
            np.full((32, 32), 2.0, dtype=np.float32),
        )
    entry = discover_prepared_sequence(sequence, source_group="group")
    depth_identity = _identity("depth")
    flow_identity = _identity("flow")
    manifest = TrainingManifest(
        splits={
            "train": (entry,),
            "calibration": (),
            "validation": (),
            "test": (),
        },
        depth_provider=depth_identity,
        flow_provider=flow_identity,
    )
    flow = FrozenBidirectionalRAFT(
        FrozenRAFTConfig(
            autocast_dtype=None,
            validity=CorrespondenceValidationConfig(
                minimum_confidence=0,
                maximum_occlusion_probability=1,
            ),
        ),
        estimator=_ZeroFlow(),
    )
    precompute_depth_sequence(entry, _Depth(), depth_identity, device="cpu")
    precompute_flow_sequence(entry, flow, flow_identity, device="cpu")
    path = tmp_path / "manifest.json"
    save_training_manifest(path, manifest)
    return path


def _config(manifest: Path, output_dir: Path) -> StabilizerTrainingConfig:
    return StabilizerTrainingConfig(
        manifest=manifest,
        output_dir=output_dir,
        model=TemporalDepthStabilizerConfig(
            channels=(8, 8, 8),
            attention_samples=1,
        ),
        epochs=2,
        batch_size=1,
        learning_rate=1e-3,
        warmup_steps=0,
        maximum_steps=3,
        checkpoint_every_steps=1,
        crop_height=32,
        crop_width=32,
        seed=17,
        device="cpu",
        amp_dtype="float32",
    )


def test_interrupted_training_resumes_bit_exactly(tmp_path: Path) -> None:
    manifest = _training_manifest(tmp_path)
    continuous = _config(manifest, tmp_path / "continuous")
    resumed = _config(manifest, tmp_path / "resumed")

    uninterrupted_report = train_stabilizer(continuous)
    partial_report = train_stabilizer(resumed, stop_after_steps=1)
    resumed_report = train_stabilizer(resumed)

    assert uninterrupted_report["global_step"] == 3
    assert partial_report["global_step"] == 1
    assert resumed_report["global_step"] == 3
    assert resumed_report["checkpoint_selection"] == (
        "calibrated-temporal-prior-fallback-no-qualifying-learned-checkpoint"
    )
    assert resumed_report["inference_checkpoint"] == resumed_report["prior_fallback_checkpoint"]
    uninterrupted = torch.load(
        continuous.output_dir / "training_latest.pt",
        map_location="cpu",
        weights_only=True,
    )
    after_resume = torch.load(
        resumed.output_dir / "training_latest.pt",
        map_location="cpu",
        weights_only=True,
    )
    assert uninterrupted["scheduler_state"] == after_resume["scheduler_state"]
    for name, tensor in uninterrupted["model_state"].items():
        torch.testing.assert_close(tensor, after_resume["model_state"][name], rtol=0, atol=0)

    model, _ = load_stabilizer_checkpoint(
        Path(resumed_report["inference_checkpoint"]),
        expected_sha256=resumed_report["inference_checkpoint_sha256"],
    )
    dataset = TemporalWindowDataset(
        load_training_manifest(manifest),
        "train",
        TemporalWindowDatasetConfig(crop_height=32, crop_width=32),
    )
    evaluation = evaluate_depth_methods(
        model,
        dataset,
        device="cpu",
        show_progress=False,
    )

    assert set(evaluation["methods"]) == {
        "raw_depth_pro",
        "ema",
        "flow_robust",
        "temporal_prior",
        "stabilizer",
    }
    assert evaluation["sample_count"] == len(dataset)


def test_training_completes_every_epoch_with_partial_accumulation(
    tmp_path: Path,
) -> None:
    manifest = _training_manifest(tmp_path)
    config = replace(
        _config(manifest, tmp_path / "complete-epochs"),
        epochs=2,
        maximum_steps=None,
        gradient_accumulation_steps=2,
    )

    report = train_stabilizer(config)

    assert report["global_step"] == 4
    assert report["epoch"] == 2


def test_checkpoint_selection_requires_improvement_over_temporal_prior(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path / "manifest.json", tmp_path / "output")
    methods = {
        "raw_depth_pro": {
            "metric_log_mae": 1.0,
            "boundary_gradient_mae": 0.1,
        },
        "temporal_prior": {
            "motion_compensated_temporal_gradient_mae": 0.08,
        },
        "stabilizer": {
            "motion_compensated_temporal_gradient_mae": 0.09,
            "metric_log_mae": 0.9,
            "boundary_gradient_mae": 0.1,
        },
    }

    rejected = _checkpoint_selection_measurements(
        {"methods": methods},
        config,
    )
    methods["stabilizer"]["motion_compensated_temporal_gradient_mae"] = 0.07
    accepted = _checkpoint_selection_measurements(
        {"methods": methods},
        config,
    )

    assert not rejected["eligible"]
    assert rejected["prior_temporal_improvement"] < 0
    assert accepted["eligible"]
    assert accepted["prior_temporal_improvement"] > 0.05


def test_training_rejects_calibration_from_a_different_prior_algorithm(
    tmp_path: Path,
) -> None:
    calibration_path = tmp_path / "calibration.json"
    calibration = {
        "schema_version": PRIOR_CALIBRATION_SCHEMA_VERSION,
        "decision": "pass",
        "selected_blend_ratio": 0.4,
        "prior_config": asdict(
            CalibratedTemporalDepthPriorConfig(
                window_size=5,
                blend_ratio=1.0,
                maximum_log_inverse_depth_correction=0.2,
            )
        ),
    }
    calibration_path.write_text(json.dumps(calibration), encoding="utf-8")

    with pytest.raises(ValueError, match="algorithm configuration"):
        StabilizerTrainingConfig.from_mapping(
            {
                "manifest": "manifest.json",
                "output_dir": "output",
                "temporal_prior_calibration": calibration_path.name,
                "model": {"window_size": 5},
            },
            base_dir=tmp_path,
        )
