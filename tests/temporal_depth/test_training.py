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
    run_one_batch_resume_smoke,
    save_training_manifest,
    train_stabilizer,
    training,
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


def _training_manifest(
    tmp_path: Path,
    *,
    validation: bool = False,
    reject_flow: bool = False,
) -> Path:
    depth_identity = _identity("depth")
    flow_identity = _identity("flow")
    flow = FrozenBidirectionalRAFT(
        FrozenRAFTConfig(
            autocast_dtype=None,
            validity=CorrespondenceValidationConfig(
                minimum_confidence=1 if reject_flow else 0,
                maximum_occlusion_probability=1,
            ),
        ),
        estimator=_ZeroFlow(),
    )
    splits = {"train": (), "calibration": (), "validation": (), "test": ()}
    for split in ("train", "validation") if validation else ("train",):
        sequence = tmp_path / split
        (sequence / "image").mkdir(parents=True)
        (sequence / "depth").mkdir()
        for index in range(8):
            rgb = np.full((32, 32, 3), 64 + 3 * index + int(split == "validation"), dtype=np.uint8)
            Image.fromarray(rgb).save(sequence / "image" / f"{index:06d}.png")
            np.save(
                sequence / "depth" / f"{index:06d}.npy",
                np.full((32, 32), 2.0, dtype=np.float32),
            )
        entry = discover_prepared_sequence(sequence, source_group=split)
        precompute_depth_sequence(entry, _Depth(), depth_identity, device="cpu")
        precompute_flow_sequence(entry, flow, flow_identity, device="cpu")
        splits[split] = (entry,)
    manifest = TrainingManifest(
        splits=splits,
        depth_provider=depth_identity,
        flow_provider=flow_identity,
    )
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
    assert torch.equal(
        uninterrupted["rng_state"]["torch_cpu"], after_resume["rng_state"]["torch_cpu"]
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
        "frame_median",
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
    for name in ("temporal_prior", "stabilizer"):
        methods[name]["motion_compensated_temporal_gradient_mae"] = 0.0
    tied = _checkpoint_selection_measurements({"methods": methods}, config)
    assert tied["prior_temporal_improvement"] == 0
    assert not tied["eligible"]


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

@pytest.mark.parametrize("changed", ["image/000006.png", "depth/000006.npy"])
def test_resume_checks_sources_before_next_update(tmp_path, changed):
    config = _config(_training_manifest(tmp_path), tmp_path / "output")
    train_stabilizer(config, stop_after_steps=1)
    path = tmp_path / "train" / changed
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="checksum mismatch"):
        train_stabilizer(config)
    checkpoint = torch.load(config.output_dir / "training_latest.pt", weights_only=True)
    assert checkpoint["global_step"] == 1


@pytest.mark.parametrize("limit", [2, 3])
def test_terminal_candidate_evaluated_at_step_limit_and_off_cadence(tmp_path, limit):
    config = replace(
        _config(_training_manifest(tmp_path, validation=True), tmp_path / "run"),
        maximum_steps=limit,
        validation_every_epochs=5,
    )
    partial = train_stabilizer(config, stop_after_steps=1)
    assert not partial["validation"]
    finished = train_stabilizer(config)
    assert finished["validation"]["global_step"] == limit
    assert finished["validation"]["sample_count"] == 4
    if finished["best_validation"]:
        assert finished["best_validation"]["global_step"] == limit


def test_smoke_requires_learning_before_and_after_resume(tmp_path):
    config = _config(_training_manifest(tmp_path), tmp_path / "run")
    result = run_one_batch_resume_smoke(config)
    assert result["passed"]
    assert result["first_correction_gradient_norm"] > 0
    assert result["resumed_correction_gradient_norm"] > 0


def test_smoke_requires_the_optimizer_to_change_the_correction_head(tmp_path):
    config = replace(_config(_training_manifest(tmp_path), tmp_path / "run"), learning_rate=0)
    with pytest.raises(RuntimeError, match="no correction parameter update"):
        run_one_batch_resume_smoke(config)


def test_smoke_rejects_zero_gradient_with_valid_ground_truth(tmp_path):
    config = _config(_training_manifest(tmp_path, reject_flow=True), tmp_path / "run")
    with pytest.raises(RuntimeError, match="nonzero correction gradient"):
        run_one_batch_resume_smoke(config)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA FP16 scaler required")
def test_fp16_overflow_replays_accumulation_group_without_counting_a_step(tmp_path, monkeypatch):
    config = replace(
        _config(_training_manifest(tmp_path), tmp_path / "run"),
        device="cuda:0",
        amp_dtype="float16",
        maximum_steps=1,
        gradient_accumulation_steps=2,
    )
    observations = []
    original = training.compute_training_losses

    def overflow_once(model, batch, config, *, global_step):
        observations.append((global_step, batch.first_target_frame_indices.item()))
        losses = original(model, batch, config, global_step=global_step)
        if len(observations) == 2:
            losses["total"].register_hook(lambda grad: torch.full_like(grad, float("inf")))
        return losses

    monkeypatch.setattr(training, "compute_training_losses", overflow_once)
    result = train_stabilizer(config)
    ckpt = torch.load(result["checkpoint"], weights_only=True, map_location="cpu")
    assert len(observations) == 4 and observations[:2] == observations[2:]
    assert ckpt["scaler_state"]["scale"] == 32768
    assert ckpt["global_step"] == ckpt["scheduler_state"]["last_epoch"] == 1
    assert ckpt["sampler_state"]["cursor"] == 2
    assert {state["step"].item() for state in ckpt["optimizer_state"]["state"].values()} == {1}
    assert torch.count_nonzero(ckpt["model_state"]["correction_head.weight"]) > 0


def test_resume_at_an_already_reached_limit_preserves_state(tmp_path: Path) -> None:
    config = _config(_training_manifest(tmp_path), tmp_path / "run")
    zero = train_stabilizer(config, stop_after_steps=0)
    assert zero["global_step"] == zero["sampler_cursor"] == 0
    first = train_stabilizer(config, stop_after_steps=1)
    saved = Path(first["checkpoint"]).read_bytes()
    for limit in (1, 0):
        repeated = train_stabilizer(config, stop_after_steps=limit)
        assert repeated["global_step"] == first["global_step"] == 1
        assert repeated["metrics"] == first["metrics"]
        assert Path(repeated["checkpoint"]).read_bytes() == saved
    complete = train_stabilizer(config)
    assert train_stabilizer(config)["metrics"] == complete["metrics"]


def test_step_cap_above_epoch_budget_matches_uncapped_schedule(tmp_path: Path) -> None:
    config = replace(_config(_training_manifest(tmp_path), tmp_path / "uncapped"), epochs=1)
    reference = train_stabilizer(replace(config, maximum_steps=None))
    capped = train_stabilizer(replace(config, maximum_steps=100, output_dir=tmp_path / "capped"))
    assert reference["latest_checkpoint_sha256"] == capped["latest_checkpoint_sha256"]
    checkpoint = torch.load(capped["checkpoint"], weights_only=True)
    assert checkpoint["scheduler_state"]["_last_lr"] == [0.0]


def test_resume_rebuilds_a_replaced_prior_fallback(tmp_path: Path) -> None:
    config = _config(_training_manifest(tmp_path), tmp_path / "run")
    first = train_stabilizer(config, stop_after_steps=1)
    fallback = Path(first["prior_fallback_checkpoint"])
    fallback.write_bytes(Path(first["latest_checkpoint"]).read_bytes())
    repeated = train_stabilizer(config, stop_after_steps=1)
    _, metadata = load_stabilizer_checkpoint(
        fallback, expected_sha256=first["prior_fallback_checkpoint_sha256"]
    )
    assert metadata.global_step == metadata.epoch == 0
    assert metadata.sha256 == repeated["inference_checkpoint_sha256"]


def test_best_selection_recovers_from_an_interrupted_epoch_commit(tmp_path, monkeypatch):
    config = replace(
        _config(_training_manifest(tmp_path, validation=True), tmp_path / "run"),
        epochs=3,
        maximum_steps=None,
        checkpoint_every_steps=100,
    )

    def qualify(validation, _config):
        return {"eligible": True, "temporal_error": 1 / validation["global_step"]}

    monkeypatch.setattr(training, "_checkpoint_selection_measurements", qualify)
    first = train_stabilizer(config, stop_after_steps=3)
    assert first["best_validation"]["global_step"] == 3
    with monkeypatch.context() as fault:

        def interrupt(*args, **kwargs):
            raise InterruptedError("simulated interruption before optimizer state commit")

        fault.setattr(training, "save_training_checkpoint", interrupt)
        with pytest.raises(InterruptedError):
            train_stabilizer(config, stop_after_steps=6)

    report_path = config.output_dir / "validation_best.json"
    alias = config.output_dir / "stabilizer_best_constrained.pt"
    assert (config.output_dir / "stabilizer_best_step_00000006.pt").is_file()
    assert json.loads(report_path.read_text())["global_step"] == 3
    report_path.write_text(json.dumps({"global_step": 999, "checkpoint": "missing.pt"}))
    alias.write_bytes((config.output_dir / "stabilizer_best_step_00000006.pt").read_bytes())
    restored = train_stabilizer(config, stop_after_steps=3)
    assert restored["best_validation"] == first["best_validation"]
    assert json.loads(report_path.read_text()) == first["best_validation"]
    _, meta = load_stabilizer_checkpoint(
        alias, expected_sha256=first["inference_checkpoint_sha256"]
    )
    assert meta.global_step == 3

    # An old-format checkpoint can import the same verified alias.
    checkpoint = torch.load(first["checkpoint"], weights_only=True)
    checkpoint.pop("history")
    torch.save(checkpoint, first["checkpoint"])
    migrated = train_stabilizer(config, stop_after_steps=3)
    assert migrated["best_validation"] == first["best_validation"]


def test_run_binds_checkpoints_to_the_manifest_actually_loaded(tmp_path, monkeypatch):
    config = _config(_training_manifest(tmp_path), tmp_path / "run")
    original = training.compute_training_losses
    original_digest = training._config_sha256(config)

    def edit_manifest_while_training(*args, **kwargs):
        manifest = json.loads(config.manifest.read_text())
        manifest["splits"]["train"][0]["fps"] += 1
        config.manifest.write_text(json.dumps(manifest))
        return original(*args, **kwargs)

    monkeypatch.setattr(training, "compute_training_losses", edit_manifest_while_training)
    result = train_stabilizer(config, stop_after_steps=1)
    saved = torch.load(result["checkpoint"], weights_only=True)
    assert saved["config_sha256"] == original_digest
    with pytest.raises(ValueError, match="configuration changed across resume"):
        train_stabilizer(config)


def test_second_writer_cannot_reset_an_active_run(tmp_path, monkeypatch):
    config = _config(_training_manifest(tmp_path), tmp_path / "run")
    original = training.compute_training_losses

    def start_competing_writer(*args, **kwargs):
        with pytest.raises(RuntimeError, match="Another trainer"):
            train_stabilizer(config, resume=False)
        return original(*args, **kwargs)

    monkeypatch.setattr(training, "compute_training_losses", start_competing_writer)
    assert train_stabilizer(config, stop_after_steps=1)["global_step"] == 1


def test_partial_accumulation_matches_a_single_sparse_batch(tmp_path, monkeypatch):
    config = replace(_config(_training_manifest(tmp_path), tmp_path / "full"), maximum_steps=1)
    original = training.compute_training_losses

    def sparse_loss(model, batch, config, *, global_step):
        index = batch.first_target_frame_indices[:, None, None, None]
        valid = torch.arange(batch.rgb.shape[-1]) < 1 + 3 * index
        batch = replace(
            batch,
            ground_truth_valid=batch.ground_truth_valid & valid,
            ground_truth_depth_m=batch.ground_truth_depth_m * (0.4 + 0.2 * index),
        )
        return original(model, batch, config, global_step=global_step)

    monkeypatch.setattr(training, "compute_training_losses", sparse_loss)
    full = train_stabilizer(replace(config, batch_size=3))
    partial = train_stabilizer(
        replace(
            config, batch_size=2, gradient_accumulation_steps=2, output_dir=tmp_path / "partial"
        )
    )
    for key, value in full["metrics"].items():
        assert partial["metrics"][key] == pytest.approx(value, abs=2e-6, rel=1e-5), key
    full_state, partial_state = (
        torch.load(report["checkpoint"], weights_only=True)["optimizer_state"]["state"]
        for report in (full, partial)
    )
    for index, state in full_state.items():
        torch.testing.assert_close(
            partial_state[index]["exp_avg"], state["exp_avg"], rtol=1e-4, atol=1e-6
        )


@pytest.mark.parametrize("failure", ["gradient", "objective"])
def test_nonfinite_update_keeps_the_last_good_checkpoint(tmp_path, monkeypatch, failure):
    config = replace(
        _config(_training_manifest(tmp_path), tmp_path / "run"),
        gradient_clip_norm=0,
        gradient_accumulation_steps=2,
    )
    calls = 0

    def failing_loss(model, batch, config, *, global_step):
        nonlocal calls
        calls += 1
        loss = model.correction_head.bias.sum()
        if calls == 1:
            if failure == "gradient":
                loss.register_hook(lambda grad: torch.full_like(grad, float("nan")))
            else:
                loss = loss + float("inf")  # Finite derivative despite invalid forward value.
        return {"total": loss, "coverage/metric": loss.detach().new_ones(())}

    monkeypatch.setattr(training, "compute_training_losses", failing_loss)
    with pytest.raises((RuntimeError, FloatingPointError), match="non-finite|Nonfinite"):
        train_stabilizer(config)
    saved = torch.load(config.output_dir / "training_latest.pt", weights_only=True)
    assert saved["global_step"] == saved["sampler_state"]["cursor"] == 0
    assert saved["optimizer_state"]["state"] == {}


def test_dropped_context_learns_from_full_context_in_training(tmp_path, monkeypatch):
    config = _config(_training_manifest(tmp_path), tmp_path / "run")
    model = training.TemporalDepthStabilizer(config.model)
    dataset = TemporalWindowDataset(
        load_training_manifest(config.manifest),
        "train",
        TemporalWindowDatasetConfig(paired_targets=True),
    )
    batch = training.collate_paired_temporal_windows([dataset[0]])
    outputs = []
    forward = model.forward_encoded

    def record(window, features):
        output = forward(window, features)
        output.depth_m.retain_grad()
        outputs.append((bool(window.context_frame_valid.all()), output))
        return output

    monkeypatch.setattr(model, "forward_encoded", record)
    losses = training.compute_training_losses(model, batch, config, global_step=0)
    losses["cross_window"].backward()
    assert len(outputs) == 3
    for full_context, output in outputs:
        assert (output.depth_m.grad is None) == full_context


@pytest.mark.parametrize("name", ["learning_rate", "gradient_clip_norm"])
def test_nonfinite_optimizer_settings_rejected(tmp_path, name):
    with pytest.raises(ValueError, match=name):
        replace(_config(tmp_path / "manifest.json", tmp_path / "run"), **{name: float("inf")})


def test_median_start_keeps_the_deployment_fallback_at_the_prior(tmp_path):
    config = _config(_training_manifest(tmp_path), tmp_path / "run")
    config = replace(
        config, model=replace(config.model, frame_correction=True, frame_correction_start="median")
    )
    report = train_stabilizer(config, stop_after_steps=1)
    fallback, _ = load_stabilizer_checkpoint(Path(report["prior_fallback_checkpoint"]))
    assert fallback.config.frame_correction_start == "zero"
    assert fallback.config.temporal_prior_blend_ratio == config.model.temporal_prior_blend_ratio
