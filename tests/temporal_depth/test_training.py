from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from temporal_depth import (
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
        "stabilizer",
    }
    assert evaluation["sample_count"] == len(dataset)
