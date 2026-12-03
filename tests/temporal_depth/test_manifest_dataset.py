from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from temporal_depth import (
    CorrespondenceValidationConfig,
    FrozenBidirectionalRAFT,
    FrozenRAFTConfig,
    ProviderIdentity,
    TemporalWindowDataset,
    TemporalWindowDatasetConfig,
    TrainingManifest,
    collate_paired_temporal_windows,
    collate_temporal_windows,
    discover_prepared_sequence,
    load_tensor_artifact,
    load_training_manifest,
    normalize_single_depth_map,
    precompute_depth_sequence,
    precompute_flow_sequence,
    save_training_manifest,
    write_tensor_artifact,
)


class _MetricDepth:
    def __init__(self) -> None:
        self.calls = 0
        self.focal_lengths: list[float | None] = []

    def __call__(
        self,
        rgb: torch.Tensor,
        *,
        focal_length_px: float | None = None,
    ) -> torch.Tensor:
        self.calls += 1
        self.focal_lengths.append(focal_length_px)
        return torch.full(rgb.shape[-2:], 2.0, device=rgb.device)


class _CountingZeroFlow(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def forward(self, image1: torch.Tensor, image2: torch.Tensor) -> torch.Tensor:
        del image2
        self.calls += 1
        return torch.zeros(
            (image1.shape[0], 2, image1.shape[-2], image1.shape[-1]),
            device=image1.device,
        )


def _identity(name: str) -> ProviderIdentity:
    digest = hashlib.sha256(name.encode()).hexdigest()
    return ProviderIdentity(
        name=name,
        version="1",
        checkpoint_sha256=digest,
        config_sha256=digest,
    )


def _prepared_sequence(root: Path, frame_count: int = 7) -> None:
    (root / "image").mkdir(parents=True)
    (root / "depth").mkdir()
    for index in range(frame_count):
        horizontal = np.arange(40, dtype=np.uint8)[None, :, None]
        vertical = np.arange(36, dtype=np.uint8)[:, None, None]
        rgb = np.broadcast_to(
            32 + index + horizontal + vertical,
            (36, 40, 3),
        ).copy()
        Image.fromarray(rgb).save(root / "image" / f"{index:06d}.png")
        np.save(
            root / "depth" / f"{index:06d}.npy",
            np.full((36, 40), 2.0 + 0.01 * index, dtype=np.float32),
        )


def _manifest(root: Path) -> TrainingManifest:
    depth_provider = _identity("depth")
    flow_provider = _identity("flow")
    entry = discover_prepared_sequence(
        root,
        source_group="environment-a",
        fps=10,
    )
    return TrainingManifest(
        splits={
            "train": (entry,),
            "calibration": (),
            "validation": (),
            "test": (),
        },
        depth_provider=depth_provider,
        flow_provider=flow_provider,
    )


def test_single_depth_output_normalization_preserves_spatial_axes() -> None:
    expected = torch.arange(20, dtype=torch.float32).reshape(4, 5)

    for value in (expected, expected[None], expected[None, None]):
        normalized = normalize_single_depth_map(value, (4, 5))
        assert normalized.shape == (4, 5)
        assert torch.equal(normalized, expected)

    with pytest.raises(ValueError, match="exactly one map"):
        normalize_single_depth_map(expected.repeat(2, 1, 1), (4, 5))
    with pytest.raises(ValueError, match="spatial dimensions"):
        normalize_single_depth_map(expected, (5, 4))


def test_manifest_round_trip_and_source_group_leakage(tmp_path: Path) -> None:
    sequence = tmp_path / "sequence"
    _prepared_sequence(sequence)
    hashed_files: list[Path] = []
    discover_prepared_sequence(
        sequence,
        sequence_id="progress-check",
        source_group="progress-check",
        file_hashed=hashed_files.append,
    )
    manifest = _manifest(sequence)
    path = tmp_path / "manifest.json"

    save_training_manifest(path, manifest)
    loaded = load_training_manifest(path)

    assert loaded.entries("train")[0].rgb_files == manifest.entries("train")[0].rgb_files
    assert loaded.entries("train")[0].rgb_sha256 == manifest.entries("train")[0].rgb_sha256
    assert len(hashed_files) == 14
    assert len(set(hashed_files)) == 14
    leaked = discover_prepared_sequence(
        sequence,
        sequence_id="other",
        source_group="environment-a",
    )
    with pytest.raises(ValueError, match="leaks"):
        TrainingManifest(
            splits={
                "train": manifest.entries("train"),
                "calibration": (leaked,),
                "validation": (),
                "test": (),
            },
            depth_provider=manifest.depth_provider,
            flow_provider=manifest.flow_provider,
        )


def test_discovery_can_bound_a_pilot_sequence_before_hashing(tmp_path: Path) -> None:
    sequence = tmp_path / "sequence"
    _prepared_sequence(sequence, frame_count=9)
    hashed_files: list[Path] = []

    entry = discover_prepared_sequence(
        sequence,
        maximum_frames=5,
        file_hashed=hashed_files.append,
    )

    assert entry.frame_count == 5
    assert entry.shot_boundaries == (0, 5)
    assert len(hashed_files) == 10
    assert entry.rgb_files[-1] == "image/000004.png"
    with pytest.raises(ValueError, match="cannot be combined"):
        discover_prepared_sequence(
            sequence,
            maximum_frames=5,
            shot_boundaries=(0, 5),
        )


def test_resumable_precompute_and_five_frame_loading(tmp_path: Path) -> None:
    sequence = tmp_path / "sequence"
    _prepared_sequence(sequence)
    manifest = _manifest(sequence)
    entry = manifest.entries("train")[0]
    depth = _MetricDepth()
    estimator = _CountingZeroFlow()
    flow = FrozenBidirectionalRAFT(
        FrozenRAFTConfig(
            autocast_dtype=None,
            validity=CorrespondenceValidationConfig(
                minimum_confidence=0,
                maximum_occlusion_probability=1,
            ),
        ),
        estimator=estimator,
    )
    depth_events: list[str] = []
    flow_events: list[str] = []

    depth_first = precompute_depth_sequence(
        entry,
        depth,
        manifest.depth_provider,
        device="cpu",
        progress=depth_events.append,
    )
    flow_first = precompute_flow_sequence(
        entry,
        flow,
        manifest.flow_provider,
        device="cpu",
        progress=flow_events.append,
    )
    depth_second = precompute_depth_sequence(
        entry,
        depth,
        manifest.depth_provider,
        device="cpu",
        progress=depth_events.append,
    )
    flow_second = precompute_flow_sequence(
        entry,
        flow,
        manifest.flow_provider,
        device="cpu",
        progress=flow_events.append,
    )

    assert depth_first["computed"] == 7
    assert depth_second["reused"] == 7
    assert depth.calls == 7
    assert flow_first["computed_pairs"] == 11
    assert flow_second["reused_pairs"] == 11
    assert estimator.calls == 11
    assert depth_events == ["computed"] * 7 + ["reused"] * 7
    assert flow_events == ["computed"] * 11 + ["reused"] * 11
    pair_paths = sorted((sequence / entry.correspondence_dir).glob("*.npz"))
    assert len(pair_paths) == 11
    pair = load_tensor_artifact(
        pair_paths[0],
        expected_kind="correspondence-pair",
    )
    assert set(pair.tensors) == {
        "low_frame_index",
        "high_frame_index",
        "full_height",
        "full_width",
        "storage_downsample",
        "flow_low_to_high",
        "confidence_low_to_high",
        "valid_low_to_high",
        "flow_high_to_low",
        "confidence_high_to_low",
        "valid_high_to_low",
    }
    assert pair.tensors["flow_low_to_high"].shape == (2, 9, 10)
    assert pair.tensors["flow_low_to_high"].dtype == torch.float16
    assert pair.tensors["confidence_low_to_high"].dtype == torch.float16
    assert pair.tensors["valid_low_to_high"].dtype == torch.bool

    dataset = TemporalWindowDataset(
        manifest,
        "train",
        TemporalWindowDatasetConfig(crop_height=32, crop_width=32),
    )
    sample = dataset[0]
    following_sample = dataset[1]
    batch = collate_temporal_windows([sample, sample])

    assert len(dataset) == 3
    assert batch.model.rgb.shape == (2, 5, 3, 32, 32)
    assert batch.model.flow_target_to_frame.shape == (2, 5, 2, 32, 32)
    assert batch.ground_truth_depth_m.shape == (2, 5, 32, 32)
    assert not batch.model.correspondence_valid[:, 2].any()
    torch.testing.assert_close(sample["rgb"][1:], following_sample["rgb"][:-1])

    paired_dataset = TemporalWindowDataset(
        manifest,
        "train",
        TemporalWindowDatasetConfig(
            crop_height=32,
            crop_width=32,
            paired_targets=True,
        ),
    )
    paired = collate_paired_temporal_windows(
        [paired_dataset[0], paired_dataset[0]]
    )
    first = paired.window(0)
    second = paired.window(1)

    assert len(paired_dataset) == 2
    assert paired.rgb.shape == (2, 6, 3, 32, 32)
    assert paired.flow_target_to_frame.shape == (2, 2, 5, 2, 32, 32)
    assert first.target_frame_indices.tolist() == [2, 2]
    assert second.target_frame_indices.tolist() == [3, 3]
    torch.testing.assert_close(first.model.rgb[:, 1:], second.model.rgb[:, :-1])


def test_changed_rgb_invalidates_only_dependent_depth_and_flow_artifacts(
    tmp_path: Path,
) -> None:
    sequence = tmp_path / "sequence"
    _prepared_sequence(sequence)
    manifest = _manifest(sequence)
    entry = manifest.entries("train")[0]
    depth = _MetricDepth()
    estimator = _CountingZeroFlow()
    flow = FrozenBidirectionalRAFT(
        FrozenRAFTConfig(
            autocast_dtype=None,
            validity=CorrespondenceValidationConfig(
                minimum_confidence=0,
                maximum_occlusion_probability=1,
            ),
        ),
        estimator=estimator,
    )
    precompute_depth_sequence(entry, depth, manifest.depth_provider, device="cpu")
    precompute_flow_sequence(entry, flow, manifest.flow_provider, device="cpu")

    changed = np.full((36, 40, 3), 240, dtype=np.uint8)
    Image.fromarray(changed).save(sequence / "image" / "000003.png")
    updated_manifest = _manifest(sequence)
    updated_entry = updated_manifest.entries("train")[0]
    depth_report = precompute_depth_sequence(
        updated_entry,
        depth,
        updated_manifest.depth_provider,
        device="cpu",
    )
    flow_report = precompute_flow_sequence(
        updated_entry,
        flow,
        updated_manifest.flow_provider,
        device="cpu",
    )

    assert depth_report["computed"] == 1
    assert depth_report["reused"] == 6
    assert flow_report["computed_pairs"] == 4
    assert flow_report["reused_pairs"] == 7


def test_known_focal_is_recorded_and_invalidates_depth_only(tmp_path: Path) -> None:
    sequence = tmp_path / "sequence"
    _prepared_sequence(sequence)
    manifest = _manifest(sequence)
    entry = manifest.entries("train")[0]
    depth = _MetricDepth()

    first = precompute_depth_sequence(
        entry,
        depth,
        manifest.depth_provider,
        device="cpu",
        focal_length_px=320.0,
    )
    second = precompute_depth_sequence(
        entry,
        depth,
        manifest.depth_provider,
        device="cpu",
        focal_length_px=320.0,
    )
    changed = precompute_depth_sequence(
        entry,
        depth,
        manifest.depth_provider,
        device="cpu",
        focal_length_px=321.0,
    )
    artifact = load_tensor_artifact(
        sequence / entry.depthpro_dir / "000000.npz",
        expected_kind="raw-depth",
    )

    assert first["computed"] == 7
    assert second["reused"] == 7
    assert changed["computed"] == 7
    assert depth.focal_lengths == [320.0] * 7 + [321.0] * 7
    assert float(artifact.tensors["focal_length_px"]) == 321.0


def test_manifest_rejects_shifted_depth_ids_even_at_equal_counts(tmp_path):
    _prepared_sequence(tmp_path)
    entry = discover_prepared_sequence(tmp_path)
    depths = entry.ground_truth_files
    with pytest.raises(ValueError, match="frame ID mismatch"):
        replace(entry, ground_truth_files=depths[1:] + depths[:1])
    (tmp_path / depths[0]).rename(tmp_path / "depth" / "000007.npy")
    with pytest.raises(ValueError, match="Missing depth for RGB frame ID"):
        discover_prepared_sequence(tmp_path, maximum_frames=5)


def test_caches_must_match_the_source_grid_before_cropping_and_on_resume(tmp_path):
    _prepared_sequence(tmp_path, frame_count=5)
    manifest = _manifest(tmp_path)
    entry = manifest.entries("train")[0]
    depth_provider = _MetricDepth()
    precompute_depth_sequence(entry, depth_provider, manifest.depth_provider, device="cpu")
    flow_provider = FrozenBidirectionalRAFT(
        FrozenRAFTConfig(autocast_dtype=None), estimator=_CountingZeroFlow()
    )
    precompute_flow_sequence(entry, flow_provider, manifest.flow_provider, device="cpu")
    dataset = TemporalWindowDataset(
        manifest, "train", TemporalWindowDatasetConfig(crop_height=32, crop_width=32)
    )
    depth_path = tmp_path / entry.depthpro_dir / "000002.npz"
    corrupt = load_tensor_artifact(depth_path)
    for fields, message in (
        ({"valid": torch.ones(1, 40, dtype=torch.bool)}, "validity"),
        ({"depth_m": torch.ones(64, 64)}, "Raw depth"),
    ):
        write_tensor_artifact(
            depth_path, metadata=corrupt.metadata, tensors={**corrupt.tensors, **fields}
        )
        with pytest.raises(ValueError, match=message):
            dataset[0]
        repaired = precompute_depth_sequence(
            entry, depth_provider, manifest.depth_provider, device="cpu"
        )
        assert repaired["computed"] == 1 and repaired["reused"] == 4

    pair_path = tmp_path / entry.correspondence_dir / "000000_000002.npz"
    pair = load_tensor_artifact(pair_path)
    write_tensor_artifact(
        pair_path,
        metadata=pair.metadata,
        tensors={**pair.tensors, "flow_high_to_low": torch.zeros(2, 5, 5, dtype=torch.float16)},
    )
    with pytest.raises(ValueError, match="flow_high_to_low"):
        dataset[0]
    repaired = precompute_flow_sequence(entry, flow_provider, manifest.flow_provider, device="cpu")
    assert repaired["computed_pairs"] == 1
    pair = load_tensor_artifact(pair_path)
    # 35 and 36 both compact to 9 rows. Internal cache dimensions alone cannot detect this.
    write_tensor_artifact(
        pair_path,
        metadata=pair.metadata,
        tensors={**pair.tensors, "full_height": torch.tensor(35)},
    )
    with pytest.raises(ValueError, match="does not match the RGB grid"):
        dataset[0]
    repaired = precompute_flow_sequence(entry, flow_provider, manifest.flow_provider, device="cpu")
    assert repaired["computed_pairs"] == 1
    pair = load_tensor_artifact(pair_path)
    fields = dict(pair.tensors)
    # Four full-resolution pixels of horizontal motion, valid throughout the crop in the source.
    fields["flow_high_to_low"][0].fill_(1)
    fields["valid_high_to_low"].fill_(True)
    fields["confidence_high_to_low"].fill_(1)
    write_tensor_artifact(pair_path, metadata=pair.metadata, tensors=fields)
    cropped = dataset[0]
    mask = cropped["correspondence_valid"][0, 0]
    assert mask[:, :-4].all() and not mask[:, -4:].any()
    assert not cropped["correspondence_confidence"][0, 0, :, -4:].any()

    # A newly fingerprinted label can still have the wrong resolution.
    np.save(tmp_path / "depth/000002.npy", np.ones((64, 64), dtype=np.float32))
    new_manifest = _manifest(tmp_path)
    with pytest.raises(ValueError, match="Ground truth.*RGB grid"):
        TemporalWindowDataset(new_manifest, "train", dataset.config)[0]


def test_simulator_training_window_needs_no_flow_cache(tmp_path):
    from temporal_depth.rigid_flow import TrainingCamera

    root = tmp_path / "sequence"
    _prepared_sequence(root)
    manifest = _manifest(root)
    (entry,) = manifest.entries("train")
    camera = TrainingCamera(
        (36, 40),
        [[32, 0, 19.5], [0, 32, 17.5], [0, 0, 1]],
        [np.eye(4).tolist()] * entry.frame_count,
    )
    entry = replace(entry, training_camera=camera)
    split = {**manifest.splits, "train": (entry,)}
    manifest = replace(manifest, splits=split)
    path = tmp_path / "geometry.json"
    save_training_manifest(path, manifest)
    precompute_depth_sequence(entry, _MetricDepth(), manifest.depth_provider, device="cpu")
    windows = TemporalWindowDataset(
        load_training_manifest(path),
        "train",
        TemporalWindowDatasetConfig(paired_targets=True, crop_height=32, crop_width=32),
    )
    sample = windows[0]
    assert sample["correspondence_valid"][:, 1].any()
    assert not sample["correspondence_valid"][:, 2].any()
    assert sample["flow_target_to_frame"].shape == (2, 5, 2, 32, 32)
    assert not (root / entry.correspondence_dir).exists()
    with pytest.raises(ValueError, match="training-split"):
        replace(manifest, splits={**split, "train": (), "validation": (entry,)})


@pytest.mark.parametrize("symmetric", [False, True])
def test_rgbd_pilot_resumes_without_flow_caches(tmp_path, monkeypatch, symmetric):
    from temporal_depth.rgbd_smoother import load_rgbd_smoother

    from temporal_depth import rgbd_training

    entries = {}
    for split in ("train", "validation"):
        root = tmp_path / split
        _prepared_sequence(root)
        for path in (root / "depth").glob("*.npy"):
            depth = np.load(path)
            depth[:, 20:] += 2.0
            np.save(path, depth)
        np.save(root / "K.npy", np.array([[30, 0, 19], [0, 30, 17], [0, 0, 1]]))
        np.save(root / "poses.npy", np.repeat(np.eye(4)[None], 7, axis=0))
        entry = discover_prepared_sequence(root, sequence_id=split, source_group=split, fps=10)
        precompute_depth_sequence(entry, _MetricDepth(), _identity("depth"), device="cpu")
        entries[split] = (entry,)
    manifest = TrainingManifest(
        {**entries, "calibration": (), "test": ()}, _identity("depth"), _identity("unused")
    )
    path = tmp_path / "manifest.json"
    save_training_manifest(path, manifest)
    config = rgbd_training.RGBDTrainingConfig(
        path, tmp_path, tmp_path / "run", epochs=2, crop_height=32, crop_width=32, device="cpu",
        symmetric_depth_weights=symmetric,
    )
    save = rgbd_training._atomic_torch_save

    def interrupt_after_epoch(path, state):
        save(path, state)
        raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(rgbd_training, "_atomic_torch_save", interrupt_after_epoch)
        with pytest.raises(InterruptedError):
            rgbd_training.train_rgbd(config, resume=False, smoke=False)
    report = rgbd_training.train_rgbd(config, resume=True, smoke=False)
    assert [epoch["steps"] for epoch in report["epochs"]] == [2, 2]
    assert report["selected_epoch"] == 0  # Constant raw estimates give every method the same depth.
    model = load_rgbd_smoother(config.output_dir / "training.pt")
    assert model.symmetric_depth_weights is symmetric
    depth = torch.full((1, 5, 8, 8), 2.0)
    torch.testing.assert_close(model(torch.zeros(1, 5, 3, 8, 8), depth, depth > 0), depth[:, 2])
