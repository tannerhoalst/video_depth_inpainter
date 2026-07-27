from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from temporal_depth import (
    ArtifactMetadata,
    load_config,
    load_tensor_artifact,
    write_tensor_artifact,
)


def _metadata() -> ArtifactMetadata:
    return ArtifactMetadata(
        kind="depth-pro",
        sequence_id="sequence",
        shot_id="shot",
        frame_index=3,
        provider_name="depth-pro",
        provider_version="1",
        provider_checkpoint_sha256="a" * 64,
        provider_config_sha256="b" * 64,
        target_rgb_sha256="c" * 64,
    )


def test_tensor_artifact_round_trip_is_atomic_and_pickle_free(tmp_path) -> None:
    path = tmp_path / "frame.npz"
    tensor = torch.arange(12, dtype=torch.float32).reshape(3, 4)

    digest = write_tensor_artifact(path, metadata=_metadata(), tensors={"depth_m": tensor})
    loaded = load_tensor_artifact(path, expected_kind="depth-pro")

    assert len(digest) == 64
    assert loaded.metadata == _metadata()
    assert torch.equal(loaded.tensors["depth_m"], tensor)
    assert not list(tmp_path.glob("*.tmp"))


def test_v2_corpus_artifacts_remain_compatible_with_prior_model_code(tmp_path) -> None:
    path = tmp_path / "cached-depth.npz"
    metadata = replace(_metadata(), schema_version="temporal-depth-v2")
    write_tensor_artifact(
        path,
        metadata=metadata,
        tensors={"depth_m": torch.ones((2, 2))},
    )

    loaded = load_tensor_artifact(path, expected_kind="depth-pro")

    assert loaded.metadata.schema_version == "temporal-depth-v2"


def test_tensor_artifact_rejects_incompatible_schema(tmp_path) -> None:
    path = tmp_path / "frame.npz"
    write_tensor_artifact(
        path,
        metadata=replace(_metadata(), schema_version="future-schema"),
        tensors={"depth_m": torch.ones((2, 2))},
    )

    with pytest.raises(ValueError, match="Incompatible artifact schema"):
        load_tensor_artifact(path)


def test_config_loader_accepts_mapping_and_rejects_sequence(tmp_path) -> None:
    mapping_path = tmp_path / "config.yaml"
    mapping_path.write_text("window: 5\n", encoding="utf-8")
    assert load_config(mapping_path) == {"window": 5}

    sequence_path = tmp_path / "invalid.json"
    sequence_path.write_text("[1, 2]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must be a mapping"):
        load_config(sequence_path)
