from __future__ import annotations

import pytest
import torch

from temporal_depth import (
    STABILIZER_CHECKPOINT_SCHEMA_VERSION,
    TemporalDepthStabilizer,
    TemporalDepthStabilizerConfig,
    load_stabilizer_checkpoint,
    save_stabilizer_checkpoint,
)


def _model() -> TemporalDepthStabilizer:
    return TemporalDepthStabilizer(
        TemporalDepthStabilizerConfig(channels=(8, 12, 16), attention_samples=3)
    )


def test_checkpoint_round_trip_is_strict_and_atomic(tmp_path) -> None:
    model = _model()
    path = tmp_path / "stabilizer.pt"

    digest = save_stabilizer_checkpoint(path, model, epoch=3, global_step=41)
    loaded, metadata = load_stabilizer_checkpoint(path, expected_sha256=digest)

    assert metadata.epoch == 3
    assert metadata.global_step == 41
    assert metadata.model_config == model.config
    assert metadata.sha256 == digest
    assert metadata.schema_version == STABILIZER_CHECKPOINT_SCHEMA_VERSION
    assert not loaded.training
    for expected, actual in zip(model.state_dict().values(), loaded.state_dict().values()):
        assert torch.equal(expected, actual)
    assert not list(tmp_path.glob("*.tmp"))


def test_checkpoint_digest_mismatch_fails_closed(tmp_path) -> None:
    path = tmp_path / "stabilizer.pt"
    save_stabilizer_checkpoint(path, _model(), epoch=0, global_step=0)

    with pytest.raises(ValueError, match="digest mismatch"):
        load_stabilizer_checkpoint(path, expected_sha256="0" * 64)


def test_old_shared_artifact_schema_is_not_accepted_as_a_model_checkpoint(
    tmp_path,
) -> None:
    path = tmp_path / "old-stabilizer.pt"
    torch.save(
        {
            "schema_version": "temporal-depth-v2",
            "model_config": {},
            "model_state": {},
            "epoch": 0,
            "global_step": 0,
        },
        path,
    )

    with pytest.raises(ValueError, match="checkpoint schema"):
        load_stabilizer_checkpoint(path)
