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


def test_v5_weights_keep_the_historical_feature_grid(tmp_path):
    path = tmp_path / "legacy.pt"
    save_stabilizer_checkpoint(path, _model(), epoch=1, global_step=3)
    payload = torch.load(path, weights_only=True)
    payload["schema_version"] = "temporal-depth-stabilizer-checkpoint-v5"
    del payload["model_config"]["feature_grid"]
    torch.save(payload, path)
    model, metadata = load_stabilizer_checkpoint(path)
    assert metadata.schema_version == payload["schema_version"]
    assert metadata.model_config.feature_grid == "legacy_resize"
    assert model.attention_sixteenth.stride is None
    ramp = torch.arange(3).float().expand(1, 1, 2, 3)
    decoded = model._upsample(ramp, (32, 48), 16)
    assert decoded[0, 0, 0, 16].item() == 0.53125


def test_pre_frame_correction_checkpoint_loads_without_frame_parameters(tmp_path):
    path = tmp_path / "local.pt"
    save_stabilizer_checkpoint(path, _model(), epoch=4, global_step=728)
    payload = torch.load(path, weights_only=True)
    del payload["model_config"]["frame_correction"]
    payload["schema_version"] = "temporal-depth-stabilizer-checkpoint-v6"
    torch.save(payload, path)
    restored, _ = load_stabilizer_checkpoint(path)
    assert restored.frame_correction is None
