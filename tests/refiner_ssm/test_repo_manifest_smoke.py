from __future__ import annotations

from pathlib import Path

import pytest
from confidence.config_io import load_config as load_conf_config
from confidence.manifest_schema import load_manifest_sequences
from refiner_ssm.config_io import load_config as load_ssm_config
from refiner_ssm.manifest import load_manifest_entries

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _repo_path(path_like: str) -> Path:
    path = Path(path_like)
    if path.is_absolute():
        return path
    return _REPO_ROOT / path


def test_repo_confidence_train_manifest_matches_loader_contract() -> None:
    cfg = load_conf_config(_REPO_ROOT / "configs/confidence/train.yaml")
    manifest_path = _repo_path(str(cfg["manifest"]))
    if not manifest_path.exists():
        pytest.skip(f"Local confidence manifest is missing: {manifest_path}")

    entries = load_manifest_sequences(manifest_path)
    assert entries

    required_keys = (
        "rgb_dir",
        "depthpro_dir",
        "labels_dir",
        "mgt_dir",
        "mc_dir",
        "mprev_dir",
        "mnext_dir",
        "prefix",
    )
    for idx, entry in enumerate(entries):
        for key in required_keys:
            value = entry.get(key)
            assert isinstance(value, str) and value.strip(), (idx, key, value)


def test_repo_ssm_train_manifest_matches_loader_contract() -> None:
    cfg = load_ssm_config(_REPO_ROOT / "configs/refiner_ssm/train.yaml")
    manifest_path = _repo_path(str(cfg["manifest"]))
    if not manifest_path.exists():
        pytest.skip(f"Local SSM manifest is missing: {manifest_path}")

    entries = load_manifest_entries(manifest_path)
    assert entries
