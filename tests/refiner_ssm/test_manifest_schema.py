import json
from pathlib import Path

import pytest
from refiner_ssm.manifest import (
    SSM_MANIFEST_SCHEMA_VERSION,
    load_manifest_entries,
    load_train_sequences,
    sequence_from_entry_eval,
    sequence_from_entry_train,
)


def _write_manifest(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload))


def _manifest_payload(entries: list[dict[str, object]]) -> dict[str, object]:
    return {
        "meta": {"schema_version": SSM_MANIFEST_SCHEMA_VERSION},
        "sequences": entries,
    }


def test_load_manifest_entries_accepts_schema_versioned_payload(tmp_path: Path) -> None:
    dict_path = tmp_path / "dict.json"
    entries = [
        {
            "rgb_dir": "/tmp/rgb",
            "depthpro_dir": "/tmp/depthpro",
            "prefix": "mono",
            "geometry_artifact_id": "geometry-v2-production",
        }
    ]

    _write_manifest(dict_path, _manifest_payload(entries))

    assert load_manifest_entries(dict_path) == entries


def test_load_manifest_entries_rejects_missing_required_fields(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    _write_manifest(path, _manifest_payload([{"rgb_dir": "/tmp/rgb"}]))

    with pytest.raises(ValueError, match="missing 'depthpro_dir'"):
        _ = load_manifest_entries(path)


def test_load_manifest_entries_rejects_invalid_field_types(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    _write_manifest(path, _manifest_payload([{"rgb_dir": 123, "depthpro_dir": "/tmp/depthpro"}]))

    with pytest.raises(ValueError, match="must be a non-empty path string"):
        _ = load_manifest_entries(path)


def test_load_manifest_entries_rejects_missing_schema_version(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    _write_manifest(path, {"sequences": [{"rgb_dir": "/tmp/rgb", "depthpro_dir": "/tmp/depthpro"}]})

    with pytest.raises(ValueError, match="missing required 'meta' object"):
        _ = load_manifest_entries(path)


def test_sequence_from_entry_eval_requires_existing_explicit_optional_paths(
    tmp_path: Path,
) -> None:
    seq_root = tmp_path / "seq0"
    (seq_root / "image").mkdir(parents=True, exist_ok=True)
    (seq_root / "depthpro").mkdir(parents=True, exist_ok=True)
    (seq_root / "confidence").mkdir(parents=True, exist_ok=True)
    (seq_root / "geometry").mkdir(parents=True, exist_ok=True)
    (seq_root / "depth").mkdir(parents=True, exist_ok=True)
    (seq_root / "poses.npy").write_bytes(b"0")
    entry = {
        "name": "seq0",
        "rgb_dir": str(seq_root / "image"),
        "depthpro_dir": str(seq_root / "depthpro"),
        "confidence_dir": str(seq_root / "confidence"),
        "geometry_dir": str(seq_root / "geometry"),
        "depth_gt_dir": str(seq_root / "depth"),
        "K_path": str(seq_root / "K.npy"),
        "poses_path": str(seq_root / "poses.npy"),
    }
    with pytest.raises(FileNotFoundError, match="Manifest path does not exist"):
        _ = sequence_from_entry_eval(entry)


def test_sequence_from_entry_train_requires_explicit_contract_paths(tmp_path: Path) -> None:
    seq_root = tmp_path / "seq0"
    (seq_root / "image").mkdir(parents=True, exist_ok=True)
    (seq_root / "depthpro").mkdir(parents=True, exist_ok=True)
    (seq_root / "confidence").mkdir(parents=True, exist_ok=True)
    (seq_root / "geometry").mkdir(parents=True, exist_ok=True)
    (seq_root / "depth").mkdir(parents=True, exist_ok=True)
    (seq_root / "K.npy").write_bytes(b"0")
    (seq_root / "poses.npy").write_bytes(b"0")
    entry = {
        "name": "seq0",
        "rgb_dir": str(seq_root / "image"),
        "depthpro_dir": str(seq_root / "depthpro"),
        "confidence_dir": str(seq_root / "confidence"),
        "geometry_dir": str(seq_root / "geometry"),
        "depth_gt_dir": str(seq_root / "depth"),
        "K_path": str(seq_root / "K.npy"),
        "poses_path": str(seq_root / "poses.npy"),
        "prefix": "mono",
    }
    seq = sequence_from_entry_train(entry)

    assert seq.confidence_dir == seq_root / "confidence"
    assert seq.geometry_dir == seq_root / "geometry"
    assert seq.depth_gt_dir == seq_root / "depth"
    assert seq.K_path == seq_root / "K.npy"
    assert seq.poses_path == seq_root / "poses.npy"
    assert seq.prefix == "mono"

    missing_path_entry = {
        "name": "seq0",
        "rgb_dir": str(seq_root / "image"),
        "depthpro_dir": str(seq_root / "depthpro"),
    }
    with pytest.raises(ValueError, match="missing required field"):
        _ = sequence_from_entry_train(missing_path_entry)


def test_load_train_sequences_returns_typed_sequences(tmp_path: Path) -> None:
    seq_root = tmp_path / "seq0"
    (seq_root / "image").mkdir(parents=True, exist_ok=True)
    (seq_root / "depthpro").mkdir(parents=True, exist_ok=True)
    (seq_root / "confidence").mkdir(parents=True, exist_ok=True)
    (seq_root / "geometry").mkdir(parents=True, exist_ok=True)
    (seq_root / "depth").mkdir(parents=True, exist_ok=True)
    (seq_root / "K.npy").write_bytes(b"0")
    (seq_root / "poses.npy").write_bytes(b"0")
    manifest = tmp_path / "train_manifest.json"
    _write_manifest(
        manifest,
        _manifest_payload(
            [
                {
                    "name": "seq0",
                    "rgb_dir": str(seq_root / "image"),
                    "depthpro_dir": str(seq_root / "depthpro"),
                    "confidence_dir": str(seq_root / "confidence"),
                    "geometry_dir": str(seq_root / "geometry"),
                    "depth_gt_dir": str(seq_root / "depth"),
                    "K_path": str(seq_root / "K.npy"),
                    "poses_path": str(seq_root / "poses.npy"),
                    "prefix": "mono",
                    "geometry_artifact_id": "geometry-v2-production",
                }
            ]
        ),
    )
    sequences = load_train_sequences(manifest)

    assert len(sequences) == 1
    assert sequences[0].name == "seq0"
    assert sequences[0].depthpro_dir == seq_root / "depthpro"
    assert sequences[0].geometry_artifact_id == "geometry-v2-production"
