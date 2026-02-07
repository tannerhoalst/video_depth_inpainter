import json
from pathlib import Path

import pytest
from ssm.manifest import (
    load_manifest_entries,
    load_train_sequences,
    sequence_from_entry_eval,
    sequence_from_entry_train,
)


def _write_manifest(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload))


def test_load_manifest_entries_accepts_dict_and_list_payloads(tmp_path: Path) -> None:
    dict_path = tmp_path / "dict.json"
    list_path = tmp_path / "list.json"
    entries = [{"rgb_dir": "/tmp/rgb", "depthpro_dir": "/tmp/depthpro"}]

    _write_manifest(dict_path, {"sequences": entries})
    _write_manifest(list_path, entries)

    assert load_manifest_entries(dict_path) == entries
    assert load_manifest_entries(list_path) == entries


def test_load_manifest_entries_rejects_missing_required_fields(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    _write_manifest(path, {"sequences": [{"rgb_dir": "/tmp/rgb"}]})

    with pytest.raises(ValueError, match="missing 'depthpro_dir'"):
        _ = load_manifest_entries(path)


def test_load_manifest_entries_rejects_invalid_field_types(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    _write_manifest(path, {"sequences": [{"rgb_dir": 123, "depthpro_dir": "/tmp/depthpro"}]})

    with pytest.raises(ValueError, match="must be a non-empty path string"):
        _ = load_manifest_entries(path)


def test_sequence_from_entry_eval_requires_existing_explicit_optional_paths() -> None:
    entry = {
        "name": "seq0",
        "rgb_dir": "/tmp/rgb",
        "depthpro_dir": "/tmp/depthpro",
        "K_path": "/definitely/missing/K.npy",
    }
    with pytest.raises(FileNotFoundError, match="Manifest path does not exist"):
        _ = sequence_from_entry_eval(entry)


def test_sequence_from_entry_train_applies_sibling_defaults() -> None:
    entry = {
        "name": "seq0",
        "rgb_dir": "/tmp/seq/image",
        "depthpro_dir": "/tmp/seq/depthpro",
    }
    seq = sequence_from_entry_train(entry)

    assert seq.confidence_dir == Path("/tmp/seq/confidence")
    assert seq.geometry_dir == Path("/tmp/seq/geometry")
    assert seq.depth_gt_dir == Path("/tmp/seq/depth")
    assert seq.K_path == Path("/tmp/seq/K.npy")
    assert seq.poses_path == Path("/tmp/seq/poses.npy")
    assert seq.prefix == "mono"


def test_load_train_sequences_returns_typed_sequences(tmp_path: Path) -> None:
    manifest = tmp_path / "train_manifest.json"
    _write_manifest(
        manifest,
        {
            "sequences": [
                {
                    "name": "seq0",
                    "rgb_dir": "/tmp/seq/image",
                    "depthpro_dir": "/tmp/seq/depthpro",
                    "prefix": "mono",
                }
            ]
        },
    )
    sequences = load_train_sequences(manifest)

    assert len(sequences) == 1
    assert sequences[0].name == "seq0"
    assert sequences[0].depthpro_dir == Path("/tmp/seq/depthpro")
