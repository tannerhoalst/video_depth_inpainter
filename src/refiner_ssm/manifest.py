from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from .data import SSMSequence

SSM_MANIFEST_SCHEMA_VERSION = "ssm_manifest/v1"

_OPTIONAL_PATH_KEYS = {
    "confidence_dir",
    "ssm_dir",
    "geometry_dir",
    "depth_gt_dir",
    "K_path",
    "poses_path",
}
_OPTIONAL_BOOL_KEYS = {"camera_forward_neg_z", "depth_is_euclidean"}
_OPTIONAL_STR_KEYS = {"name", "dataset", "geometry_artifact_id"}
_REQUIRED_STR_KEYS = {"prefix"}
_REQUIRED_PATH_KEYS = {"rgb_dir", "depthpro_dir"}
_REQUIRED_SEQUENCE_PATH_KEYS = (
    "confidence_dir",
    "geometry_dir",
    "depth_gt_dir",
    "K_path",
    "poses_path",
)
_ALLOWED_ENTRY_KEYS = (
    _REQUIRED_PATH_KEYS
    | _OPTIONAL_PATH_KEYS
    | _OPTIONAL_BOOL_KEYS
    | _OPTIONAL_STR_KEYS
    | _REQUIRED_STR_KEYS
)


def _coerce_path_value(value: Any, *, field: str) -> str:
    if isinstance(value, Path):
        value = str(value)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Manifest field '{field}' must be a non-empty path string.")
    return value


def _validate_entry(entry: Any, *, index: int) -> dict[str, Any]:
    if not isinstance(entry, dict):
        raise ValueError(f"Manifest sequence entry at index {index} must be a mapping.")
    normalized = dict(entry)
    unknown = sorted(set(normalized) - _ALLOWED_ENTRY_KEYS)
    if unknown:
        raise ValueError(
            "Manifest sequence entry at index "
            f"{index} has unknown fields: {', '.join(unknown)}."
        )

    for key in _REQUIRED_PATH_KEYS:
        if key not in normalized:
            raise ValueError(f"Manifest sequence entry at index {index} is missing '{key}'.")
        normalized[key] = _coerce_path_value(normalized[key], field=key)

    for key in _OPTIONAL_PATH_KEYS:
        if key not in normalized or normalized[key] is None:
            continue
        normalized[key] = _coerce_path_value(normalized[key], field=key)

    for key in _OPTIONAL_BOOL_KEYS:
        if key not in normalized or normalized[key] is None:
            continue
        if not isinstance(normalized[key], bool):
            raise ValueError(f"Manifest field '{key}' must be a boolean when provided.")

    for key in _OPTIONAL_STR_KEYS:
        if key not in normalized or normalized[key] is None:
            continue
        if not isinstance(normalized[key], str):
            raise ValueError(f"Manifest field '{key}' must be a string when provided.")
    for key in _REQUIRED_STR_KEYS:
        if key not in normalized:
            raise ValueError(f"Manifest sequence entry at index {index} is missing '{key}'.")
        if not isinstance(normalized[key], str) or not normalized[key].strip():
            raise ValueError(f"Manifest field '{key}' must be a non-empty string.")
    return normalized


def load_manifest_entries(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError("SSM manifest must be a JSON object with 'meta' and 'sequences'.")
    meta = payload.get("meta")
    if not isinstance(meta, dict):
        raise ValueError("SSM manifest is missing required 'meta' object.")
    schema_version = meta.get("schema_version")
    if schema_version != SSM_MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            "Unsupported SSM manifest schema_version: "
            f"{schema_version!r}. Expected {SSM_MANIFEST_SCHEMA_VERSION!r}."
        )
    entries = payload.get("sequences")
    if not isinstance(entries, list):
        raise ValueError("SSM manifest field 'sequences' must be a list.")
    return [_validate_entry(entry, index=i) for i, entry in enumerate(entries)]


def _maybe_existing_path(
    raw_value: Any,
    *,
    key: str,
    require_exists: bool,
) -> Path | None:
    if raw_value is None:
        return None
    path = Path(_coerce_path_value(raw_value, field=key))
    if require_exists and not path.exists():
        raise FileNotFoundError(f"Manifest path does not exist: {path}")
    return path


def _require_existing_path(entry: Mapping[str, Any], *, key: str) -> Path:
    if key not in entry:
        raise ValueError(f"Manifest entry missing required field '{key}'.")
    path = _maybe_existing_path(entry.get(key), key=key, require_exists=True)
    if path is None:
        raise ValueError(f"Manifest field '{key}' must be provided and non-empty.")
    return path


def sequence_from_entry_eval(entry: Mapping[str, Any]) -> SSMSequence:
    rgb_dir = _require_existing_path(entry, key="rgb_dir")
    depthpro_dir = _require_existing_path(entry, key="depthpro_dir")
    required_paths = {
        key: _require_existing_path(entry, key=key) for key in _REQUIRED_SEQUENCE_PATH_KEYS
    }

    return SSMSequence(
        name=str(entry.get("name", depthpro_dir.parent.name)),
        rgb_dir=rgb_dir,
        depthpro_dir=depthpro_dir,
        confidence_dir=required_paths["confidence_dir"],
        dataset=entry.get("dataset"),
        camera_forward_neg_z=entry.get("camera_forward_neg_z"),
        depth_is_euclidean=entry.get("depth_is_euclidean"),
        ssm_dir=_maybe_existing_path(entry.get("ssm_dir"), key="ssm_dir", require_exists=True),
        geometry_dir=required_paths["geometry_dir"],
        depth_gt_dir=required_paths["depth_gt_dir"],
        K_path=required_paths["K_path"],
        poses_path=required_paths["poses_path"],
        prefix=str(entry["prefix"]),
        geometry_artifact_id=str(entry.get("geometry_artifact_id", "geometry-v2")),
    )


def sequence_from_entry_train(entry: Mapping[str, Any]) -> SSMSequence:
    rgb_dir = _require_existing_path(entry, key="rgb_dir")
    depthpro_dir = _require_existing_path(entry, key="depthpro_dir")
    required_paths = {
        key: _require_existing_path(entry, key=key) for key in _REQUIRED_SEQUENCE_PATH_KEYS
    }

    ssm_raw = entry.get("ssm_dir")
    ssm_dir = _maybe_existing_path(ssm_raw, key="ssm_dir", require_exists=True)
    return SSMSequence(
        name=str(entry.get("name", depthpro_dir.parent.name)),
        rgb_dir=rgb_dir,
        depthpro_dir=depthpro_dir,
        confidence_dir=required_paths["confidence_dir"],
        dataset=entry.get("dataset"),
        camera_forward_neg_z=entry.get("camera_forward_neg_z"),
        depth_is_euclidean=entry.get("depth_is_euclidean"),
        ssm_dir=ssm_dir,
        geometry_dir=required_paths["geometry_dir"],
        depth_gt_dir=required_paths["depth_gt_dir"],
        K_path=required_paths["K_path"],
        poses_path=required_paths["poses_path"],
        prefix=str(entry["prefix"]),
        geometry_artifact_id=str(entry.get("geometry_artifact_id", "geometry-v2")),
    )


def load_eval_sequences(path: Path) -> list[SSMSequence]:
    return [sequence_from_entry_eval(entry) for entry in load_manifest_entries(path)]


def load_train_sequences(path: Path) -> list[SSMSequence]:
    return [sequence_from_entry_train(entry) for entry in load_manifest_entries(path)]


__all__ = [
    "SSM_MANIFEST_SCHEMA_VERSION",
    "load_eval_sequences",
    "load_manifest_entries",
    "load_train_sequences",
    "sequence_from_entry_eval",
    "sequence_from_entry_train",
]
