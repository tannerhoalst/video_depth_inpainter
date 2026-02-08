"""Schema helpers for Confidence pipeline manifests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping

CONFIDENCE_MANIFEST_SCHEMA_VERSION = "confidence_manifest/v1"


def build_manifest_payload(
    sequences: Iterable[Mapping[str, Any]],
    *,
    meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    meta_out = dict(meta or {})
    current_schema = meta_out.get("schema_version")
    if current_schema is not None and current_schema != CONFIDENCE_MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            "Confidence manifest meta.schema_version mismatch: "
            f"got {current_schema!r}, expected {CONFIDENCE_MANIFEST_SCHEMA_VERSION!r}."
        )
    meta_out["schema_version"] = CONFIDENCE_MANIFEST_SCHEMA_VERSION
    return {"meta": meta_out, "sequences": [dict(entry) for entry in sequences]}


def load_manifest_sequences(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError("Confidence manifest must be a JSON object with 'meta' and 'sequences'.")
    meta = payload.get("meta")
    if not isinstance(meta, dict):
        raise ValueError("Confidence manifest is missing required 'meta' object.")
    schema_version = meta.get("schema_version")
    if schema_version != CONFIDENCE_MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            "Unsupported confidence manifest schema_version: "
            f"{schema_version!r}. Expected {CONFIDENCE_MANIFEST_SCHEMA_VERSION!r}."
        )
    sequences = payload.get("sequences")
    if not isinstance(sequences, list):
        raise ValueError("Confidence manifest field 'sequences' must be a list.")
    normalized: list[dict[str, Any]] = []
    for idx, entry in enumerate(sequences):
        if not isinstance(entry, dict):
            raise ValueError(
                f"Confidence manifest sequence entry at index {idx} must be a mapping."
            )
        normalized.append(dict(entry))
    return normalized


__all__ = [
    "CONFIDENCE_MANIFEST_SCHEMA_VERSION",
    "build_manifest_payload",
    "load_manifest_sequences",
]
