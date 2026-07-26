"""Atomic, versioned tensor artifacts without pickle."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import numpy as np
import torch
from torch import Tensor

from .contracts import TEMPORAL_DEPTH_SCHEMA_VERSION

_METADATA_KEY = "__metadata_utf8__"
CORRESPONDENCE_PAIR_KIND = "correspondence-pair"


@dataclass(frozen=True, slots=True)
class ArtifactMetadata:
    kind: str
    sequence_id: str
    shot_id: str
    frame_index: int
    provider_name: str
    provider_version: str
    provider_checkpoint_sha256: str
    provider_config_sha256: str
    target_rgb_sha256: str
    neighbor_rgb_sha256: str | None = None
    schema_version: str = TEMPORAL_DEPTH_SCHEMA_VERSION

    def __post_init__(self) -> None:
        for name in (
            "kind",
            "sequence_id",
            "shot_id",
            "provider_name",
            "provider_version",
            "provider_checkpoint_sha256",
            "provider_config_sha256",
            "target_rgb_sha256",
            "schema_version",
        ):
            if not getattr(self, name):
                raise ValueError(f"{name} must be non-empty.")
        if self.frame_index < 0:
            raise ValueError("frame_index must be non-negative.")
        for name in (
            "provider_checkpoint_sha256",
            "provider_config_sha256",
            "target_rgb_sha256",
        ):
            value = getattr(self, name)
            if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
                raise ValueError(f"{name} must be a lowercase SHA-256 digest.")
        if self.neighbor_rgb_sha256 is not None and (
            len(self.neighbor_rgb_sha256) != 64
            or any(
                character not in "0123456789abcdef"
                for character in self.neighbor_rgb_sha256
            )
        ):
            raise ValueError("neighbor_rgb_sha256 must be a lowercase SHA-256 digest.")
        if self.kind in {"correspondence", CORRESPONDENCE_PAIR_KIND} and (
            self.neighbor_rgb_sha256 is None
        ):
            raise ValueError("Correspondence artifacts require neighbor_rgb_sha256.")


@dataclass(frozen=True, slots=True)
class LoadedArtifact:
    metadata: ArtifactMetadata
    tensors: Mapping[str, Tensor]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tensor_arrays(tensors: Mapping[str, Tensor]) -> dict[str, np.ndarray]:
    if not tensors:
        raise ValueError("At least one tensor is required.")
    arrays: dict[str, np.ndarray] = {}
    for name, tensor in tensors.items():
        if not name or name == _METADATA_KEY:
            raise ValueError(f"Invalid tensor name: {name!r}.")
        if not isinstance(tensor, Tensor):
            raise TypeError(f"Artifact value {name!r} must be a torch.Tensor.")
        if tensor.layout is not torch.strided:
            raise TypeError(f"Artifact tensor {name!r} must use strided layout.")
        arrays[name] = tensor.detach().contiguous().cpu().numpy()
    return arrays


def write_tensor_artifact(
    path: Path,
    *,
    metadata: ArtifactMetadata,
    tensors: Mapping[str, Tensor],
) -> str:
    """Atomically write one compressed artifact and return its SHA-256 digest."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = _tensor_arrays(tensors)
    metadata_bytes = json.dumps(
        asdict(metadata),
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    arrays[_METADATA_KEY] = np.frombuffer(metadata_bytes, dtype=np.uint8)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w+b",
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return sha256_file(path)


def load_tensor_artifact(
    path: Path,
    *,
    expected_kind: str | None = None,
    expected_schema_version: str = TEMPORAL_DEPTH_SCHEMA_VERSION,
) -> LoadedArtifact:
    """Load and validate a tensor artifact without enabling NumPy pickle."""

    path = Path(path)
    with np.load(path, allow_pickle=False) as payload:
        if _METADATA_KEY not in payload.files:
            raise ValueError(f"Artifact has no metadata: {path}.")
        metadata_raw = bytes(payload[_METADATA_KEY].tolist()).decode("utf-8")
        metadata = ArtifactMetadata(**json.loads(metadata_raw))
        if metadata.schema_version != expected_schema_version:
            raise ValueError(
                "Incompatible artifact schema "
                f"{metadata.schema_version!r}; expected {expected_schema_version!r}."
            )
        if expected_kind is not None and metadata.kind != expected_kind:
            raise ValueError(
                f"Incompatible artifact kind {metadata.kind!r}; expected {expected_kind!r}."
            )
        tensors = {
            name: torch.from_numpy(payload[name].copy())
            for name in payload.files
            if name != _METADATA_KEY
        }
    if not tensors:
        raise ValueError(f"Artifact contains no tensors: {path}.")
    return LoadedArtifact(metadata=metadata, tensors=MappingProxyType(tensors))
