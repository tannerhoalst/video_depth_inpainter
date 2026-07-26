"""Sequence-disjoint training manifests for canonical temporal depth."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .contracts import ProviderIdentity

TRAINING_MANIFEST_SCHEMA_VERSION = "temporal-depth-training-manifest-v2"
_SPLITS = ("train", "calibration", "validation", "test")
_SHA256_HEX_LENGTH = 64


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_digests(values: tuple[str, ...], *, name: str, expected: int) -> None:
    if len(values) != expected:
        raise ValueError(f"{name} count must match the RGB frame count.")
    for digest in values:
        if (
            len(digest) != _SHA256_HEX_LENGTH
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise ValueError(f"{name} must contain lowercase SHA-256 digests.")


@dataclass(frozen=True, slots=True)
class SequenceManifestEntry:
    sequence_id: str
    source_group: str
    root: str
    rgb_files: tuple[str, ...]
    rgb_sha256: tuple[str, ...]
    ground_truth_files: tuple[str, ...]
    ground_truth_sha256: tuple[str, ...]
    shot_boundaries: tuple[int, ...]
    fps: float
    depthpro_dir: str = "depthpro_artifacts"
    correspondence_dir: str = "correspondence"

    def __post_init__(self) -> None:
        if not self.sequence_id or not self.source_group or not self.root:
            raise ValueError("Sequence identity, source group, and root must be non-empty.")
        if len(self.rgb_files) < 1:
            raise ValueError("A sequence must contain at least one RGB frame.")
        if len(self.ground_truth_files) != len(self.rgb_files):
            raise ValueError("RGB and ground-truth frame counts must match.")
        _validate_digests(
            self.rgb_sha256,
            name="rgb_sha256",
            expected=len(self.rgb_files),
        )
        _validate_digests(
            self.ground_truth_sha256,
            name="ground_truth_sha256",
            expected=len(self.rgb_files),
        )
        if not self.shot_boundaries:
            raise ValueError("shot_boundaries must be non-empty.")
        if self.shot_boundaries[0] != 0 or self.shot_boundaries[-1] != len(self.rgb_files):
            raise ValueError("shot_boundaries must span [0, frame_count].")
        if any(
            right <= left
            for left, right in zip(self.shot_boundaries[:-1], self.shot_boundaries[1:], strict=True)
        ):
            raise ValueError("shot_boundaries must be strictly increasing.")
        if self.fps <= 0:
            raise ValueError("fps must be positive.")
        if len(set(self.rgb_files)) != len(self.rgb_files):
            raise ValueError("RGB frame paths must be unique within a sequence.")

    @property
    def frame_count(self) -> int:
        return len(self.rgb_files)

    def shot_for_frame(self, frame_index: int) -> tuple[str, int, int]:
        if not 0 <= frame_index < self.frame_count:
            raise IndexError(frame_index)
        for shot_index, (start, stop) in enumerate(
            zip(self.shot_boundaries[:-1], self.shot_boundaries[1:], strict=True)
        ):
            if start <= frame_index < stop:
                return f"{self.sequence_id}:shot-{shot_index:04d}", start, stop
        raise RuntimeError("Frame was not assigned to a shot.")


@dataclass(frozen=True, slots=True)
class TrainingManifest:
    splits: Mapping[str, tuple[SequenceManifestEntry, ...]]
    depth_provider: ProviderIdentity
    flow_provider: ProviderIdentity
    schema_version: str = TRAINING_MANIFEST_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != TRAINING_MANIFEST_SCHEMA_VERSION:
            raise ValueError(f"Unsupported training manifest schema: {self.schema_version!r}.")
        unknown = set(self.splits) - set(_SPLITS)
        if unknown:
            raise ValueError(f"Unknown split names: {sorted(unknown)}.")
        missing = set(_SPLITS) - set(self.splits)
        if missing:
            raise ValueError(f"Missing split names: {sorted(missing)}.")
        sequence_ids: set[str] = set()
        group_owners: dict[str, str] = {}
        for split, entries in self.splits.items():
            for entry in entries:
                if entry.sequence_id in sequence_ids:
                    raise ValueError(f"Duplicate sequence ID: {entry.sequence_id}.")
                sequence_ids.add(entry.sequence_id)
                owner = group_owners.setdefault(entry.source_group, split)
                if owner != split:
                    raise ValueError(
                        f"Source group {entry.source_group!r} leaks across {owner!r} and {split!r}."
                    )

    def entries(self, split: str) -> tuple[SequenceManifestEntry, ...]:
        if split not in self.splits:
            raise KeyError(split)
        return self.splits[split]


def _provider_payload(provider: ProviderIdentity) -> dict[str, str]:
    return asdict(provider)


def _entry_payload(entry: SequenceManifestEntry) -> dict[str, Any]:
    payload = asdict(entry)
    for key in (
        "rgb_files",
        "rgb_sha256",
        "ground_truth_files",
        "ground_truth_sha256",
        "shot_boundaries",
    ):
        payload[key] = list(payload[key])
    return payload


def save_training_manifest(path: Path, manifest: TrainingManifest) -> None:
    payload = {
        "schema_version": manifest.schema_version,
        "depth_provider": _provider_payload(manifest.depth_provider),
        "flow_provider": _provider_payload(manifest.flow_provider),
        "splits": {
            split: [_entry_payload(entry) for entry in manifest.entries(split)]
            for split in _SPLITS
        },
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(payload, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _provider(value: Any, name: str) -> ProviderIdentity:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping.")
    return ProviderIdentity(**dict(value))


def load_training_manifest(path: Path) -> TrainingManifest:
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("Training manifest root must be a mapping.")
    raw_splits = payload.get("splits")
    if not isinstance(raw_splits, Mapping):
        raise ValueError("Training manifest splits must be a mapping.")
    splits: dict[str, tuple[SequenceManifestEntry, ...]] = {}
    for split in _SPLITS:
        raw_entries = raw_splits.get(split)
        if not isinstance(raw_entries, Sequence) or isinstance(raw_entries, (str, bytes)):
            raise ValueError(f"Split {split!r} must be a sequence.")
        entries = []
        for raw_entry in raw_entries:
            if not isinstance(raw_entry, Mapping):
                raise ValueError(f"Split {split!r} contains a non-mapping entry.")
            value = dict(raw_entry)
            for key in (
                "rgb_files",
                "rgb_sha256",
                "ground_truth_files",
                "ground_truth_sha256",
                "shot_boundaries",
            ):
                value[key] = tuple(value[key])
            root = Path(str(value["root"]))
            if not root.is_absolute():
                value["root"] = str((path.parent / root).resolve())
            entries.append(SequenceManifestEntry(**value))
        splits[split] = tuple(entries)
    return TrainingManifest(
        schema_version=str(payload.get("schema_version", "")),
        splits=splits,
        depth_provider=_provider(payload.get("depth_provider"), "depth_provider"),
        flow_provider=_provider(payload.get("flow_provider"), "flow_provider"),
    )


def discover_prepared_sequence(
    root: Path,
    *,
    sequence_id: str | None = None,
    source_group: str | None = None,
    fps: float = 10.0,
    shot_boundaries: Sequence[int] | None = None,
    maximum_frames: int | None = None,
    file_hashed: Callable[[Path], None] | None = None,
) -> SequenceManifestEntry:
    if maximum_frames is not None and maximum_frames < 1:
        raise ValueError("maximum_frames must be positive when provided.")
    root = Path(root).resolve()
    rgb_files = sorted(
        path
        for path in (root / "image").iterdir()
        if path.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    ground_truth_files = sorted((root / "depth").glob("*.npy"))
    if not rgb_files or len(rgb_files) != len(ground_truth_files):
        raise ValueError(f"Prepared sequence has mismatched RGB/depth frames: {root}.")
    if maximum_frames is not None:
        rgb_files = rgb_files[:maximum_frames]
        ground_truth_files = ground_truth_files[:maximum_frames]
    if shot_boundaries is not None and maximum_frames is not None:
        raise ValueError(
            "Explicit shot_boundaries cannot be combined with maximum_frames."
        )
    boundaries = tuple(shot_boundaries or (0, len(rgb_files)))
    rgb_sha256 = []
    for path in rgb_files:
        rgb_sha256.append(_sha256_file(path))
        if file_hashed is not None:
            file_hashed(path)
    ground_truth_sha256 = []
    for path in ground_truth_files:
        ground_truth_sha256.append(_sha256_file(path))
        if file_hashed is not None:
            file_hashed(path)
    return SequenceManifestEntry(
        sequence_id=sequence_id or root.name,
        source_group=source_group or root.name,
        root=str(root),
        rgb_files=tuple(str(path.relative_to(root)) for path in rgb_files),
        rgb_sha256=tuple(rgb_sha256),
        ground_truth_files=tuple(str(path.relative_to(root)) for path in ground_truth_files),
        ground_truth_sha256=tuple(ground_truth_sha256),
        shot_boundaries=boundaries,
        fps=fps,
    )


__all__ = [
    "TRAINING_MANIFEST_SCHEMA_VERSION",
    "SequenceManifestEntry",
    "TrainingManifest",
    "discover_prepared_sequence",
    "load_training_manifest",
    "save_training_manifest",
]
