"""Sequence-disjoint training manifests for canonical temporal depth."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from PIL import Image

from .artifacts import sha256_file
from .contracts import ProviderIdentity
from .rigid_flow import TrainingCamera

TRAINING_MANIFEST_SCHEMA_VERSION = "temporal-depth-training-manifest-v3"
_CACHED_FLOW_SCHEMA = "temporal-depth-training-manifest-v2"
_SPLITS = ("train", "calibration", "validation", "test")
_SHA256_HEX_LENGTH = 64


def _check_frame_pairs(rgb_files: Sequence[str | Path], depths: Sequence[str | Path]) -> None:
    seen = set()
    for rgb, depth in zip(rgb_files, depths, strict=True):
        frame_id = Path(rgb).stem
        if frame_id != Path(depth).stem:
            raise ValueError(f"RGB/depth frame ID mismatch: {rgb} and {depth}.")
        if frame_id in seen:
            raise ValueError(f"Duplicate source frame ID: {frame_id}.")
        seen.add(frame_id)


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
    training_camera: TrainingCamera | None = None

    def __post_init__(self) -> None:
        if (
            self.training_camera is not None
            and len(self.training_camera.camera_to_world) != self.frame_count
        ):
            raise ValueError("Training poses must match manifest frame order and count.")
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
        _check_frame_pairs(self.rgb_files, self.ground_truth_files)

    def verify_sources(
        self,
        *,
        rgb_only: bool = False,
        file_verified: Callable[[Path], None] | None = None,
    ) -> None:
        """Check the snapshot used by a run, including labels, before loading any windows."""
        groups = [("RGB", self.rgb_files, self.rgb_sha256)]
        if not rgb_only:
            groups.append(("Ground-truth", self.ground_truth_files, self.ground_truth_sha256))
        for kind, paths, digests in groups:
            for relative, expected in zip(paths, digests, strict=True):
                path = Path(self.root) / relative
                if sha256_file(path) != expected:
                    raise ValueError(f"{kind} checksum mismatch: {path}")
                if file_verified is not None:
                    file_verified(path)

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


def load_prepared_camera(entry: SequenceManifestEntry, prepared_root: Path) -> TrainingCamera:
    """Load TartanAir poses in manifest order after verifying the prepared RGB frames."""
    sequence = prepared_root / entry.sequence_id
    poses = np.load(sequence / "poses.npy", allow_pickle=False)
    k = np.load(sequence / "K.npy", allow_pickle=False)
    indices = []
    for rgb_file, expected in zip(entry.rgb_files, entry.rgb_sha256, strict=True):
        image = sequence / "image" / Path(rgb_file).name
        if not image.stem.isdecimal() or sha256_file(image) != expected:
            raise ValueError(f"Prepared camera row cannot be matched to manifest RGB: {image}")
        # The preparer numbers output image files and pose rows together, even for strided input.
        indices.append(int(image.stem))
    with Image.open(sequence / "image" / Path(entry.rgb_files[0]).name) as image:
        size = (image.height, image.width)
    return TrainingCamera(size, k.tolist(), poses[indices].tolist())


@dataclass(frozen=True, slots=True)
class TrainingManifest:
    splits: Mapping[str, tuple[SequenceManifestEntry, ...]]
    depth_provider: ProviderIdentity
    flow_provider: ProviderIdentity
    schema_version: str = TRAINING_MANIFEST_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version not in (_CACHED_FLOW_SCHEMA, TRAINING_MANIFEST_SCHEMA_VERSION):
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
                if entry.training_camera is not None and (
                    split != "train" or self.schema_version == _CACHED_FLOW_SCHEMA
                ):
                    raise ValueError("Simulator cameras require a v3 training-split entry.")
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
    if entry.training_camera is None:
        del payload["training_camera"]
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
    return load_training_manifest_snapshot(path)[0]


def load_training_manifest_snapshot(path: Path) -> tuple[TrainingManifest, str]:
    """Parse and fingerprint the same bytes, even if the file is replaced during a run."""
    path = Path(path)
    contents = path.read_bytes()
    payload = json.loads(contents)
    digest = hashlib.sha256(contents).hexdigest()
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
            if value.get("training_camera") is not None:
                value["training_camera"] = TrainingCamera(**value["training_camera"])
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
    manifest = TrainingManifest(
        schema_version=str(payload.get("schema_version", "")),
        splits=splits,
        depth_provider=_provider(payload.get("depth_provider"), "depth_provider"),
        flow_provider=_provider(payload.get("flow_provider"), "flow_provider"),
    )
    return manifest, digest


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
    rgb_files = [
        path
        for path in (root / "image").iterdir()
        if path.suffix.lower() in {".png", ".jpg", ".jpeg"}
    ]
    depths_by_id = {path.stem: path for path in (root / "depth").glob("*.npy")}
    if not rgb_files or len(rgb_files) != len(depths_by_id):
        raise ValueError(f"Prepared sequence has mismatched RGB/depth frames: {root}.")
    if all(path.stem.isdecimal() for path in rgb_files):
        rgb_files.sort(key=lambda path: int(path.stem))
    else:
        rgb_files.sort(key=lambda path: path.stem)
    try:
        ground_truth_files = [depths_by_id[path.stem] for path in rgb_files]
    except KeyError as error:
        raise ValueError(f"Missing depth for RGB frame ID {error.args[0]!r} in {root}.") from error
    _check_frame_pairs(rgb_files, ground_truth_files)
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
        rgb_sha256.append(sha256_file(path))
        if file_hashed is not None:
            file_hashed(path)
    ground_truth_sha256 = []
    for path in ground_truth_files:
        ground_truth_sha256.append(sha256_file(path))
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
    "load_training_manifest_snapshot",
    "save_training_manifest",
]
