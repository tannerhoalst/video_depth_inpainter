"""Schema-versioned manifests for synchronized rectangular stereo videos."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

STEREO_CORPUS_MANIFEST_SCHEMA_VERSION = "rectangular-stereo-corpus-v2"
CHECKSUM_CACHE_SCHEMA_VERSION = "rectangular-stereo-checksum-cache-v1"
SPLITS = ("train", "calibration", "validation", "test")
_PAIR_PATTERN = re.compile(r"^(?P<prefix>.+)_(?P<eye>left|right)_(?P<suffix>.+\.mp4)$")


def _is_sha256(value: str) -> bool:
    return len(value) == 64 and all(character in "0123456789abcdef" for character in value)


def _ratio(value: str) -> float:
    numerator, denominator = value.split("/", maxsplit=1)
    if int(denominator) == 0:
        raise ValueError(f"Invalid zero-denominator rational: {value!r}")
    return float(numerator) / float(denominator)


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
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


@dataclass(frozen=True, slots=True)
class StereoStreamMetadata:
    codec: str
    width: int
    height: int
    sample_aspect_ratio: str
    pixel_format: str
    color_range: str | None
    color_space: str | None
    color_transfer: str | None
    color_primaries: str | None
    frame_rate_numerator: int
    frame_rate_denominator: int
    frame_count: int
    start_time_seconds: float
    duration_seconds: float
    bit_rate: int
    has_audio: bool

    def __post_init__(self) -> None:
        if not self.codec or self.width < 1 or self.height < 1 or not self.pixel_format:
            raise ValueError("Stereo stream metadata has invalid codec or image geometry.")
        if self.frame_rate_numerator < 1 or self.frame_rate_denominator < 1:
            raise ValueError("Stereo stream frame rate must be positive.")
        if self.frame_count < 1 or self.duration_seconds <= 0 or self.bit_rate < 0:
            raise ValueError("Stereo stream duration, frame count, and bit rate must be valid.")

    @property
    def frame_rate(self) -> float:
        return self.frame_rate_numerator / self.frame_rate_denominator


@dataclass(frozen=True, slots=True)
class StereoFileIdentity:
    path: str
    size_bytes: int
    mtime_ns: int
    sha256: str

    def __post_init__(self) -> None:
        if not Path(self.path).is_absolute():
            raise ValueError("Stereo source paths must be absolute.")
        if self.size_bytes < 1 or self.mtime_ns < 0 or not _is_sha256(self.sha256):
            raise ValueError("Stereo file identity is invalid.")


@dataclass(frozen=True, slots=True)
class StereoPairManifestEntry:
    pair_id: str
    source_group: str
    rig_id: str
    rectification_unit_id: str
    split: str
    left: StereoFileIdentity
    right: StereoFileIdentity
    left_stream: StereoStreamMetadata
    right_stream: StereoStreamMetadata

    def __post_init__(self) -> None:
        if (
            not self.pair_id
            or not self.source_group
            or not self.rig_id
            or not self.rectification_unit_id
        ):
            raise ValueError(
                "Stereo pair, source group, rig, and rectification identities must be non-empty."
            )
        if self.split not in SPLITS:
            raise ValueError(f"Unknown stereo split: {self.split!r}.")
        if self.left.path == self.right.path:
            raise ValueError("Left and right eye paths must differ.")
        ensure_streams_compatible(self.left_stream, self.right_stream)


@dataclass(frozen=True, slots=True)
class StereoCorpusManifest:
    root: str
    split_seed: str
    pairs: tuple[StereoPairManifestEntry, ...]
    schema_version: str = STEREO_CORPUS_MANIFEST_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != STEREO_CORPUS_MANIFEST_SCHEMA_VERSION:
            raise ValueError(f"Unsupported stereo corpus schema: {self.schema_version!r}.")
        if not Path(self.root).is_absolute() or not self.split_seed or not self.pairs:
            raise ValueError("Stereo corpus root, split seed, and pairs must be non-empty.")
        pair_ids: set[str] = set()
        paths: set[str] = set()
        group_splits: dict[str, str] = {}
        rectification_rigs: dict[str, str] = {}
        for pair in self.pairs:
            if pair.pair_id in pair_ids:
                raise ValueError(f"Duplicate stereo pair ID: {pair.pair_id!r}.")
            pair_ids.add(pair.pair_id)
            for identity in (pair.left, pair.right):
                if identity.path in paths:
                    raise ValueError(f"Stereo source appears in multiple pairs: {identity.path}.")
                paths.add(identity.path)
            owner = group_splits.setdefault(pair.source_group, pair.split)
            if owner != pair.split:
                raise ValueError(
                    f"Stereo source group {pair.source_group!r} leaks across {owner!r} "
                    f"and {pair.split!r}."
                )
            rig_owner = rectification_rigs.setdefault(pair.rectification_unit_id, pair.rig_id)
            if rig_owner != pair.rig_id:
                raise ValueError(
                    f"Rectification unit {pair.rectification_unit_id!r} spans rigs "
                    f"{rig_owner!r} and {pair.rig_id!r}."
                )

    def pairs_for_rig(self, rig_id: str) -> tuple[StereoPairManifestEntry, ...]:
        pairs = tuple(pair for pair in self.pairs if pair.rig_id == rig_id)
        if not pairs:
            raise KeyError(f"Unknown stereo rig: {rig_id!r}.")
        return pairs

    def pairs_for_rectification_unit(
        self, rectification_unit_id: str
    ) -> tuple[StereoPairManifestEntry, ...]:
        pairs = tuple(
            pair for pair in self.pairs if pair.rectification_unit_id == rectification_unit_id
        )
        if not pairs:
            raise KeyError(f"Unknown stereo rectification unit: {rectification_unit_id!r}.")
        rig_ids = {pair.rig_id for pair in pairs}
        if len(rig_ids) != 1:
            raise ValueError(
                f"Rectification unit {rectification_unit_id!r} spans multiple rigs: "
                f"{sorted(rig_ids)}."
            )
        return pairs


def probe_stereo_stream(path: Path) -> StereoStreamMetadata:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(path),
    ]
    payload = json.loads(subprocess.run(command, check=True, capture_output=True, text=True).stdout)
    streams = payload["streams"]
    video = next(stream for stream in streams if stream["codec_type"] == "video")
    numerator, denominator = (int(value) for value in video["avg_frame_rate"].split("/"))
    duration = float(video.get("duration", payload["format"]["duration"]))
    frame_count = int(video.get("nb_frames", round(duration * _ratio(video["avg_frame_rate"]))))
    return StereoStreamMetadata(
        codec=str(video["codec_name"]),
        width=int(video["width"]),
        height=int(video["height"]),
        sample_aspect_ratio=str(video.get("sample_aspect_ratio", "1:1")),
        pixel_format=str(video["pix_fmt"]),
        color_range=video.get("color_range"),
        color_space=video.get("color_space"),
        color_transfer=video.get("color_transfer"),
        color_primaries=video.get("color_primaries"),
        frame_rate_numerator=numerator,
        frame_rate_denominator=denominator,
        frame_count=frame_count,
        start_time_seconds=float(video.get("start_time", payload["format"].get("start_time", 0))),
        duration_seconds=duration,
        bit_rate=int(video.get("bit_rate", payload["format"].get("bit_rate", 0))),
        has_audio=any(stream["codec_type"] == "audio" for stream in streams),
    )


def ensure_streams_compatible(
    left: StereoStreamMetadata,
    right: StereoStreamMetadata,
) -> None:
    exact_fields = (
        "width",
        "height",
        "sample_aspect_ratio",
        "pixel_format",
        "color_range",
        "color_space",
        "color_transfer",
        "color_primaries",
        "frame_rate_numerator",
        "frame_rate_denominator",
        "frame_count",
    )
    mismatched = [name for name in exact_fields if getattr(left, name) != getattr(right, name)]
    if mismatched:
        raise ValueError(f"Stereo eye streams disagree on: {', '.join(mismatched)}.")
    if not math.isclose(left.start_time_seconds, right.start_time_seconds, abs_tol=1e-6):
        raise ValueError("Stereo eye streams have different start timestamps.")
    if not math.isclose(left.duration_seconds, right.duration_seconds, abs_tol=1e-6):
        raise ValueError("Stereo eye streams have different durations.")


class ChecksumCache:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._entries: dict[str, dict[str, Any]] = {}
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("schema_version") != CHECKSUM_CACHE_SCHEMA_VERSION:
                raise ValueError(f"Incompatible checksum cache: {path}.")
            entries = payload.get("entries")
            if not isinstance(entries, dict):
                raise ValueError(f"Checksum cache entries must be a mapping: {path}.")
            self._entries = {str(key): dict(value) for key, value in entries.items()}

    def digest(self, path: Path) -> tuple[str, bool]:
        resolved = str(path.resolve())
        stat = path.stat()
        cached = self._entries.get(resolved)
        if (
            cached is not None
            and int(cached.get("size_bytes", -1)) == stat.st_size
            and int(cached.get("mtime_ns", -1)) == stat.st_mtime_ns
            and _is_sha256(str(cached.get("sha256", "")))
        ):
            return str(cached["sha256"]), True
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        value = digest.hexdigest()
        self._entries[resolved] = {
            "size_bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "sha256": value,
        }
        self.save()
        return value, False

    def save(self) -> None:
        _atomic_json(
            self.path,
            {
                "schema_version": CHECKSUM_CACHE_SCHEMA_VERSION,
                "entries": self._entries,
            },
        )


def discover_stereo_pairs(root: Path) -> tuple[tuple[str, str, Path, Path], ...]:
    root = root.resolve()
    by_key: dict[tuple[str, str], dict[str, Path]] = {}
    for path in sorted(root.rglob("*.mp4")):
        match = _PAIR_PATTERN.match(path.name)
        if match is None:
            raise ValueError(f"Unrecognized stereo filename: {path}.")
        group = str(path.parent.relative_to(root))
        key = (group, f"{match.group('prefix')}__EYE__{match.group('suffix')}")
        eyes = by_key.setdefault(key, {})
        eye = match.group("eye")
        if eye in eyes:
            raise ValueError(f"Duplicate {eye} eye for stereo key {key!r}.")
        eyes[eye] = path.resolve()
    pairs = []
    for (group, key), eyes in sorted(by_key.items()):
        if set(eyes) != {"left", "right"}:
            raise ValueError(f"Incomplete stereo pair {group}/{key}: found {sorted(eyes)}.")
        pair_id = f"{group}/{key.removesuffix('.mp4')}"
        pairs.append((pair_id, group, eyes["left"], eyes["right"]))
    if not pairs:
        raise ValueError(f"No stereo pairs found under {root}.")
    return tuple(pairs)


def assign_group_splits(
    groups: Sequence[str],
    *,
    split_counts: Mapping[str, int],
    seed: str,
    group_weights: Mapping[str, int] | None = None,
) -> dict[str, str]:
    if set(split_counts) != set(SPLITS):
        raise ValueError(f"split_counts must declare exactly {SPLITS}.")
    if any(int(value) < 1 for value in split_counts.values()):
        raise ValueError("Every stereo split must receive at least one source group.")
    unique_groups = sorted(set(groups))
    if sum(int(value) for value in split_counts.values()) != len(unique_groups):
        raise ValueError("Stereo split counts must consume every source group exactly once.")
    weights = dict(group_weights or {group: 1 for group in unique_groups})
    if set(weights) != set(unique_groups) or any(int(value) < 1 for value in weights.values()):
        raise ValueError("group_weights must assign every source group a positive weight.")
    ordered = sorted(
        unique_groups,
        key=lambda group: (
            -int(weights[group]),
            hashlib.sha256(f"{seed}\0{group}".encode()).digest(),
        ),
    )
    total_weight = sum(int(weights[group]) for group in unique_groups)
    target_weights = {
        split: total_weight * int(split_counts[split]) / len(unique_groups) for split in SPLITS
    }
    assigned_weights = {split: 0 for split in SPLITS}
    remaining_slots = {split: int(split_counts[split]) for split in SPLITS}
    assignments: dict[str, str] = {}
    for group in ordered:
        candidates = [split for split in SPLITS if remaining_slots[split] > 0]
        split = min(
            candidates,
            key=lambda candidate: (
                (assigned_weights[candidate] + int(weights[group])) / target_weights[candidate],
                hashlib.sha256(f"{seed}\0{group}\0{candidate}".encode()).digest(),
            ),
        )
        assignments[group] = split
        assigned_weights[split] += int(weights[group])
        remaining_slots[split] -= 1
    return assignments


def _file_identity(path: Path, cache: ChecksumCache) -> tuple[StereoFileIdentity, bool]:
    sha256, reused = cache.digest(path)
    stat = path.stat()
    return (
        StereoFileIdentity(
            path=str(path.resolve()),
            size_bytes=stat.st_size,
            mtime_ns=stat.st_mtime_ns,
            sha256=sha256,
        ),
        reused,
    )


def build_stereo_corpus_manifest(
    root: Path,
    *,
    checksum_cache: Path,
    split_counts: Mapping[str, int],
    split_seed: str,
    rig_mapping: Mapping[str, str] | None = None,
    rectification_mapping: Mapping[str, str] | None = None,
    progress: Callable[[Path, bool], None] | None = None,
) -> StereoCorpusManifest:
    discovered = discover_stereo_pairs(root)
    group_weights = Counter(group for _, group, _, _ in discovered)
    assignments = assign_group_splits(
        [group for _, group, _, _ in discovered],
        split_counts=split_counts,
        seed=split_seed,
        group_weights=group_weights,
    )
    mapping = dict(rig_mapping or {})
    unknown_rig_groups = set(mapping) - set(assignments)
    if unknown_rig_groups:
        raise ValueError(
            f"Rig mapping contains unknown source groups: {sorted(unknown_rig_groups)}."
        )
    rectification_units = dict(rectification_mapping or {})
    discovered_pair_ids = {pair_id for pair_id, _, _, _ in discovered}
    unknown_rectification_pairs = set(rectification_units) - discovered_pair_ids
    if unknown_rectification_pairs:
        raise ValueError(
            "Rectification mapping contains unknown pair IDs: "
            f"{sorted(unknown_rectification_pairs)}."
        )
    cache = ChecksumCache(checksum_cache)
    pairs = []
    for pair_id, group, left_path, right_path in discovered:
        left_identity, left_reused = _file_identity(left_path, cache)
        if progress is not None:
            progress(left_path, left_reused)
        right_identity, right_reused = _file_identity(right_path, cache)
        if progress is not None:
            progress(right_path, right_reused)
        left_stream = probe_stereo_stream(left_path)
        right_stream = probe_stereo_stream(right_path)
        pairs.append(
            StereoPairManifestEntry(
                pair_id=pair_id,
                source_group=group,
                rig_id=mapping.get(group, f"unverified-source-group:{group}"),
                rectification_unit_id=rectification_units.get(pair_id, f"recording:{pair_id}"),
                split=assignments[group],
                left=left_identity,
                right=right_identity,
                left_stream=left_stream,
                right_stream=right_stream,
            )
        )
    return StereoCorpusManifest(
        root=str(root.resolve()),
        split_seed=split_seed,
        pairs=tuple(pairs),
    )


def save_stereo_corpus_manifest(path: Path, manifest: StereoCorpusManifest) -> None:
    _atomic_json(path, asdict(manifest))


def load_stereo_corpus_manifest(path: Path) -> StereoCorpusManifest:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("Stereo corpus manifest root must be a mapping.")
    pairs = []
    raw_pairs = payload.get("pairs")
    if not isinstance(raw_pairs, Sequence) or isinstance(raw_pairs, (str, bytes)):
        raise ValueError("Stereo corpus manifest pairs must be a sequence.")
    for raw_pair in raw_pairs:
        if not isinstance(raw_pair, Mapping):
            raise ValueError("Stereo corpus contains a non-mapping pair.")
        value = dict(raw_pair)
        pairs.append(
            StereoPairManifestEntry(
                pair_id=str(value["pair_id"]),
                source_group=str(value["source_group"]),
                rig_id=str(value["rig_id"]),
                rectification_unit_id=str(value["rectification_unit_id"]),
                split=str(value["split"]),
                left=StereoFileIdentity(**dict(value["left"])),
                right=StereoFileIdentity(**dict(value["right"])),
                left_stream=StereoStreamMetadata(**dict(value["left_stream"])),
                right_stream=StereoStreamMetadata(**dict(value["right_stream"])),
            )
        )
    return StereoCorpusManifest(
        root=str(payload["root"]),
        split_seed=str(payload["split_seed"]),
        pairs=tuple(pairs),
        schema_version=str(payload.get("schema_version", "")),
    )


__all__ = [
    "CHECKSUM_CACHE_SCHEMA_VERSION",
    "SPLITS",
    "STEREO_CORPUS_MANIFEST_SCHEMA_VERSION",
    "ChecksumCache",
    "StereoCorpusManifest",
    "StereoFileIdentity",
    "StereoPairManifestEntry",
    "StereoStreamMetadata",
    "assign_group_splits",
    "build_stereo_corpus_manifest",
    "discover_stereo_pairs",
    "ensure_streams_compatible",
    "load_stereo_corpus_manifest",
    "probe_stereo_stream",
    "save_stereo_corpus_manifest",
]
