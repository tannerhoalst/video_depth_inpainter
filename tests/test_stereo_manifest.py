from __future__ import annotations

from pathlib import Path

import pytest
from inpainter.stereo_manifest import (
    SPLITS,
    ChecksumCache,
    StereoCorpusManifest,
    StereoFileIdentity,
    StereoPairManifestEntry,
    StereoStreamMetadata,
    assign_group_splits,
    discover_stereo_pairs,
    load_stereo_corpus_manifest,
    save_stereo_corpus_manifest,
)


def _stream() -> StereoStreamMetadata:
    return StereoStreamMetadata(
        codec="hevc",
        width=2880,
        height=2688,
        sample_aspect_ratio="1:1",
        pixel_format="yuv420p",
        color_range="tv",
        color_space="bt709",
        color_transfer="bt709",
        color_primaries="bt709",
        frame_rate_numerator=60_000,
        frame_rate_denominator=1_001,
        frame_count=120,
        start_time_seconds=0.202,
        duration_seconds=2.002,
        bit_rate=31_000_000,
        has_audio=False,
    )


def _identity(path: Path, value: str) -> StereoFileIdentity:
    return StereoFileIdentity(
        path=str(path.resolve()),
        size_bytes=1,
        mtime_ns=0,
        sha256=value * 64,
    )


def test_discovery_pairs_exact_eye_counterparts(tmp_path: Path) -> None:
    group = tmp_path / "source"
    group.mkdir()
    left = group / "scene_left_flat_2880x2688_h265_clip01.mp4"
    right = group / "scene_right_flat_2880x2688_h265_clip01.mp4"
    left.touch()
    right.touch()

    pairs = discover_stereo_pairs(tmp_path)

    assert pairs == (("source/scene__EYE__flat_2880x2688_h265_clip01", "source", left, right),)


def test_discovery_rejects_incomplete_pairs(tmp_path: Path) -> None:
    group = tmp_path / "source"
    group.mkdir()
    (group / "scene_left_flat_2880x2688_h265_clip01.mp4").touch()

    with pytest.raises(ValueError, match="Incomplete stereo pair"):
        discover_stereo_pairs(tmp_path)


def test_split_assignment_is_complete_disjoint_and_deterministic() -> None:
    groups = [f"group-{index}" for index in range(12)]
    counts = dict(zip(SPLITS, (6, 2, 2, 2), strict=True))

    first = assign_group_splits(groups, split_counts=counts, seed="locked")
    second = assign_group_splits(reversed(groups), split_counts=counts, seed="locked")

    assert first == second
    assert set(first) == set(groups)
    assert {split: list(first.values()).count(split) for split in SPLITS} == counts


def test_split_assignment_balances_large_groups_toward_larger_split() -> None:
    groups = [f"group-{index}" for index in range(12)]
    counts = dict(zip(SPLITS, (6, 2, 2, 2), strict=True))
    weights = {group: 1 for group in groups}
    weights["group-0"] = 26

    assignments = assign_group_splits(
        groups,
        split_counts=counts,
        seed="locked",
        group_weights=weights,
    )

    assert assignments["group-0"] == "train"
    assert {split: list(assignments.values()).count(split) for split in SPLITS} == counts


def test_checksum_cache_reuses_unchanged_file(tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
    source.write_bytes(b"stereo")
    cache = ChecksumCache(tmp_path / "checksums.json")

    first_digest, first_reused = cache.digest(source)
    second_digest, second_reused = cache.digest(source)

    assert first_digest == second_digest
    assert not first_reused
    assert second_reused


def test_manifest_round_trip_and_source_group_leakage_guard(tmp_path: Path) -> None:
    left = _identity(tmp_path / "left.mp4", "a")
    right = _identity(tmp_path / "right.mp4", "b")
    pair = StereoPairManifestEntry(
        pair_id="group/pair",
        source_group="group",
        rig_id="rig",
        rectification_unit_id="recording:group/pair",
        split="train",
        left=left,
        right=right,
        left_stream=_stream(),
        right_stream=_stream(),
    )
    manifest = StereoCorpusManifest(
        root=str(tmp_path.resolve()),
        split_seed="locked",
        pairs=(pair,),
    )
    path = tmp_path / "manifest.json"

    save_stereo_corpus_manifest(path, manifest)

    assert load_stereo_corpus_manifest(path) == manifest
    assert manifest.pairs_for_rectification_unit("recording:group/pair") == (pair,)
    leaked = StereoPairManifestEntry(
        pair_id="group/other",
        source_group="group",
        rig_id="rig",
        rectification_unit_id="recording:group/other",
        split="test",
        left=_identity(tmp_path / "other-left.mp4", "c"),
        right=_identity(tmp_path / "other-right.mp4", "d"),
        left_stream=_stream(),
        right_stream=_stream(),
    )
    with pytest.raises(ValueError, match="leaks"):
        StereoCorpusManifest(
            root=str(tmp_path.resolve()),
            split_seed="locked",
            pairs=(pair, leaked),
        )


def test_manifest_rejects_rectification_unit_spanning_physical_rigs(
    tmp_path: Path,
) -> None:
    def pair(
        group: str, rig_id: str, left_digest: str, right_digest: str
    ) -> StereoPairManifestEntry:
        return StereoPairManifestEntry(
            pair_id=f"{group}/pair",
            source_group=group,
            rig_id=rig_id,
            rectification_unit_id="shared-geometry",
            split="train",
            left=_identity(tmp_path / f"{group}-left.mp4", left_digest),
            right=_identity(tmp_path / f"{group}-right.mp4", right_digest),
            left_stream=_stream(),
            right_stream=_stream(),
        )

    with pytest.raises(ValueError, match="spans rigs"):
        StereoCorpusManifest(
            root=str(tmp_path.resolve()),
            split_seed="locked",
            pairs=(
                pair("first", "rig-a", "a", "b"),
                pair("second", "rig-b", "c", "d"),
            ),
        )
