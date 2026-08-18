from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import inpainter.stereo_segments as stereo_segments
import numpy as np
from inpainter.stereo_manifest import (
    StereoFileIdentity,
    StereoPairManifestEntry,
    StereoStreamMetadata,
)
from inpainter.stereo_rectification import (
    CALIBRATED_RECTIFICATION_SCHEMA_VERSION,
    RECTIFICATION_SCHEMA_VERSION,
    CalibratedRectificationConfig,
    RectificationConfig,
    StereoFrameSample,
    StereoMatchedSample,
    StereoRectification,
)
from inpainter.stereo_segments import (
    GeometrySegmentConfig,
    load_geometry_segment_manifest,
    prepare_geometry_segments,
    save_geometry_segment_manifest,
)


def _stream() -> StereoStreamMetadata:
    return StereoStreamMetadata(
        codec="hevc",
        width=8,
        height=6,
        sample_aspect_ratio="1:1",
        pixel_format="yuv420p",
        color_range="tv",
        color_space="bt709",
        color_transfer="bt709",
        color_primaries="bt709",
        frame_rate_numerator=10,
        frame_rate_denominator=1,
        frame_count=100,
        start_time_seconds=0,
        duration_seconds=10,
        bit_rate=1,
        has_audio=False,
    )


def _pair(tmp_path: Path) -> StereoPairManifestEntry:
    def identity(name: str, digest: str) -> StereoFileIdentity:
        return StereoFileIdentity(
            path=str((tmp_path / name).resolve()),
            size_bytes=1,
            mtime_ns=0,
            sha256=digest * 64,
        )

    return StereoPairManifestEntry(
        pair_id="group/pair",
        source_group="group",
        rig_id="rig",
        rectification_unit_id="recording:group/pair",
        split="train",
        left=identity("left.mp4", "a"),
        right=identity("right.mp4", "b"),
        left_stream=_stream(),
        right_stream=_stream(),
    )


def _matched_samples(pair: StereoPairManifestEntry) -> tuple[StereoMatchedSample, ...]:
    horizontal = np.float64([[0, 0, 0], [0, 0, -1], [0, 1, 0]])
    shifted = np.float64([[0, 0, 0], [0, 0, -1], [0, 1, 10]])
    left_points = np.float64([[10 + index, 12 + (index % 7)] for index in range(20)])
    matched = []
    for index, frame_index in enumerate(range(5, 100, 10)):
        local_fundamental = horizontal if index < 5 else shifted
        vertical_shift = 0 if index < 5 else 10
        right_points = left_points - np.float64([2, -vertical_shift])
        matched.append(
            StereoMatchedSample(
                sample=StereoFrameSample(
                    pair_id=pair.pair_id,
                    left_path=pair.left.path,
                    right_path=pair.right.path,
                    frame_index=frame_index,
                    relative_timestamp_seconds=frame_index / 10,
                ),
                left_points=left_points,
                right_points=right_points,
                tentative_matches=24,
                local_fundamental=local_fundamental,
            )
        )
    return tuple(matched)


def test_recursive_geometry_preparation_splits_at_geometry_change(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    pair = _pair(tmp_path)
    matched = _matched_samples(pair)
    samples = tuple(item.sample for item in matched)
    monkeypatch.setattr(
        stereo_segments,
        "sample_recording_frames",
        lambda pair, config: samples,
    )

    def fake_match(samples: object, **_: object) -> tuple[object, tuple[int, int]]:
        del samples
        return matched, (8, 6)

    def fake_calibrate(**kwargs: object) -> StereoRectification:
        calibration = kwargs["matched_calibration"]
        validation = kwargs["matched_validation"]
        assert isinstance(calibration, Sequence)
        assert isinstance(validation, Sequence)
        frames = [item.sample.frame_index for item in (*calibration, *validation)]
        decision = "pass" if max(frames) < 50 or min(frames) >= 50 else "fail"
        unit_id = str(kwargs["rectification_unit_id"])
        return StereoRectification(
            rectification_unit_id=unit_id,
            rig_id="rig",
            width=8,
            height=6,
            left_homography=np.eye(3),
            right_homography=np.eye(3),
            common_crop_xywh=(0, 0, 8, 6),
            report={
                "schema_version": RECTIFICATION_SCHEMA_VERSION,
                "rectification_unit_id": unit_id,
                "rig_id": "rig",
                "image_size": [8, 6],
                "decision": decision,
                "gates": {"vertical_disparity": decision == "pass"},
            },
        )

    monkeypatch.setattr(stereo_segments, "match_stereo_samples", fake_match)
    monkeypatch.setattr(
        stereo_segments,
        "calibrate_matched_stereo_rectification",
        fake_calibrate,
    )

    manifest = prepare_geometry_segments(
        pair,
        source_manifest_sha256="c" * 64,
        artifact_directory=tmp_path / "artifacts",
        segment_config=GeometrySegmentConfig(minimum_samples_per_segment=5),
        rectification_config=RectificationConfig(),
    )

    assert [(segment.start_frame, segment.end_frame) for segment in manifest.segments] == [
        (0, 50),
        (50, 100),
    ]
    assert all(segment.decision == "pass" for segment in manifest.segments)
    assert manifest.admitted_fraction == 1
    assert len(tuple((tmp_path / "artifacts").glob("*.npz"))) == 2
    path = tmp_path / "segments.json"
    save_geometry_segment_manifest(path, manifest)
    assert load_geometry_segment_manifest(path) == manifest


def test_calibrated_geometry_preparation_dispatches_locked_focal(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    pair = _pair(tmp_path)
    matched = _matched_samples(pair)
    monkeypatch.setattr(
        stereo_segments,
        "sample_recording_frames",
        lambda pair, config: tuple(item.sample for item in matched),
    )
    monkeypatch.setattr(
        stereo_segments,
        "match_stereo_samples",
        lambda samples, **kwargs: (matched, (8, 6)),
    )
    calls: list[dict[str, object]] = []

    def fake_calibrate(**kwargs: object) -> StereoRectification:
        calls.append(kwargs)
        unit_id = str(kwargs["rectification_unit_id"])
        return StereoRectification(
            rectification_unit_id=unit_id,
            rig_id="rig",
            width=8,
            height=6,
            left_homography=np.eye(3),
            right_homography=np.eye(3),
            common_crop_xywh=(0, 0, 8, 6),
            report={
                "schema_version": CALIBRATED_RECTIFICATION_SCHEMA_VERSION,
                "rectification_unit_id": unit_id,
                "rig_id": "rig",
                "image_size": [8, 6],
                "decision": "pass",
                "gates": {"vertical_disparity": True},
                "calibration_kind": "pinhole-shared-focal-unit-baseline",
            },
        )

    monkeypatch.setattr(
        stereo_segments,
        "calibrate_matched_pinhole_rectification",
        fake_calibrate,
    )
    manifest = prepare_geometry_segments(
        pair,
        source_manifest_sha256="c" * 64,
        artifact_directory=tmp_path / "calibrated",
        segment_config=GeometrySegmentConfig(minimum_samples_per_segment=5),
        rectification_config=RectificationConfig(),
        calibrated_config=CalibratedRectificationConfig(),
        focal_length_px=1_384.5,
        focal_estimate_sha256="d" * 64,
    )

    assert len(calls) == 1
    assert calls[0]["focal_length_px"] == 1_384.5
    assert calls[0]["focal_estimate_sha256"] == "d" * 64
    assert manifest.rectification_config["calibration_kind"] == (
        "pinhole-shared-focal-unit-baseline"
    )
    assert manifest.admitted_fraction == 1
