"""Geometry-stable temporal segmentation for rectangular stereo recordings."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .stereo_manifest import SPLITS, StereoPairManifestEntry
from .stereo_rectification import (
    CalibratedRectificationConfig,
    RectificationConfig,
    StereoFrameSample,
    StereoMatchedSample,
    calibrate_matched_pinhole_rectification,
    calibrate_matched_stereo_rectification,
    match_stereo_samples,
    save_stereo_rectification,
)

GEOMETRY_SEGMENT_SCHEMA_VERSION = "rectangular-stereo-geometry-segments-v1"


@dataclass(frozen=True, slots=True)
class GeometrySegmentConfig:
    sampling_interval_seconds: float = 20.0
    edge_margin_seconds: float = 1.0
    minimum_samples_per_segment: int = 5
    minimum_split_fraction: float = 0.2
    maximum_split_depth: int = 8

    def __post_init__(self) -> None:
        if self.sampling_interval_seconds <= 0:
            raise ValueError("sampling_interval_seconds must be positive.")
        if self.edge_margin_seconds < 0:
            raise ValueError("edge_margin_seconds cannot be negative.")
        if self.minimum_samples_per_segment < 5:
            raise ValueError("minimum_samples_per_segment must be at least five.")
        if not 0 < self.minimum_split_fraction <= 0.5:
            raise ValueError("minimum_split_fraction must lie in (0, 0.5].")
        if self.maximum_split_depth < 0:
            raise ValueError("maximum_split_depth cannot be negative.")


@dataclass(frozen=True, slots=True)
class StereoGeometrySegment:
    segment_id: str
    start_frame: int
    end_frame: int
    start_time_seconds: float
    end_time_seconds: float
    calibration_frame_indices: tuple[int, ...]
    validation_frame_indices: tuple[int, ...]
    decision: str
    artifact_path: str | None
    rectification_report: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not self.segment_id or self.start_frame < 0 or self.end_frame <= self.start_frame:
            raise ValueError("Geometry segment identity and frame range must be valid.")
        if self.start_time_seconds < 0 or self.end_time_seconds <= self.start_time_seconds:
            raise ValueError("Geometry segment timestamps must be increasing.")
        if not self.calibration_frame_indices or not self.validation_frame_indices:
            raise ValueError("Geometry segments require calibration and validation samples.")
        if set(self.calibration_frame_indices) & set(self.validation_frame_indices):
            raise ValueError("Geometry segment calibration and validation frames overlap.")
        if self.decision not in {"pass", "fail", "error"}:
            raise ValueError(f"Unknown geometry segment decision: {self.decision!r}.")
        if self.decision == "pass":
            if self.artifact_path is None or not Path(self.artifact_path).is_absolute():
                raise ValueError("Passing geometry segments require an absolute artifact path.")
        elif self.artifact_path is not None:
            raise ValueError("Failed geometry segments cannot publish rectification artifacts.")


@dataclass(frozen=True, slots=True)
class StereoGeometrySegmentManifest:
    source_manifest_sha256: str
    pair_id: str
    source_group: str
    split: str
    rig_id: str
    recording_rectification_unit_id: str
    frame_count: int
    frame_rate: float
    sampled_frame_indices: tuple[int, ...]
    segment_config: Mapping[str, Any]
    rectification_config: Mapping[str, Any]
    attempts: tuple[Mapping[str, Any], ...]
    segments: tuple[StereoGeometrySegment, ...]
    schema_version: str = GEOMETRY_SEGMENT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != GEOMETRY_SEGMENT_SCHEMA_VERSION:
            raise ValueError(f"Unsupported geometry-segment schema: {self.schema_version!r}.")
        if (
            not self.source_manifest_sha256
            or not self.pair_id
            or not self.source_group
            or not self.rig_id
            or not self.recording_rectification_unit_id
        ):
            raise ValueError("Geometry-segment source identities must be non-empty.")
        if self.split not in SPLITS or self.frame_count < 1 or self.frame_rate <= 0:
            raise ValueError("Geometry-segment source timing or split is invalid.")
        if tuple(sorted(set(self.sampled_frame_indices))) != self.sampled_frame_indices:
            raise ValueError("Geometry-segment sampled frames must be unique and ordered.")
        if not self.segments or self.segments[0].start_frame != 0:
            raise ValueError("Geometry segments must cover the recording from frame zero.")
        previous_end = 0
        for segment in self.segments:
            if segment.start_frame != previous_end:
                raise ValueError("Geometry segments must be contiguous and ordered.")
            previous_end = segment.end_frame
        if previous_end != self.frame_count:
            raise ValueError("Geometry segments must cover the complete recording.")

    @property
    def admitted_frame_count(self) -> int:
        return sum(
            segment.end_frame - segment.start_frame
            for segment in self.segments
            if segment.decision == "pass"
        )

    @property
    def admitted_fraction(self) -> float:
        return self.admitted_frame_count / self.frame_count


def sample_recording_frames(
    pair: StereoPairManifestEntry,
    config: GeometrySegmentConfig,
) -> tuple[StereoFrameSample, ...]:
    frame_rate = pair.left_stream.frame_rate
    frame_count = pair.left_stream.frame_count
    interval = max(1, round(config.sampling_interval_seconds * frame_rate))
    margin = min(
        max(0, round(config.edge_margin_seconds * frame_rate)),
        max(0, (frame_count - 1) // 2),
    )
    first = margin
    last = frame_count - margin - 1
    indices = list(range(first, last + 1, interval))
    if indices and last - indices[-1] > interval // 2:
        indices.append(last)
    if len(indices) < config.minimum_samples_per_segment:
        indices = np.linspace(
            first,
            last,
            config.minimum_samples_per_segment,
            dtype=np.int64,
        ).tolist()
    indices = sorted(set(int(index) for index in indices))
    if len(indices) < config.minimum_samples_per_segment:
        raise ValueError(
            f"Recording {pair.pair_id!r} is too short for "
            f"{config.minimum_samples_per_segment} distinct geometry samples."
        )
    return tuple(
        StereoFrameSample(
            pair_id=pair.pair_id,
            left_path=pair.left.path,
            right_path=pair.right.path,
            frame_index=frame_index,
            relative_timestamp_seconds=frame_index / frame_rate,
        )
        for frame_index in indices
    )


def _sampson_errors(
    fundamental: np.ndarray,
    left_points: np.ndarray,
    right_points: np.ndarray,
) -> np.ndarray:
    ones = np.ones((left_points.shape[0], 1), dtype=np.float64)
    left_h = np.concatenate((left_points, ones), axis=1)
    right_h = np.concatenate((right_points, ones), axis=1)
    f_left = left_h @ fundamental.T
    ft_right = right_h @ fundamental
    numerator = np.sum(right_h * f_left, axis=1) ** 2
    denominator = f_left[:, 0] ** 2 + f_left[:, 1] ** 2 + ft_right[:, 0] ** 2 + ft_right[:, 1] ** 2
    return np.sqrt(numerator / np.maximum(denominator, np.finfo(np.float64).eps))


def adjacent_geometry_disagreement(
    left: StereoMatchedSample,
    right: StereoMatchedSample,
) -> float:
    """Return a symmetric robust pixel error between adjacent local geometries."""
    left_on_right = _sampson_errors(
        left.local_fundamental,
        right.left_points,
        right.right_points,
    )
    right_on_left = _sampson_errors(
        right.local_fundamental,
        left.left_points,
        left.right_points,
    )
    return float(
        max(
            np.percentile(left_on_right, 75),
            np.percentile(right_on_left, 75),
        )
    )


def _best_split(
    matched: Sequence[StereoMatchedSample],
    *,
    start: int,
    end: int,
    minimum_samples: int,
    minimum_split_fraction: float,
) -> tuple[int, float] | None:
    minimum_child_samples = max(
        minimum_samples,
        int(np.ceil((end - start) * minimum_split_fraction)),
    )
    candidates = range(
        start + minimum_child_samples,
        end - minimum_child_samples + 1,
    )
    scored = [
        (
            split,
            adjacent_geometry_disagreement(matched[split - 1], matched[split]),
        )
        for split in candidates
    ]
    if not scored:
        return None
    midpoint = (start + end) / 2
    return max(scored, key=lambda item: (item[1], -abs(item[0] - midpoint)))


def _segment_id(
    recording_unit_id: str,
    pair_id: str,
    start_frame: int,
    end_frame: int,
) -> str:
    identity = f"{recording_unit_id}\0{start_frame}\0{end_frame}"
    digest = hashlib.sha256(identity.encode()).hexdigest()[:12]
    pair_name = pair_id.rsplit("/", maxsplit=1)[-1]
    return f"{pair_name}__frames_{start_frame:09d}_{end_frame:09d}__{digest}"


def prepare_geometry_segments(
    pair: StereoPairManifestEntry,
    *,
    source_manifest_sha256: str,
    artifact_directory: Path,
    segment_config: GeometrySegmentConfig,
    rectification_config: RectificationConfig,
    calibrated_config: CalibratedRectificationConfig | None = None,
    focal_length_px: float | None = None,
    focal_estimate_sha256: str | None = None,
    progress: Callable[[int, int, StereoFrameSample], None] | None = None,
) -> StereoGeometrySegmentManifest:
    """Recursively partition one recording until static held-out rectification passes."""
    if (calibrated_config is None) != (focal_length_px is None):
        raise ValueError(
            "Calibrated segment preparation requires both calibrated_config and focal_length_px."
        )
    if calibrated_config is None and focal_estimate_sha256 is not None:
        raise ValueError("A focal-estimate identity requires calibrated segment preparation.")
    samples = sample_recording_frames(pair, segment_config)
    matched, image_size = match_stereo_samples(
        samples,
        config=rectification_config,
        progress=progress,
    )
    artifact_directory = artifact_directory.resolve()
    artifact_directory.mkdir(parents=True, exist_ok=True)
    frame_rate = pair.left_stream.frame_rate
    attempts: list[Mapping[str, Any]] = []
    leaves: list[StereoGeometrySegment] = []

    def visit(start: int, end: int, start_frame: int, end_frame: int, depth: int) -> None:
        candidate = matched[start:end]
        calibration = candidate[::2]
        validation = candidate[1::2]
        segment_id = _segment_id(
            pair.rectification_unit_id,
            pair.pair_id,
            start_frame,
            end_frame,
        )
        segment_unit_id = f"{pair.rectification_unit_id}:frames:{start_frame}-{end_frame}"
        rectification = None
        error: str | None = None
        try:
            if calibrated_config is None:
                rectification = calibrate_matched_stereo_rectification(
                    rectification_unit_id=segment_unit_id,
                    rig_id=pair.rig_id,
                    matched_calibration=calibration,
                    matched_validation=validation,
                    image_size=image_size,
                    config=rectification_config,
                    manifest_sha256=source_manifest_sha256,
                )
            else:
                assert focal_length_px is not None
                rectification = calibrate_matched_pinhole_rectification(
                    rectification_unit_id=segment_unit_id,
                    rig_id=pair.rig_id,
                    matched_calibration=calibration,
                    matched_validation=validation,
                    image_size=image_size,
                    focal_length_px=focal_length_px,
                    config=rectification_config,
                    calibrated_config=calibrated_config,
                    manifest_sha256=source_manifest_sha256,
                    focal_estimate_sha256=focal_estimate_sha256,
                )
            decision = str(rectification.report["decision"])
            rectification_report: Mapping[str, Any] = dict(rectification.report)
        except (RuntimeError, ValueError) as exception:
            decision = "error"
            error = str(exception)
            rectification_report = {"decision": "error", "error": error}

        split = None
        if decision != "pass" and depth < segment_config.maximum_split_depth:
            split = _best_split(
                matched,
                start=start,
                end=end,
                minimum_samples=segment_config.minimum_samples_per_segment,
                minimum_split_fraction=segment_config.minimum_split_fraction,
            )
        attempt: dict[str, Any] = {
            "segment_id": segment_id,
            "start_frame": start_frame,
            "end_frame": end_frame,
            "depth": depth,
            "sample_count": len(candidate),
            "calibration_frame_indices": [item.sample.frame_index for item in calibration],
            "validation_frame_indices": [item.sample.frame_index for item in validation],
            "decision": decision,
            "gates": rectification_report.get("gates"),
            "error": error,
        }
        if split is not None:
            split_index, split_score = split
            split_frame = (
                matched[split_index - 1].sample.frame_index
                + matched[split_index].sample.frame_index
            ) // 2
            attempt.update(
                {
                    "split_frame": split_frame,
                    "split_geometry_disagreement_px": split_score,
                }
            )
            attempts.append(attempt)
            visit(start, split_index, start_frame, split_frame, depth + 1)
            visit(split_index, end, split_frame, end_frame, depth + 1)
            return

        artifact_path: str | None = None
        if decision == "pass":
            assert rectification is not None
            path = artifact_directory / f"{segment_id}.npz"
            save_stereo_rectification(path, rectification)
            artifact_path = str(path)
        attempts.append(attempt)
        leaves.append(
            StereoGeometrySegment(
                segment_id=segment_id,
                start_frame=start_frame,
                end_frame=end_frame,
                start_time_seconds=start_frame / frame_rate,
                end_time_seconds=end_frame / frame_rate,
                calibration_frame_indices=tuple(item.sample.frame_index for item in calibration),
                validation_frame_indices=tuple(item.sample.frame_index for item in validation),
                decision=decision,
                artifact_path=artifact_path,
                rectification_report=rectification_report,
            )
        )

    visit(0, len(matched), 0, pair.left_stream.frame_count, 0)
    leaves.sort(key=lambda segment: segment.start_frame)
    return StereoGeometrySegmentManifest(
        source_manifest_sha256=source_manifest_sha256,
        pair_id=pair.pair_id,
        source_group=pair.source_group,
        split=pair.split,
        rig_id=pair.rig_id,
        recording_rectification_unit_id=pair.rectification_unit_id,
        frame_count=pair.left_stream.frame_count,
        frame_rate=frame_rate,
        sampled_frame_indices=tuple(sample.frame_index for sample in samples),
        segment_config=asdict(segment_config),
        rectification_config=(
            asdict(rectification_config)
            if calibrated_config is None
            else {
                "calibration_kind": "pinhole-shared-focal-unit-baseline",
                "focal_length_px": focal_length_px,
                "focal_estimate_sha256": focal_estimate_sha256,
                "matching_and_validation": asdict(rectification_config),
                "calibrated": asdict(calibrated_config),
            }
        ),
        attempts=tuple(attempts),
        segments=tuple(leaves),
    )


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


def save_geometry_segment_manifest(
    path: Path,
    manifest: StereoGeometrySegmentManifest,
) -> None:
    payload = asdict(manifest)
    payload["admitted_frame_count"] = manifest.admitted_frame_count
    payload["admitted_fraction"] = manifest.admitted_fraction
    _atomic_json(path, payload)


def load_geometry_segment_manifest(path: Path) -> StereoGeometrySegmentManifest:
    payload = json.loads(path.read_text(encoding="utf-8"))
    raw_segments = payload.pop("segments")
    payload.pop("admitted_frame_count", None)
    payload.pop("admitted_fraction", None)
    payload["sampled_frame_indices"] = tuple(payload["sampled_frame_indices"])
    payload["attempts"] = tuple(payload["attempts"])
    payload["segments"] = tuple(
        StereoGeometrySegment(
            **{
                **segment,
                "calibration_frame_indices": tuple(segment["calibration_frame_indices"]),
                "validation_frame_indices": tuple(segment["validation_frame_indices"]),
            }
        )
        for segment in raw_segments
    )
    return StereoGeometrySegmentManifest(**payload)


__all__ = [
    "GEOMETRY_SEGMENT_SCHEMA_VERSION",
    "GeometrySegmentConfig",
    "StereoGeometrySegment",
    "StereoGeometrySegmentManifest",
    "adjacent_geometry_disagreement",
    "load_geometry_segment_manifest",
    "prepare_geometry_segments",
    "sample_recording_frames",
    "save_geometry_segment_manifest",
]
