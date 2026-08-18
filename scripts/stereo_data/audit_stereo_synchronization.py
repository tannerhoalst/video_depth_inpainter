#!/usr/bin/env python3
"""Audit integer, sub-frame, and rolling-readout stereo synchronization on held-out frames."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Mapping, TypeVar

import cv2
import numpy as np
from inpainter.stereo_manifest import load_stereo_corpus_manifest
from inpainter.stereo_rectification import (
    RectificationConfig,
    StereoFrameSample,
    StereoMatchedSample,
    StereoRectification,
    load_stereo_rectification,
    match_stereo_frame_pair,
    rectify_stereo_points,
)
from inpainter.stereo_segments import load_geometry_segment_manifest
from inpainter.stereo_sync import (
    StereoSynchronizationConfig,
    StereoSynchronizationFrame,
    fit_stereo_synchronization,
)
from temporal_depth.config import load_config
from tqdm import tqdm

from temporal_depth import sha256_file

_REPORT_SCHEMA_VERSION = "rectangular-stereo-synchronization-audit-v1"


@dataclass(frozen=True, slots=True)
class SynchronizationSelectionConfig:
    frames_per_segment_per_partition: int = 3
    candidate_interval_seconds: float = 2.0
    candidate_edge_margin_seconds: float = 0.5
    integer_offset_radius_frames: int = 2
    motion_analysis_max_dimension: int = 960
    motion_maximum_features: int = 2_000
    minimum_motion_tracks: int = 100
    maximum_lk_error: float = 30.0
    maximum_observations_per_frame: int = 750
    minimum_observations_per_frame: int = 100
    minimum_nonzero_integer_improvement_fraction: float = 0.1

    def __post_init__(self) -> None:
        if self.frames_per_segment_per_partition < 3:
            raise ValueError(
                "Synchronization selection requires at least three frames per segment."
            )
        if self.candidate_interval_seconds <= 0 or self.candidate_edge_margin_seconds < 0:
            raise ValueError("Synchronization candidate timing is invalid.")
        if not 0 <= self.integer_offset_radius_frames <= 3:
            raise ValueError("Integer synchronization radius must lie in [0, 3].")
        if self.motion_analysis_max_dimension < 256 or self.motion_maximum_features < 128:
            raise ValueError("Synchronization motion-analysis budgets are too small.")
        if self.minimum_motion_tracks < 32 or self.maximum_lk_error <= 0:
            raise ValueError("Synchronization LK support settings are invalid.")
        if (
            self.minimum_observations_per_frame < 32
            or self.maximum_observations_per_frame < self.minimum_observations_per_frame
        ):
            raise ValueError("Synchronization observation budgets are invalid.")
        if not 0 <= self.minimum_nonzero_integer_improvement_fraction < 1:
            raise ValueError("Integer-offset improvement fraction must lie in [0, 1).")


_Config = TypeVar(
    "_Config",
    RectificationConfig,
    StereoSynchronizationConfig,
    SynchronizationSelectionConfig,
)


class _VideoReader:
    def __init__(self, path: str) -> None:
        self._capture = cv2.VideoCapture(path)
        if not self._capture.isOpened():
            raise RuntimeError(f"Could not open video: {path}")

    def read(self, frame_index: int) -> np.ndarray:
        if frame_index < 0 or not self._capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index):
            raise RuntimeError(f"Could not seek to frame {frame_index}.")
        ok, frame = self._capture.read()
        if not ok or frame is None:
            raise RuntimeError(f"Could not decode frame {frame_index}.")
        return frame

    def read_triplet(self, frame_index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if frame_index < 1 or not self._capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index - 1):
            raise RuntimeError(f"Could not seek to frame {frame_index - 1}.")
        frames = []
        for current_index in range(frame_index - 1, frame_index + 2):
            ok, frame = self._capture.read()
            if not ok or frame is None:
                raise RuntimeError(f"Could not decode frame {current_index}.")
            frames.append(frame)
        return frames[0], frames[1], frames[2]

    def close(self) -> None:
        self._capture.release()

    def __enter__(self) -> _VideoReader:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _resolve(config: Path, value: Any) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else (config.parent / path).resolve()


def _dataclass_config(raw: Any, config_type: type[_Config], name: str) -> _Config:
    if not isinstance(raw, Mapping):
        raise ValueError(f"{name} must be a mapping.")
    allowed = {field.name for field in fields(config_type)}
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f"Unknown {name} keys: {sorted(unknown)}.")
    return config_type(**dict(raw))


def _resize_gray(frame: np.ndarray, maximum_dimension: int) -> tuple[np.ndarray, float]:
    height, width = frame.shape[:2]
    scale = min(1.0, maximum_dimension / max(width, height))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return gray, scale


def _lk(
    center: np.ndarray,
    target: np.ndarray,
    points: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tracked, status, error = cv2.calcOpticalFlowPyrLK(
        center,
        target,
        points[:, None, :].astype(np.float32),
        None,
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    if tracked is None or status is None or error is None:
        raise RuntimeError("Stereo synchronization LK tracking failed.")
    return tracked.reshape(-1, 2), status.ravel().astype(bool), error.ravel()


def _motion_score(
    previous: np.ndarray,
    center: np.ndarray,
    following: np.ndarray,
    config: SynchronizationSelectionConfig,
) -> dict[str, float | int]:
    center_gray, scale = _resize_gray(center, config.motion_analysis_max_dimension)
    previous_gray, previous_scale = _resize_gray(previous, config.motion_analysis_max_dimension)
    following_gray, following_scale = _resize_gray(following, config.motion_analysis_max_dimension)
    if not np.isclose(scale, previous_scale) or not np.isclose(scale, following_scale):
        raise RuntimeError("Synchronization motion-analysis scales disagree.")
    features = cv2.goodFeaturesToTrack(
        center_gray,
        maxCorners=config.motion_maximum_features,
        qualityLevel=0.01,
        minDistance=5,
        blockSize=7,
    )
    if features is None or len(features) < config.minimum_motion_tracks:
        raise RuntimeError("Insufficient monocular features for synchronization motion scoring.")
    points = features.reshape(-1, 2)
    previous_points, previous_valid, previous_error = _lk(center_gray, previous_gray, points)
    following_points, following_valid, following_error = _lk(center_gray, following_gray, points)
    valid = (
        previous_valid
        & following_valid
        & (previous_error <= config.maximum_lk_error)
        & (following_error <= config.maximum_lk_error)
    )
    if int(valid.sum()) < config.minimum_motion_tracks:
        raise RuntimeError("Insufficient valid monocular tracks for synchronization scoring.")
    velocity = (following_points[valid] - previous_points[valid]) / (2 * scale)
    return {
        "track_count": int(valid.sum()),
        "vertical_motion_p75_px_per_frame": float(np.percentile(np.abs(velocity[:, 1]), 75)),
        "motion_magnitude_p75_px_per_frame": float(
            np.percentile(np.linalg.norm(velocity, axis=1), 75)
        ),
    }


def _inside_crop(points: np.ndarray, crop: tuple[int, int, int, int]) -> np.ndarray:
    x, y, width, height = crop
    return (
        (points[:, 0] >= x)
        & (points[:, 0] < x + width)
        & (points[:, 1] >= y)
        & (points[:, 1] < y + height)
    )


def _rectified_residuals(
    matched: StereoMatchedSample,
    rectification: StereoRectification,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    left, right = rectify_stereo_points(
        matched.left_points,
        matched.right_points,
        rectification,
    )
    retained = _inside_crop(left, rectification.common_crop_xywh) & _inside_crop(
        right, rectification.common_crop_xywh
    )
    if int(retained.sum()) < 16:
        raise RuntimeError("Synchronization crop retained fewer than 16 stereo matches.")
    return left[retained], right[retained], retained


def _track_matched_right_points(
    *,
    previous: np.ndarray,
    center: np.ndarray,
    following: np.ndarray,
    matched: StereoMatchedSample,
    rectification: StereoRectification,
    config: SynchronizationSelectionConfig,
) -> StereoSynchronizationFrame:
    center_gray, scale = _resize_gray(center, config.motion_analysis_max_dimension)
    previous_gray, previous_scale = _resize_gray(previous, config.motion_analysis_max_dimension)
    following_gray, following_scale = _resize_gray(following, config.motion_analysis_max_dimension)
    if not np.isclose(scale, previous_scale) or not np.isclose(scale, following_scale):
        raise RuntimeError("Synchronization tracking scales disagree.")
    points = matched.right_points * scale
    previous_points, previous_valid, previous_error = _lk(center_gray, previous_gray, points)
    following_points, following_valid, following_error = _lk(center_gray, following_gray, points)
    valid = (
        previous_valid
        & following_valid
        & (previous_error <= config.maximum_lk_error)
        & (following_error <= config.maximum_lk_error)
    )
    if int(valid.sum()) < config.minimum_observations_per_frame:
        raise RuntimeError("Insufficient stereo tracks for synchronization regression.")
    left_source = matched.left_points[valid]
    right_source = matched.right_points[valid]
    previous_source = previous_points[valid] / scale
    following_source = following_points[valid] / scale
    left_rectified, right_rectified = rectify_stereo_points(
        left_source,
        right_source,
        rectification,
    )
    _, previous_rectified = rectify_stereo_points(
        left_source,
        previous_source,
        rectification,
    )
    _, following_rectified = rectify_stereo_points(
        left_source,
        following_source,
        rectification,
    )
    crop = rectification.common_crop_xywh
    retained = (
        _inside_crop(left_rectified, crop)
        & _inside_crop(right_rectified, crop)
        & _inside_crop(previous_rectified, crop)
        & _inside_crop(following_rectified, crop)
    )
    if int(retained.sum()) < config.minimum_observations_per_frame:
        raise RuntimeError("Synchronization crop retained insufficient tracked correspondences.")
    left_rectified = left_rectified[retained]
    right_rectified = right_rectified[retained]
    previous_rectified = previous_rectified[retained]
    following_rectified = following_rectified[retained]
    if left_rectified.shape[0] > config.maximum_observations_per_frame:
        selected = np.linspace(
            0,
            left_rectified.shape[0] - 1,
            config.maximum_observations_per_frame,
            dtype=np.int64,
        )
        left_rectified = left_rectified[selected]
        right_rectified = right_rectified[selected]
        previous_rectified = previous_rectified[selected]
        following_rectified = following_rectified[selected]
    crop_x, crop_y, crop_width, crop_height = crop
    normalized_x = 2 * (right_rectified[:, 0] - crop_x) / crop_width - 1
    normalized_y = 2 * (right_rectified[:, 1] - crop_y) / crop_height - 1
    return StereoSynchronizationFrame(
        segment_id=rectification.rectification_unit_id,
        frame_index=matched.sample.frame_index,
        normalized_x=normalized_x,
        normalized_y=normalized_y,
        vertical_residual_px=left_rectified[:, 1] - right_rectified[:, 1],
        right_vertical_velocity_px_per_frame=(following_rectified[:, 1] - previous_rectified[:, 1])
        / 2,
    )


def _partition_metrics(frame_reports: list[dict[str, Any]]) -> dict[str, Any]:
    if not frame_reports:
        raise RuntimeError("Synchronization offset candidate has no measurable frames.")
    p95 = np.asarray([report["p95_vertical_px"] for report in frame_reports])
    median = np.asarray([report["median_absolute_vertical_px"] for report in frame_reports])
    return {
        "frame_count": len(frame_reports),
        "median_frame_p95_absolute_vertical_disparity_px": float(np.median(p95)),
        "maximum_frame_p95_absolute_vertical_disparity_px": float(np.max(p95)),
        "median_frame_median_absolute_vertical_disparity_px": float(np.median(median)),
        "minimum_correspondences": min(report["correspondences"] for report in frame_reports),
        "frames": frame_reports,
    }


def _packet_timing(path: str) -> dict[str, Any]:
    timing = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "packet=pts,dts,duration",
            "-of",
            "csv=p=0",
            path,
        ],
        check=True,
        capture_output=True,
    ).stdout
    lines = timing.splitlines()
    return {
        "packet_count": len(lines),
        "packet_timing_sha256": hashlib.sha256(timing).hexdigest(),
        "first_packet_timing": lines[0].decode() if lines else None,
        "last_packet_timing": lines[-1].decode() if lines else None,
    }


def _container_tags(path: str) -> dict[str, Any]:
    payload = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format_tags:stream_tags:stream_side_data",
            "-of",
            "json",
            path,
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return json.loads(payload)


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


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    raw = load_config(args.config)
    required = {"manifest", "segment_manifest", "output"}
    missing = required - set(raw)
    if missing:
        raise ValueError(f"Missing synchronization-audit keys: {sorted(missing)}.")
    manifest_path = _resolve(args.config, raw["manifest"])
    segment_manifest_path = _resolve(args.config, raw["segment_manifest"])
    output = _resolve(args.config, raw["output"])
    selection_config = _dataclass_config(
        raw.get("selection", {}),
        SynchronizationSelectionConfig,
        "selection",
    )
    matching_config = _dataclass_config(
        raw.get("matching", {}),
        RectificationConfig,
        "matching",
    )
    synchronization_config = _dataclass_config(
        raw.get("synchronization", {}),
        StereoSynchronizationConfig,
        "synchronization",
    )
    corpus = load_stereo_corpus_manifest(manifest_path)
    segment_manifest = load_geometry_segment_manifest(segment_manifest_path)
    pair = next((item for item in corpus.pairs if item.pair_id == segment_manifest.pair_id), None)
    if pair is None:
        raise KeyError(f"Unknown stereo pair: {segment_manifest.pair_id!r}.")
    passing_segments = [
        segment for segment in segment_manifest.segments if segment.decision == "pass"
    ]
    if not passing_segments:
        raise RuntimeError("Synchronization audit requires passing rectification segments.")
    rectifications = {
        segment.segment_id: load_stereo_rectification(Path(str(segment.artifact_path)))
        for segment in passing_segments
    }

    candidates: dict[str, list[dict[str, Any]]] = {"calibration": [], "validation": []}
    candidate_partitions: dict[str, dict[str, list[int]]] = {}
    frame_rate = pair.left_stream.frame_rate
    candidate_interval = max(1, round(selection_config.candidate_interval_seconds * frame_rate))
    candidate_margin = max(1, round(selection_config.candidate_edge_margin_seconds * frame_rate))
    for segment in passing_segments:
        first = segment.start_frame + candidate_margin
        last = segment.end_frame - candidate_margin - 1
        excluded = set(segment.calibration_frame_indices) | set(segment.validation_frame_indices)
        eligible = [
            frame_index
            for frame_index in range(first, last + 1, candidate_interval)
            if frame_index not in excluded
        ]
        partitioned = {
            "calibration": eligible[::2],
            "validation": eligible[1::2],
        }
        if any(
            len(indices) < selection_config.frames_per_segment_per_partition
            for indices in partitioned.values()
        ):
            raise RuntimeError(
                f"Segment {segment.segment_id} has insufficient disjoint sync candidates."
            )
        candidate_partitions[segment.segment_id] = partitioned
    with _VideoReader(pair.right.path) as right_reader:
        candidate_count = sum(
            len(indices)
            for partitions in candidate_partitions.values()
            for indices in partitions.values()
        )
        with tqdm(
            total=candidate_count, desc="Motion-rich sync selection", unit="frame"
        ) as progress:
            for segment in passing_segments:
                for partition, indices in candidate_partitions[segment.segment_id].items():
                    scored = []
                    for frame_index in indices:
                        previous, center, following = right_reader.read_triplet(frame_index)
                        score = _motion_score(
                            previous,
                            center,
                            following,
                            selection_config,
                        )
                        scored.append(
                            {
                                "segment_id": segment.segment_id,
                                "frame_index": frame_index,
                                **score,
                            }
                        )
                        progress.update()
                    scored.sort(
                        key=lambda item: (
                            -float(item["vertical_motion_p75_px_per_frame"]),
                            -float(item["motion_magnitude_p75_px_per_frame"]),
                            int(item["frame_index"]),
                        )
                    )
                    candidates[partition].extend(
                        scored[: selection_config.frames_per_segment_per_partition]
                    )

    offsets = range(
        -selection_config.integer_offset_radius_frames,
        selection_config.integer_offset_radius_frames + 1,
    )
    matched_by_identity: dict[tuple[str, int, int], StereoMatchedSample] = {}
    offset_reports: dict[int, dict[str, Any]] = {}
    total_matches = sum(len(items) for items in candidates.values()) * len(offsets)
    with (
        _VideoReader(pair.left.path) as left_reader,
        _VideoReader(pair.right.path) as right_reader,
        tqdm(total=total_matches, desc="Integer sync offsets", unit="pair") as progress,
    ):
        for offset in offsets:
            partition_reports: dict[str, list[dict[str, Any]]] = {
                "calibration": [],
                "validation": [],
            }
            for partition, selected_frames in candidates.items():
                for selected in selected_frames:
                    frame_index = int(selected["frame_index"])
                    segment_id = str(selected["segment_id"])
                    sample = StereoFrameSample(
                        pair_id=pair.pair_id,
                        left_path=pair.left.path,
                        right_path=pair.right.path,
                        frame_index=frame_index,
                        relative_timestamp_seconds=frame_index / pair.left_stream.frame_rate,
                    )
                    matched, _ = match_stereo_frame_pair(
                        left_reader.read(frame_index),
                        right_reader.read(frame_index + offset),
                        sample=sample,
                        config=matching_config,
                    )
                    matched_by_identity[(segment_id, frame_index, offset)] = matched
                    left_rectified, right_rectified, _ = _rectified_residuals(
                        matched,
                        rectifications[segment_id],
                    )
                    residual = left_rectified[:, 1] - right_rectified[:, 1]
                    partition_reports[partition].append(
                        {
                            "segment_id": segment_id,
                            "frame_index": frame_index,
                            "correspondences": int(residual.size),
                            "median_absolute_vertical_px": float(np.median(np.abs(residual))),
                            "p95_vertical_px": float(np.percentile(np.abs(residual), 95)),
                        }
                    )
                    progress.update()
            offset_reports[offset] = {
                partition: _partition_metrics(reports)
                for partition, reports in partition_reports.items()
            }

        calibration_scores = {
            offset: report["calibration"]["median_frame_p95_absolute_vertical_disparity_px"]
            for offset, report in offset_reports.items()
        }
        raw_best_offset = min(offsets, key=lambda offset: (calibration_scores[offset], abs(offset)))
        zero_score = calibration_scores[0]
        best_improvement = (zero_score - calibration_scores[raw_best_offset]) / max(
            zero_score,
            np.finfo(np.float64).eps,
        )
        selected_offset = (
            raw_best_offset
            if raw_best_offset != 0
            and best_improvement >= selection_config.minimum_nonzero_integer_improvement_fraction
            else 0
        )
        validation_zero = offset_reports[0]["validation"]
        validation_selected = offset_reports[selected_offset]["validation"]
        validation_integer_improvement = (
            validation_zero["median_frame_p95_absolute_vertical_disparity_px"]
            - validation_selected["median_frame_p95_absolute_vertical_disparity_px"]
        ) / max(
            validation_zero["median_frame_p95_absolute_vertical_disparity_px"],
            np.finfo(np.float64).eps,
        )
        integer_correction_pass = selected_offset != 0 and (
            validation_integer_improvement
            >= selection_config.minimum_nonzero_integer_improvement_fraction
            and validation_selected["maximum_frame_p95_absolute_vertical_disparity_px"]
            <= synchronization_config.maximum_validation_p95_vertical_disparity_px
        )
        locked_integer_offset = selected_offset if integer_correction_pass else 0

        sync_frames: dict[str, list[StereoSynchronizationFrame]] = {
            "calibration": [],
            "validation": [],
        }
        for partition, selected_frames in candidates.items():
            for selected in selected_frames:
                frame_index = int(selected["frame_index"])
                segment_id = str(selected["segment_id"])
                right_index = frame_index + locked_integer_offset
                previous, center, following = right_reader.read_triplet(right_index)
                sync_frames[partition].append(
                    _track_matched_right_points(
                        previous=previous,
                        center=center,
                        following=following,
                        matched=matched_by_identity[
                            (segment_id, frame_index, locked_integer_offset)
                        ],
                        rectification=rectifications[segment_id],
                        config=selection_config,
                    )
                )

    synchronization = fit_stereo_synchronization(
        sync_frames["calibration"],
        sync_frames["validation"],
        config=synchronization_config,
    )
    integer_report = {
        "candidate_offsets": [
            {"right_frame_offset": offset, **offset_reports[offset]} for offset in offsets
        ],
        "raw_best_calibration_offset": raw_best_offset,
        "raw_best_calibration_improvement_fraction": best_improvement,
        "selected_offset_before_validation": selected_offset,
        "validation_improvement_fraction": validation_integer_improvement,
        "correction_pass": integer_correction_pass,
        "locked_integer_offset": locked_integer_offset,
    }
    timing_left = _packet_timing(pair.left.path)
    timing_right = _packet_timing(pair.right.path)
    report = {
        "schema_version": _REPORT_SCHEMA_VERSION,
        "corpus_manifest_sha256": sha256_file(manifest_path),
        "segment_manifest_sha256": sha256_file(segment_manifest_path),
        "pair_id": pair.pair_id,
        "source_group": pair.source_group,
        "left_sha256": pair.left.sha256,
        "right_sha256": pair.right.sha256,
        "selection_config": asdict(selection_config),
        "matching_config": asdict(matching_config),
        "selected_motion_frames": candidates,
        "candidate_frame_partitions": candidate_partitions,
        "container_metadata": {
            "left_stream": asdict(pair.left_stream),
            "right_stream": asdict(pair.right_stream),
            "left_packet_timing": timing_left,
            "right_packet_timing": timing_right,
            "packet_timing_identical": timing_left["packet_timing_sha256"]
            == timing_right["packet_timing_sha256"],
            "left_tags_and_side_data": _container_tags(pair.left.path),
            "right_tags_and_side_data": _container_tags(pair.right.path),
            "camera_or_export_calibration_recovered": False,
        },
        "integer_offset": integer_report,
        "subframe_and_readout": synchronization,
        "decision": synchronization["decision"],
        "apply_correction": integer_correction_pass or synchronization["apply_correction"],
    }
    _atomic_json(output, report)
    print(
        f"Stereo synchronization decision={report['decision']}; "
        f"integer={locked_integer_offset:+d}, "
        f"subframe={synchronization['center_offset_frames']:+.4f}, "
        f"readout-span={synchronization['readout_top_to_bottom_span_frames']:+.4f}; "
        f"wrote {output}"
    )


if __name__ == "__main__":
    main()
