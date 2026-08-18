#!/usr/bin/env python3
"""Audit a synchronized rectangular stereo video pair before dataset preparation."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

SCHEMA_VERSION = "rectangular-stereo-pair-audit-v1"


@dataclass(frozen=True)
class VideoMetadata:
    path: str
    codec: str
    width: int
    height: int
    pixel_format: str
    color_range: str | None
    color_space: str | None
    frame_rate: float
    frame_count: int
    start_time_seconds: float
    duration_seconds: float
    bit_rate: int
    has_audio: bool


@dataclass(frozen=True)
class FrameAudit:
    frame_index: int
    relative_timestamp_seconds: float
    detected_left_features: int
    detected_right_features: int
    tentative_matches: int
    fundamental_inliers: int
    inlier_fraction: float
    median_vertical_disparity_px: float
    p95_absolute_vertical_disparity_px: float
    median_horizontal_disparity_px: float
    p05_horizontal_disparity_px: float
    p95_horizontal_disparity_px: float
    positive_horizontal_disparity_fraction: float
    median_sampson_error_px: float
    p95_sampson_error_px: float
    median_right_minus_left_rgb: tuple[float, float, float]
    median_absolute_rgb_difference: float


@dataclass(frozen=True)
class SynchronizationCandidate:
    right_frame_offset: int
    fundamental_inliers: int
    inlier_fraction: float
    median_sampson_error_px: float
    p95_absolute_vertical_disparity_px: float


def _ratio(value: str) -> float:
    numerator, denominator = value.split("/", maxsplit=1)
    return float(numerator) / float(denominator)


def probe_video(path: Path) -> VideoMetadata:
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
    audio = any(stream["codec_type"] == "audio" for stream in streams)
    frame_rate = _ratio(video["avg_frame_rate"])
    duration = float(video.get("duration", payload["format"]["duration"]))
    frame_count = int(video.get("nb_frames", round(duration * frame_rate)))
    return VideoMetadata(
        path=str(path.resolve()),
        codec=str(video["codec_name"]),
        width=int(video["width"]),
        height=int(video["height"]),
        pixel_format=str(video["pix_fmt"]),
        color_range=video.get("color_range"),
        color_space=video.get("color_space"),
        frame_rate=frame_rate,
        frame_count=frame_count,
        start_time_seconds=float(video.get("start_time", payload["format"].get("start_time", 0))),
        duration_seconds=duration,
        bit_rate=int(video.get("bit_rate", payload["format"].get("bit_rate", 0))),
        has_audio=audio,
    )


class FrameReader:
    def __init__(self, path: Path) -> None:
        self._capture = cv2.VideoCapture(str(path))
        if not self._capture.isOpened():
            raise RuntimeError(f"Could not open video: {path}")

    def read(self, frame_index: int) -> np.ndarray:
        if frame_index < 0:
            raise ValueError("frame_index must be non-negative")
        if not self._capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index):
            raise RuntimeError(f"Could not seek to frame {frame_index}")
        ok, frame = self._capture.read()
        if not ok or frame is None:
            raise RuntimeError(f"Could not decode frame {frame_index}")
        return frame

    def close(self) -> None:
        self._capture.release()

    def __enter__(self) -> FrameReader:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _resize(image: np.ndarray, max_dimension: int) -> tuple[np.ndarray, float]:
    height, width = image.shape[:2]
    scale = min(1.0, max_dimension / max(height, width))
    if scale == 1.0:
        return image, scale
    resized = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return resized, scale


def _mutual_ratio_matches(
    left_descriptors: np.ndarray,
    right_descriptors: np.ndarray,
    ratio_threshold: float,
) -> list[cv2.DMatch]:
    matcher = cv2.BFMatcher(cv2.NORM_L2)

    def accepted(source: np.ndarray, target: np.ndarray) -> dict[int, cv2.DMatch]:
        result: dict[int, cv2.DMatch] = {}
        for pair in matcher.knnMatch(source, target, k=2):
            if len(pair) == 2 and pair[0].distance < ratio_threshold * pair[1].distance:
                result[pair[0].queryIdx] = pair[0]
        return result

    forward = accepted(left_descriptors, right_descriptors)
    reverse = accepted(right_descriptors, left_descriptors)
    return [
        match
        for match in forward.values()
        if (candidate := reverse.get(match.trainIdx)) is not None
        and candidate.trainIdx == match.queryIdx
    ]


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
    numerators = np.sum(right_h * f_left, axis=1) ** 2
    denominators = f_left[:, 0] ** 2 + f_left[:, 1] ** 2 + ft_right[:, 0] ** 2 + ft_right[:, 1] ** 2
    return np.sqrt(numerators / np.maximum(denominators, np.finfo(np.float64).eps))


def _sample_rgb(image: np.ndarray, points: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    xy = np.rint(points).astype(np.int64)
    xy[:, 0] = np.clip(xy[:, 0], 0, width - 1)
    xy[:, 1] = np.clip(xy[:, 1], 0, height - 1)
    return image[xy[:, 1], xy[:, 0], ::-1].astype(np.float32)


def audit_frame_pair(
    left: np.ndarray,
    right: np.ndarray,
    *,
    frame_index: int,
    frame_rate: float,
    max_dimension: int,
    maximum_features: int,
    ratio_threshold: float,
) -> tuple[FrameAudit, list[list[float]]]:
    if left.shape != right.shape:
        raise ValueError(f"Stereo frames have different shapes: {left.shape} != {right.shape}")
    left_small, scale = _resize(left, max_dimension)
    right_small, right_scale = _resize(right, max_dimension)
    if not math.isclose(scale, right_scale):
        raise RuntimeError("Stereo frames were resized with inconsistent scales")

    detector = cv2.SIFT_create(nfeatures=maximum_features)
    left_keypoints, left_descriptors = detector.detectAndCompute(
        cv2.cvtColor(left_small, cv2.COLOR_BGR2GRAY), None
    )
    right_keypoints, right_descriptors = detector.detectAndCompute(
        cv2.cvtColor(right_small, cv2.COLOR_BGR2GRAY), None
    )
    if left_descriptors is None or right_descriptors is None:
        raise RuntimeError(f"No stereo features detected at frame {frame_index}")
    matches = _mutual_ratio_matches(left_descriptors, right_descriptors, ratio_threshold)
    if len(matches) < 16:
        raise RuntimeError(f"Only {len(matches)} stereo matches at frame {frame_index}")

    left_points = np.float64([left_keypoints[match.queryIdx].pt for match in matches])
    right_points = np.float64([right_keypoints[match.trainIdx].pt for match in matches])
    fundamental, mask = cv2.findFundamentalMat(
        left_points,
        right_points,
        cv2.USAC_MAGSAC,
        1.0,
        0.999,
        100_000,
    )
    if fundamental is None or fundamental.shape != (3, 3) or mask is None:
        raise RuntimeError(f"Fundamental-matrix estimation failed at frame {frame_index}")
    inliers = mask.ravel().astype(bool)
    left_inliers = left_points[inliers]
    right_inliers = right_points[inliers]
    if left_inliers.shape[0] < 12:
        raise RuntimeError(f"Only {left_inliers.shape[0]} geometric inliers at frame {frame_index}")

    inverse_scale = 1.0 / scale
    vertical = (left_inliers[:, 1] - right_inliers[:, 1]) * inverse_scale
    horizontal = (left_inliers[:, 0] - right_inliers[:, 0]) * inverse_scale
    sampson = _sampson_errors(fundamental, left_inliers, right_inliers) * inverse_scale
    left_rgb = _sample_rgb(left_small, left_inliers)
    right_rgb = _sample_rgb(right_small, right_inliers)
    rgb_difference = right_rgb - left_rgb

    normalized_fundamental = fundamental / np.linalg.norm(fundamental)
    audit = FrameAudit(
        frame_index=frame_index,
        relative_timestamp_seconds=frame_index / frame_rate,
        detected_left_features=len(left_keypoints),
        detected_right_features=len(right_keypoints),
        tentative_matches=len(matches),
        fundamental_inliers=int(inliers.sum()),
        inlier_fraction=float(inliers.mean()),
        median_vertical_disparity_px=float(np.median(vertical)),
        p95_absolute_vertical_disparity_px=float(np.percentile(np.abs(vertical), 95)),
        median_horizontal_disparity_px=float(np.median(horizontal)),
        p05_horizontal_disparity_px=float(np.percentile(horizontal, 5)),
        p95_horizontal_disparity_px=float(np.percentile(horizontal, 95)),
        positive_horizontal_disparity_fraction=float(np.mean(horizontal > 0)),
        median_sampson_error_px=float(np.median(sampson)),
        p95_sampson_error_px=float(np.percentile(sampson, 95)),
        median_right_minus_left_rgb=tuple(
            float(value) for value in np.median(rgb_difference, axis=0)
        ),
        median_absolute_rgb_difference=float(np.median(np.abs(rgb_difference))),
    )
    return audit, normalized_fundamental.tolist()


def _aggregate(frame_audits: list[FrameAudit]) -> dict[str, Any]:
    vertical_p95 = np.array(
        [audit.p95_absolute_vertical_disparity_px for audit in frame_audits], dtype=np.float64
    )
    median_horizontal = np.array(
        [audit.median_horizontal_disparity_px for audit in frame_audits], dtype=np.float64
    )
    positive_fraction = np.array(
        [audit.positive_horizontal_disparity_fraction for audit in frame_audits], dtype=np.float64
    )
    return {
        "maximum_sample_p95_absolute_vertical_disparity_px": float(vertical_p95.max()),
        "median_sample_horizontal_disparity_px": float(np.median(median_horizontal)),
        "median_sample_positive_horizontal_disparity_fraction": float(np.median(positive_fraction)),
        "empirically_rectified_at_two_pixel_p95": bool(np.all(vertical_p95 <= 2.0)),
        "eye_order_consistent_with_left_to_right_positive_disparity": bool(
            np.median(positive_fraction) >= 0.75
        ),
    }


def audit_synchronization(
    left_reader: FrameReader,
    right_reader: FrameReader,
    *,
    frame_index: int,
    frame_rate: float,
    offsets: tuple[int, ...],
    max_dimension: int,
    maximum_features: int,
    ratio_threshold: float,
) -> dict[str, Any]:
    left = left_reader.read(frame_index)
    candidates: list[SynchronizationCandidate] = []
    for offset in offsets:
        audit, _ = audit_frame_pair(
            left,
            right_reader.read(frame_index + offset),
            frame_index=frame_index,
            frame_rate=frame_rate,
            max_dimension=max_dimension,
            maximum_features=maximum_features,
            ratio_threshold=ratio_threshold,
        )
        candidates.append(
            SynchronizationCandidate(
                right_frame_offset=offset,
                fundamental_inliers=audit.fundamental_inliers,
                inlier_fraction=audit.inlier_fraction,
                median_sampson_error_px=audit.median_sampson_error_px,
                p95_absolute_vertical_disparity_px=(audit.p95_absolute_vertical_disparity_px),
            )
        )
    best = max(
        candidates,
        key=lambda candidate: (
            candidate.fundamental_inliers,
            candidate.inlier_fraction,
            -candidate.median_sampson_error_px,
            -abs(candidate.right_frame_offset),
        ),
    )
    zero_offset = next(candidate for candidate in candidates if candidate.right_frame_offset == 0)
    inlier_tolerance = max(5, round(best.fundamental_inliers * 0.01))
    return {
        "left_frame_index": frame_index,
        "candidate_right_frame_offsets": [asdict(candidate) for candidate in candidates],
        "best_descriptor_geometry_offset": best.right_frame_offset,
        "zero_offset_inliers_within_one_percent_of_best": (
            best.fundamental_inliers - zero_offset.fundamental_inliers <= inlier_tolerance
        ),
        "interpretation": (
            "Descriptor/epipolar evidence only; static regions can make adjacent-frame offsets "
            "indistinguishable. Container timestamps remain the authoritative initial alignment."
        ),
    }


def _validate_metadata(left: VideoMetadata, right: VideoMetadata) -> dict[str, bool]:
    return {
        "matching_dimensions": (left.width, left.height) == (right.width, right.height),
        "matching_frame_rate": math.isclose(left.frame_rate, right.frame_rate, abs_tol=1e-9),
        "matching_frame_count": left.frame_count == right.frame_count,
        "matching_start_time": math.isclose(
            left.start_time_seconds, right.start_time_seconds, abs_tol=1e-6
        ),
        "matching_duration": math.isclose(
            left.duration_seconds, right.duration_seconds, abs_tol=1e-6
        ),
        "matching_pixel_format": left.pixel_format == right.pixel_format,
        "matching_color_metadata": (
            left.color_range,
            left.color_space,
        )
        == (
            right.color_range,
            right.color_space,
        ),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", type=Path, required=True)
    parser.add_argument("--right", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-fractions", type=float, nargs="+", default=(0.1, 0.5, 0.9))
    parser.add_argument("--max-dimension", type=int, default=1440)
    parser.add_argument("--maximum-features", type=int, default=8_000)
    parser.add_argument("--ratio-threshold", type=float, default=0.75)
    parser.add_argument("--sync-radius-frames", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if not args.sample_fractions or any(not 0 < value < 1 for value in args.sample_fractions):
        raise ValueError("sample fractions must lie strictly between zero and one")
    if args.max_dimension < 256:
        raise ValueError("max_dimension must be at least 256")
    if args.sync_radius_frames < 0:
        raise ValueError("sync_radius_frames must be non-negative")

    left_metadata = probe_video(args.left)
    right_metadata = probe_video(args.right)
    comparable_frames = min(left_metadata.frame_count, right_metadata.frame_count)
    indices = sorted(
        {
            min(comparable_frames - 1, round((comparable_frames - 1) * value))
            for value in args.sample_fractions
        }
    )

    frame_audits: list[FrameAudit] = []
    fundamental_matrices: list[list[list[float]]] = []
    with FrameReader(args.left) as left_reader, FrameReader(args.right) as right_reader:
        for frame_index in indices:
            audit, fundamental = audit_frame_pair(
                left_reader.read(frame_index),
                right_reader.read(frame_index),
                frame_index=frame_index,
                frame_rate=left_metadata.frame_rate,
                max_dimension=args.max_dimension,
                maximum_features=args.maximum_features,
                ratio_threshold=args.ratio_threshold,
            )
            frame_audits.append(audit)
            fundamental_matrices.append(fundamental)
        synchronization = audit_synchronization(
            left_reader,
            right_reader,
            frame_index=indices[len(indices) // 2],
            frame_rate=left_metadata.frame_rate,
            offsets=tuple(range(-args.sync_radius_frames, args.sync_radius_frames + 1)),
            max_dimension=args.max_dimension,
            maximum_features=args.maximum_features,
            ratio_threshold=args.ratio_threshold,
        )

    report = {
        "schema_version": SCHEMA_VERSION,
        "left": asdict(left_metadata),
        "right": asdict(right_metadata),
        "metadata_checks": _validate_metadata(left_metadata, right_metadata),
        "eye_extraction": {
            "mode": "separate-files",
            "spatial_split_required": False,
            "left_source": str(args.left.resolve()),
            "right_source": str(args.right.resolve()),
        },
        "calibration_availability": {
            "intrinsics_in_container": False,
            "distortion_in_container": False,
            "extrinsics_in_container": False,
            "metric_baseline_in_container": False,
            "status": "empirical-rectification-audit-only",
        },
        "sampling": {
            "frame_indices": indices,
            "max_analysis_dimension": args.max_dimension,
            "maximum_features": args.maximum_features,
            "ratio_threshold": args.ratio_threshold,
        },
        "frames": [asdict(audit) for audit in frame_audits],
        "normalized_fundamental_matrices": fundamental_matrices,
        "synchronization": synchronization,
        "aggregate": _aggregate(frame_audits),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(f"Wrote stereo-pair audit to {args.output}")


if __name__ == "__main__":
    main()
