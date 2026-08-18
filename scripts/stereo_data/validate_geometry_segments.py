#!/usr/bin/env python3
"""Densely qualify admitted stereo-geometry intervals on unseen motion-stratified frames."""

from __future__ import annotations

import argparse
from dataclasses import asdict, fields, replace
from pathlib import Path
from typing import Any, Mapping, TypeVar

import cv2
from inpainter.stereo_dense_validation import (
    DenseGeometryValidationConfig,
    DenseGeometryValidationFrame,
    measure_temporal_motion,
    sample_dense_frame_indices,
    validate_dense_geometry,
)
from inpainter.stereo_manifest import load_stereo_corpus_manifest
from inpainter.stereo_rectification import (
    RectificationConfig,
    StereoFrameSample,
    evaluate_stereo_rectification_sample,
    load_stereo_rectification,
    match_stereo_samples,
)
from inpainter.stereo_segments import (
    StereoGeometrySegmentManifest,
    load_geometry_segment_manifest,
    save_geometry_segment_manifest,
)
from temporal_depth.config import load_config
from tqdm import tqdm

from temporal_depth import sha256_file

_Config = TypeVar("_Config", RectificationConfig, DenseGeometryValidationConfig)


class _VideoReader:
    def __init__(self, path: str) -> None:
        self._capture = cv2.VideoCapture(path)
        if not self._capture.isOpened():
            raise RuntimeError(f"Could not open video: {path}")

    def read_triplet(self, frame_index: int) -> tuple[Any, Any, Any]:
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


def _resolve(config_path: Path, value: Any) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else (config_path.parent / path).resolve()


def _dataclass_config(raw: Any, config_type: type[_Config], name: str) -> _Config:
    if not isinstance(raw, Mapping):
        raise ValueError(f"{name} must be a mapping.")
    allowed = {field.name for field in fields(config_type)}
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f"Unknown {name} keys: {sorted(unknown)}.")
    return config_type(**dict(raw))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    raw = load_config(args.config)
    required = {"manifest", "segment_manifest", "output", "matching", "validation"}
    missing = required - set(raw)
    if missing:
        raise ValueError(f"Missing dense-validation configuration keys: {sorted(missing)}.")
    manifest_path = _resolve(args.config, raw["manifest"])
    source_segment_path = _resolve(args.config, raw["segment_manifest"])
    output_path = _resolve(args.config, raw["output"])
    if output_path == source_segment_path:
        raise ValueError("Dense validation must not overwrite its sparse source manifest.")
    matching = _dataclass_config(raw["matching"], RectificationConfig, "matching")
    validation = _dataclass_config(
        raw["validation"],
        DenseGeometryValidationConfig,
        "validation",
    )

    corpus = load_stereo_corpus_manifest(manifest_path)
    source = load_geometry_segment_manifest(source_segment_path)
    manifest_sha256 = sha256_file(manifest_path)
    if manifest_sha256 != source.source_manifest_sha256:
        raise ValueError("Geometry manifest was not derived from the configured corpus manifest.")
    pair = next((entry for entry in corpus.pairs if entry.pair_id == source.pair_id), None)
    if pair is None:
        raise KeyError(f"Unknown stereo pair: {source.pair_id!r}.")

    candidates_by_segment: dict[str, tuple[int, ...]] = {}
    for segment in source.segments:
        if segment.decision != "pass":
            continue
        candidates_by_segment[segment.segment_id] = sample_dense_frame_indices(
            start_frame=segment.start_frame,
            end_frame=segment.end_frame,
            frame_count=source.frame_count,
            frame_rate=source.frame_rate,
            excluded_frame_indices=(
                *segment.calibration_frame_indices,
                *segment.validation_frame_indices,
            ),
            config=validation,
        )
    total_candidates = sum(len(indices) for indices in candidates_by_segment.values())
    if total_candidates == 0:
        raise ValueError("Sparse geometry manifest has no admitted intervals to qualify.")

    updated_segments = []
    dense_attempts: list[Mapping[str, Any]] = []
    with (
        _VideoReader(pair.right.path) as right_reader,
        tqdm(total=total_candidates, desc="Dense stereo geometry", unit="frame") as progress,
    ):
        for segment in source.segments:
            if segment.decision != "pass":
                updated_segments.append(segment)
                continue
            frame_indices = candidates_by_segment[segment.segment_id]
            samples = tuple(
                StereoFrameSample(
                    pair_id=pair.pair_id,
                    left_path=pair.left.path,
                    right_path=pair.right.path,
                    frame_index=frame_index,
                    relative_timestamp_seconds=frame_index / source.frame_rate,
                )
                for frame_index in frame_indices
            )
            progress_start = progress.n
            try:
                rectification = load_stereo_rectification(Path(segment.artifact_path or ""))
                matched, image_size = match_stereo_samples(
                    samples,
                    config=matching,
                    progress=lambda *_: progress.update(),
                )
                if image_size != (rectification.width, rectification.height):
                    raise ValueError("Dense samples disagree with rectification image dimensions.")
                dense_frames = []
                for correspondence in matched:
                    previous, center, following = right_reader.read_triplet(
                        correspondence.sample.frame_index
                    )
                    motion = measure_temporal_motion(
                        previous,
                        center,
                        following,
                        config=validation,
                    )
                    metrics = evaluate_stereo_rectification_sample(
                        correspondence,
                        rectification,
                        shared_threshold_px=matching.shared_ransac_threshold_px,
                    )
                    dense_frames.append(
                        DenseGeometryValidationFrame(
                            metrics=metrics,
                            motion_magnitude_p75_px_per_frame=float(
                                motion["motion_magnitude_p75_px_per_frame"]
                            ),
                            motion_track_count=int(motion["track_count"]),
                        )
                    )
                dense_report: Mapping[str, Any] = validate_dense_geometry(
                    dense_frames,
                    rectification_config=matching,
                    validation_config=validation,
                )
                decision = str(dense_report["decision"])
            except Exception as error:  # noqa: BLE001 - persist data-quality failures per segment
                completed = int(progress.n - progress_start)
                progress.update(max(0, len(samples) - completed))
                decision = "error"
                dense_report = {
                    "schema_version": "rectangular-stereo-dense-validation-v1",
                    "sampling_config": asdict(validation),
                    "frame_indices": list(frame_indices),
                    "error": f"{type(error).__name__}: {error}",
                    "decision": decision,
                }

            report = {
                **dict(segment.rectification_report),
                "sparse_validation_decision": segment.decision,
                "dense_validation": dense_report,
                "decision": decision,
            }
            updated_segments.append(
                replace(
                    segment,
                    validation_frame_indices=frame_indices,
                    decision=decision,
                    artifact_path=segment.artifact_path if decision == "pass" else None,
                    rectification_report=report,
                )
            )
            dense_attempts.append(
                {
                    "stage": "dense-unseen-qualification",
                    "segment_id": segment.segment_id,
                    "source_decision": segment.decision,
                    "validation_frame_indices": list(frame_indices),
                    "decision": decision,
                    "report": dense_report,
                }
            )

    all_dense_indices = {
        frame_index
        for frame_indices in candidates_by_segment.values()
        for frame_index in frame_indices
    }
    qualified = StereoGeometrySegmentManifest(
        source_manifest_sha256=source.source_manifest_sha256,
        pair_id=source.pair_id,
        source_group=source.source_group,
        split=source.split,
        rig_id=source.rig_id,
        recording_rectification_unit_id=source.recording_rectification_unit_id,
        frame_count=source.frame_count,
        frame_rate=source.frame_rate,
        sampled_frame_indices=tuple(sorted(set(source.sampled_frame_indices) | all_dense_indices)),
        segment_config={
            **dict(source.segment_config),
            "dense_validation": asdict(validation),
            "dense_source_manifest": str(source_segment_path),
            "dense_source_manifest_sha256": sha256_file(source_segment_path),
        },
        rectification_config=asdict(matching),
        attempts=(*source.attempts, *dense_attempts),
        segments=tuple(updated_segments),
    )
    save_geometry_segment_manifest(output_path, qualified)
    passed = sum(segment.decision == "pass" for segment in qualified.segments)
    print(f"Wrote dense geometry manifest: {output_path}")
    print(f"Qualified intervals: {passed}/{len(candidates_by_segment)}")
    print(f"Admitted frames: {qualified.admitted_frame_count}/{qualified.frame_count}")


if __name__ == "__main__":
    main()
