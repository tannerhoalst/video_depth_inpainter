#!/usr/bin/env python3
"""Fit held-out effective stereo scale from Depth Pro and rectified correspondences."""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from dataclasses import fields, replace
from pathlib import Path
from typing import Any, Mapping, Sequence, TypeVar, cast

import cv2
import depth_pro
import numpy as np
import torch
from depth_pro.depth_pro import DEFAULT_MONODEPTH_CONFIG_DICT
from inpainter.stereo_focal import load_locked_stereo_focal
from inpainter.stereo_manifest import load_stereo_corpus_manifest
from inpainter.stereo_rectification import (
    RectificationConfig,
    StereoFrameSample,
    StereoMatchedSample,
    StereoRectification,
    load_stereo_rectification,
    match_stereo_samples,
    rectify_stereo_points,
)
from inpainter.stereo_scale import (
    StereoScaleConfig,
    StereoScaleFrameObservations,
    fit_effective_stereo_scale,
    save_effective_stereo_scale,
)
from inpainter.stereo_segments import load_geometry_segment_manifest
from temporal_depth.config import load_config
from tqdm import tqdm

from temporal_depth import sha256_file

_Config = TypeVar("_Config", RectificationConfig, StereoScaleConfig)
_REPORT_SCHEMA_VERSION = "rectangular-stereo-effective-scale-report-v2"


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


def _fractions(raw: Any, name: str) -> tuple[float, ...]:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise ValueError(f"{name} must be a sequence.")
    fractions = tuple(float(value) for value in raw)
    if not fractions or any(not 0 < value < 1 for value in fractions):
        raise ValueError(f"{name} values must lie strictly between zero and one.")
    return fractions


def _unique_frame(
    *,
    start_frame: int,
    end_frame: int,
    fraction: float,
    excluded: set[int],
) -> int:
    candidate = start_frame + round((end_frame - start_frame - 1) * fraction)
    for offset in range(end_frame - start_frame):
        for frame_index in (candidate + offset, candidate - offset):
            if start_frame <= frame_index < end_frame and frame_index not in excluded:
                excluded.add(frame_index)
                return frame_index
    raise ValueError("Could not select a distinct stereo-scale frame.")


def _bilinear_sample(image: np.ndarray, points: np.ndarray) -> np.ndarray:
    height, width = image.shape
    x = np.clip(points[:, 0], 0, width - 1)
    y = np.clip(points[:, 1], 0, height - 1)
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    wx = x - x0
    wy = y - y0
    return (
        image[y0, x0] * (1 - wx) * (1 - wy)
        + image[y0, x1] * wx * (1 - wy)
        + image[y1, x0] * (1 - wx) * wy
        + image[y1, x1] * wx * wy
    )


class _VideoReader:
    def __init__(self, path: str) -> None:
        self.capture = cv2.VideoCapture(path)
        if not self.capture.isOpened():
            raise RuntimeError(f"Could not open video: {path}")

    def read(self, frame_index: int) -> np.ndarray:
        if not self.capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index):
            raise RuntimeError(f"Could not seek to frame {frame_index}.")
        ok, frame = self.capture.read()
        if not ok or frame is None:
            raise RuntimeError(f"Could not decode frame {frame_index}.")
        return frame

    def close(self) -> None:
        self.capture.release()

    def __enter__(self) -> _VideoReader:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _observation(
    *,
    matched: StereoMatchedSample,
    rectification: StereoRectification,
    depth_m: np.ndarray,
) -> StereoScaleFrameObservations:
    left, right = rectify_stereo_points(
        matched.left_points,
        matched.right_points,
        rectification,
    )
    crop_x, crop_y, crop_width, crop_height = rectification.common_crop_xywh
    offset = np.float64([crop_x, crop_y])
    left -= offset
    right -= offset
    retained = (
        (left[:, 0] >= 0)
        & (left[:, 0] < crop_width - 1)
        & (left[:, 1] >= 0)
        & (left[:, 1] < crop_height - 1)
        & (right[:, 0] >= 0)
        & (right[:, 0] < crop_width - 1)
        & (right[:, 1] >= 0)
        & (right[:, 1] < crop_height - 1)
    )
    left = left[retained]
    right = right[retained]
    source_left = matched.left_points[retained]
    depth_height, depth_width = depth_m.shape
    source_in_bounds = (
        (source_left[:, 0] >= 0)
        & (source_left[:, 0] < depth_width - 1)
        & (source_left[:, 1] >= 0)
        & (source_left[:, 1] < depth_height - 1)
    )
    left = left[source_in_bounds]
    right = right[source_in_bounds]
    source_left = source_left[source_in_bounds]
    sampled_depth = _bilinear_sample(depth_m, source_left)
    valid_depth = np.isfinite(sampled_depth) & (sampled_depth > 0)
    return StereoScaleFrameObservations(
        frame_index=matched.sample.frame_index,
        inverse_depth_per_m=1 / sampled_depth[valid_depth],
        horizontal_disparity_px=(left[:, 0] - right[:, 0])[valid_depth],
        vertical_disparity_px=(left[:, 1] - right[:, 1])[valid_depth],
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


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    raw = load_config(args.config)
    required = {
        "manifest",
        "segment_manifest",
        "focal_report",
        "depth_checkpoint",
        "artifact_directory",
        "output",
    }
    missing = required - set(raw)
    if missing:
        raise ValueError(f"Missing effective-scale configuration keys: {sorted(missing)}.")
    if not torch.cuda.is_available():
        raise RuntimeError("Effective stereo-scale preparation requires CUDA Depth Pro.")
    manifest_path = _resolve(args.config, raw["manifest"])
    segment_manifest_path = _resolve(args.config, raw["segment_manifest"])
    focal_report_path = _resolve(args.config, raw["focal_report"])
    depth_checkpoint = _resolve(args.config, raw["depth_checkpoint"])
    artifact_directory = _resolve(args.config, raw["artifact_directory"])
    output = _resolve(args.config, raw["output"])
    locked_focal = load_locked_stereo_focal(focal_report_path)
    focal_estimate_sha256 = sha256_file(focal_report_path)
    artifact_directory.mkdir(parents=True, exist_ok=True)
    corpus = load_stereo_corpus_manifest(manifest_path)
    segment_manifest = load_geometry_segment_manifest(segment_manifest_path)
    pair = next(
        (pair for pair in corpus.pairs if pair.pair_id == segment_manifest.pair_id),
        None,
    )
    if pair is None:
        raise KeyError(f"Unknown stereo pair: {segment_manifest.pair_id!r}.")
    calibration_fractions = _fractions(
        raw.get("calibration_fractions", (0.25, 0.45)),
        "calibration_fractions",
    )
    validation_fractions = _fractions(
        raw.get("validation_fractions", (0.65, 0.85)),
        "validation_fractions",
    )
    scale_config = _dataclass_config(
        raw.get("scale", {}),
        StereoScaleConfig,
        "scale",
    )
    matching_config = _dataclass_config(
        raw.get("matching", {}),
        RectificationConfig,
        "matching",
    )
    passing_segments = [
        segment for segment in segment_manifest.segments if segment.decision == "pass"
    ]
    selected: list[tuple[str, str, int]] = []
    segment_partitions: dict[str, dict[str, list[int]]] = {}
    rectifications: dict[str, StereoRectification] = {}
    for segment in passing_segments:
        assert segment.artifact_path is not None
        rectification = load_stereo_rectification(Path(segment.artifact_path))
        rectification_focal_sha256 = rectification.report.get("focal_estimate_sha256")
        calibrated_pinhole = str(rectification.report.get("calibration_kind", "")).startswith(
            "pinhole-"
        )
        if calibrated_pinhole and rectification_focal_sha256 != focal_estimate_sha256:
            raise ValueError(
                f"Rectification {segment.segment_id} does not use the configured focal report."
            )
        if calibrated_pinhole:
            rectification_focal = float(rectification.report["shared_physical_focal_length_px"])
            if not math.isclose(
                rectification_focal,
                locked_focal.focal_length_px,
                rel_tol=0.0,
                abs_tol=1e-9,
            ):
                raise ValueError(
                    f"Rectification {segment.segment_id} does not use the locked physical focal."
                )
        rectifications[segment.segment_id] = rectification
        excluded = set(segment.calibration_frame_indices) | set(segment.validation_frame_indices)
        calibration_frames = [
            _unique_frame(
                start_frame=segment.start_frame,
                end_frame=segment.end_frame,
                fraction=fraction,
                excluded=excluded,
            )
            for fraction in calibration_fractions
        ]
        validation_frames = [
            _unique_frame(
                start_frame=segment.start_frame,
                end_frame=segment.end_frame,
                fraction=fraction,
                excluded=excluded,
            )
            for fraction in validation_fractions
        ]
        segment_partitions[segment.segment_id] = {
            "calibration": calibration_frames,
            "validation": validation_frames,
        }
        selected.extend(
            (segment.segment_id, partition, frame_index)
            for partition, frames in (
                ("calibration", calibration_frames),
                ("validation", validation_frames),
            )
            for frame_index in frames
        )
    samples = tuple(
        StereoFrameSample(
            pair_id=pair.pair_id,
            left_path=pair.left.path,
            right_path=pair.right.path,
            frame_index=frame_index,
            relative_timestamp_seconds=frame_index / pair.left_stream.frame_rate,
        )
        for _, _, frame_index in selected
    )
    with tqdm(total=len(samples), desc="Scale stereo matching", unit="frame") as progress:
        matched, _ = match_stereo_samples(
            samples,
            config=matching_config,
            progress=lambda completed, total, sample: progress.update(completed - progress.n),
        )

    device = torch.device("cuda")
    model_config = replace(
        DEFAULT_MONODEPTH_CONFIG_DICT,
        checkpoint_uri=str(depth_checkpoint),
    )
    model, transform = depth_pro.create_model_and_transforms(
        model_config,
        device=device,
        precision=None,
        autocast_dtype=torch.bfloat16,
        enable_flash_attention=True,
        compile_model=False,
        channels_last=True,
    )
    model.eval()
    observations: dict[tuple[str, str], list[StereoScaleFrameObservations]] = {}
    depth_diagnostics: list[dict[str, Any]] = []
    with _VideoReader(pair.left.path) as reader:
        with tqdm(
            total=len(matched),
            desc="Fixed-focal source-left depth",
            unit="frame",
        ) as progress:
            for identity, matched_sample in zip(selected, matched, strict=True):
                segment_id, partition, frame_index = identity
                frame = reader.read(frame_index)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                tensor = cast(torch.Tensor, transform(rgb))
                with torch.inference_mode():
                    prediction = model.infer(
                        tensor,
                        f_px=locked_focal.focal_length_px,
                    )
                depth_m = prediction["depth"].float().cpu().numpy()
                depth_diagnostics.append(
                    {
                        "segment_id": segment_id,
                        "partition": partition,
                        "frame_index": frame_index,
                        "applied_focal_length_px": float(
                            prediction["focallength_px"].float().cpu()
                        ),
                        "input_domain": "source-left-unrectified",
                        "minimum_depth_m": float(np.nanmin(depth_m)),
                        "maximum_depth_m": float(np.nanmax(depth_m)),
                    }
                )
                observations.setdefault((segment_id, partition), []).append(
                    _observation(
                        matched=matched_sample,
                        rectification=rectifications[segment_id],
                        depth_m=depth_m,
                    )
                )
                progress.update()

    depth_checkpoint_sha256 = sha256_file(depth_checkpoint)
    results = []
    passing_scale_count = 0
    for segment in passing_segments:
        rectification_path = Path(cast(str, segment.artifact_path))
        try:
            scale = fit_effective_stereo_scale(
                segment_id=segment.segment_id,
                rectification_artifact_sha256=sha256_file(rectification_path),
                depth_checkpoint_sha256=depth_checkpoint_sha256,
                depth_focal_length_px=locked_focal.focal_length_px,
                depth_input_domain="source-left-unrectified",
                calibration=observations[(segment.segment_id, "calibration")],
                validation=observations[(segment.segment_id, "validation")],
                config=scale_config,
            )
            artifact_path = None
            if scale.report["decision"] == "pass":
                artifact_path = artifact_directory / f"{segment.segment_id}.json"
                save_effective_stereo_scale(artifact_path, scale)
                passing_scale_count += 1
            results.append(
                {
                    "segment_id": segment.segment_id,
                    "decision": scale.report["decision"],
                    "artifact_path": str(artifact_path) if artifact_path else None,
                    "report": dict(scale.report),
                }
            )
        except ValueError as exception:
            results.append(
                {
                    "segment_id": segment.segment_id,
                    "decision": "error",
                    "artifact_path": None,
                    "error": str(exception),
                }
            )
    report = {
        "schema_version": _REPORT_SCHEMA_VERSION,
        "corpus_manifest_sha256": sha256_file(manifest_path),
        "segment_manifest_sha256": sha256_file(segment_manifest_path),
        "focal_estimate_sha256": focal_estimate_sha256,
        "depth_checkpoint_sha256": depth_checkpoint_sha256,
        "pair_id": pair.pair_id,
        "calibration_fractions": calibration_fractions,
        "validation_fractions": validation_fractions,
        "focal_estimate": locked_focal.report,
        "segment_partitions": segment_partitions,
        "depth_diagnostics": depth_diagnostics,
        "segments": results,
        "passing_scale_count": passing_scale_count,
    }
    _atomic_json(output, report)
    print(
        f"Effective stereo scale passed for {passing_scale_count}/{len(passing_segments)} "
        f"rectified segments; wrote {output}"
    )
    if passing_scale_count == 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
