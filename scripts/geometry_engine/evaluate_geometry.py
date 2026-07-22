"""Evaluate geometry artifacts, transform direction, metric scale, and dense masks."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from geometry_engine.warps import dense_rigid_projection

from geometry_engine import GeometryArtifactStore


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--artifact-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calibration-jsonl", type=Path)
    parser.add_argument("--max-sequences", type=int, default=0)
    parser.add_argument("--max-rotation-error-deg", type=float, default=2.0)
    parser.add_argument("--max-translation-error-m", type=float, default=0.10)
    parser.add_argument("--max-translation-relative-error", type=float, default=0.25)
    return parser.parse_args()


def _load_depth(root: Path, prefix: str, index: int) -> np.ndarray:
    for candidate in (
        root / f"{prefix}_depth_{index:06d}.npy",
        root / f"depth_{index:06d}.npy",
        root / f"{index:06d}.npy",
    ):
        if candidate.exists():
            value = np.load(candidate).astype(np.float32).squeeze()
            if value.ndim != 2:
                raise ValueError(f"Expected 2D depth at {candidate}, got {value.shape}.")
            return value
    raise FileNotFoundError(f"Missing depth frame {index} under {root}.")


def _intrinsics(entry: dict[str, Any], frame_count: int) -> list[np.ndarray]:
    path = Path(
        str(
            entry.get("K_path")
            or entry.get("intrinsics_npy")
            or Path(str(entry["rgb_dir"])).parent / "K.npy"
        )
    )
    value = np.load(path).astype(np.float64)
    if value.shape == (3, 3):
        matrices = np.repeat(value[None], frame_count, axis=0)
    elif value.shape == (frame_count, 3, 3):
        matrices = value
    else:
        raise ValueError(f"Invalid intrinsics shape {value.shape} at {path}.")
    return [matrix for matrix in matrices]


def _pose_path(entry: dict[str, Any]) -> Path | None:
    explicit = entry.get("poses_npy") or entry.get("poses_path")
    path = Path(str(explicit)) if explicit else Path(str(entry["rgb_dir"])).parent / "poses.npy"
    return path if path.exists() else None


def _rotation_error_deg(estimated: np.ndarray, target: np.ndarray) -> float:
    relative = estimated[:3, :3] @ target[:3, :3].T
    cosine = np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def _rotation_magnitude_deg(transform: np.ndarray) -> float:
    vector, _ = cv2.Rodrigues(transform[:3, :3])
    return float(np.degrees(np.linalg.norm(vector)))


def _summary(values: list[float]) -> dict[str, float | int | None]:
    finite = np.asarray([value for value in values if np.isfinite(value)], dtype=np.float64)
    if finite.size == 0:
        return {"count": 0, "mean": None, "median": None, "p05": None, "p95": None}
    return {
        "count": int(finite.size),
        "mean": float(np.mean(finite)),
        "median": float(np.median(finite)),
        "p05": float(np.quantile(finite, 0.05)),
        "p95": float(np.quantile(finite, 0.95)),
    }


def _median_valid(value: np.ndarray, valid: np.ndarray) -> float:
    keep = valid & np.isfinite(value)
    return float(np.median(value[keep])) if np.any(keep) else math.inf


def _evaluate_sequence(
    entry: dict[str, Any],
    artifact_id: str,
    thresholds: argparse.Namespace,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rgb_paths = sorted(
        path
        for path in Path(str(entry["rgb_dir"])).iterdir()
        if path.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    frame_count = len(rgb_paths)
    intrinsics = _intrinsics(entry, frame_count)
    poses_path = _pose_path(entry)
    poses = np.load(poses_path).astype(np.float64) if poses_path else None
    if poses is not None:
        if poses.ndim != 3 or poses.shape[1:] != (4, 4) or poses.shape[0] < frame_count:
            raise ValueError(f"Expected at least T world-from-camera poses at {poses_path}.")
        poses = poses[:frame_count]
    geometry_root = Path(
        str(
            entry.get("geometry_dir")
            or Path(str(entry["rgb_dir"])).parent / "geometry"
        )
    )
    pair_root = geometry_root / "pairs"
    store = GeometryArtifactStore(pair_root)
    metadata_paths = sorted(pair_root.glob(f"*_{artifact_id}.json"))
    if not metadata_paths:
        raise FileNotFoundError(f"No {artifact_id!r} pair artifacts under {pair_root}.")

    status: Counter[str] = Counter()
    pair_reliability: list[float] = []
    correct_residuals: list[float] = []
    inverse_residuals: list[float] = []
    direction_votes: list[float] = []
    translations: list[float] = []
    speeds: list[float] = []
    rotations: list[float] = []
    flow_confidences: list[float] = []
    flow_valid_fractions: list[float] = []
    fb_errors: list[float] = []
    dynamic_means: list[float] = []
    dynamic_fractions: list[float] = []
    rotation_errors: list[float] = []
    translation_errors: list[float] = []
    scale_ratios: list[float] = []
    calibration_rows: list[dict[str, Any]] = []
    transform_valid_count = 0

    prefix = str(entry.get("prefix", "mono"))
    depth_root = Path(str(entry["depthpro_dir"]))
    for metadata_path in metadata_paths:
        arrays_path = metadata_path.with_suffix(".npz")
        pair = store.read_pair(arrays_path, metadata_path)
        status[pair.status.value] += 1
        pair_reliability.append(pair.pair_reliability)
        transform = pair.transform_target_from_source
        translation = float(np.linalg.norm(transform[:3, 3]))
        translations.append(translation)
        rotations.append(_rotation_magnitude_deg(transform))
        elapsed = float(pair.metadata.get("elapsed_seconds", 0.0))
        if elapsed > 0:
            speeds.append(translation / elapsed)

        direction = pair.source_to_target
        valid = np.asarray(direction.valid, dtype=bool)
        confidence = np.asarray(direction.flow_confidence, dtype=np.float64)
        flow_confidences.append(_median_valid(confidence, valid))
        flow_valid_fractions.append(float(np.mean(valid)))
        fb_errors.append(_median_valid(np.asarray(direction.flow_fb_error), valid))
        dynamic = np.asarray(direction.dynamic_probability, dtype=np.float64)
        dynamic_means.append(float(np.mean(dynamic[valid])) if np.any(valid) else 0.0)
        dynamic_fractions.append(float(np.mean(dynamic[valid] >= 0.5)) if np.any(valid) else 0.0)

        if pair.transform_valid:
            transform_valid_count += 1
            depth = _load_depth(depth_root, prefix, pair.source_index)
            correct = dense_rigid_projection(
                depth,
                intrinsics[pair.source_index],
                intrinsics[pair.target_index],
                transform,
                direction.observed_flow,
                valid,
            )
            inverse = dense_rigid_projection(
                depth,
                intrinsics[pair.source_index],
                intrinsics[pair.target_index],
                np.linalg.inv(transform),
                direction.observed_flow,
                valid,
            )
            correct_median = _median_valid(correct.reprojection_error, correct.valid)
            inverse_median = _median_valid(inverse.reprojection_error, inverse.valid)
            correct_residuals.append(correct_median)
            inverse_residuals.append(inverse_median)
            direction_votes.append(float(correct_median < inverse_median))

        label = 0
        if poses is not None and pair.transform_valid:
            target_from_source = np.linalg.inv(poses[pair.target_index]) @ poses[pair.source_index]
            rotation_error = _rotation_error_deg(transform, target_from_source)
            translation_error = float(
                np.linalg.norm(transform[:3, 3] - target_from_source[:3, 3])
            )
            target_translation = float(np.linalg.norm(target_from_source[:3, 3]))
            rotation_errors.append(rotation_error)
            translation_errors.append(translation_error)
            if target_translation > 1e-5:
                scale_ratios.append(translation / target_translation)
            allowed_translation = max(
                thresholds.max_translation_error_m,
                thresholds.max_translation_relative_error * target_translation,
            )
            label = int(
                rotation_error <= thresholds.max_rotation_error_deg
                and translation_error <= allowed_translation
            )
        if poses is not None:
            calibration_rows.append(
                {
                    "sequence": str(entry.get("name") or entry.get("id") or rgb_paths[0].parent),
                    "source_index": pair.source_index,
                    "target_index": pair.target_index,
                    "label": label,
                    "diagnostics": asdict(pair.diagnostics),
                }
            )

    pair_count = len(metadata_paths)
    report = {
        "sequence": str(entry.get("name") or entry.get("id") or rgb_paths[0].parent),
        "frame_count": frame_count,
        "pair_count": pair_count,
        "status_counts": dict(sorted(status.items())),
        "acceptance_rate": transform_valid_count / pair_count,
        "rejection_rate": 1.0 - transform_valid_count / pair_count,
        "pair_reliability": _summary(pair_reliability),
        "transform_direction": {
            "correct_residual_px": _summary(correct_residuals),
            "inverse_residual_px": _summary(inverse_residuals),
            "correct_vote_fraction": float(np.mean(direction_votes)) if direction_votes else None,
        },
        "metric_motion": {
            "translation_m": _summary(translations),
            "translation_speed_m_per_s": _summary(speeds),
            "rotation_deg": _summary(rotations),
        },
        "flow": {
            "median_confidence": _summary(flow_confidences),
            "valid_fraction": _summary(flow_valid_fractions),
            "median_cycle_error_px": _summary(fb_errors),
        },
        "motion_masks": {
            "mean_dynamic_probability": _summary(dynamic_means),
            "dynamic_pixel_fraction_at_0_5": _summary(dynamic_fractions),
        },
        "ground_truth": {
            "available": poses is not None,
            "rotation_error_deg": _summary(rotation_errors),
            "translation_error_m": _summary(translation_errors),
            "translation_scale_ratio": _summary(scale_ratios),
        },
    }
    return report, calibration_rows


def main() -> None:
    args = _parse_args()
    payload = json.loads(args.manifest.read_text(encoding="utf-8"))
    sequences = payload.get("sequences")
    if not isinstance(sequences, list) or not sequences:
        raise ValueError("Manifest must contain a non-empty sequences list.")
    reports: list[dict[str, Any]] = []
    calibration_rows: list[dict[str, Any]] = []
    if args.max_sequences < 0:
        raise ValueError("--max-sequences must be non-negative.")
    selected = sequences[: args.max_sequences] if args.max_sequences > 0 else sequences
    for entry in selected:
        report, rows = _evaluate_sequence(entry, args.artifact_id, args)
        reports.append(report)
        calibration_rows.extend(rows)
    pair_count = sum(int(report["pair_count"]) for report in reports)
    accepted_count = sum(
        int(round(float(report["acceptance_rate"]) * int(report["pair_count"])))
        for report in reports
    )
    status_counts: Counter[str] = Counter()
    direction_votes = 0.0
    direction_count = 0
    for report in reports:
        status_counts.update(report["status_counts"])
        direction = report["transform_direction"]
        count = int(direction["correct_residual_px"]["count"])
        fraction = direction["correct_vote_fraction"]
        if fraction is not None:
            direction_votes += float(fraction) * count
            direction_count += count
    labeled_count = len(calibration_rows)
    positive_count = sum(int(row["label"]) for row in calibration_rows)
    output = {
        "schema": "geometry-evaluation/v1",
        "artifact_id": args.artifact_id,
        "summary": {
            "sequence_count": len(reports),
            "pair_count": pair_count,
            "status_counts": dict(sorted(status_counts.items())),
            "acceptance_rate": accepted_count / max(pair_count, 1),
            "rejection_rate": 1.0 - accepted_count / max(pair_count, 1),
            "correct_transform_direction_fraction": (
                direction_votes / direction_count if direction_count else None
            ),
            "metric_pose_label_count": labeled_count,
            "metric_pose_pass_fraction": (
                positive_count / labeled_count if labeled_count else None
            ),
        },
        "sequences": reports,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    if args.calibration_jsonl is not None:
        if not calibration_rows:
            raise ValueError("Calibration rows require manifest sequences with ground-truth poses.")
        args.calibration_jsonl.parent.mkdir(parents=True, exist_ok=True)
        args.calibration_jsonl.write_text(
            "".join(json.dumps(row) + "\n" for row in calibration_rows), encoding="utf-8"
        )
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
