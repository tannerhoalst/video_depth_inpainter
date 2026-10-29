"""Opt-in, bounded depth refinement for measured temporal geometry instability."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

POLICY = {
    "radius_frames": 2,
    "current_weight": 3.0,
    "flow_backward_error_px": 1.0,
    "flow_error_sigma_px": 0.75,
    "grayscale_difference": 12.0,
    "relative_depth_tolerance": 0.06,
    "maximum_relative_depth_change": 0.02,
    "opencv_threads": 4,
}


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def refine_depth_frame(
    index,
    first,
    stop,
    frame_at,
    flow_at,
    grid,
    *,
    protect_depth_edges: bool = True,
    maximum_relative_depth_change: float = 0.02,
):
    """Refine one frame using only mutually consistent, same-shot observations.

    ``frame_at`` returns grayscale RGB, metric depth, and a local depth gradient.
    The callbacks keep storage bounded when processing a long video.
    """
    gray, depth, edge = frame_at(index)
    height, width = depth.shape
    total = POLICY["current_weight"] / depth
    denominator = np.full_like(depth, POLICY["current_weight"])
    supported = np.zeros_like(depth, bool)

    def remap(array, flow):
        mapping = grid + flow
        return cv2.remap(
            array,
            mapping[..., 0],
            mapping[..., 1],
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )

    def displacement(start, end):
        if abs(start - end) == 1:
            return flow_at(start, end)
        middle = (start + end) // 2
        initial = flow_at(start, middle)
        return initial + remap(flow_at(middle, end), initial)

    for offset in (-2, -1, 1, 2):
        other = index + offset
        if not first <= other < stop:
            continue
        other_gray, other_depth, other_edge = frame_at(other)
        forward, backward = displacement(index, other), displacement(other, index)
        error = np.linalg.norm(forward + remap(backward, forward), axis=-1)
        sampled = remap(other_depth, forward)
        difference = np.abs(remap(other_gray, forward) - gray)
        mapping = grid + forward
        tolerance = POLICY["relative_depth_tolerance"] * depth
        valid = (
            (mapping[..., 0] >= 2)
            & (mapping[..., 0] < width - 2)
            & (mapping[..., 1] >= 2)
            & (mapping[..., 1] < height - 2)
            & (error < POLICY["flow_backward_error_px"])
            & (difference < POLICY["grayscale_difference"])
            & (sampled > 0)
            & (np.abs(sampled - depth) < tolerance)
        )
        if protect_depth_edges:
            valid &= (edge < tolerance) & (remap(other_edge, forward) < tolerance)
        weight = (
            (2.0 if abs(offset) == 1 else 1.0)
            * np.exp(-0.5 * (error / POLICY["flow_error_sigma_px"]) ** 2)
            * np.maximum(0, 1 - difference / POLICY["grayscale_difference"])
            * valid
        )
        total += weight / np.maximum(sampled, 0.05)
        denominator += weight
        supported |= valid
    limit = maximum_relative_depth_change
    refined = np.clip(denominator / total, depth * (1 - limit), depth * (1 + limit))
    # No valid temporal evidence means an exactly unchanged depth value.
    return np.where(supported, refined, depth).astype(np.float32), supported


def run_motion_stabilization(
    frames: list[Path],
    depth_dir: Path,
    boundaries: list[int],
    destination: Path,
    *,
    resume: bool = True,
    protect_depth_edges: bool = True,
    maximum_relative_depth_change: float = 0.02,
) -> dict:
    if not 0 < maximum_relative_depth_change < 1:
        raise ValueError("The relative depth adjustment limit must be between zero and one.")
    policy = {
        **POLICY,
        "protect_depth_edges": protect_depth_edges,
        "maximum_relative_depth_change": maximum_relative_depth_change,
    }
    count = len(frames)
    if not count or len(boundaries) < 2 or boundaries[0] != 0 or boundaries[-1] != count:
        raise ValueError("Complete frame coverage and shot boundaries are required.")
    if any(a >= b for a, b in zip(boundaries, boundaries[1:])):
        raise ValueError("Shot boundaries must increase strictly.")
    names = [f"{index:06d}.npy" for index in range(count)]
    identity = {
        "schema": "bounded-motion-depth-v1",
        "policy": policy,
        "opencv": cv2.__version__,
        "source_code": _sha256(Path(__file__)),
        "frames": [_sha256(path) for path in frames],
        "depths": {name: _sha256(depth_dir / name) for name in names},
        "boundaries": boundaries,
    }
    destination.mkdir(parents=True, exist_ok=True)
    identity_path, report_path = destination / "identity.json", destination / "report.json"
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError("Motion-depth inputs/settings changed; use a new work directory.")
    _write_json(identity_path, identity)
    if resume and report_path.exists():
        report = json.loads(report_path.read_text())
        if len(report.get("output_sha256", {})) == count and all(
            (destination / name).is_file() and _sha256(destination / name) == digest
            for name, digest in report["output_sha256"].items()
        ):
            return {**report, "resumed": True}
    report_path.unlink(missing_ok=True)
    original_threads = cv2.getNumThreads()
    cv2.setNumThreads(POLICY["opencv_threads"])
    estimator = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)

    @lru_cache(maxsize=5)
    def frame(index):
        gray = cv2.imread(str(frames[index]), cv2.IMREAD_GRAYSCALE)
        depth = np.load(depth_dir / names[index]).astype(np.float32)
        if gray is None or depth.shape != gray.shape or not np.isfinite(depth).all():
            raise ValueError(f"Invalid image/depth pair at frame {index}.")
        if (depth < 0.05).any():
            raise ValueError("Motion refinement requires valid metric optical-z depth >=0.05m.")
        edge = cv2.morphologyEx(depth, cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8))
        return gray, depth, edge

    def observation(index):
        gray, depth, edge = frame(index)
        return cv2.GaussianBlur(gray, (3, 3), 0).astype(np.float32), depth, edge

    @lru_cache(maxsize=8)
    def flow(first, second):
        return estimator.calc(frame(first)[0], frame(second)[0], None)

    records = []
    try:
        height, width = frame(0)[1].shape
        y, x = np.mgrid[:height, :width].astype(np.float32)
        grid = np.stack((x, y), axis=-1)
        for first, stop in zip(boundaries, boundaries[1:]):
            frame.cache_clear()
            flow.cache_clear()
            for index in tqdm(range(first, stop), desc="Refining motion-aligned depth"):
                refined, supported = refine_depth_frame(
                    index,
                    first,
                    stop,
                    observation,
                    flow,
                    grid,
                    protect_depth_edges=protect_depth_edges,
                    maximum_relative_depth_change=maximum_relative_depth_change,
                )
                original = frame(index)[1]
                path = destination / names[index]
                temporary = path.with_suffix(".tmp")
                with temporary.open("wb") as stream:
                    np.save(stream, refined)
                temporary.replace(path)
                records.append(
                    {
                        "frame": index,
                        "supported_fraction": float(supported.mean()),
                        "maximum_relative_change": float(np.max(np.abs(refined / original - 1))),
                    }
                )
    finally:
        cv2.setNumThreads(original_threads)
    report = {
        "method": "bounded-motion-depth-refinement",
        "experimental": True,
        "identity_path": str(identity_path.resolve()),
        "policy": policy,
        "input_depth_directory": str(depth_dir.resolve()),
        "frame_count": count,
        "output_sha256": {name: _sha256(destination / name) for name in names},
        "units": "metres",
        "axis": "optical-z",
        "frames": records,
    }
    _write_json(report_path, report)
    return report
