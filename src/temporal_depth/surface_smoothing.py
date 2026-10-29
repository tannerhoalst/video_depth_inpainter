"""Optional disparity-surface smoothing before calibrated stereo rendering."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm
from warping.baseline import AngularParallaxBaselineSelector, AngularParallaxConfig

POLICY = {"diameter": 61, "sigma_disparity_px": 6.0, "sigma_spatial_px": 20.0, "opencv_threads": 4}


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def smooth_depth_surface(depth: np.ndarray, focal_times_baseline: float) -> np.ndarray:
    """Smooth small disparity variations, retaining large foreground/background jumps."""
    if depth.ndim != 2 or not np.isfinite(depth).all() or np.any(depth < 0.05):
        raise ValueError("Surface smoothing requires finite metric optical-z depth >=0.05m.")
    if not np.isfinite(focal_times_baseline) or focal_times_baseline <= 0:
        raise ValueError("The focal-length/baseline product must be positive and finite.")
    factor = np.float64(focal_times_baseline)
    disparity = np.float32(factor / depth)
    smoothed = cv2.bilateralFilter(
        disparity, POLICY["diameter"], POLICY["sigma_disparity_px"], POLICY["sigma_spatial_px"]
    )
    return np.maximum(np.float32(factor / smoothed), 0.05)


def run_surface_smoothing(
    depth_dir: Path,
    intrinsics_path: Path,
    boundaries: list[int],
    destination: Path,
    *,
    requested_baseline_m: float,
    maximum_angular_parallax_deg: float,
    resume: bool = True,
) -> dict:
    intrinsics = np.load(intrinsics_path)
    count = len(intrinsics)
    if intrinsics.shape != (count, 3, 3) or not np.isfinite(intrinsics).all():
        raise ValueError("Intrinsics must contain one finite 3x3 matrix per frame.")
    if (
        not count
        or len(boundaries) < 2
        or boundaries[0] != 0
        or boundaries[-1] != count
        or any(a >= b for a, b in zip(boundaries, boundaries[1:]))
    ):
        raise ValueError("Complete, strictly increasing shot boundaries are required.")
    if not np.isfinite(requested_baseline_m) or requested_baseline_m <= 0:
        raise ValueError("The requested eye separation must be positive and finite.")
    selector = AngularParallaxBaselineSelector(
        AngularParallaxConfig(
            maximum_angle_rad=np.deg2rad(maximum_angular_parallax_deg),
            sample_stride=8,
        )
    )
    names = [f"{index:06d}.npy" for index in range(count)]
    identity = {
        "schema": "depth-surface-smoothing-v1",
        "policy": POLICY,
        "opencv": cv2.__version__,
        "torch": torch.__version__,
        "source_code": _sha256(Path(__file__)),
        "baseline_code": _sha256(Path(__file__).parents[1] / "warping/baseline.py"),
        "intrinsics": _sha256(intrinsics_path),
        "depths": {name: _sha256(depth_dir / name) for name in names},
        "boundaries": boundaries,
        "requested_baseline_m": requested_baseline_m,
        "maximum_angular_parallax_deg": maximum_angular_parallax_deg,
    }
    destination.mkdir(parents=True, exist_ok=True)
    identity_path, report_path = destination / "identity.json", destination / "report.json"
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError("Depth-smoothing inputs/settings changed; use a new work directory.")
    _write_json(identity_path, identity)
    if resume and report_path.exists():
        cached = json.loads(report_path.read_text())
        if set(cached.get("output_sha256", {})) == set(names) and all(
            (destination / name).is_file()
            and _sha256(destination / name) == cached["output_sha256"][name]
            for name in names
        ):
            return {**cached, "resumed": True}
    report_path.unlink(missing_ok=True)
    original_threads = cv2.getNumThreads()
    cv2.setNumThreads(POLICY["opencv_threads"])
    selections = []
    try:
        for first, stop in zip(boundaries, boundaries[1:]):
            stride = max(1, (stop - first + 31) // 32)
            samples = list(range(first, stop, stride))
            sampled_depth = torch.from_numpy(
                np.stack(
                    [np.load(depth_dir / names[index]).astype(np.float32) for index in samples]
                )
            )
            sampled_k = torch.from_numpy(intrinsics[samples].astype(np.float32))
            selection = selector.select(sampled_depth, sampled_k, requested_baseline_m)
            baseline = selection.selected_baseline_m
            selections.append(
                {
                    "shot_start": first,
                    "shot_stop": stop,
                    "reference_baseline_m": baseline,
                }
            )
            del sampled_depth, sampled_k
            for index in tqdm(range(first, stop), desc="Smoothing depth surfaces"):
                depth = np.load(depth_dir / names[index])
                refined = smooth_depth_surface(depth, intrinsics[index, 0, 0] * baseline)
                path = destination / names[index]
                temporary = path.with_suffix(".tmp")
                with temporary.open("wb") as stream:
                    np.save(stream, refined)
                temporary.replace(path)
    finally:
        cv2.setNumThreads(original_threads)
    report = {
        "method": "edge-preserving-depth-surface-smoothing",
        "policy": POLICY,
        "experimental": True,
        "identity_path": str(identity_path.resolve()),
        "input_depth_directory": str(depth_dir.resolve()),
        "frame_count": count,
        "reference_baselines": selections,
        "baseline_policy": (
            "Filter scale uses the comfort-limited baseline from unfiltered depth. "
            "Rendering independently applies its normal comfort limit to the refined depth."
        ),
        "output_sha256": {name: _sha256(destination / name) for name in names},
        "units": "metres",
        "axis": "optical-z",
    }
    _write_json(report_path, report)
    return report
