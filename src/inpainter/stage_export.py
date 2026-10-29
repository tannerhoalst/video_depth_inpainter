"""Synchronized inspection videos and retained metric-depth artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from .video_io import VideoMetadata, encode_rgb_video, encode_sbs

_DEPTH_COLOR_ANCHORS = np.array(
    (
        (48, 18, 59),
        (40, 90, 190),
        (25, 170, 190),
        (130, 220, 70),
        (250, 185, 45),
        (180, 4, 38),
    ),
    dtype=np.float32,
)
_DEPTH_LUT_X = np.linspace(0, len(_DEPTH_COLOR_ANCHORS) - 1, 256)
_DEPTH_LUT = np.stack(
    [
        np.interp(
            _DEPTH_LUT_X,
            np.arange(len(_DEPTH_COLOR_ANCHORS)),
            _DEPTH_COLOR_ANCHORS[:, channel],
        )
        for channel in range(3)
    ],
    axis=1,
).astype(np.uint8)


def depth_to_rgb(
    depth_m: np.ndarray,
    *,
    near_m: float,
    far_m: float,
    valid: np.ndarray | None = None,
) -> np.ndarray:
    if depth_m.ndim != 2:
        raise ValueError("depth_m must have shape [H,W].")
    validity = np.isfinite(depth_m) & (depth_m > 0)
    if valid is not None:
        if valid.shape != depth_m.shape:
            raise ValueError("valid must match depth_m.")
        validity &= valid
    safe = np.where(validity, depth_m, far_m)
    near_inverse = 1.0 / near_m
    far_inverse = 1.0 / far_m
    normalized = (1.0 / np.clip(safe, near_m, far_m) - far_inverse) / (near_inverse - far_inverse)
    indices = np.rint(np.clip(normalized, 0, 1) * 255).astype(np.uint8)
    rgb = _DEPTH_LUT[indices]
    rgb[~validity] = 0
    return rgb


def _depth_range(paths: list[Path]) -> tuple[float, float]:
    samples = []
    for index in np.linspace(0, len(paths) - 1, min(len(paths), 32), dtype=int):
        depth = np.load(paths[index], mmap_mode="r")
        values = depth[::8, ::8]
        samples.append(values[np.isfinite(values) & (values > 0)])
    values = np.concatenate(samples)
    if not values.size:
        raise ValueError("Depth source contains no valid values.")
    near_m, far_m = np.quantile(values, (0.02, 0.98))
    return float(near_m), float(max(far_m, near_m + 1e-3))


def export_stages(
    sequence: Path,
    depth_dir: Path,
    depth_pattern: str,
    source: Path,
    sbs_output: Path,
    destination: Path,
    metadata: VideoMetadata,
    frame_count: int,
) -> dict:
    """Export the actual emitted render, final right eye, and depth used for warping."""
    destination.mkdir(parents=True, exist_ok=True)
    depths = [depth_dir / depth_pattern.format(index=i) for i in range(frame_count)]
    near_m, far_m = _depth_range(depths)
    videos = {
        name: destination / f"{name}.mp4"
        for name in ("left", "left_depth", "right_warp", "inpaint_mask", "right_inpainted")
    }

    def images(directory: str):
        for index in range(frame_count):
            with Image.open(sequence / directory / f"{index:06d}.png") as image:
                yield np.asarray(image.convert("RGB"))

    for name, directory in (
        ("left", "image"),
        ("right_warp", "warped_right"),
        ("inpaint_mask", "inpaint_mask"),
    ):
        encode_rgb_video(
            images(directory),
            source,
            videos[name],
            metadata,
            frame_count=frame_count,
            copy_audio=name != "inpaint_mask",
        )
    encode_rgb_video(
        (depth_to_rgb(np.load(path), near_m=near_m, far_m=far_m) for path in depths),
        source,
        videos["left_depth"],
        metadata,
        frame_count=frame_count,
        copy_audio=False,
    )
    encode_sbs(
        sequence / "stereo_frames", source, videos["right_inpainted"], metadata, right_only=True
    )
    manifest = {
        "schema_version": "stereo-stage-exports-v1",
        "frame_count": frame_count,
        "frame_rate": metadata.frame_rate,
        "videos": {name: str(path.resolve()) for name, path in videos.items()},
        "sbs": str(sbs_output.resolve()),
        "original_source": str(source.resolve()),
        "raw_sequence": str(sequence.resolve()),
        "metric_depth": {
            "directory": str(depth_dir.resolve()),
            "pattern": depth_pattern,
            "units": "metres",
            "axis": "optical-z",
        },
        "depth_visualization": {
            "near_m": near_m,
            "far_m": far_m,
            "scale": "fixed inverse-depth across the entire clip",
            "near_color": "red",
            "far_color": "purple",
            "invalid_color": "black",
        },
        "notes": {
            "left": "Decoded working left-eye frames; original source is retained separately.",
            "left_depth": "Viewing visualization only. Use the float32 NPY maps for metric depth.",
            "right_warp": "Renderer output captured before inpainting at each emitted frame.",
            "inpaint_mask": "White is selected for inpainting; black is outside the edit mask.",
            "right_inpainted": "Final production right eye, including temporal overlap blending.",
            "raw_sequence": "Lossless RGB/warp/mask/SBS PNGs, depth NPY arrays, and calibration.",
        },
    }
    if (sequence / "depthdirector/report.json").is_file():
        for name in ("right_depth_condition", "right_visibility"):
            path = destination / f"{name}.mp4"
            encode_rgb_video(
                images(name), source, path, metadata, frame_count=frame_count, copy_audio=False
            )
            manifest["videos"][name] = str(path.resolve())
        manifest["right_metric_depth"] = {
            "directory": str((sequence / "right_depth").resolve()),
            "pattern": "{index:06d}.npy",
            "units": "metres",
            "invalid": 0,
        }
        manifest["depthdirector"] = json.loads((sequence / "depthdirector/report.json").read_text())
        manifest["notes"].update(
            {
                "right_depth_condition": (
                    "DepthDirector target-depth encoding, fixed range per shot. Model inputs are "
                    "resized to model_size in the report. Raw conditioning PNGs are retained."
                ),
                "right_visibility": "White is valid depth; black is missing. NOT the edit mask.",
                "right_inpainted": (
                    "Experimental DepthDirector full right view, including overlap crossfades."
                ),
            }
        )
    if (sequence / "stereocrafter2/report.json").is_file():
        manifest["stereocrafter2"] = json.loads(
            (sequence / "stereocrafter2/report.json").read_text()
        )
        manifest["notes"]["right_inpainted"] = (
            "Experimental StereoCrafter2 complete right frames; original warped RGB and masks "
            "condition overlapping windows, and only new frames are emitted. "
            "No generated-frame feedback or overlap crossfade."
        )
        repair = manifest["stereocrafter2"].get("conditioning_repair")
        if repair:
            for name, folder in (
                ("conditioning_rgb", repair["rgb_folder"]),
                ("conditioning_mask", repair["mask_folder"]),
            ):
                path = destination / f"{name}.mp4"
                encode_rgb_video(
                    images(folder),
                    source,
                    path,
                    metadata,
                    frame_count=frame_count,
                    copy_audio=False,
                )
                manifest["videos"][name] = str(path.resolve())
            manifest["notes"]["conditioning_rgb"] = (
                "Same-frame isolated-hole repair before model resizing; raw warp retained."
            )
            manifest["notes"]["conditioning_mask"] = (
                "Actual model edit mask after removing locally repaired isolated gaps."
            )
    refinement_path = depth_dir / "report.json"
    if refinement_path.is_file():
        refinement = json.loads(refinement_path.read_text())
        refinement_keys = {
            "bounded-motion-depth-refinement": "motion_depth_refinement",
            "edge-preserving-depth-surface-smoothing": "surface_depth_refinement",
        }
        if refinement.get("method") in refinement_keys:
            original_dir = Path(refinement["input_depth_directory"])
            path = destination / "left_depth_unfiltered.mp4"
            encode_rgb_video(
                (
                    depth_to_rgb(np.load(original_dir / f"{i:06d}.npy"), near_m=near_m, far_m=far_m)
                    for i in range(frame_count)
                ),
                source,
                path,
                metadata,
                frame_count=frame_count,
                copy_audio=False,
            )
            manifest["videos"]["left_depth_unfiltered"] = str(path.resolve())
            manifest[refinement_keys[refinement["method"]]] = refinement
            manifest["notes"]["left_depth_unfiltered"] = (
                "Original Video Depth Anything output, using the same color scale as left_depth."
            )
    path = destination / "manifest.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(path)
    return manifest
