#!/usr/bin/env python3
"""Run the production 2D-to-stereo video pipeline as resumable stages."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterable
from dataclasses import MISSING, asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import yaml
from inpainter import (
    InpaintMaskConfig,
    M2SVideoConfig,
    M2SVideoInpainter,
    RightCompositionMode,
    StereoVideoPipeline,
    blend_temporal_overlap,
    temporal_window_starts,
)
from inpainter.stage_export import export_stages
from inpainter.video_io import VideoMetadata, decode_video, encode_sbs, probe_video
from PIL import Image
from tqdm import tqdm

from temporal_depth import (
    CALIBRATED_PRIOR_RUNTIME_SCHEMA_VERSION,
    CalibratedTemporalDepthPriorConfig,
    FrameKey,
    FrozenBidirectionalRAFT,
    FrozenRAFTConfig,
    FullShotTemporalDepthPriorRuntime,
    FullShotTemporalDepthRuntime,
    HardCutDetectorConfig,
    ProviderIdentity,
    RawRGBDFrame,
    detect_hard_cut_boundaries,
    load_stabilizer_checkpoint,
)
from warping import (
    AngularParallaxBaselineSelector,
    AngularParallaxConfig,
    RectilinearStereoRenderer,
    RectilinearStereoRendererConfig,
)

_DEPTH_FOCAL_POLICY: Mapping[str, Any] = {
    "estimator": "depth-pro-fov",
    "input_domain": "source-left-unrectified",
    "scope": "recording",
    "aggregation": "geometric-median",
    "lock_mode": "median",
    "calibration_samples": 32,
    "minimum_focal_width_ratio": 0.25,
    "maximum_focal_width_ratio": 3.0,
}


@dataclass(frozen=True)
class ReleaseConfig:
    inpainter_checkpoint: Path
    open_clip_checkpoint: Path
    inpainter_backend: str = "m2svid"
    depthdirector: dict[str, Any] | None = None
    stereocrafter2: dict[str, Any] | None = None
    depth_compile: bool = False
    temporal_depth_mode: str = "raw-depth"
    video_depth_model_root: Path | None = None
    depth_motion_stabilization: bool = False
    depth_surface_smoothing: bool = False
    temporal_depth_blend_ratio: float = 0.0
    temporal_depth_window_size: int = 5
    temporal_depth_minimum_depth_m: float = 0.05
    temporal_depth_maximum_depth_m: float = 500.0
    temporal_depth_minimum_supporting_neighbors: int = 2
    temporal_depth_maximum_pair_disagreement_log: float = 0.05
    temporal_depth_maximum_correction_log: float = 0.12
    temporal_depth_boundary_threshold_log: float = 0.05
    temporal_depth_boundary_dilation_px: int = 1
    temporal_depth_checkpoint: Path | None = None
    temporal_depth_checkpoint_sha256: str | None = None
    geometry_adapter_checkpoint: Path | None = None
    geometry_adapter_checkpoint_sha256: str | None = None
    flow_weights: str = "C_T_SKHT_V2"
    shot_cut_threshold: float = 0.35
    baseline_m: float = 0.065
    maximum_angular_parallax_deg: float = 2.0
    inpainter_tile_size: int = 320
    inpainter_tile_overlap: int = 64
    inpainter_temporal_overlap: int = 5
    right_composition_mode: RightCompositionMode = "generated-full"
    renderer_confidence_threshold: float = 0.0
    renderer_uncertainty_band_px: int = 1
    renderer_mask_dilation_px: int = 1

    @classmethod
    def load(cls, path: Path) -> "ReleaseConfig":
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise ValueError(f"Release config must be a mapping: {path}")
        known = set(cls.__dataclass_fields__)
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"Unknown release config keys: {sorted(unknown)}")
        required = {
            name
            for name, field in cls.__dataclass_fields__.items()
            if field.default is MISSING and field.default_factory is MISSING
        }
        missing = required - set(raw)
        if missing:
            raise ValueError(f"Missing release config keys: {sorted(missing)}")
        path_fields = {
            "video_depth_model_root",
            "temporal_depth_checkpoint",
            "geometry_adapter_checkpoint",
            "inpainter_checkpoint",
            "open_clip_checkpoint",
        }
        values = dict(raw)
        for name in path_fields:
            if values.get(name) is not None:
                value = Path(str(values[name])).expanduser()
                values[name] = value if value.is_absolute() else (path.parent / value).resolve()
        for backend in ("depthdirector", "stereocrafter2"):
            if isinstance(values.get(backend), dict) and values[backend].get("model_root"):
                options = dict(values[backend])
                root = Path(options["model_root"]).expanduser()
                options["model_root"] = str(
                    root if root.is_absolute() else (path.parent / root).resolve()
                )
                values[backend] = options
        config = cls(**values)
        if config.inpainter_backend not in {"m2svid", "depthdirector", "stereocrafter2"}:
            raise ValueError("inpainter_backend must be m2svid, depthdirector, or stereocrafter2.")
        if config.inpainter_backend != "m2svid":
            if config.inpainter_backend == "depthdirector":
                config.depthdirector_config()
            else:
                config.stereocrafter2_config()
            if config.right_composition_mode != "generated-full":
                raise ValueError("Experimental video backends require generated-full composition.")
            if config.geometry_adapter_checkpoint is not None:
                raise ValueError("M2SVid geometry adapters require the M2SVid backend.")
        if config.temporal_depth_mode not in {
            "raw-depth",
            "calibrated-prior",
            "learned-stabilizer",
            "video-depth-anything",
        }:
            raise ValueError(
                "temporal_depth_mode must be 'raw-depth', 'calibrated-prior', or "
                "'learned-stabilizer', or 'video-depth-anything'."
            )
        CalibratedTemporalDepthPriorConfig(
            window_size=config.temporal_depth_window_size,
            blend_ratio=config.temporal_depth_blend_ratio,
            minimum_depth_m=config.temporal_depth_minimum_depth_m,
            maximum_depth_m=config.temporal_depth_maximum_depth_m,
            minimum_supporting_neighbors=(config.temporal_depth_minimum_supporting_neighbors),
            maximum_pair_disagreement_log=(config.temporal_depth_maximum_pair_disagreement_log),
            maximum_log_inverse_depth_correction=(config.temporal_depth_maximum_correction_log),
            boundary_threshold_log=config.temporal_depth_boundary_threshold_log,
            boundary_dilation_px=config.temporal_depth_boundary_dilation_px,
        )
        if config.temporal_depth_mode in {"raw-depth", "calibrated-prior", "video-depth-anything"}:
            if (
                config.temporal_depth_checkpoint is not None
                or config.temporal_depth_checkpoint_sha256 is not None
            ):
                raise ValueError(
                    "Raw-depth and calibrated-prior releases must not declare a learned checkpoint."
                )
        elif (
            config.temporal_depth_checkpoint is None
            or config.temporal_depth_checkpoint_sha256 is None
        ):
            raise ValueError("Learned-stabilizer releases require a checkpoint and SHA-256.")
        if config.temporal_depth_mode in {"raw-depth", "video-depth-anything"} and (
            config.temporal_depth_blend_ratio != 0
        ):
            raise ValueError("Raw-depth releases require temporal_depth_blend_ratio: 0.0.")
        if (
            config.temporal_depth_mode == "video-depth-anything"
            and config.video_depth_model_root is None
        ):
            raise ValueError("Video Depth Anything requires video_depth_model_root.")
        if (
            config.depth_motion_stabilization
            and config.temporal_depth_mode != "video-depth-anything"
        ):
            raise ValueError("Motion-depth refinement requires video-depth-anything.")
        if config.depth_surface_smoothing and config.temporal_depth_mode != "video-depth-anything":
            raise ValueError("Depth-surface smoothing requires video-depth-anything.")
        if config.depth_motion_stabilization and config.depth_surface_smoothing:
            raise ValueError("Choose one depth refinement; combining them has not been evaluated.")
        if config.baseline_m <= 0:
            raise ValueError("baseline_m must be positive.")
        if not 0 < config.maximum_angular_parallax_deg < 180:
            raise ValueError("maximum_angular_parallax_deg must lie in (0,180).")
        digest = config.temporal_depth_checkpoint_sha256
        if digest is not None and (
            len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise ValueError("temporal_depth_checkpoint_sha256 must be a lowercase SHA-256 digest.")
        adapter_fields = (
            config.geometry_adapter_checkpoint,
            config.geometry_adapter_checkpoint_sha256,
        )
        if (adapter_fields[0] is None) != (adapter_fields[1] is None):
            raise ValueError("Geometry-adapter checkpoint and SHA-256 must be configured together.")
        adapter_digest = config.geometry_adapter_checkpoint_sha256
        if adapter_digest is not None and (
            len(adapter_digest) != 64
            or any(character not in "0123456789abcdef" for character in adapter_digest)
        ):
            raise ValueError(
                "geometry_adapter_checkpoint_sha256 must be a lowercase SHA-256 digest."
            )
        if not 0 < config.shot_cut_threshold <= 1:
            raise ValueError("shot_cut_threshold must lie in (0,1].")
        if not 0 <= config.inpainter_temporal_overlap < 25:
            raise ValueError("inpainter_temporal_overlap must lie in [0,25).")
        if config.right_composition_mode not in {"masked-exact", "generated-full"}:
            raise ValueError("right_composition_mode must be 'masked-exact' or 'generated-full'.")
        if not 0 <= config.renderer_confidence_threshold <= 1:
            raise ValueError("renderer_confidence_threshold must lie in [0,1].")
        if config.renderer_uncertainty_band_px < 0:
            raise ValueError("renderer_uncertainty_band_px must be non-negative.")
        if config.renderer_mask_dilation_px < 0:
            raise ValueError("renderer_mask_dilation_px must be non-negative.")
        return config

    def depthdirector_config(self):
        from inpainter.depthdirector import DepthDirectorConfig

        if not isinstance(self.depthdirector, dict) or "model_root" not in self.depthdirector:
            raise ValueError("DepthDirector requires a depthdirector mapping with model_root.")
        options = dict(self.depthdirector)
        options["model_root"] = Path(options["model_root"]).expanduser().resolve()
        return DepthDirectorConfig(**options)

    def validate_assets(self, *, require_inpainter: bool) -> None:
        if self.temporal_depth_mode == "video-depth-anything":
            from temporal_depth.video_depth_anything import load_installation

            load_installation(self.video_depth_model_root)
        names: list[str] = []
        if self.temporal_depth_mode == "learned-stabilizer":
            names.append("temporal_depth_checkpoint")
        if require_inpainter and self.inpainter_backend == "depthdirector":
            from inpainter.depthdirector import load_installation

            load_installation(self.depthdirector_config().model_root)
        if require_inpainter and self.inpainter_backend == "stereocrafter2":
            from inpainter.stereocrafter2 import load_installation

            load_installation(self.stereocrafter2_config().model_root)
        if require_inpainter and self.inpainter_backend == "m2svid":
            names.extend(("inpainter_checkpoint", "open_clip_checkpoint"))
            if self.geometry_adapter_checkpoint is not None:
                names.append("geometry_adapter_checkpoint")
        for name in names:
            path = getattr(self, name)
            if path is None:
                raise ValueError(f"Release asset {name} is not configured.")
            if not path.exists():
                raise FileNotFoundError(f"Release asset {name} does not exist: {path}")

    def stereocrafter2_config(self):
        from inpainter.stereocrafter2 import StereoCrafter2Config

        if not isinstance(self.stereocrafter2, dict) or "model_root" not in self.stereocrafter2:
            raise ValueError("StereoCrafter2 requires a stereocrafter2 mapping with model_root.")
        options = dict(self.stereocrafter2)
        options["model_root"] = Path(options["model_root"]).expanduser().resolve()
        return StereoCrafter2Config(**options)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--right-output",
        type=Path,
        help="Optional standalone rectangular right-eye video.",
    )
    parser.add_argument(
        "--release",
        "--config",
        dest="release",
        type=Path,
        required=True,
        help="Immutable production release YAML (aliases: --release, --config).",
    )
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--working-width", type=int, default=1280)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-inpaint", action="store_true")
    parser.add_argument("--keep-work-dir", action="store_true")
    parser.add_argument(
        "--save-stages",
        action="store_true",
        help="Save synchronized stage MP4s in <output_stem>_stages/ and retain raw work artifacts.",
    )
    parser.add_argument(
        "--viewable-output",
        type=Path,
        help=(
            "Optional H.264/AAC Full-SBS MP4 path. By default, a *_Full_SBS.mp4 "
            "file is written beside --output."
        ),
    )
    parser.add_argument(
        "--no-viewable-mp4",
        action="store_true",
        help="Disable the automatic broadly compatible H.264/AAC Full-SBS MP4 export.",
    )
    parser.add_argument("--ffmpeg", type=Path, default=Path("/usr/bin/ffmpeg"))
    parser.add_argument("--ffprobe", type=Path, default=Path("/usr/bin/ffprobe"))
    parser.add_argument(
        "--video-backend",
        choices=("ffmpeg", "pyav"),
        default="ffmpeg",
        help="PyAV exports H.264 MP4 with source audio without a system FFmpeg executable.",
    )
    return parser.parse_args()


def _run(command: Sequence[str]) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(list(command), check=True)


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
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


def _probe(path: Path, ffprobe: Path) -> VideoMetadata:
    result = subprocess.run(
        [
            str(ffprobe),
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,avg_frame_rate",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    stream = json.loads(result.stdout)["streams"][0]
    numerator, denominator = (int(value) for value in stream["avg_frame_rate"].split("/"))
    fps = numerator / denominator
    if fps <= 0:
        raise ValueError("Input video has no valid average frame rate.")
    return VideoMetadata(
        int(stream["width"]),
        int(stream["height"]),
        fps,
        f"{numerator}/{denominator}",
    )


def _work_identity(
    source: Path,
    metadata: VideoMetadata,
    *,
    working_width: int,
    max_frames: int,
    depth_compile: bool = False,
    video_backend: str = "ffmpeg",
    video_depth_identity: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    stat = source.stat()
    identity = {
        "schema_version": "stereo-work-identity-v3",
        "source": {
            "path": str(source.resolve()),
            "size_bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        },
        "source_video": asdict(metadata),
        "decode": {
            "working_width": working_width,
            "max_frames": max_frames,
            **({"backend": "pyav-rgb24-v1"} if video_backend == "pyav" else {}),
        },
        "depth_focal_policy": _DEPTH_FOCAL_POLICY,
        "depth_runtime": {
            "precision": "bfloat16-autocast",
            "compile": depth_compile,
            "pipelined_io": True,
        },
    }
    if video_depth_identity is not None:
        identity["depth_runtime"] = {
            "backend": "metric-video-depth-anything-large",
            "precision": "float16-autocast",
            "installation": dict(video_depth_identity),
            "input_size": 518,
            "spatial_encoder_batch_size": 4,
        }
    return identity


def _claim_work_directory(work_dir: Path, identity: Mapping[str, Any]) -> None:
    identity_path = work_dir / "work_identity.json"
    sequence = work_dir / "sequence"
    if identity_path.is_file():
        existing = json.loads(identity_path.read_text(encoding="utf-8"))
        if existing != identity:
            existing_source = existing.get("source", {}).get("path", "unknown")
            requested_source = identity.get("source", {}).get("path", "unknown")
            raise RuntimeError(
                f"Work directory {work_dir} belongs to {existing_source}, not "
                f"{requested_source}. Use a distinct --work-dir so --resume cannot mix "
                "frames, depth, flow, or inpainting artifacts from different videos."
            )
        return
    if sequence.exists() and any(sequence.iterdir()):
        raise RuntimeError(
            f"Work directory {work_dir} contains legacy artifacts without a source "
            "identity. Use a new --work-dir for this input; existing artifacts were "
            "left untouched."
        )
    _write_json_atomic(identity_path, identity)


def _decode(
    source: Path,
    image_dir: Path,
    metadata: VideoMetadata,
    *,
    working_width: int,
    max_frames: int,
    ffmpeg: Path,
    resume: bool,
) -> None:
    existing = sorted(image_dir.glob("*.png")) if image_dir.exists() else []
    if resume and existing:
        return
    image_dir.mkdir(parents=True, exist_ok=True)
    command = [str(ffmpeg), "-y", "-i", str(source), "-map", "0:v:0"]
    if working_width > 0 and metadata.width > working_width:
        command.extend(("-vf", f"scale={working_width}:-2:flags=lanczos"))
    if max_frames > 0:
        command.extend(("-frames:v", str(max_frames)))
    command.extend(("-start_number", "0", str(image_dir / "%06d.png")))
    _run(command)


def _frame_paths(image_dir: Path) -> list[Path]:
    paths = sorted(image_dir.glob("*.png"))
    if not paths:
        raise FileNotFoundError(f"No decoded frames under {image_dir}.")
    return paths


def _write_intrinsics(sequence: Path, frame_count: int) -> np.ndarray:
    focal_path = sequence / "depthpro" / "mono_focal_locked_px_series.npy"
    focals = np.load(focal_path).astype(np.float64).reshape(-1)
    if len(focals) != frame_count:
        raise ValueError("Depth focal series does not match the decoded frame count.")
    with Image.open(sequence / "image" / "000000.png") as frame:
        width, height = frame.size
    intrinsics = np.zeros((frame_count, 3, 3), dtype=np.float64)
    intrinsics[:, 0, 0] = focals
    intrinsics[:, 1, 1] = focals
    intrinsics[:, 0, 2] = (width - 1) / 2
    intrinsics[:, 1, 2] = (height - 1) / 2
    intrinsics[:, 2, 2] = 1.0
    np.save(sequence / "K.npy", intrinsics)
    return intrinsics


def _load_rgb_frame(path: Path) -> torch.Tensor:
    with Image.open(path) as image:
        array = np.array(image.convert("RGB"), dtype=np.uint8, copy=True)
    return torch.from_numpy(array).permute(2, 0, 1).float().div_(255)


def _detect_shots(
    image_paths: Sequence[Path],
    sequence: Path,
    *,
    threshold: float,
    resume: bool,
) -> list[int]:
    artifact_path = sequence / "shot_boundaries.json"
    if resume and artifact_path.is_file():
        payload = json.loads(artifact_path.read_text(encoding="utf-8"))
        boundaries = [int(value) for value in payload["boundaries"]]
        if boundaries and boundaries[0] == 0 and boundaries[-1] == len(image_paths):
            return boundaries
    boundaries = detect_hard_cut_boundaries(
        (
            _load_rgb_frame(path)
            for path in tqdm(image_paths, desc="Detecting hard cuts", unit="frame")
        ),
        HardCutDetectorConfig(threshold=threshold),
    )
    _write_json_atomic(
        artifact_path,
        {
            "schema_version": "hard-cuts-v1",
            "frame_count": len(image_paths),
            "threshold": threshold,
            "boundaries": boundaries,
        },
    )
    return boundaries


class _DepthProShotSource:
    def __init__(
        self,
        image_paths: Sequence[Path],
        depth_dir: Path,
        *,
        sequence_id: str,
        shot_id: str,
        global_start: int,
        fps: float,
        minimum_depth_m: float,
        maximum_depth_m: float,
    ) -> None:
        if not image_paths:
            raise ValueError("A shot source cannot be empty.")
        self.image_paths = list(image_paths)
        self.depth_dir = depth_dir
        self.sequence_id = sequence_id
        self.shot_id = shot_id
        self.global_start = global_start
        self.fps = fps
        self.minimum_depth_m = minimum_depth_m
        self.maximum_depth_m = maximum_depth_m

    def __len__(self) -> int:
        return len(self.image_paths)

    def load(self, index: int) -> RawRGBDFrame:
        if not 0 <= index < len(self):
            raise IndexError(index)
        global_index = self.global_start + index
        rgb = _load_rgb_frame(self.image_paths[index])
        depth_path = self.depth_dir / f"mono_depth_{global_index:06d}.npy"
        depth_array = np.asarray(np.load(depth_path), dtype=np.float32)
        height, width = rgb.shape[-2:]
        if depth_array.shape != (height, width):
            raise ValueError(
                f"Depth shape {depth_array.shape} does not match RGB shape {(height, width)}: "
                f"{depth_path}"
            )
        depth = torch.from_numpy(np.array(depth_array, copy=True))
        valid = (
            torch.isfinite(depth)
            & (depth >= self.minimum_depth_m)
            & (depth <= self.maximum_depth_m)
        )
        depth = torch.where(valid, depth, torch.zeros_like(depth))
        return RawRGBDFrame(
            frame=FrameKey(
                sequence_id=self.sequence_id,
                shot_id=self.shot_id,
                frame_index=global_index,
                timestamp_s=global_index / self.fps,
                width=width,
                height=height,
            ),
            rgb=rgb,
            depth_m=depth,
            valid=valid,
        )


def _model_config_digest(config: object) -> str:
    payload = json.dumps(asdict(config), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _stabilize_depth(
    sequence: Path,
    release: ReleaseConfig,
    boundaries: Sequence[int],
    *,
    device: torch.device,
    fps: float,
    resume: bool,
) -> tuple[Path, dict[str, Any]]:
    image_paths = _frame_paths(sequence / "image")
    frame_count = len(image_paths)
    if release.temporal_depth_mode == "video-depth-anything":
        from temporal_depth.video_depth_anything import run_metric_video_depth

        depth_dir = sequence / "video_depth_anything"
        report = run_metric_video_depth(
            image_paths,
            list(boundaries),
            fps,
            depth_dir,
            model_root=release.video_depth_model_root,
            device=device,
            resume=resume,
        )
        if release.depth_motion_stabilization:
            from temporal_depth.motion_stabilization import run_motion_stabilization

            refined_dir = sequence / "video_depth_motion"
            refinement = run_motion_stabilization(
                image_paths, depth_dir, list(boundaries), refined_dir, resume=resume
            )
            refinement.pop("resumed", None)  # Cache reuse must not change the render identity.
            return refined_dir, {**report, "motion_refinement": refinement, "flow_processing": True}
        if release.depth_surface_smoothing:
            from temporal_depth.surface_smoothing import run_surface_smoothing

            refined_dir = sequence / "video_depth_surface"
            refinement = run_surface_smoothing(
                depth_dir,
                sequence / "K.npy",
                list(boundaries),
                refined_dir,
                requested_baseline_m=release.baseline_m,
                maximum_angular_parallax_deg=release.maximum_angular_parallax_deg,
                resume=resume,
            )
            refinement.pop("resumed", None)
            return refined_dir, {**report, "surface_refinement": refinement}
        return depth_dir, report
    if release.temporal_depth_mode == "raw-depth":
        raw_depth_dir = sequence / "depthpro"
        missing = next(
            (
                raw_depth_dir / f"mono_depth_{index:06d}.npy"
                for index in range(frame_count)
                if not (raw_depth_dir / f"mono_depth_{index:06d}.npy").is_file()
            ),
            None,
        )
        if missing is not None:
            raise FileNotFoundError(f"Missing raw Depth Pro artifact: {missing}")
        return raw_depth_dir, {
            "schema_version": "raw-depth-run-v1",
            "method": "raw-depth",
            "frame_count": frame_count,
            "shot_boundaries": list(boundaries),
            "source": "framewise-depth-pro",
            "temporal_processing": False,
            "flow_processing": False,
        }

    output_dir = sequence / "stabilized_depth"
    correction_dir = sequence / "stabilizer_correction_confidence"
    support_dir = sequence / "stabilizer_temporal_support"
    manifest_path = sequence / "stabilized_depth_manifest.json"
    for path in (output_dir, correction_dir, support_dir):
        path.mkdir(parents=True, exist_ok=True)
    prior_config = CalibratedTemporalDepthPriorConfig(
        window_size=release.temporal_depth_window_size,
        blend_ratio=release.temporal_depth_blend_ratio,
        minimum_depth_m=release.temporal_depth_minimum_depth_m,
        maximum_depth_m=release.temporal_depth_maximum_depth_m,
        minimum_supporting_neighbors=(release.temporal_depth_minimum_supporting_neighbors),
        maximum_pair_disagreement_log=(release.temporal_depth_maximum_pair_disagreement_log),
        maximum_log_inverse_depth_correction=(release.temporal_depth_maximum_correction_log),
        boundary_threshold_log=release.temporal_depth_boundary_threshold_log,
        boundary_dilation_px=release.temporal_depth_boundary_dilation_px,
    )
    model = None
    if release.temporal_depth_mode == "learned-stabilizer":
        if (
            release.temporal_depth_checkpoint is None
            or release.temporal_depth_checkpoint_sha256 is None
        ):
            raise RuntimeError("Validated learned-stabilizer assets are missing.")
        model, metadata = load_stabilizer_checkpoint(
            release.temporal_depth_checkpoint,
            device=device,
            expected_sha256=release.temporal_depth_checkpoint_sha256,
        )
        minimum_depth_m = model.config.minimum_depth_m
        maximum_depth_m = model.config.maximum_depth_m
        config_digest = _model_config_digest(metadata.model_config)
        provider = ProviderIdentity(
            name="rgbd-temporal-depth-stabilizer",
            version=metadata.schema_version,
            checkpoint_sha256=metadata.sha256,
            config_sha256=config_digest,
        )
        method_identity: dict[str, Any] = {
            "checkpoint_sha256": metadata.sha256,
            "checkpoint_epoch": metadata.epoch,
            "checkpoint_global_step": metadata.global_step,
            "model_config_sha256": config_digest,
        }
    else:
        minimum_depth_m = prior_config.minimum_depth_m
        maximum_depth_m = prior_config.maximum_depth_m
        config_digest = _model_config_digest(prior_config)
        algorithm_digest = hashlib.sha256(
            CALIBRATED_PRIOR_RUNTIME_SCHEMA_VERSION.encode("utf-8")
        ).hexdigest()
        provider = ProviderIdentity(
            name="conservative-bracketing-temporal-depth-prior",
            version=CALIBRATED_PRIOR_RUNTIME_SCHEMA_VERSION,
            checkpoint_sha256=algorithm_digest,
            config_sha256=config_digest,
        )
        method_identity = {
            "prior_runtime_schema": CALIBRATED_PRIOR_RUNTIME_SCHEMA_VERSION,
            "prior_config": asdict(prior_config),
            "prior_config_sha256": config_digest,
        }
    expected_identity = {
        "schema_version": "stabilized-depth-run-v2",
        "method": release.temporal_depth_mode,
        "frame_count": frame_count,
        "shot_boundaries": list(boundaries),
        "flow_weights": release.flow_weights,
        **method_identity,
    }
    if resume and manifest_path.is_file():
        completed = json.loads(manifest_path.read_text(encoding="utf-8"))
        identity_matches = all(
            completed.get(name) == value for name, value in expected_identity.items()
        )
        file_counts_match = (
            len(list(output_dir.glob("*.npy"))) == frame_count
            and len(list(correction_dir.glob("*.npy"))) == frame_count
            and len(list(support_dir.glob("*.npy"))) == frame_count
        )
        if identity_matches and file_counts_match:
            return output_dir, {
                "resumed": True,
                **expected_identity,
                "shots": completed.get("shots", []),
            }

    flow_provider = FrozenBidirectionalRAFT(FrozenRAFTConfig(weights=release.flow_weights))
    shot_reports: list[dict[str, Any]] = []
    progress = tqdm(total=frame_count, desc="Stabilizing metric depth", unit="frame")
    try:
        for shot_number, (start, stop) in enumerate(
            zip(boundaries[:-1], boundaries[1:], strict=True)
        ):
            source = _DepthProShotSource(
                image_paths[start:stop],
                sequence / "depthpro",
                sequence_id=sequence.name,
                shot_id=f"shot-{shot_number:04d}",
                global_start=start,
                fps=fps,
                minimum_depth_m=minimum_depth_m,
                maximum_depth_m=maximum_depth_m,
            )
            if model is None:
                runtime = FullShotTemporalDepthPriorRuntime(
                    flow_provider,
                    output_provider=provider,
                    device=device,
                    prior_config=prior_config,
                )
            else:
                runtime = FullShotTemporalDepthRuntime(
                    model,
                    flow_provider,
                    output_provider=provider,
                )
            for output in runtime.stabilize(source):
                index = output.frame.frame_index
                np.save(
                    output_dir / f"{index:06d}.npy",
                    output.depth_m.numpy().astype(np.float32, copy=False),
                )
                np.save(
                    correction_dir / f"{index:06d}.npy",
                    output.correction_confidence.numpy().astype(np.float32, copy=False),
                )
                np.save(
                    support_dir / f"{index:06d}.npy",
                    output.temporal_support.numpy(),
                )
                progress.update()
            shot_reports.append(
                {
                    "start": start,
                    "stop": stop,
                    "encoded_frames": runtime.stats.encoded_frames,
                    "flow_pairs": runtime.stats.flow_pairs,
                    "maximum_feature_cache_frames": (runtime.stats.maximum_feature_cache_frames),
                    "maximum_flow_cache_pairs": runtime.stats.maximum_flow_cache_pairs,
                }
            )
    finally:
        progress.close()
    report = {
        **expected_identity,
        "shots": shot_reports,
    }
    _write_json_atomic(manifest_path, report)
    return output_dir, report


def _load_video_chunk(paths: Sequence[Path], device: torch.device) -> torch.Tensor:
    arrays = []
    for path in paths:
        with Image.open(path) as image:
            arrays.append(np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0)
    value = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2)
    return value.to(device=device, dtype=torch.float16).unsqueeze(0)


def _load_depth_chunk(
    root: Path,
    indices: Sequence[int],
    device: torch.device,
    *,
    filename_pattern: str = "{index:06d}.npy",
) -> torch.Tensor:
    depth = np.stack(
        [np.load(root / filename_pattern.format(index=index)) for index in indices]
    ).astype(np.float32, copy=False)
    if not np.isfinite(depth).all() or np.any(depth < 0):
        raise ValueError(f"Invalid metric-depth artifact in {root}.")
    return torch.from_numpy(depth).to(device=device, dtype=torch.float32).unsqueeze(0)


def _save_sbs(left: torch.Tensor, right: torch.Tensor, root: Path, start: int) -> None:
    left_u8 = left[0].float().clamp(0, 1).mul(255).byte().cpu().permute(0, 2, 3, 1).numpy()
    right_u8 = right[0].float().clamp(0, 1).mul(255).byte().cpu().permute(0, 2, 3, 1).numpy()
    _save_pngs(
        (
            np.concatenate((left_frame, right_frame), axis=1)
            for left_frame, right_frame in zip(left_u8, right_u8)
        ),
        root,
        start,
    )


def _save_pngs(frames: Iterable[np.ndarray], root: Path, start: int) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for offset, frame in enumerate(frames):
        output_path = root / f"{start + offset:06d}.png"
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w+b",
                dir=root,
                prefix=f".{output_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                temporary_path = Path(handle.name)
                Image.fromarray(frame).save(handle, format="PNG")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_path, output_path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)


def _save_render_conditioning(output, sequence: Path, start: int, count: int) -> None:
    warp = (
        output.warped_right[0, :count]
        .float()
        .clamp(0, 1)
        .mul(255)
        .byte()
        .cpu()
        .permute(0, 2, 3, 1)
        .numpy()
    )
    _save_pngs(warp, sequence / "warped_right", start)
    _save_pngs(
        output.inpaint_mask[0, :count].byte().mul(255).cpu().numpy(),
        sequence / "inpaint_mask",
        start,
    )


def _tile_boundaries(length: int, tile_size: int, overlap: int) -> list[int]:
    """Return the internal tile edges used by overlap-tile inference."""
    tile = min(tile_size, length)
    tile = max(64, tile - tile % 64)
    padded_length = length + max(tile - length, (-length) % 64)
    if padded_length <= tile:
        return []
    stride = tile - overlap
    span = padded_length - tile
    segment_count = math.ceil(span / stride)
    starts = [round(segment * span / segment_count) for segment in range(segment_count + 1)]
    return sorted(
        {
            boundary
            for start in starts
            for boundary in (start, start + tile)
            if 0 < boundary < length
        }
    )


@dataclass
class _MaskedMean:
    total: float = 0.0
    count: int = 0

    def add(self, values: torch.Tensor, mask: torch.Tensor) -> None:
        if values.ndim == mask.ndim + 1:
            mask = mask.unsqueeze(2).expand_as(values)
        if values.shape != mask.shape:
            raise ValueError("Metric values and mask must have matching shapes.")
        selected = values.detach().masked_select(mask)
        if selected.numel() == 0:
            return
        self.total += float(selected.float().sum())
        self.count += selected.numel()

    @property
    def mean(self) -> float:
        return self.total / self.count if self.count else 0.0


def _accumulate_spatial_mask_metrics(
    image: torch.Tensor,
    mask: torch.Tensor,
    generated: _MaskedMean,
    boundary: _MaskedMean,
) -> None:
    values = (image[..., 1:] - image[..., :-1]).abs()
    generated.add(values, mask[..., 1:] & mask[..., :-1])
    boundary.add(values, mask[..., 1:] != mask[..., :-1])
    del values

    values = (image[..., 1:, :] - image[..., :-1, :]).abs()
    generated.add(values, mask[..., 1:, :] & mask[..., :-1, :])
    boundary.add(values, mask[..., 1:, :] != mask[..., :-1, :])
    del values


def _asset_stat_identity(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def _render_stage_identity(
    release: ReleaseConfig,
    *,
    frame_count: int,
    boundaries: Sequence[int],
    stabilized_depth_dir: Path,
    temporal_depth_report: Mapping[str, Any],
    fps: float,
    skip_inpaint: bool,
    depth_filename_pattern: str = "{index:06d}.npy",
) -> dict[str, Any]:
    completion_mode = "warp-only" if skip_inpaint else "M2SVid"
    temporal_depth_identity = {
        name: value
        for name, value in temporal_depth_report.items()
        if name not in {"resumed", "shots"}
    }
    identity: dict[str, Any] = {
        "schema_version": "stereo-render-stage-v7",
        "frame_count": frame_count,
        "shot_boundaries": list(boundaries),
        "stabilized_depth_dir": str(stabilized_depth_dir.resolve()),
        "temporal_depth": temporal_depth_identity,
        "completion_mode": completion_mode,
        "right_composition_mode": release.right_composition_mode,
        "baseline_m": release.baseline_m,
        "maximum_angular_parallax_deg": release.maximum_angular_parallax_deg,
        "renderer_confidence_threshold": release.renderer_confidence_threshold,
        "renderer_uncertainty_band_px": release.renderer_uncertainty_band_px,
        "renderer_mask_dilation_px": release.renderer_mask_dilation_px,
        "inpainter_tile_size": release.inpainter_tile_size,
        "inpainter_tile_overlap": release.inpainter_tile_overlap,
        "inpainter_temporal_overlap": release.inpainter_temporal_overlap,
        "inpainter_noise_policy": "global-frame-spatial-v1",
        "inpainter_blend_policy": "raised-cosine-halo-v1",
    }
    if depth_filename_pattern != "{index:06d}.npy":
        identity["depth_filename_pattern"] = depth_filename_pattern
    if not skip_inpaint:
        identity["inpainter_fps_condition"] = fps
        identity["inpainter_checkpoint"] = _asset_stat_identity(release.inpainter_checkpoint)
        identity["open_clip_checkpoint"] = _asset_stat_identity(release.open_clip_checkpoint)
        if release.geometry_adapter_checkpoint is not None:
            identity["geometry_adapter_checkpoint"] = _asset_stat_identity(
                release.geometry_adapter_checkpoint
            )
            identity["geometry_adapter_checkpoint_sha256"] = (
                release.geometry_adapter_checkpoint_sha256
            )
    return identity


def _render_and_inpaint(
    sequence: Path,
    release: ReleaseConfig,
    boundaries: Sequence[int],
    stabilized_depth_dir: Path,
    *,
    temporal_depth_report: Mapping[str, Any],
    fps: float,
    device: torch.device,
    skip_inpaint: bool,
    resume: bool,
    depth_filename_pattern: str = "{index:06d}.npy",
    save_stages: bool = False,
    conditioning_only: bool = False,
) -> tuple[Path, dict[str, Any]]:
    if conditioning_only and not (skip_inpaint and save_stages):
        raise ValueError("Conditioning-only rendering requires skip_inpaint and save_stages.")
    if release.inpainter_backend == "stereocrafter2" and not skip_inpaint:
        from inpainter.stereocrafter2 import run_inpainting

        _, render_report = _render_and_inpaint(
            sequence,
            release,
            boundaries,
            stabilized_depth_dir,
            temporal_depth_report=temporal_depth_report,
            fps=fps,
            device=device,
            skip_inpaint=True,
            resume=resume,
            depth_filename_pattern=depth_filename_pattern,
            save_stages=True,
            conditioning_only=True,
        )
        torch.cuda.empty_cache()
        stereo, completion_report = run_inpainting(
            sequence,
            release.stereocrafter2_config(),
            list(boundaries),
            fps=fps,
            device=str(device),
            resume=resume,
        )
        return stereo, {
            **completion_report,
            "inpainter": "StereoCrafter2",
            "shot_baselines": render_report["shot_baselines"],
            "maximum_angular_parallax_deg": release.maximum_angular_parallax_deg,
            "renderer_confidence_threshold": release.renderer_confidence_threshold,
            "renderer_uncertainty_band_px": release.renderer_uncertainty_band_px,
            "renderer_mask_dilation_px": release.renderer_mask_dilation_px,
            "stereo_conditioning": render_report,
        }
    if release.inpainter_backend == "depthdirector" and not skip_inpaint:
        from inpainter.depthdirector import render_and_complete

        return render_and_complete(
            sequence,
            stabilized_depth_dir,
            depth_filename_pattern,
            list(boundaries),
            release.depthdirector_config(),
            baseline_m=release.baseline_m,
            maximum_angle_deg=release.maximum_angular_parallax_deg,
            mask_config=InpaintMaskConfig(
                confidence_threshold=release.renderer_confidence_threshold,
                edge_uncertainty_radius_px=release.renderer_uncertainty_band_px,
                dilation_px=release.renderer_mask_dilation_px,
            ),
            device=device,
            fps=fps,
            resume=resume,
        )
    image_paths = _frame_paths(sequence / "image")
    output_dir = sequence / ("warped_right" if conditioning_only else "stereo_frames")
    stage_report_path = sequence / (
        "stereo_conditioning_report.json" if conditioning_only else "stereo_render_report.json"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    stage_identity = _render_stage_identity(
        release,
        frame_count=len(image_paths),
        boundaries=boundaries,
        stabilized_depth_dir=stabilized_depth_dir,
        temporal_depth_report=temporal_depth_report,
        fps=fps,
        skip_inpaint=skip_inpaint,
        depth_filename_pattern=depth_filename_pattern,
    )
    if conditioning_only:
        from inpainter.stereocrafter2 import file_sha256

        stage_identity["conditioning_only"] = True
        stage_identity["inputs_sha256"] = {
            "intrinsics": file_sha256(sequence / "K.npy"),
            "rgb": [file_sha256(path) for path in image_paths],
            "depth": [
                file_sha256(stabilized_depth_dir / depth_filename_pattern.format(index=index))
                for index in range(len(image_paths))
            ],
        }
    required_frame_dirs = [output_dir]
    if save_stages:
        required_frame_dirs.extend([sequence / "warped_right", sequence / "inpaint_mask"])
    if (
        resume
        and all(
            [p.name for p in sorted(directory.glob("*.png"))] == [p.name for p in image_paths]
            for directory in required_frame_dirs
        )
        and stage_report_path.is_file()
    ):
        completed = json.loads(stage_report_path.read_text(encoding="utf-8"))
        if completed.get("stage_identity") == stage_identity and (
            not save_stages or completed.get("saved_render_stages") is True
        ):
            if not conditioning_only or (
                len(completed.get("conditioning_sha256", {})) == 2 * len(image_paths)
                and all(
                    file_sha256(sequence / path) == digest
                    for path, digest in completed["conditioning_sha256"].items()
                )
            ):
                return output_dir, {**completed, "resumed": True}
    stage_report_path.unlink(missing_ok=True)
    renderer = RectilinearStereoRenderer(RectilinearStereoRendererConfig()).to(device)
    completion_progress: Any | None = None
    progress_context: dict[str, str] = {}
    if skip_inpaint:

        class _WarpOnly:
            def __call__(self, conditioning):
                return conditioning.warped_right

        inpainter = _WarpOnly()
    else:

        def update_completion_progress(
            event: str,
            tile_index: int,
            tile_count: int,
            requires_generation: bool,
        ) -> None:
            if completion_progress is None:
                return
            completion_progress.set_postfix(
                progress_context,
                tile=f"{tile_index}/{tile_count}",
                work="generate" if requires_generation else "copy",
                peak_vram=(
                    f"{torch.cuda.max_memory_allocated(device) / (1024**3):.1f} GiB"
                    if device.type == "cuda"
                    else "n/a"
                ),
                refresh=event == "start",
            )
            if event == "complete":
                completion_progress.update()

        print(f"Initializing M2SVid model (fps conditioning: {fps:g})...", flush=True)
        setup_started_at = time.perf_counter()
        inpainter = M2SVideoInpainter(
            M2SVideoConfig(
                checkpoint=release.inpainter_checkpoint,
                open_clip_checkpoint=release.open_clip_checkpoint,
                geometry_adapter_checkpoint=release.geometry_adapter_checkpoint,
                geometry_adapter_checkpoint_sha256=(release.geometry_adapter_checkpoint_sha256),
                device=str(device),
                fps_condition=fps,
                tile_size=release.inpainter_tile_size,
                tile_overlap=release.inpainter_tile_overlap,
                temporal_overlap=release.inpainter_temporal_overlap,
                generate_all_tiles=release.right_composition_mode == "generated-full",
            ),
            eager=True,
            progress_callback=update_completion_progress,
        )
        print(
            f"M2SVid model initialized in {time.perf_counter() - setup_started_at:.2f}s.",
            flush=True,
        )
    pipeline = StereoVideoPipeline(
        renderer,
        inpainter,
        InpaintMaskConfig(
            confidence_threshold=release.renderer_confidence_threshold,
            edge_uncertainty_radius_px=release.renderer_uncertainty_band_px,
            dilation_px=release.renderer_mask_dilation_px,
        ),
        composition_mode=release.right_composition_mode,
    ).to(device)
    intrinsics = np.load(sequence / "K.npy").astype(np.float32)
    baseline_selector = AngularParallaxBaselineSelector(
        AngularParallaxConfig(
            maximum_angle_rad=np.deg2rad(release.maximum_angular_parallax_deg),
            sample_stride=8,
        )
    )
    baseline_reports: list[dict[str, float | int]] = []
    known_max_error = 0.0
    mask_fractions: list[float] = []
    temporal_right: list[float] = []
    temporal_left: list[float] = []
    disocclusion_fractions: list[float] = []
    collision_fractions: list[float] = []
    edge_uncertainty_fractions: list[float] = []
    selected_edge_uncertainty_fractions: list[float] = []
    seam_gradients: list[float] = []
    image_gradients: list[float] = []
    generated_temporal_right = _MaskedMean()
    generated_temporal_left = _MaskedMean()
    generated_spatial_right = _MaskedMean()
    generated_spatial_left = _MaskedMean()
    edit_boundary_right = _MaskedMean()
    edit_boundary_left = _MaskedMean()
    generated_temporal_pair_pixels = 0
    temporal_pair_pixels = 0
    shot_ranges = list(zip(boundaries[:-1], boundaries[1:]))
    if skip_inpaint:
        completion_progress = tqdm(
            total=len(image_paths),
            desc="Rendering right eye",
            unit="frame",
        )
    else:
        with Image.open(image_paths[0]) as first_image:
            frame_width, frame_height = first_image.size
        window_count = sum(
            len(
                temporal_window_starts(
                    shot_stop - shot_start,
                    25,
                    release.inpainter_temporal_overlap,
                )
            )
            for shot_start, shot_stop in shot_ranges
        )
        completion_progress = tqdm(
            total=window_count * inpainter.spatial_tile_count(frame_height, frame_width),
            desc="M2SVid completion",
            unit="tile",
        )
    for shot_index, (shot_start, shot_stop) in enumerate(shot_ranges):
        shot_length = shot_stop - shot_start
        frame_stride = max(1, (shot_length + 31) // 32)
        sample_indices = list(range(shot_start, shot_stop, frame_stride))
        sampled_depth = _load_depth_chunk(
            stabilized_depth_dir,
            sample_indices,
            device,
            filename_pattern=depth_filename_pattern,
        )[0].float()
        sampled_intrinsics = torch.from_numpy(intrinsics[sample_indices]).to(
            device=device, dtype=torch.float32
        )
        selection = baseline_selector.select(
            sampled_depth,
            sampled_intrinsics,
            release.baseline_m,
        )
        transform = baseline_selector.right_from_left(
            selection.selected_baseline_m,
            device=device,
            dtype=torch.float32,
        )
        baseline_reports.append(
            {
                "shot_start": shot_start,
                "shot_stop": shot_stop,
                "selected_baseline_m": selection.selected_baseline_m,
                "requested_parallax_deg": float(np.rad2deg(selection.requested_parallax_rad)),
                "selected_parallax_deg": float(np.rad2deg(selection.selected_parallax_rad)),
                "valid_samples": selection.valid_samples,
            }
        )
        del sampled_depth, sampled_intrinsics
        starts = [
            shot_start + offset
            for offset in temporal_window_starts(
                shot_length,
                25,
                release.inpainter_temporal_overlap,
            )
        ]
        if conditioning_only:
            starts = list(range(shot_start, shot_stop, 4))
        pending_right: torch.Tensor | None = None
        pending_mask: torch.Tensor | None = None
        pending_start: int | None = None
        previous_emitted_right: torch.Tensor | None = None
        previous_emitted_left: torch.Tensor | None = None
        previous_emitted_mask: torch.Tensor | None = None
        for window_index, start in enumerate(starts):
            stop = min(start + (4 if conditioning_only else 25), shot_stop)
            progress_context.clear()
            progress_context.update(
                {
                    "shot": f"{shot_index + 1}/{len(shot_ranges)}",
                    "window": f"{window_index + 1}/{len(starts)}",
                    "frames": f"{start}-{stop - 1}",
                }
            )
            completion_progress.set_postfix(progress_context, refresh=True)
            indices = list(range(start, stop))
            left = _load_video_chunk(image_paths[start:stop], device)
            depth = _load_depth_chunk(
                stabilized_depth_dir,
                indices,
                device,
                filename_pattern=depth_filename_pattern,
            )
            K = torch.from_numpy(intrinsics[start:stop]).to(device=device, dtype=torch.float32)
            with torch.inference_mode():
                output = pipeline(
                    left,
                    depth,
                    K.unsqueeze(0),
                    K.unsqueeze(0),
                    transform,
                    frame_indices=torch.tensor(
                        indices,
                        device=device,
                        dtype=torch.int64,
                    ).unsqueeze(0),
                )
            if conditioning_only:
                _save_render_conditioning(output, sequence, start, stop - start)
                completion_progress.update(stop - start)
                del left, depth, K, output
                continue
            right = output.right
            composition_mask = (
                torch.ones_like(output.inpaint_mask)
                if release.right_composition_mode == "generated-full"
                else output.inpaint_mask
            )
            if pending_right is not None:
                if pending_mask is None or pending_start != start:
                    raise RuntimeError("Temporal overlap state is inconsistent.")
                overlap = pending_right.shape[1]
                if overlap <= 0 or overlap > right.shape[1]:
                    raise RuntimeError("Temporal overlap has an invalid length.")
                prefix = blend_temporal_overlap(
                    pending_right,
                    right[:, :overlap],
                    pending_mask,
                    composition_mask[:, :overlap],
                )
                right = torch.cat((prefix, right[:, overlap:]), dim=1)
            next_start = starts[window_index + 1] if window_index + 1 < len(starts) else stop
            emit_count = next_start - start
            if not 0 < emit_count <= right.shape[1]:
                raise RuntimeError("Temporal window schedule produced an invalid output span.")
            known = ~output.inpaint_mask
            if known.any():
                error = (output.right - output.warped_right).abs().masked_select(known.unsqueeze(2))
                known_max_error = max(known_max_error, float(error.max()))
                mask_fractions.append(float(output.inpaint_mask.float().mean()))
                disocclusion_fractions.append(float(output.render.disocclusion.float().mean()))
                collision_fractions.append(float(output.render.collision.float().mean()))
                edge_uncertainty_fractions.append(
                    float(output.render.edge_uncertainty.float().mean())
                )
                selected_edge_uncertainty_fractions.append(
                    float(
                        (
                            output.inpaint_mask
                            & output.render.edge_uncertainty.reshape_as(output.inpaint_mask)
                            & ~output.render.disocclusion.reshape_as(output.inpaint_mask)
                        )
                        .float()
                        .mean()
                    )
                )
                del error
            del known
            if right.shape[1] > 1:
                temporal_right.append(float((right[:, 1:] - right[:, :-1]).abs().mean()))
                temporal_left.append(float((output.left[:, 1:] - output.left[:, :-1]).abs().mean()))
            emitted_right = right[:, :emit_count]
            emitted_left = output.left[:, :emit_count]
            emitted_mask = output.inpaint_mask[:, :emit_count]
            if previous_emitted_right is not None:
                if previous_emitted_left is None or previous_emitted_mask is None:
                    raise RuntimeError("Generated-region metric state is inconsistent.")
                pair_mask = previous_emitted_mask & emitted_mask[:, :1]
                metric_values = (emitted_right[:, :1] - previous_emitted_right).abs()
                generated_temporal_right.add(metric_values, pair_mask)
                del metric_values
                metric_values = (emitted_left[:, :1] - previous_emitted_left).abs()
                generated_temporal_left.add(metric_values, pair_mask)
                del metric_values
                generated_temporal_pair_pixels += int(pair_mask.sum())
                temporal_pair_pixels += pair_mask.numel()
                del pair_mask
            if emit_count > 1:
                pair_mask = emitted_mask[:, 1:] & emitted_mask[:, :-1]
                metric_values = (emitted_right[:, 1:] - emitted_right[:, :-1]).abs()
                generated_temporal_right.add(metric_values, pair_mask)
                del metric_values
                metric_values = (emitted_left[:, 1:] - emitted_left[:, :-1]).abs()
                generated_temporal_left.add(metric_values, pair_mask)
                del metric_values
                generated_temporal_pair_pixels += int(pair_mask.sum())
                temporal_pair_pixels += pair_mask.numel()
                del pair_mask
            previous_emitted_right = emitted_right[:, -1:].detach().clone()
            previous_emitted_left = emitted_left[:, -1:].detach().clone()
            previous_emitted_mask = emitted_mask[:, -1:].detach().clone()

            _accumulate_spatial_mask_metrics(
                emitted_right,
                emitted_mask,
                generated_spatial_right,
                edit_boundary_right,
            )
            _accumulate_spatial_mask_metrics(
                emitted_left,
                emitted_mask,
                generated_spatial_left,
                edit_boundary_left,
            )
            gradient = (right[..., 1:] - right[..., :-1]).abs()
            image_gradients.append(float(gradient.mean()))
            for boundary in _tile_boundaries(
                right.shape[-1],
                release.inpainter_tile_size,
                release.inpainter_tile_overlap,
            ):
                seam_gradients.append(float(gradient[..., boundary - 1].mean()))
            del gradient
            gradient = (right[..., 1:, :] - right[..., :-1, :]).abs()
            image_gradients.append(float(gradient.mean()))
            for boundary in _tile_boundaries(
                right.shape[-2],
                release.inpainter_tile_size,
                release.inpainter_tile_overlap,
            ):
                seam_gradients.append(float(gradient[..., boundary - 1, :].mean()))
            del gradient
            _save_sbs(
                emitted_left,
                emitted_right,
                output_dir,
                start,
            )
            if save_stages:
                _save_render_conditioning(output, sequence, start, emit_count)
            pending_right = right[:, emit_count:].detach().clone()
            pending_mask = composition_mask[:, emit_count:].detach().clone()
            pending_start = next_start
            if skip_inpaint:
                completion_progress.update(emit_count)
            del emitted_left, emitted_mask, emitted_right
            del composition_mask, left, depth, K, output, right
            torch.cuda.empty_cache()
        if not conditioning_only and (pending_right is None or pending_right.shape[1] != 0):
            raise RuntimeError("Temporal overlap left un-emitted frames.")
    completion_progress.close()
    if conditioning_only:
        report = {
            "stage_identity": stage_identity,
            "saved_render_stages": True,
            "shot_baselines": baseline_reports,
            "conditioning_sha256": {
                str(path.relative_to(sequence)): file_sha256(path)
                for folder in ("warped_right", "inpaint_mask")
                for path in sorted((sequence / folder).glob("*.png"))
            },
        }
        _write_json_atomic(stage_report_path, report)
        return output_dir, report
    report = {
        "stage_identity": stage_identity,
        "saved_render_stages": save_stages,
        "source_supported_max_absolute_change": known_max_error,
        "known_pixel_max_absolute_error": (
            known_max_error if release.right_composition_mode == "masked-exact" else None
        ),
        "known_pixel_preservation_enforced": release.right_composition_mode == "masked-exact",
        "mean_inpaint_mask_fraction": float(np.mean(mask_fractions)),
        "mean_disocclusion_fraction": float(np.mean(disocclusion_fractions)),
        "mean_collision_fraction": float(np.mean(collision_fractions)),
        "mean_edge_uncertainty_fraction": float(np.mean(edge_uncertainty_fractions)),
        "mean_selected_edge_uncertainty_fraction": float(
            np.mean(selected_edge_uncertainty_fractions)
        ),
        "temporal_l1_right": float(np.mean(temporal_right)) if temporal_right else 0.0,
        "temporal_l1_left": float(np.mean(temporal_left)) if temporal_left else 0.0,
        "temporal_l1_right_to_left_ratio": (
            float(np.mean(temporal_right)) / max(float(np.mean(temporal_left)), 1e-8)
            if temporal_right
            else 0.0
        ),
        "generated_region_temporal_l1_right": generated_temporal_right.mean,
        "generated_region_temporal_l1_left": generated_temporal_left.mean,
        "generated_region_temporal_l1_right_to_left_ratio": (
            generated_temporal_right.mean / max(generated_temporal_left.mean, 1e-8)
            if generated_temporal_right.count
            else 0.0
        ),
        "generated_region_temporal_pair_fraction": (
            generated_temporal_pair_pixels / temporal_pair_pixels if temporal_pair_pixels else 0.0
        ),
        "generated_region_spatial_gradient_l1_right": generated_spatial_right.mean,
        "generated_region_spatial_gradient_l1_left": generated_spatial_left.mean,
        "generated_region_spatial_gradient_right_to_left_ratio": (
            generated_spatial_right.mean / max(generated_spatial_left.mean, 1e-8)
            if generated_spatial_right.count
            else 0.0
        ),
        "edit_boundary_gradient_l1_right": edit_boundary_right.mean,
        "edit_boundary_gradient_l1_left": edit_boundary_left.mean,
        "edit_boundary_gradient_right_to_left_ratio": (
            edit_boundary_right.mean / max(edit_boundary_left.mean, 1e-8)
            if edit_boundary_right.count
            else 0.0
        ),
        "tile_seam_gradient_ratio": (
            float(np.mean(seam_gradients)) / max(float(np.mean(image_gradients)), 1e-8)
            if seam_gradients
            else 0.0
        ),
        "maximum_angular_parallax_deg": release.maximum_angular_parallax_deg,
        "shot_baselines": baseline_reports,
        "inpainter": "warp-only" if skip_inpaint else "M2SVid",
        "inpainter_fps_condition": None if skip_inpaint else fps,
        "right_composition_mode": release.right_composition_mode,
        "inpainter_temporal_overlap": release.inpainter_temporal_overlap,
        "inpainter_noise_policy": "global-frame-spatial-v1",
        "inpainter_blend_policy": "raised-cosine-halo-v1",
        "geometry_adapter": (
            inpainter.geometry_adapter_metadata
            if isinstance(inpainter, M2SVideoInpainter)
            else None
        ),
        "renderer_confidence_threshold": release.renderer_confidence_threshold,
        "renderer_uncertainty_band_px": release.renderer_uncertainty_band_px,
        "renderer_mask_dilation_px": release.renderer_mask_dilation_px,
    }
    if release.right_composition_mode == "masked-exact" and known_max_error != 0.0:
        raise RuntimeError("Known-pixel preservation invariant was violated.")
    _write_json_atomic(stage_report_path, report)
    return output_dir, report


def _encode_video(
    frames: Path,
    source: Path,
    output: Path,
    metadata: VideoMetadata,
    ffmpeg: Path,
    *,
    video_filter: str | None = None,
    stereo_mode: str,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    frame_count = len(_frame_paths(frames))
    duration_s = frame_count / metadata.fps
    command = [
        str(ffmpeg),
        "-y",
        "-thread_queue_size",
        "512",
        "-framerate",
        metadata.frame_rate,
        "-start_number",
        "0",
        "-i",
        str(frames / "%06d.png"),
        "-i",
        str(source),
        "-map",
        "0:v:0",
        "-map",
        "1:a?",
        "-map_metadata",
        "1",
    ]
    if video_filter is not None:
        command.extend(("-vf", video_filter))
    command.extend(
        (
            "-frames:v",
            str(frame_count),
            "-t",
            f"{duration_s:.9f}",
            "-c:v",
            "hevc_nvenc",
            "-preset",
            "p6",
            "-tune",
            "hq",
            "-rc",
            "vbr",
            "-cq",
            "18",
            "-pix_fmt",
            "p010le",
            "-c:a",
            "copy",
            "-metadata:s:v:0",
            f"stereo_mode={stereo_mode}",
            str(output),
        )
    )
    _run(command)


def _encode_outputs(
    frames: Path,
    source: Path,
    stereo_output: Path,
    right_output: Path | None,
    metadata: VideoMetadata,
    ffmpeg: Path,
) -> None:
    _encode_video(
        frames,
        source,
        stereo_output,
        metadata,
        ffmpeg,
        stereo_mode="left_right",
    )
    if right_output is not None:
        _encode_video(
            frames,
            source,
            right_output,
            metadata,
            ffmpeg,
            video_filter="crop=iw/2:ih:iw/2:0",
            stereo_mode="mono",
        )


def _default_viewable_output(stereo_output: Path) -> Path:
    stem = stereo_output.stem
    if stem.lower().endswith("_sbs"):
        stem = stem[:-4]
    return stereo_output.with_name(f"{stem}_Full_SBS.mp4")


def _encode_viewable_sbs(
    frames: Path,
    source: Path,
    output: Path,
    metadata: VideoMetadata,
    ffmpeg: Path,
) -> None:
    """Encode a broadly playable Full-SBS MP4 from final composed frames."""
    output.parent.mkdir(parents=True, exist_ok=True)
    frame_count = len(_frame_paths(frames))
    duration_s = frame_count / metadata.fps
    _run(
        [
            str(ffmpeg),
            "-y",
            "-thread_queue_size",
            "512",
            "-framerate",
            metadata.frame_rate,
            "-start_number",
            "0",
            "-i",
            str(frames / "%06d.png"),
            "-i",
            str(source),
            "-map",
            "0:v:0",
            "-map",
            "1:a?",
            "-map_metadata",
            "1",
            "-frames:v",
            str(frame_count),
            "-t",
            f"{duration_s:.9f}",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            "-metadata:s:v:0",
            "stereo_mode=left_right",
            str(output),
        ]
    )


def main() -> None:
    args = _parse_args()
    if not args.input.exists():
        raise FileNotFoundError(args.input)
    if args.max_frames < 0 or args.working_width < 0:
        raise ValueError("--max-frames and --working-width must be non-negative.")
    if args.right_output is not None and args.right_output.resolve() == args.output.resolve():
        raise ValueError("--right-output must differ from --output.")
    viewable_output = (
        None
        if args.no_viewable_mp4
        else (
            args.viewable_output
            or (None if args.video_backend == "pyav" else _default_viewable_output(args.output))
        )
    )
    if args.no_viewable_mp4 and args.viewable_output is not None:
        raise ValueError("--viewable-output and --no-viewable-mp4 cannot be used together.")
    if viewable_output is not None:
        reserved_outputs = {args.output.resolve()}
        if args.right_output is not None:
            reserved_outputs.add(args.right_output.resolve())
        if viewable_output.resolve() in reserved_outputs:
            raise ValueError("The viewable MP4 path must differ from --output and --right-output.")
    if args.video_backend == "ffmpeg" and (not args.ffmpeg.exists() or not args.ffprobe.exists()):
        raise FileNotFoundError("The configured ffmpeg/ffprobe binaries do not exist.")
    if args.video_backend == "pyav" and any(
        path is not None and path.suffix.lower() != ".mp4"
        for path in (args.output, args.right_output, viewable_output)
    ):
        raise ValueError("The PyAV backend requires .mp4 output paths.")
    release = ReleaseConfig.load(args.release.resolve())
    release.validate_assets(require_inpainter=not args.skip_inpaint)
    video_depth_identity = None
    if release.temporal_depth_mode == "video-depth-anything":
        from temporal_depth.video_depth_anything import load_installation

        video_depth_identity = load_installation(release.video_depth_model_root)
    if not torch.cuda.is_available():
        raise RuntimeError("The production stereo pipeline requires CUDA.")
    device = torch.device(f"cuda:{args.gpu_id}")
    stages_dir = args.output.parent / f"{args.output.stem}_stages" if args.save_stages else None
    work_dir = args.work_dir or (
        stages_dir / "raw" if stages_dir else args.output.parent / f".{args.output.stem}.work"
    )
    if stages_dir is not None:
        reserved_paths = {
            stages_dir / f"{name}.mp4"
            for name in ("left", "left_depth", "right_warp", "inpaint_mask", "right_inpainted")
        }
        if args.input.resolve() in {p.resolve() for p in reserved_paths}:
            raise ValueError("Input video must not be one of the stage export paths.")
        if (
            stages_dir.exists()
            and any(stages_dir.iterdir())
            and not (work_dir / "work_identity.json").is_file()
        ):
            raise FileExistsError(f"Stage directory already contains unrelated files: {stages_dir}")
    metadata = (
        probe_video(args.input)
        if args.video_backend == "pyav"
        else _probe(args.input, args.ffprobe)
    )
    work_dir.mkdir(parents=True, exist_ok=True)
    _claim_work_directory(
        work_dir,
        _work_identity(
            args.input,
            metadata,
            working_width=args.working_width,
            max_frames=args.max_frames,
            depth_compile=release.depth_compile,
            video_backend=args.video_backend,
            video_depth_identity=video_depth_identity,
        ),
    )
    sequence = work_dir / "sequence"
    sequence.mkdir(parents=True, exist_ok=True)

    decoder = decode_video if args.video_backend == "pyav" else _decode
    decoder(
        args.input,
        sequence / "image",
        metadata,
        working_width=args.working_width,
        max_frames=args.max_frames,
        resume=args.resume,
        **({} if args.video_backend == "pyav" else {"ffmpeg": args.ffmpeg}),
    )
    frames = _frame_paths(sequence / "image")
    depth_sentinel = sequence / "depthpro" / f"mono_depth_{len(frames) - 1:06d}.npy"
    if video_depth_identity is not None:
        depth_sentinel = sequence / "depthpro" / "mono_focal_calibration.json"
    focal_series = sequence / "depthpro" / "mono_focal_locked_px_series.npy"
    if not (args.resume and depth_sentinel.exists() and focal_series.exists()):
        depth_command = [
            sys.executable,
            "scripts/temporal_depth/precompute_depthpro.py",
            "--rgb-dir",
            str(sequence / "image"),
            "--out-dir",
            str(sequence / "depthpro"),
            "--format",
            "npy",
            "--save-invdepth",
            "--auto-focal",
            "--focal-lock-mode",
            str(_DEPTH_FOCAL_POLICY["lock_mode"]),
            "--focal-calibration-samples",
            str(_DEPTH_FOCAL_POLICY["calibration_samples"]),
            "--focal-clip-min-ratio",
            str(_DEPTH_FOCAL_POLICY["minimum_focal_width_ratio"]),
            "--focal-clip-max-ratio",
            str(_DEPTH_FOCAL_POLICY["maximum_focal_width_ratio"]),
            "--gpu-id",
            str(args.gpu_id),
            "--precision",
            "auto",
        ]
        if release.depth_compile:
            depth_command.append("--compile")
        if video_depth_identity is not None:
            depth_command.append("--focal-only")
        _run(depth_command)
    _write_intrinsics(sequence, len(frames))
    boundaries = _detect_shots(
        frames,
        sequence,
        threshold=release.shot_cut_threshold,
        resume=args.resume,
    )
    stabilized_depth_dir, temporal_depth_report = _stabilize_depth(
        sequence,
        release,
        boundaries,
        device=device,
        fps=metadata.fps,
        resume=args.resume,
    )
    depth_filename_pattern = (
        "mono_depth_{index:06d}.npy"
        if release.temporal_depth_mode == "raw-depth"
        else "{index:06d}.npy"
    )
    stereo_frames, report = _render_and_inpaint(
        sequence,
        release,
        boundaries,
        stabilized_depth_dir,
        temporal_depth_report=temporal_depth_report,
        fps=metadata.fps,
        device=device,
        skip_inpaint=args.skip_inpaint,
        resume=args.resume,
        depth_filename_pattern=depth_filename_pattern,
        save_stages=args.save_stages,
    )
    if args.video_backend == "pyav":
        encode_sbs(stereo_frames, args.input, args.output, metadata)
        if args.right_output is not None:
            encode_sbs(stereo_frames, args.input, args.right_output, metadata, right_only=True)
    else:
        _encode_outputs(
            stereo_frames,
            args.input,
            args.output,
            args.right_output,
            metadata,
            args.ffmpeg,
        )
    if viewable_output is not None:
        encoder = encode_sbs if args.video_backend == "pyav" else _encode_viewable_sbs
        encoder(
            stereo_frames,
            args.input,
            viewable_output,
            metadata,
            **({} if args.video_backend == "pyav" else {"ffmpeg": args.ffmpeg}),
        )
    if stages_dir is not None:
        report["stage_exports"] = export_stages(
            sequence,
            stabilized_depth_dir,
            depth_filename_pattern,
            args.input,
            args.output,
            stages_dir,
            metadata,
            len(frames),
        )
    depth_performance_path = sequence / "depthpro" / "mono_performance.json"
    depth_performance = (
        json.loads(depth_performance_path.read_text(encoding="utf-8"))
        if depth_performance_path.is_file()
        else None
    )
    report.update(
        {
            "input": str(args.input),
            "output": str(args.output),
            "right_output": str(args.right_output) if args.right_output is not None else None,
            "viewable_output": (str(viewable_output) if viewable_output is not None else None),
            "frame_count": len(frames),
            "shot_boundaries": boundaries,
            "fps": metadata.fps,
            "video_backend": args.video_backend,
            "depth_pro_performance": depth_performance,
            "temporal_depth": temporal_depth_report,
        }
    )
    report_path = args.output.with_suffix(".report.json")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not args.keep_work_dir and not args.save_stages:
        shutil.rmtree(work_dir)
    print(f"Stereo video: {args.output}")
    if args.right_output is not None:
        print(f"Right-eye video: {args.right_output}")
    if viewable_output is not None:
        print(f"Viewable Full-SBS MP4: {viewable_output}")
    print(f"Validation report: {report_path}")
    if stages_dir is not None:
        print(f"Stage videos and manifest: {stages_dir}\nRetained raw artifacts: {work_dir}")


if __name__ == "__main__":
    main()
