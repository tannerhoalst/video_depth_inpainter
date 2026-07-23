#!/usr/bin/env python3
"""Run the production 2D-to-stereo video pipeline as resumable stages."""

from __future__ import annotations

import argparse
import inspect
import json
import shutil
import subprocess
import sys
from dataclasses import MISSING, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import yaml
from inpainter import (
    InpaintMaskConfig,
    M2SVideoConfig,
    M2SVideoInpainter,
    StereoVideoPipeline,
    blend_temporal_overlap,
    temporal_window_starts,
)
from PIL import Image
from refiner_ssm.data import SSMSequence
from refiner_ssm.precompute_inputs import PrecomputeSSMInputsConfig, precompute_sequence
from refiner_ssm.runtime import SSMRuntimeConfig, refine_sequence
from refiner_ssm.training import build_inputs_from_batch
from refiner_ssm.uncertainty import refined_depth_confidence

from refiner_ssm import SSMClipDataset, SSMClipDatasetConfig, SSMRefiner, SSMRefinerConfig
from warping import (
    AngularParallaxBaselineSelector,
    AngularParallaxConfig,
    RectilinearStereoRenderer,
    RectilinearStereoRendererConfig,
)


@dataclass(frozen=True)
class ReleaseConfig:
    geometry_config: Path
    geometry_artifact_id: str
    confidence_checkpoint: Path
    confidence_calibration: Path
    confidence_m_scale: float
    confidence_u_scale: float
    refiner_checkpoint: Path
    inpainter_checkpoint: Path
    open_clip_checkpoint: Path
    baseline_m: float = 0.065
    maximum_angular_parallax_deg: float = 2.0
    inpainter_tile_size: int = 512
    inpainter_tile_overlap: int = 64
    inpainter_temporal_overlap: int = 5
    refiner_window: int = 128
    refiner_overlap: int = 32
    refined_confidence_threshold: float = 0.05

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
            "geometry_config",
            "confidence_checkpoint",
            "confidence_calibration",
            "refiner_checkpoint",
            "inpainter_checkpoint",
            "open_clip_checkpoint",
        }
        values = dict(raw)
        for name in path_fields:
            value = Path(str(values[name]))
            values[name] = value if value.is_absolute() else (path.parent / value).resolve()
        config = cls(**values)
        if config.baseline_m <= 0:
            raise ValueError("baseline_m must be positive.")
        if not 0 < config.maximum_angular_parallax_deg < 180:
            raise ValueError("maximum_angular_parallax_deg must lie in (0,180).")
        if config.confidence_m_scale <= 0 or config.confidence_u_scale <= 0:
            raise ValueError("Confidence normalization scales must be positive.")
        if not 0 <= config.inpainter_temporal_overlap < 25:
            raise ValueError("inpainter_temporal_overlap must lie in [0,25).")
        if not 0 <= config.refined_confidence_threshold <= 1:
            raise ValueError("refined_confidence_threshold must lie in [0,1].")
        return config

    def validate_assets(self) -> None:
        for name in (
            "geometry_config",
            "confidence_checkpoint",
            "confidence_calibration",
            "refiner_checkpoint",
            "inpainter_checkpoint",
            "open_clip_checkpoint",
        ):
            path = getattr(self, name)
            if not path.exists():
                raise FileNotFoundError(f"Release asset {name} does not exist: {path}")


@dataclass(frozen=True)
class VideoMetadata:
    width: int
    height: int
    fps: float
    frame_rate: str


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
    parser.add_argument("--ffmpeg", type=Path, default=Path("/usr/bin/ffmpeg"))
    parser.add_argument("--ffprobe", type=Path, default=Path("/usr/bin/ffprobe"))
    return parser.parse_args()


def _run(command: Sequence[str]) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(list(command), check=True)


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


def _write_sequence_manifest(sequence: Path, path: Path) -> None:
    entry = {
        "name": sequence.name,
        "rgb_dir": str(sequence / "image"),
        "depthpro_dir": str(sequence / "depthpro"),
        "confidence_dir": str(sequence / "confidence"),
        "geometry_dir": str(sequence / "geometry"),
        "K_path": str(sequence / "K.npy"),
        "focal_series_path": str(sequence / "depthpro" / "mono_focal_locked_px_series.npy"),
        "prefix": "mono",
    }
    path.write_text(json.dumps({"sequences": [entry]}, indent=2) + "\n", encoding="utf-8")


def _shot_boundaries(sequence: Path, artifact_id: str, frame_count: int) -> list[int]:
    path = sequence / "geometry" / f"shot_boundaries_{artifact_id}.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    boundaries = [int(value) for value in payload["boundaries"]]
    if not boundaries or boundaries[0] != 0 or boundaries[-1] != frame_count:
        raise ValueError(f"Invalid geometry shot boundaries in {path}.")
    return boundaries


def _safe_load_refiner(path: Path, device: torch.device) -> SSMRefiner:
    kwargs = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        kwargs["weights_only"] = False
    if hasattr(torch.serialization, "safe_globals"):
        with torch.serialization.safe_globals([SSMRefinerConfig]):
            checkpoint = torch.load(path, **kwargs)
    else:
        checkpoint = torch.load(path, **kwargs)
    raw_config = checkpoint.get("config")
    if isinstance(raw_config, SSMRefinerConfig):
        model_config = raw_config
    elif isinstance(raw_config, Mapping):
        model_config = SSMRefinerConfig(**raw_config)
    else:
        raise ValueError("Refiner checkpoint does not contain its model configuration.")
    if model_config.in_channels != 15:
        raise ValueError("Refiner checkpoint is not compatible with the 15-channel contract.")
    model = SSMRefiner(model_config).to(device).eval()
    model.load_state_dict(checkpoint["model"], strict=True)
    return model


def _refine_depth(
    sequence: Path,
    release: ReleaseConfig,
    boundaries: Sequence[int],
    *,
    device: torch.device,
    fps: float,
    resume: bool,
) -> tuple[Path, Path]:
    output_dir = sequence / "refined_invdepth"
    confidence_output_dir = sequence / "refined_confidence"
    output_dir.mkdir(parents=True, exist_ok=True)
    confidence_output_dir.mkdir(parents=True, exist_ok=True)
    frame_count = len(_frame_paths(sequence / "image"))
    if (
        resume
        and len(list(output_dir.glob("*.npy"))) == frame_count
        and len(list(confidence_output_dir.glob("*.npy"))) == frame_count
    ):
        return output_dir, confidence_output_dir
    model = _safe_load_refiner(release.refiner_checkpoint, device)
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        length = stop - start
        if length <= 0:
            continue
        seq = SSMSequence(
            name=sequence.name,
            rgb_dir=sequence / "image",
            depthpro_dir=sequence / "depthpro",
            confidence_dir=sequence / "confidence",
            ssm_dir=sequence / "refiner_ssm",
            geometry_dir=sequence / "geometry",
            K_path=sequence / "K.npy",
            prefix="mono",
            geometry_artifact_id=release.geometry_artifact_id,
        )
        dataset = SSMClipDataset(
            seq,
            SSMClipDatasetConfig(
                clip_len=length,
                stride=1,
                random_start=False,
                confidence_subdir="pred",
                input_fps=fps,
                include_depth_gt=False,
                include_masks=False,
                use_precomputed_ssm=True,
                strict_refiner_pack=True,
            ),
        )
        sample = dataset[start]
        batch = {
            key: value.unsqueeze(0).to(device) if isinstance(value, torch.Tensor) else value
            for key, value in sample.items()
        }
        inputs = build_inputs_from_batch(batch)
        conf_depth = batch.get("conf_depth")
        conf_covis_sharp = batch.get("conf_covis_sharp")
        if not isinstance(conf_depth, torch.Tensor) or not isinstance(
            conf_covis_sharp, torch.Tensor
        ):
            raise KeyError(
                "Refiner inference requires calibrated conf_depth and conf_covis_sharp maps."
            )
        depth_confidence = refined_depth_confidence(conf_depth, conf_covis_sharp)
        refined, _ = refine_sequence(
            model,
            inputs,
            SSMRuntimeConfig(
                offline_enable=True,
                offline_window_len=min(release.refiner_window, length),
                offline_window_overlap=min(release.refiner_overlap, max(0, length - 1)),
                offline_blend_mode="raised_cosine",
                reference_fps=fps,
            ),
        )
        for offset, value in enumerate(refined[0]):
            np.save(
                output_dir / f"{start + offset:06d}.npy",
                value.detach().float().cpu().numpy().astype(np.float32),
            )
            np.save(
                confidence_output_dir / f"{start + offset:06d}.npy",
                depth_confidence[0, offset].detach().float().cpu().numpy().astype(np.float32),
            )
        del batch, inputs, refined, depth_confidence, dataset
        torch.cuda.empty_cache()
    return output_dir, confidence_output_dir


def _load_video_chunk(paths: Sequence[Path], device: torch.device) -> torch.Tensor:
    arrays = []
    for path in paths:
        with Image.open(path) as image:
            arrays.append(np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0)
    value = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2)
    return value.to(device=device, dtype=torch.float16).unsqueeze(0)


def _load_depth_chunk(root: Path, indices: Sequence[int], device: torch.device) -> torch.Tensor:
    inverse = np.stack([np.load(root / f"{index:06d}.npy") for index in indices])
    depth = np.zeros_like(inverse, dtype=np.float32)
    valid = np.isfinite(inverse) & (inverse > 1e-6)
    depth[valid] = 1.0 / inverse[valid]
    return torch.from_numpy(depth).to(device=device, dtype=torch.float32).unsqueeze(0)


def _load_confidence_chunk(
    root: Path,
    indices: Sequence[int],
    device: torch.device,
) -> torch.Tensor:
    confidence = np.stack([np.load(root / f"{index:06d}.npy") for index in indices])
    if not np.isfinite(confidence).all() or np.any((confidence < 0.0) | (confidence > 1.0)):
        raise ValueError(f"Invalid refined-depth confidence artifact in {root}.")
    return torch.from_numpy(confidence).to(device=device, dtype=torch.float32).unsqueeze(0)


def _save_sbs(left: torch.Tensor, right: torch.Tensor, root: Path, start: int) -> None:
    left_u8 = left[0].float().clamp(0, 1).mul(255).byte().cpu().permute(0, 2, 3, 1).numpy()
    right_u8 = right[0].float().clamp(0, 1).mul(255).byte().cpu().permute(0, 2, 3, 1).numpy()
    for offset, (left_frame, right_frame) in enumerate(zip(left_u8, right_u8)):
        Image.fromarray(np.concatenate((left_frame, right_frame), axis=1)).save(
            root / f"{start + offset:06d}.png"
        )


def _tile_boundaries(length: int, tile_size: int, overlap: int) -> list[int]:
    """Return the internal tile edges used by overlap-tile inference."""
    tile = min(tile_size, length)
    if length <= tile:
        return []
    stride = tile - overlap
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return sorted(
        {
            boundary
            for start in starts
            for boundary in (start, start + tile)
            if 0 < boundary < length
        }
    )


def _render_and_inpaint(
    sequence: Path,
    release: ReleaseConfig,
    boundaries: Sequence[int],
    refined_dir: Path,
    refined_confidence_dir: Path,
    *,
    device: torch.device,
    skip_inpaint: bool,
    resume: bool,
) -> tuple[Path, dict[str, Any]]:
    image_paths = _frame_paths(sequence / "image")
    output_dir = sequence / "stereo_frames"
    output_dir.mkdir(parents=True, exist_ok=True)
    if resume and len(list(output_dir.glob("*.png"))) == len(image_paths):
        return output_dir, {"resumed": True}
    renderer = RectilinearStereoRenderer(RectilinearStereoRendererConfig()).to(device)
    if skip_inpaint:

        class _WarpOnly:
            def __call__(self, conditioning):
                return conditioning.warped_right

        inpainter = _WarpOnly()
    else:
        inpainter = M2SVideoInpainter(
            M2SVideoConfig(
                checkpoint=release.inpainter_checkpoint,
                open_clip_checkpoint=release.open_clip_checkpoint,
                device=str(device),
                tile_size=release.inpainter_tile_size,
                tile_overlap=release.inpainter_tile_overlap,
                temporal_overlap=release.inpainter_temporal_overlap,
            ),
            eager=True,
        )
    pipeline = StereoVideoPipeline(
        renderer,
        inpainter,
        InpaintMaskConfig(confidence_threshold=release.refined_confidence_threshold),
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
    seam_gradients: list[float] = []
    image_gradients: list[float] = []
    for shot_start, shot_stop in zip(boundaries[:-1], boundaries[1:]):
        shot_length = shot_stop - shot_start
        frame_stride = max(1, (shot_length + 31) // 32)
        sample_indices = list(range(shot_start, shot_stop, frame_stride))
        sampled_depth = _load_depth_chunk(refined_dir, sample_indices, device)[0].float()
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
        pending_right: torch.Tensor | None = None
        pending_mask: torch.Tensor | None = None
        pending_start: int | None = None
        for window_index, start in enumerate(starts):
            stop = min(start + 25, shot_stop)
            indices = list(range(start, stop))
            left = _load_video_chunk(image_paths[start:stop], device)
            depth = _load_depth_chunk(refined_dir, indices, device)
            depth_confidence = _load_confidence_chunk(
                refined_confidence_dir,
                indices,
                device,
            )
            K = torch.from_numpy(intrinsics[start:stop]).to(device=device, dtype=torch.float32)
            with torch.inference_mode():
                output = pipeline(
                    left,
                    depth,
                    K.unsqueeze(0),
                    K.unsqueeze(0),
                    transform,
                    confidence_left=depth_confidence,
                )
            right = output.right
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
                    output.inpaint_mask[:, :overlap],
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
            if right.shape[1] > 1:
                temporal_right.append(float((right[:, 1:] - right[:, :-1]).abs().mean()))
                temporal_left.append(float((output.left[:, 1:] - output.left[:, :-1]).abs().mean()))
            gradient_x = (right[..., 1:] - right[..., :-1]).abs()
            gradient_y = (right[..., 1:, :] - right[..., :-1, :]).abs()
            image_gradients.extend((float(gradient_x.mean()), float(gradient_y.mean())))
            for boundary in _tile_boundaries(
                right.shape[-1],
                release.inpainter_tile_size,
                release.inpainter_tile_overlap,
            ):
                seam_gradients.append(float(gradient_x[..., boundary - 1].mean()))
            for boundary in _tile_boundaries(
                right.shape[-2],
                release.inpainter_tile_size,
                release.inpainter_tile_overlap,
            ):
                seam_gradients.append(float(gradient_y[..., boundary - 1, :].mean()))
            _save_sbs(
                output.left[:, :emit_count],
                right[:, :emit_count],
                output_dir,
                start,
            )
            pending_right = right[:, emit_count:].detach().clone()
            pending_mask = output.inpaint_mask[:, emit_count:].detach().clone()
            pending_start = next_start
            del left, depth, depth_confidence, K, output, right
            torch.cuda.empty_cache()
        if pending_right is None or pending_right.shape[1] != 0:
            raise RuntimeError("Temporal overlap left un-emitted frames.")
    report = {
        "known_pixel_max_absolute_error": known_max_error,
        "mean_inpaint_mask_fraction": float(np.mean(mask_fractions)),
        "temporal_l1_right": float(np.mean(temporal_right)) if temporal_right else 0.0,
        "temporal_l1_left": float(np.mean(temporal_left)) if temporal_left else 0.0,
        "temporal_l1_right_to_left_ratio": (
            float(np.mean(temporal_right)) / max(float(np.mean(temporal_left)), 1e-8)
            if temporal_right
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
        "inpainter_temporal_overlap": release.inpainter_temporal_overlap,
        "refined_confidence_threshold": release.refined_confidence_threshold,
    }
    if known_max_error != 0.0:
        raise RuntimeError("Known-pixel preservation invariant was violated.")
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
    command = [
        str(ffmpeg),
        "-y",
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
            "yuv420p10le",
            "-c:a",
            "copy",
            "-metadata:s:v:0",
            f"stereo_mode={stereo_mode}",
            "-shortest",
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


def main() -> None:
    args = _parse_args()
    if not args.input.exists():
        raise FileNotFoundError(args.input)
    if args.max_frames < 0 or args.working_width < 0:
        raise ValueError("--max-frames and --working-width must be non-negative.")
    if args.right_output is not None and args.right_output.resolve() == args.output.resolve():
        raise ValueError("--right-output must differ from --output.")
    if not args.ffmpeg.exists() or not args.ffprobe.exists():
        raise FileNotFoundError("The configured ffmpeg/ffprobe binaries do not exist.")
    release = ReleaseConfig.load(args.release.resolve())
    release.validate_assets()
    if not torch.cuda.is_available():
        raise RuntimeError("The production stereo pipeline requires CUDA.")
    device = torch.device(f"cuda:{args.gpu_id}")
    work_dir = args.work_dir or args.output.parent / f".{args.output.stem}.work"
    sequence = work_dir / "sequence"
    sequence.mkdir(parents=True, exist_ok=True)
    metadata = _probe(args.input, args.ffprobe)

    _decode(
        args.input,
        sequence / "image",
        metadata,
        working_width=args.working_width,
        max_frames=args.max_frames,
        ffmpeg=args.ffmpeg,
        resume=args.resume,
    )
    frames = _frame_paths(sequence / "image")
    depth_sentinel = sequence / "depthpro" / f"mono_depth_{len(frames) - 1:06d}.npy"
    if not (args.resume and depth_sentinel.exists()):
        _run(
            [
                sys.executable,
                "scripts/confidence/precompute_dataset_depthpro.py",
                "--rgb-dir",
                str(sequence / "image"),
                "--out-dir",
                str(sequence / "depthpro"),
                "--format",
                "npy",
                "--save-invdepth",
                "--auto-focal",
                "--focal-lock-mode",
                "piecewise",
                "--gpu-id",
                str(args.gpu_id),
                "--precision",
                "auto",
            ]
        )
    _write_intrinsics(sequence, len(frames))
    manifest = work_dir / "sequence_manifest.json"
    _write_sequence_manifest(sequence, manifest)
    geometry_sentinel = (
        sequence / "geometry" / f"shot_boundaries_{release.geometry_artifact_id}.json"
    )
    if len(frames) > 1 and not (args.resume and geometry_sentinel.exists()):
        _run(
            [
                sys.executable,
                "scripts/geometry_engine/precompute_geometry.py",
                "--manifest",
                str(manifest),
                "--config",
                str(release.geometry_config),
                "--fps",
                str(metadata.fps),
                "--artifact-id",
                release.geometry_artifact_id,
                "--resume",
            ]
        )
    boundaries = _shot_boundaries(sequence, release.geometry_artifact_id, len(frames))
    meta_dir = sequence / "confidence" / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    np.save(meta_dir / "mono_m_scale.npy", np.array([release.confidence_m_scale], np.float32))
    np.save(meta_dir / "mono_u_scale.npy", np.array([release.confidence_u_scale], np.float32))
    mc_sentinel = sequence / "confidence" / "mc" / f"mono_mc_valid_next_{len(frames) - 1:06d}.npy"
    if not (args.resume and mc_sentinel.exists()):
        _run(
            [
                sys.executable,
                "scripts/confidence/precompute_dataset_mc_features.py",
                "--root",
                str(sequence),
                "--pose-source",
                "geometry",
                "--geometry-artifact-id",
                release.geometry_artifact_id,
                "--device",
                str(device),
            ]
        )
    pred_sentinel = sequence / "confidence" / "pred" / f"mono_support_{len(frames) - 1:06d}.npy"
    if not (args.resume and pred_sentinel.exists()):
        _run(
            [
                sys.executable,
                "scripts/confidence/precompute_confidence_predictions.py",
                "--seq-dir",
                str(sequence),
                "--ckpt",
                str(release.confidence_checkpoint),
                "--calibration",
                str(release.confidence_calibration),
                "--geometry-artifact-id",
                release.geometry_artifact_id,
                "--device",
                str(device),
            ]
        )
    ssm_sentinel = sequence / "refiner_ssm" / f"mono_rho_pro_median_{len(frames) - 1:06d}.npy"
    if not (args.resume and ssm_sentinel.exists()):
        precompute_sequence(
            sequence,
            PrecomputeSSMInputsConfig(
                input_fps=metadata.fps,
                compute_f_flicker=True,
                motion_source="geometry",
                geometry_artifact_id=release.geometry_artifact_id,
            ),
        )
    refined_dir, refined_confidence_dir = _refine_depth(
        sequence,
        release,
        boundaries,
        device=device,
        fps=metadata.fps,
        resume=args.resume,
    )
    stereo_frames, report = _render_and_inpaint(
        sequence,
        release,
        boundaries,
        refined_dir,
        refined_confidence_dir,
        device=device,
        skip_inpaint=args.skip_inpaint,
        resume=args.resume,
    )
    _encode_outputs(
        stereo_frames,
        args.input,
        args.output,
        args.right_output,
        metadata,
        args.ffmpeg,
    )
    report.update(
        {
            "input": str(args.input),
            "output": str(args.output),
            "right_output": str(args.right_output) if args.right_output is not None else None,
            "frame_count": len(frames),
            "shot_boundaries": boundaries,
            "fps": metadata.fps,
        }
    )
    report_path = args.output.with_suffix(".report.json")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not args.keep_work_dir:
        shutil.rmtree(work_dir)
    print(f"Stereo video: {args.output}")
    if args.right_output is not None:
        print(f"Right-eye video: {args.right_output}")
    print(f"Validation report: {report_path}")


if __name__ == "__main__":
    main()
