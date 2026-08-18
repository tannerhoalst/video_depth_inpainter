#!/usr/bin/env python3
"""Export inspection-friendly MP4 diagnostics from a stereo pipeline work directory."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from inpainter import InpaintMaskConfig, StereoVideoPipeline
from PIL import Image, ImageDraw
from torch import Tensor
from tqdm import tqdm

from warping import (
    AngularParallaxBaselineSelector,
    RectilinearStereoRenderer,
    RectilinearStereoRendererConfig,
)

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


class _WarpOnly:
    def __call__(self, conditioning: Any) -> Tensor:
        return conditioning.warped_right


class _FFmpegRGBWriter:
    """Stream RGB frames into a broadly playable H.264 MP4 without temporary images."""

    def __init__(
        self,
        path: Path,
        *,
        width: int,
        height: int,
        fps: float,
        ffmpeg: Path,
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        command = [
            str(ffmpeg),
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-video_size",
            f"{width}x{height}",
            "-framerate",
            f"{fps:.12g}",
            "-i",
            "-",
            "-an",
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(path),
        ]
        self.path = path
        self.width = width
        self.height = height
        self.process = subprocess.Popen(  # noqa: S603
            command,
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    def write(self, frame: np.ndarray) -> None:
        if frame.shape != (self.height, self.width, 3) or frame.dtype != np.uint8:
            raise ValueError(
                f"Expected uint8 RGB {(self.height, self.width, 3)}, got "
                f"{frame.shape} {frame.dtype}."
            )
        if self.process.stdin is None:
            raise RuntimeError("Diagnostic encoder stdin is unavailable.")
        try:
            self.process.stdin.write(np.ascontiguousarray(frame).tobytes())
        except BrokenPipeError as exc:
            raise RuntimeError(f"Diagnostic encoder failed for {self.path}.") from exc

    def close(self) -> None:
        if self.process.stdin is not None:
            self.process.stdin.close()
        stderr = (
            self.process.stderr.read().decode("utf-8", errors="replace")
            if self.process.stderr is not None
            else ""
        )
        return_code = self.process.wait()
        if return_code:
            raise RuntimeError(f"Diagnostic encoder failed for {self.path}: {stderr.strip()}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--work-dir",
        type=Path,
        required=True,
        help="Work directory passed to run_stereo_pipeline.py.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        required=True,
        help="Completed stereo pipeline report JSON.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--ffmpeg", type=Path, default=Path("/usr/bin/ffmpeg"))
    parser.add_argument(
        "--depth-source",
        choices=("stabilized", "raw"),
        default="stabilized",
        help=(
            "Depth passed to right-eye rendering. 'raw' bypasses stabilized artifacts and "
            "requires a report produced by temporal_depth_mode: raw-depth."
        ),
    )
    return parser.parse_args()


def _frame_paths(root: Path) -> list[Path]:
    paths = sorted(root.glob("*.png"))
    if not paths:
        raise FileNotFoundError(f"No PNG frames found under {root}.")
    expected = [f"{index:06d}.png" for index in range(len(paths))]
    if [path.name for path in paths] != expected:
        raise ValueError(f"Frames under {root} are not contiguous from zero.")
    return paths


def _load_rgb(paths: Sequence[Path]) -> np.ndarray:
    frames = []
    for path in paths:
        with Image.open(path) as image:
            frames.append(np.asarray(image.convert("RGB"), dtype=np.uint8))
    return np.stack(frames)


def _load_depths(root: Path, indices: Sequence[int], pattern: str) -> np.ndarray:
    values = [
        np.asarray(np.load(root / pattern.format(index=index)), dtype=np.float32)
        for index in indices
    ]
    result = np.stack(values)
    if not np.isfinite(result).all() or np.any(result < 0):
        raise ValueError(f"Invalid depth values under {root}.")
    return result


def _depth_range(root: Path, frame_count: int, pattern: str) -> tuple[float, float]:
    sample_count = min(frame_count, 32)
    indices = np.linspace(0, frame_count - 1, sample_count, dtype=np.int64)
    samples = _load_depths(root, indices.tolist(), pattern)
    values = samples[:, ::8, ::8]
    values = values[np.isfinite(values) & (values > 0)]
    if values.size == 0:
        raise ValueError("Depth source contains no valid values.")
    near_m, far_m = np.quantile(values, (0.02, 0.98)).tolist()
    if far_m <= near_m:
        near_m = float(values.min())
        far_m = float(values.max())
    if far_m <= near_m:
        far_m = near_m + 1e-3
    return float(near_m), float(far_m)


def _depth_to_rgb(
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


def _mask_rgb(mask: np.ndarray) -> np.ndarray:
    if mask.ndim != 2:
        raise ValueError("mask must have shape [H,W].")
    result = np.zeros((*mask.shape, 3), dtype=np.uint8)
    result[mask.astype(bool)] = (255, 0, 255)
    return result


def _label(frame: np.ndarray, text: str) -> np.ndarray:
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    box = draw.textbbox((0, 0), text)
    width = box[2] - box[0] + 12
    height = box[3] - box[1] + 10
    draw.rectangle((0, 0, width, height), fill=(0, 0, 0))
    draw.text((6, 4), text, fill=(255, 255, 255))
    return np.asarray(image)


def _overview(
    panels: Sequence[tuple[str, np.ndarray]],
    *,
    panel_width: int,
    panel_height: int,
) -> np.ndarray:
    if len(panels) != 6:
        raise ValueError("Overview requires exactly six panels.")
    resized = []
    for label, frame in panels:
        image = Image.fromarray(frame).resize(
            (panel_width, panel_height),
            Image.Resampling.LANCZOS,
        )
        resized.append(_label(np.asarray(image), label))
    top = np.concatenate(resized[:3], axis=1)
    bottom = np.concatenate(resized[3:], axis=1)
    return np.concatenate((top, bottom), axis=0)


def _shot_for_frame(
    frame_index: int,
    shots: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    for shot in shots:
        if int(shot["shot_start"]) <= frame_index < int(shot["shot_stop"]):
            return shot
    raise ValueError(f"No shot baseline covers frame {frame_index}.")


def _depth_source(
    sequence: Path,
    mode: str,
) -> tuple[Path, str]:
    if mode == "raw":
        return sequence / "depthpro", "mono_depth_{index:06d}.npy"
    if mode == "stabilized":
        return sequence / "stabilized_depth", "{index:06d}.npy"
    raise ValueError(f"Unsupported diagnostic depth source: {mode!r}.")


def main() -> None:
    args = _parse_args()
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive.")
    if not args.ffmpeg.is_file():
        raise FileNotFoundError(args.ffmpeg)
    if not torch.cuda.is_available() and str(args.device).startswith("cuda"):
        raise RuntimeError("CUDA diagnostics requested, but CUDA is unavailable.")

    sequence = args.work_dir / "sequence"
    image_paths = _frame_paths(sequence / "image")
    frame_count = len(image_paths)
    report = json.loads(args.report.read_text(encoding="utf-8"))
    if int(report["frame_count"]) != frame_count:
        raise ValueError("Report frame count does not match the work directory.")
    fps = float(report["fps"])
    shots = list(report["shot_baselines"])
    boundaries = [int(value) for value in report["shot_boundaries"]]
    if boundaries[0] != 0 or boundaries[-1] != frame_count:
        raise ValueError("Report shot boundaries do not cover every frame.")
    report_depth_method = str(report.get("temporal_depth", {}).get("method", ""))
    if args.depth_source == "raw" and report_depth_method != "raw-depth":
        raise ValueError(
            "--depth-source raw requires a completed report from temporal_depth_mode: raw-depth."
        )

    intrinsics = np.asarray(np.load(sequence / "K.npy"), dtype=np.float32)
    if intrinsics.shape != (frame_count, 3, 3):
        raise ValueError("K.npy does not match the frame count.")
    raw_root = sequence / "depthpro"
    render_depth_root, render_depth_pattern = _depth_source(sequence, args.depth_source)
    near_m, far_m = _depth_range(render_depth_root, frame_count, render_depth_pattern)

    with Image.open(image_paths[0]) as first:
        width, height = first.size
    panel_width = max(2, (width // 2) // 2 * 2)
    panel_height = max(2, (height // 2) // 2 * 2)
    output_shapes = {
        "left_rgb": (width, height),
        "raw_depth": (width, height),
        "warped_right_rgb": (width, height),
        "warped_right_depth": (width, height),
        "inpaint_mask": (width, height),
        "overview": (3 * panel_width, 2 * panel_height),
    }
    if args.depth_source == "stabilized":
        output_shapes["stabilized_depth"] = (width, height)
    writers = {
        name: _FFmpegRGBWriter(
            args.output_dir / f"{name}.mp4",
            width=shape[0],
            height=shape[1],
            fps=fps,
            ffmpeg=args.ffmpeg,
        )
        for name, shape in output_shapes.items()
    }

    device = torch.device(args.device)
    renderer = RectilinearStereoRenderer(RectilinearStereoRendererConfig()).to(device)
    pipeline = StereoVideoPipeline(
        renderer,
        _WarpOnly(),
        InpaintMaskConfig(
            confidence_threshold=float(report.get("renderer_confidence_threshold", 0.0)),
            edge_uncertainty_radius_px=int(report.get("renderer_uncertainty_band_px", 1)),
            dilation_px=int(report.get("renderer_mask_dilation_px", 1)),
        ),
        composition_mode="masked-exact",
    ).to(device)
    progress = tqdm(total=frame_count, desc="Stereo diagnostics", unit="frame")
    try:
        for shot_start, shot_stop in zip(boundaries[:-1], boundaries[1:], strict=True):
            shot = _shot_for_frame(shot_start, shots)
            baseline_m = float(shot["selected_baseline_m"])
            transform = AngularParallaxBaselineSelector.right_from_left(
                baseline_m,
                device=device,
                dtype=torch.float32,
            )
            for start in range(shot_start, shot_stop, args.batch_size):
                stop = min(start + args.batch_size, shot_stop)
                indices = list(range(start, stop))
                left_u8 = _load_rgb(image_paths[start:stop])
                raw_depth = _load_depths(
                    raw_root,
                    indices,
                    "mono_depth_{index:06d}.npy",
                )
                render_depth = (
                    raw_depth
                    if args.depth_source == "raw"
                    else _load_depths(render_depth_root, indices, render_depth_pattern)
                )
                left = (
                    torch.from_numpy(left_u8)
                    .permute(0, 3, 1, 2)
                    .to(device=device, dtype=torch.float32)
                    .div_(255)
                )
                depth = torch.from_numpy(render_depth).to(
                    device=device,
                    dtype=torch.float32,
                )
                K = torch.from_numpy(intrinsics[start:stop]).to(device)
                with torch.inference_mode():
                    output = pipeline(
                        left.unsqueeze(0),
                        depth.unsqueeze(0),
                        K.unsqueeze(0),
                        K.unsqueeze(0),
                        transform,
                    )
                warped_rgb = (
                    output.warped_right[0]
                    .clamp(0, 1)
                    .mul(255)
                    .byte()
                    .permute(0, 2, 3, 1)
                    .cpu()
                    .numpy()
                )
                warped_depth = output.render.target_depth.reshape(-1, height, width).cpu().numpy()
                warped_valid = (
                    output.render.target_depth_valid.reshape(-1, height, width).cpu().numpy()
                )
                masks = output.inpaint_mask[0].cpu().numpy()

                for offset in range(stop - start):
                    raw_rgb = _depth_to_rgb(
                        raw_depth[offset],
                        near_m=near_m,
                        far_m=far_m,
                    )
                    warped_depth_rgb = _depth_to_rgb(
                        warped_depth[offset],
                        near_m=near_m,
                        far_m=far_m,
                        valid=warped_valid[offset],
                    )
                    mask_rgb = _mask_rgb(masks[offset])
                    frames = {
                        "left_rgb": left_u8[offset],
                        "raw_depth": raw_rgb,
                        "warped_right_rgb": warped_rgb[offset],
                        "warped_right_depth": warped_depth_rgb,
                        "inpaint_mask": mask_rgb,
                    }
                    if args.depth_source == "stabilized":
                        frames["stabilized_depth"] = _depth_to_rgb(
                            render_depth[offset],
                            near_m=near_m,
                            far_m=far_m,
                        )
                    for name, frame in frames.items():
                        writers[name].write(frame)
                    if args.depth_source == "raw":
                        title_panel = np.zeros_like(left_u8[offset])
                        panels = (
                            ("Left RGB", left_u8[offset]),
                            ("Raw Depth Pro (Render Input)", raw_rgb),
                            ("RAW DEPTH PIPELINE", title_panel),
                            ("Raw-Warped Right RGB", warped_rgb[offset]),
                            ("Raw-Warped Right Depth", warped_depth_rgb),
                            ("Raw-Render Inpaint Mask", mask_rgb),
                        )
                    else:
                        panels = (
                            ("Left RGB", left_u8[offset]),
                            ("Raw Depth Pro", raw_rgb),
                            ("Stabilized Depth", frames["stabilized_depth"]),
                            ("Warped Right RGB", warped_rgb[offset]),
                            ("Warped Right Depth", warped_depth_rgb),
                            ("Inpaint Mask", mask_rgb),
                        )
                    writers["overview"].write(
                        _overview(
                            panels,
                            panel_width=panel_width,
                            panel_height=panel_height,
                        )
                    )
                    progress.update()
    finally:
        progress.close()
        errors = []
        for writer in writers.values():
            try:
                writer.close()
            except RuntimeError as exc:
                errors.append(str(exc))
        if errors:
            raise RuntimeError("\n".join(errors))

    manifest = {
        "schema_version": "stereo-diagnostics-v2",
        "source_report": str(args.report.resolve()),
        "depth_source": args.depth_source,
        "depth_method": report_depth_method,
        "render_depth_root": str(render_depth_root.resolve()),
        "render_depth_pattern": render_depth_pattern,
        "frame_count": frame_count,
        "fps": fps,
        "depth_visualization_near_m": near_m,
        "depth_visualization_far_m": far_m,
        "outputs": {
            name: str((args.output_dir / f"{name}.mp4").resolve()) for name in output_shapes
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Diagnostic overview: {args.output_dir / 'overview.mp4'}")


if __name__ == "__main__":
    main()
