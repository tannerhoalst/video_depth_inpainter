"""Pinned metric Video Depth Anything inference and source-identified depth caches."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import subprocess
import sys
import time
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import torch
from PIL import Image

DEFAULT_MODEL_ROOT = Path.home() / ".local/share/video_depth_inpainter/video-depth-anything"
INPUT_SIZE = 518
ENCODER_BATCH_SIZE = 4


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def load_installation(model_root: Path, *, verify_checkpoint: bool = False) -> dict:
    installation = json.loads((model_root / "installation.json").read_text())
    if installation["model"] != "depth-anything/Metric-Video-Depth-Anything-Large":
        raise ValueError("Expected the tested Metric Video Depth Anything Large installation.")
    revision = subprocess.check_output(
        ["git", "-C", str(model_root), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != installation["code_revision"]:
        raise ValueError("Video-depth code revision differs from the installation manifest.")
    checkpoint = Path(installation["checkpoint"])
    if checkpoint.stat().st_size != installation["size_bytes"]:
        raise ValueError("Video-depth checkpoint size differs from its installation manifest.")
    if verify_checkpoint and sha256(checkpoint) != installation["sha256"]:
        raise ValueError("Video-depth checkpoint checksum differs from its installation manifest.")
    return installation


class FrameBatchedEncoder(torch.nn.Module):
    """Bound spatial-encoder memory while retaining the entire temporal window."""

    def __init__(self, encoder: torch.nn.Module, batch_size: int) -> None:
        super().__init__()
        if batch_size < 1:
            raise ValueError("Encoder batch size must be positive.")
        self.encoder = encoder
        self.batch_size = batch_size

    def get_intermediate_layers(self, images, indices, *, return_class_token):
        if not return_class_token:
            raise ValueError("Video Depth Anything requires class-token features.")
        chunks = [
            self.encoder.get_intermediate_layers(chunk, indices, return_class_token=True)
            for chunk in images.split(self.batch_size)
        ]
        return tuple(
            tuple(torch.cat([chunk[layer][kind] for chunk in chunks]) for kind in range(2))
            for layer in range(len(chunks[0]))
        )


def _model_class(model_root: Path):
    sys.path.insert(0, str(model_root))
    # Resolve upstream's namespace-only utils directory without replacing our utils package.
    name = "utils.util"
    previous = sys.modules.get(name)
    try:
        spec = spec_from_file_location(name, model_root / "utils/util.py")
        if spec is None or spec.loader is None:
            raise ImportError("Cannot load upstream video-depth helpers.")
        helper = module_from_spec(spec)
        sys.modules[name] = helper
        spec.loader.exec_module(helper)
        from video_depth_anything.video_depth import VideoDepthAnything

        return VideoDepthAnything
    finally:
        sys.path.remove(str(model_root))
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous


def infer_metric_video_depth(
    frames: list[Path],
    boundaries: list[int],
    fps: float,
    destination: Path,
    *,
    model_root: Path,
    device: torch.device,
    input_size: int = INPUT_SIZE,
    encoder_batch_size: int = ENCODER_BATCH_SIZE,
) -> dict:
    if device.type != "cuda":
        raise ValueError("Metric Video Depth Anything requires CUDA.")
    installation = load_installation(model_root, verify_checkpoint=True)
    model = _model_class(model_root)(
        encoder="vitl", features=256, out_channels=[256, 512, 1024, 1024], metric=True
    )
    model.load_state_dict(
        torch.load(installation["checkpoint"], map_location="cpu", weights_only=True), strict=True
    )
    model.eval().to(device)
    if encoder_batch_size:
        model.pretrained = FrameBatchedEncoder(model.pretrained, encoder_batch_size).eval()
    destination.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats(device)
    start = time.monotonic()
    clamped = 0
    try:
        with torch.inference_mode(), torch.cuda.device(device):
            for first, stop in zip(boundaries[:-1], boundaries[1:], strict=True):
                images = []
                for path in frames[first:stop]:
                    with Image.open(path) as image:
                        images.append(np.asarray(image.convert("RGB")))
                images = np.stack(images)
                depths, returned_fps = model.infer_video_depth(
                    images, fps, input_size=input_size, device="cuda", fp32=False
                )
                if returned_fps != fps or depths.shape != images.shape[:3]:
                    raise ValueError("Depth must preserve frame count, resolution, and FPS.")
                if not np.isfinite(depths).all() or np.any(depths < 0):
                    raise ValueError("Video-depth prediction contains invalid values.")
                clamped += int(np.count_nonzero(depths < 0.05))
                for offset, depth in enumerate(depths):
                    path = destination / f"{first + offset:06d}.npy"
                    temporary = path.with_suffix(".tmp")
                    with temporary.open("wb") as stream:
                        np.save(stream, np.maximum(depth, 0.05).astype(np.float32))
                    temporary.replace(path)
                del images, depths
        return {
            "seconds": time.monotonic() - start,
            "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
            "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30,
            "pixels_clamped_to_0_05m": clamped,
        }
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()


def run_metric_video_depth(
    frames: list[Path],
    boundaries: list[int],
    fps: float,
    destination: Path,
    *,
    model_root: Path,
    device: torch.device,
    resume: bool,
) -> dict:
    if (
        not frames
        or len(boundaries) < 2
        or boundaries[0] != 0
        or boundaries[-1] != len(frames)
        or sorted(set(boundaries)) != boundaries
        or not math.isfinite(fps)
        or fps <= 0
    ):
        raise ValueError("Video depth requires valid frame timing and complete shot boundaries.")
    identity = {
        "schema_version": "metric-video-depth-run-v1",
        "method": "metric-video-depth-anything-large",
        "installation": load_installation(model_root),
        "model_root": str(model_root.resolve()),
        "source_frames": [{"name": p.name, "sha256": sha256(p)} for p in frames],
        "frame_count": len(frames),
        "fps": fps,
        "shot_boundaries": boundaries,
        "input_size": INPUT_SIZE,
        "spatial_encoder_batch_size": ENCODER_BATCH_SIZE,
        "temporal_window": 32,
        "temporal_overlap": 10,
        "temporal_processing": True,
        "flow_processing": False,
        "units": "metres",
        "axis": "optical-z",
        "minimum_depth_m": 0.05,
    }
    destination.mkdir(parents=True, exist_ok=True)
    manifest = destination / "manifest.json"
    outputs = [destination / f"{index:06d}.npy" for index in range(len(frames))]
    if resume and manifest.is_file():
        cached = json.loads(manifest.read_text())
        if cached.get("identity") == identity and all(
            path.is_file() and sha256(path) == cached.get("files", {}).get(path.name)
            for path in outputs
        ):
            return {**identity, "performance": cached["performance"], "resumed": True}
    # The completion manifest is committed only after every depth map is durable.
    manifest.unlink(missing_ok=True)
    performance = infer_metric_video_depth(
        frames, boundaries, fps, destination, model_root=model_root, device=device
    )
    _write_json(
        manifest,
        {
            "identity": identity,
            "performance": performance,
            "files": {path.name: sha256(path) for path in outputs},
        },
    )
    return {**identity, "performance": performance}
