"""Precompute canonical Depth Pro inputs for datasets or videos.

- Dataset mode: run DepthPro on a directory of RGB frames, save per-frame depth
  .npy, optional inverse depth, and m_gt masks derived from GT depth.
- Prepared dataset mode: run over roots containing per-sequence folders with
  image/ and depth/ subdirs; outputs go to each sequence's depthpro/.
- Video mode (existing): all-GPU VPF decode → DepthPro → optional MP4 viz.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, List, Optional, Sequence, cast

import numpy as np
import torch
from PIL import Image
from torch.utils import dlpack as torch_dlpack
from tqdm import tqdm

# Lazy imports for video pipeline; dataset mode should not require VPF.
try:  # pragma: no cover - optional dependency
    import pycuda.driver as cuda  # type: ignore
    import PyNvVideoCodec as nvc  # type: ignore
except Exception:  # noqa: BLE001
    cuda = None
    nvc = None

import depth_pro
from temporal_depth.config import load_config

from temporal_depth import (
    load_training_manifest,
    precompute_depth_sequence,
    sha256_file,
)

_DEFAULT_F_PX = 320.0


def parse_args() -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, help="Optional YAML/JSON config.")
    pre_args, _ = pre.parse_known_args()
    defaults = load_config(pre_args.config)

    parser = argparse.ArgumentParser(
        description=(
            "Run DepthPro either on a video (VPF) or on a directory of RGB frames (dataset mode)."
        ),
    )
    parser.add_argument("--config", type=Path, help="Optional YAML/JSON config.")

    input_group = parser.add_mutually_exclusive_group(required=False)
    input_group.add_argument("--video", type=Path, help="Input video path (VPF pipeline).")
    input_group.add_argument(
        "--rgb-dir", type=Path, help="Directory containing RGB frames (dataset mode)."
    )
    input_group.add_argument(
        "--roots",
        type=Path,
        nargs="+",
        help="Prepared dataset root(s) containing per-sequence folders (prepared dataset mode).",
    )
    input_group.add_argument(
        "--manifest",
        type=Path,
        help="Canonical training manifest (identity-checked resumable corpus mode).",
    )

    parser.add_argument(
        "--out-dir", type=Path, help="Directory for outputs (video or dataset mode)."
    )
    parser.add_argument(
        "--format",
        choices=["npy", "mp4"],
        default="mp4",
        help="Output format: per-frame .npy depth maps or a colorized .mp4 (video mode only).",
    )
    parser.add_argument(
        "--prefix", default="mono", help="Filename prefix for saved maps (dataset mode)."
    )
    parser.add_argument(
        "--focal-only",
        action="store_true",
        help="Estimate the locked recording focal from RGB samples without saving depth maps.",
    )
    parser.add_argument(
        "--save-invdepth", action="store_true", help="Also save inverse depth .npy (dataset mode)."
    )
    parser.add_argument(
        "--gt-dir", type=Path, help="GT depth directory matching rgb-dir (dataset mode, optional)."
    )
    parser.add_argument(
        "--gt-scale", type=float, default=1.0, help="Multiply loaded GT depth by this scale."
    )
    parser.add_argument(
        "--f-px",
        type=float,
        default=_DEFAULT_F_PX,
        help=(
            "Fallback focal length (pixels) for DepthPro inference in dataset modes. "
            "When intrinsics are available, fx from K is used instead."
        ),
    )
    parser.add_argument(
        "--intrinsics-npy",
        type=Path,
        help="Optional 3x3 intrinsics file for --rgb-dir mode (uses fx as f_px).",
    )
    parser.add_argument(
        "--auto-focal",
        action="store_true",
        help=(
            "Use Depth Pro's FOV head for focal calibration. With median locking, a bounded "
            "source-frame prepass estimates one focal before fixed-focal depth inference."
        ),
    )
    parser.add_argument(
        "--focal-lock-mode",
        choices=["none", "median", "piecewise"],
        default="none",
        help="Apply focal locking schedule to saved depth maps.",
    )
    parser.add_argument(
        "--focal-calibration-samples",
        type=int,
        default=32,
        help=(
            "Maximum evenly distributed source frames used to estimate one focal before the "
            "depth pass when --auto-focal --focal-lock-mode median is selected."
        ),
    )
    parser.add_argument(
        "--zoom-window",
        type=int,
        default=31,
        help="Centered window size for local log-focal median in piecewise mode.",
    )
    parser.add_argument(
        "--zoom-threshold-log",
        type=float,
        default=0.08,
        help="Persistent |log(f)-local_median| threshold for zoom change detection.",
    )
    parser.add_argument(
        "--zoom-min-run",
        type=int,
        default=6,
        help="Minimum run length for persistent zoom candidates in piecewise mode.",
    )
    parser.add_argument(
        "--focal-clip-min-ratio",
        type=float,
        default=0.25,
        help="Clamp locked focal to at least this ratio times image width.",
    )
    parser.add_argument(
        "--focal-clip-max-ratio",
        type=float,
        default=3.0,
        help="Clamp locked focal to at most this ratio times image width.",
    )
    parser.add_argument("--gpu-id", type=int, default=0, help="CUDA GPU id to use.")
    parser.add_argument(
        "--split",
        action="append",
        dest="splits",
        help="Manifest split to process; repeat as needed (default: all).",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--bitrate", default="10M", help="Target bitrate for encoded mp4.")
    parser.add_argument("--gop", default="30", help="GOP size (frames).")
    parser.add_argument("--preset", default="p4", help="NVENC preset (p1..p7).")
    parser.add_argument(
        "--surface-count",
        type=int,
        default=0,
        help="NVENC surface pool size (0 = driver default).",
    )
    parser.add_argument(
        "--precision",
        default="auto",
        choices=["auto", "float32", "bfloat16", "float16"],
        help="Autocast precision for inference. 'auto' picks bfloat16 on CUDA.",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help=(
            "Enable torch.compile for the depth model (CUDA only). First iteration will recompile."
        ),
    )
    parser.add_argument(
        "--io-workers",
        type=int,
        default=min(4, os.cpu_count() or 1),
        help="Parallel RGB loaders used by the fixed-focal CUDA depth pass.",
    )
    parser.add_argument(
        "--prefetch-frames",
        type=int,
        default=8,
        help="Bounded number of pinned CPU frames prefetched ahead of inference.",
    )
    parser.add_argument(
        "--output-workers",
        type=int,
        default=2,
        help="Parallel CPU workers for depth postprocessing and artifact writes.",
    )
    parser.add_argument(
        "--max-pending-writes",
        type=int,
        default=8,
        help="Bounded asynchronous output queue depth.",
    )
    parser.add_argument(
        "--pipelined-io",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Overlap fixed-focal RGB loading, CUDA transfers, inference, and artifact writes.",
    )
    if defaults:
        valid = {action.dest for action in parser._actions}
        unknown = sorted(set(defaults) - valid)
        if unknown:
            raise SystemExit(f"Unknown config keys: {', '.join(unknown)}")
        parser.set_defaults(**defaults)
    return parser.parse_args()


def _grad_mag(arr: np.ndarray) -> np.ndarray:
    dx = np.zeros_like(arr, dtype=np.float32)
    dy = np.zeros_like(arr, dtype=np.float32)
    dx[:, 1:] = arr[:, 1:] - arr[:, :-1]
    dy[1:, :] = arr[1:, :] - arr[:-1, :]
    return np.sqrt(dx * dx + dy * dy).astype(np.float32)


def load_rgb_image(path: Path, device: torch.device) -> torch.Tensor:
    """Load an RGB image file to CUDA uint8 CHW tensor."""
    arr = _load_rgb_image_cpu(path, pin_memory=device.type == "cuda")
    arr = arr.to(device, non_blocking=device.type == "cuda")
    return arr


def _load_rgb_image_cpu(path: Path, *, pin_memory: bool) -> torch.Tensor:
    with Image.open(path) as image:
        array = np.array(image.convert("RGB"), copy=True)
    arr = torch.from_numpy(array)
    if arr.dim() != 3 or arr.shape[2] != 3:
        raise ValueError(f"Unexpected RGB shape for {path}: {arr.shape}")
    chw = arr.permute(2, 0, 1).contiguous()
    return chw.pin_memory() if pin_memory else chw


def find_matching_gt(stem: str, gt_dir: Path, prefix: Optional[str] = None) -> Optional[Path]:
    for cand in _gt_candidates(stem, gt_dir, prefix=prefix):
        if cand.exists():
            return cand
    return None


def _gt_candidates(stem: str, gt_dir: Path, prefix: Optional[str]) -> List[Path]:
    exts: Sequence[str] = (".npy", ".npz", ".png")
    names: List[str] = [stem]
    if prefix:
        names.append(f"{prefix}_depth_{stem}")
    dedup_names: List[str] = []
    for name in names:
        if name not in dedup_names:
            dedup_names.append(name)
    return [gt_dir / f"{name}{ext}" for name in dedup_names for ext in exts]


def load_gt_depth(path: Path, scale: float) -> np.ndarray:
    if path.suffix == ".npy":
        depth = np.load(path)
    elif path.suffix == ".npz":
        with np.load(path) as data:
            depth = data[list(data.files)[0]]
    else:  # png assumed uint16 or float
        img = Image.open(path)
        depth = np.array(img, dtype=np.float32)
    depth = depth.astype(np.float32) * scale
    return depth


def _load_intrinsics_matrix(path: Path) -> np.ndarray:
    arr = np.load(path)
    if isinstance(arr, np.lib.npyio.NpzFile):
        arr = arr[list(arr.files)[0]]
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.shape != (3, 3):
        raise ValueError(f"Expected intrinsics 3x3, got {arr.shape} from {path}")
    return arr.astype(np.float32)


def _resolve_f_px(intrinsics_npy: Optional[Path], fallback_f_px: float) -> float:
    if intrinsics_npy is None:
        return float(fallback_f_px)
    K = _load_intrinsics_matrix(intrinsics_npy)
    fx = float(K[0, 0])
    if not np.isfinite(fx) or fx <= 0.0:
        raise ValueError(f"Invalid fx={fx} in intrinsics file: {intrinsics_npy}")
    return fx


def _rolling_median_1d(values: np.ndarray, window: int) -> np.ndarray:
    n = int(values.size)
    if n == 0:
        return values.astype(np.float32, copy=True)
    w = max(1, int(window))
    if w == 1:
        return values.astype(np.float32, copy=True)
    half = w // 2
    out = np.empty(n, dtype=np.float32)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out[i] = float(np.median(values[lo:hi]))
    return out


def _persistent_runs(mask: np.ndarray, min_len: int) -> np.ndarray:
    out = np.zeros_like(mask, dtype=bool)
    n = int(mask.size)
    i = 0
    while i < n:
        if not bool(mask[i]):
            i += 1
            continue
        j = i + 1
        while j < n and bool(mask[j]):
            j += 1
        if (j - i) >= int(max(1, min_len)):
            out[i:j] = True
        i = j
    return out


def _compute_focal_lock(
    f_pred: np.ndarray,
    *,
    width: int,
    mode: str,
    zoom_window: int,
    zoom_threshold_log: float,
    zoom_min_run: int,
    clip_min_ratio: float,
    clip_max_ratio: float,
) -> tuple[np.ndarray, np.ndarray]:
    if f_pred.ndim != 1:
        raise ValueError(f"Expected 1D focal sequence, got {f_pred.shape}.")
    if f_pred.size == 0:
        return f_pred.astype(np.float32), np.zeros(0, dtype=np.int32)
    f_safe = np.maximum(f_pred.astype(np.float32), 1e-6)
    log_f = np.log(f_safe).astype(np.float32)
    locked = np.empty_like(f_safe, dtype=np.float32)
    segments = np.zeros_like(f_safe, dtype=np.int32)

    mode_l = str(mode).lower()
    if mode_l == "none":
        locked[:] = f_safe
        return locked.astype(np.float32), segments.astype(np.int32)
    elif mode_l == "median":
        f_lock = float(np.exp(np.median(log_f)))
        locked[:] = f_lock
    elif mode_l == "piecewise":
        local_med = _rolling_median_1d(log_f, max(1, int(zoom_window)))
        candidate = np.abs(log_f - local_med) > float(max(0.0, zoom_threshold_log))
        persistent = _persistent_runs(candidate, max(1, int(zoom_min_run)))
        boundaries = {0, int(f_safe.size)}
        i = 0
        while i < persistent.size:
            if not bool(persistent[i]):
                i += 1
                continue
            j = i + 1
            while j < persistent.size and bool(persistent[j]):
                j += 1
            boundaries.add(i)
            boundaries.add(j)
            i = j
        points = sorted(boundaries)
        seg_id = 0
        for lo, hi in zip(points[:-1], points[1:]):
            if hi <= lo:
                continue
            seg_lock = float(np.exp(np.median(log_f[lo:hi])))
            locked[lo:hi] = seg_lock
            segments[lo:hi] = seg_id
            seg_id += 1
    else:
        raise ValueError(f"Unsupported focal lock mode: {mode}")

    f_min = float(clip_min_ratio) * float(width)
    f_max = float(clip_max_ratio) * float(width)
    if f_max <= f_min:
        raise ValueError(f"Invalid focal clamp range: min={f_min}, max={f_max}.")
    locked = np.clip(locked, f_min, f_max).astype(np.float32)
    return locked, segments.astype(np.int32)


def _calibration_frame_indices(frame_count: int, maximum_samples: int) -> np.ndarray:
    if frame_count < 1:
        raise ValueError("Focal calibration requires at least one frame.")
    if maximum_samples < 1:
        raise ValueError("focal_calibration_samples must be positive.")
    sample_count = min(frame_count, maximum_samples)
    return np.unique(np.rint(np.linspace(0, frame_count - 1, sample_count)).astype(np.int64))


def _estimate_recording_focal(
    rgb_paths: Sequence[Path],
    *,
    model: depth_pro.DepthPro,
    autocast_dtype: torch.dtype,
    device: torch.device,
    maximum_samples: int,
    focal_clip_min_ratio: float,
    focal_clip_max_ratio: float,
    progress: Optional[tqdm] = None,
) -> tuple[float, dict[str, Any]]:
    indices = _calibration_frame_indices(len(rgb_paths), maximum_samples)
    if progress is not None:
        progress.reset(total=len(indices))
        progress.set_description_str("Focal calibration")
        progress.refresh()
    predictions: list[float] = []
    frame_width: int | None = None
    for index in indices:
        frame_uint8 = load_rgb_image(rgb_paths[int(index)], device=device)
        if frame_width is None:
            frame_width = int(frame_uint8.shape[-1])
        input_tensor = preprocess_frame(frame_uint8, precision=torch.float32)
        with (
            torch.no_grad(),
            torch.autocast(
                device_type=device.type,
                dtype=autocast_dtype,
                enabled=(autocast_dtype != torch.float32),
            ),
        ):
            prediction = model.infer(input_tensor, f_px=None)
        focal = prediction.get("focallength_px")
        if focal is None:
            raise RuntimeError("Depth Pro did not return focal length during calibration.")
        value = (
            float(focal.detach().float().cpu().reshape(-1)[0].item())
            if torch.is_tensor(focal)
            else float(focal)
        )
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid focal prediction at frame {int(index)}: {value}.")
        predictions.append(value)
        if progress is not None:
            progress.update()
    if progress is not None:
        progress.close()
    assert frame_width is not None
    locked, _ = _compute_focal_lock(
        np.asarray(predictions, dtype=np.float32),
        width=frame_width,
        mode="median",
        zoom_window=1,
        zoom_threshold_log=0.0,
        zoom_min_run=1,
        clip_min_ratio=focal_clip_min_ratio,
        clip_max_ratio=focal_clip_max_ratio,
    )
    focal_length_px = float(locked[0])
    report = {
        "policy": "recording-locked-geometric-median",
        "input_domain": "source-left-unrectified",
        "sample_frame_indices": indices.tolist(),
        "sample_focal_predictions_px": predictions,
        "locked_focal_length_px": focal_length_px,
        "image_width": frame_width,
    }
    return focal_length_px, report


def save_recording_focal(
    rgb_paths: Sequence[Path], out_dir: Path, *, prefix: str, **calibration_kwargs: Any
) -> None:
    """Commit just the calibration needed by an independent video-depth backend."""
    focal, report = _estimate_recording_focal(rgb_paths, **calibration_kwargs)
    out_dir.mkdir(parents=True, exist_ok=True)
    series = out_dir / f"{prefix}_focal_locked_px_series.npy"
    temporary = series.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, np.full(len(rgb_paths), focal, dtype=np.float32))
    temporary.replace(series)
    manifest = out_dir / f"{prefix}_focal_calibration.json"
    temporary = manifest.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(manifest)


def create_lut(device: torch.device) -> torch.Tensor:
    """Inferno colormap LUT as uint8 on the given device."""
    from matplotlib import colormaps

    lut_np = (colormaps["inferno"](np.linspace(0, 1, 256))[:, :3] * 255).astype("uint8")
    return torch.as_tensor(lut_np, device=device, dtype=torch.uint8)


def depth_to_colormap_cuda(depth: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
    """Convert depth (meters) to a uint8 RGB colormap image on CUDA.
    Standard Normalization: Close = Index 0 (Dark), Far = Index 255 (Bright).
    """
    if depth.dim() == 2:
        depth = depth.unsqueeze(0)
    finite = torch.isfinite(depth)

    if not finite.any():
        H, W = depth.shape[-2], depth.shape[-1]
        return torch.zeros((3, H, W), device=depth.device, dtype=torch.uint8)

    d = depth[finite]
    # Robust normalization
    vmin = torch.quantile(d, 0.02)
    vmax = torch.quantile(d, 0.98)

    if vmax <= vmin:
        vmin = torch.min(d)
        vmax = torch.max(d)

    # Scale: 0.0 (Close) to 1.0 (Far)
    scale_raw = (depth - vmin) / (vmax - vmin + 1e-8)
    scale = torch.clamp(scale_raw, 0, 1)

    scale[~finite] = 0.0

    idx = (scale * 255).to(torch.long).squeeze(0)
    rgb = lut[idx]  # HxWx3
    return rgb.permute(2, 0, 1).contiguous()  # CHW uint8


def preprocess_frame(frame_chw_uint8: torch.Tensor, precision: torch.dtype) -> torch.Tensor:
    """Normalize uint8 CHW to model input range [-1,1]."""
    frame = frame_chw_uint8.float().div_(255.0)
    frame = (frame - 0.5) / 0.5
    return frame.to(dtype=precision).unsqueeze(0)


class _DepthProCorpusProvider:
    def __init__(
        self,
        model: torch.nn.Module,
        *,
        autocast_dtype: torch.dtype,
        device: torch.device,
        compiled: bool,
    ) -> None:
        self.model = model
        self.autocast_dtype = autocast_dtype
        self.device = device
        self.compiled = compiled

    def __call__(
        self,
        rgb: torch.Tensor,
        *,
        focal_length_px: float | None = None,
    ) -> torch.Tensor:
        if rgb.shape[0] != 1:
            raise ValueError("Depth Pro corpus preprocessing expects one frame at a time.")
        if focal_length_px is None or focal_length_px <= 0:
            raise ValueError(
                "Canonical Depth Pro corpus preprocessing requires a known positive focal length."
            )
        model_input = rgb.mul(2).sub(1)
        with (
            torch.inference_mode(),
            torch.autocast(
                device_type=self.device.type,
                dtype=self.autocast_dtype,
                enabled=self.device.type == "cuda" and self.autocast_dtype != torch.float32,
            ),
        ):
            prediction = self.model.infer(model_input, f_px=float(focal_length_px))
        return prediction["depth"].float()

    def config_sha256(self) -> str:
        payload = {
            "autocast_dtype": str(self.autocast_dtype),
            "compiled": self.compiled,
            "depth_convention": "metric-optical-axis",
            "focal_policy": "dataset-intrinsics-fx",
            "input_normalization": "rgb-[0,1]-to-[-1,1]",
            "model": "depth-pro-v1",
        }
        encoded = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        return hashlib.sha256(encoded).hexdigest()


def tensor_from_decoded_frame(frame) -> torch.Tensor:
    """Convert VPF DecodedFrame to CUDA uint8 tensor CHW."""
    t = torch_dlpack.from_dlpack(frame)
    if t.dim() != 3:
        raise ValueError(f"Unexpected decoded frame dims: {t.shape}")
    if t.shape[0] in (3, 4):  # CHW
        return t[:3].contiguous()
    if t.shape[-1] in (3, 4):  # HWC
        return t[..., :3].permute(2, 0, 1).contiguous()
    raise ValueError(f"Cannot interpret decoded frame shape: {t.shape}")


def encode_frame(encoder: Any, frame_chw_uint8: torch.Tensor, pic_flags: int = 0) -> bytes:
    """Encode a CHW uint8 tensor living on CUDA."""
    return encoder.Encode(frame_chw_uint8, pic_flags)


def flush_encoder(encoder: Any, device: torch.device) -> bytes:
    """Send EOS to encoder and return remaining bytes."""
    return encoder.EndEncode()


@dataclass(frozen=True)
class _PrefetchedFrame:
    index: int
    path: Path
    rgb: torch.Tensor
    load_ms: float


@dataclass(frozen=True)
class _ArtifactWriteResult:
    focal_length_px: float
    load_ms: float
    upload_ms: float
    preprocess_ms: float
    inference_ms: float
    download_ms: float
    output_ms: float


def _load_prefetched_frame(index: int, path: Path, *, pin_memory: bool) -> _PrefetchedFrame:
    started_at = time.perf_counter()
    rgb = _load_rgb_image_cpu(path, pin_memory=pin_memory)
    return _PrefetchedFrame(
        index=index,
        path=path,
        rgb=rgb,
        load_ms=(time.perf_counter() - started_at) * 1000.0,
    )


def _prefetch_rgb_frames(
    paths: Sequence[Path],
    *,
    workers: int,
    capacity: int,
    pin_memory: bool,
) -> Iterator[_PrefetchedFrame]:
    """Load frames concurrently while yielding them in deterministic source order."""
    if workers < 1 or capacity < 1:
        raise ValueError("I/O worker count and prefetch capacity must be positive.")
    iterator = iter(enumerate(paths))
    pending: deque[Future[_PrefetchedFrame]] = deque()
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="depth-rgb") as executor:
        for _ in range(min(capacity, len(paths))):
            index, path = next(iterator)
            pending.append(
                executor.submit(_load_prefetched_frame, index, path, pin_memory=pin_memory)
            )
        while pending:
            yield pending.popleft().result()
            try:
                index, path = next(iterator)
            except StopIteration:
                continue
            pending.append(
                executor.submit(_load_prefetched_frame, index, path, pin_memory=pin_memory)
            )


def _write_depth_artifacts(
    *,
    completion: torch.cuda.Event,
    timing_events: dict[str, tuple[torch.cuda.Event, torch.cuda.Event]],
    depth_cpu: torch.Tensor,
    retained_rgb_cpu: torch.Tensor,
    index: int,
    rgb_path: Path,
    depth_dir: Path,
    mask_dir: Path,
    inv_dir: Path | None,
    gt_dir: Path | None,
    gt_scale: float,
    prefix: str,
    focal_length_px: float,
    load_ms: float,
) -> _ArtifactWriteResult:
    completion.synchronize()
    del retained_rgb_cpu  # Its lifetime protects the non-blocking pinned-memory upload.
    output_started_at = time.perf_counter()
    depth = depth_cpu.numpy()
    np.save(depth_dir / f"{prefix}_depth_{index:06d}.npy", depth)
    np.save(
        depth_dir / f"{prefix}_focal_px_{index:06d}.npy",
        np.array([focal_length_px], dtype=np.float32),
    )
    inv = np.zeros_like(depth, dtype=np.float32)
    valid = np.isfinite(depth) & (depth > 0)
    inv[valid] = 1.0 / (depth[valid] + 1e-8)
    if inv_dir is not None:
        np.save(inv_dir / f"{prefix}_invdepth_{index:06d}.npy", inv)
    np.save(depth_dir / f"{prefix}_g_invdepth_{index:06d}.npy", _grad_mag(inv))

    if gt_dir is not None:
        gt_path = find_matching_gt(rgb_path.stem, gt_dir, prefix=prefix)
        if gt_path is None:
            tried = ", ".join(path.name for path in _gt_candidates(rgb_path.stem, gt_dir, prefix))
            raise FileNotFoundError(
                f"Missing GT depth for frame {index} ({rgb_path.name}) in {gt_dir}. Tried: {tried}"
            )
        gt_depth = load_gt_depth(gt_path, scale=gt_scale)
        mask = (np.isfinite(gt_depth) & (gt_depth > 0)).astype(np.uint8)
        np.save(mask_dir / f"{prefix}_m_gt_{index:06d}.npy", mask)

    stage_ms = {name: start.elapsed_time(end) for name, (start, end) in timing_events.items()}
    return _ArtifactWriteResult(
        focal_length_px=focal_length_px,
        load_ms=load_ms,
        upload_ms=stage_ms["upload"],
        preprocess_ms=stage_ms["preprocess"],
        inference_ms=stage_ms["inference"],
        download_ms=stage_ms["download"],
        output_ms=(time.perf_counter() - output_started_at) * 1000.0,
    )


def _fixed_focal_cuda_depth_pass(
    rgb_paths: Sequence[Path],
    *,
    depth_dir: Path,
    mask_dir: Path,
    inv_dir: Path | None,
    gt_dir: Path | None,
    gt_scale: float,
    prefix: str,
    model: depth_pro.DepthPro,
    device: torch.device,
    focal_length_px: float,
    io_workers: int,
    prefetch_frames: int,
    output_workers: int,
    max_pending_writes: int,
    progress: Optional[tqdm],
) -> tuple[np.ndarray, int, dict[str, Any]]:
    """Run a bounded fixed-focal pipeline with overlapped CPU, CUDA, and output work."""
    if output_workers < 1 or max_pending_writes < 1:
        raise ValueError("Output worker count and pending-write capacity must be positive.")
    current_stream = torch.cuda.current_stream(device)
    upload_stream = torch.cuda.Stream(device=device)
    download_stream = torch.cuda.Stream(device=device)
    pending: deque[Future[_ArtifactWriteResult]] = deque()
    results: list[_ArtifactWriteResult] = []
    frame_width: int | None = None
    started_at = time.perf_counter()

    def collect(future: Future[_ArtifactWriteResult]) -> None:
        results.append(future.result())
        if progress is not None:
            progress.update()

    with ThreadPoolExecutor(
        max_workers=output_workers,
        thread_name_prefix="depth-output",
    ) as output_executor:
        for frame in _prefetch_rgb_frames(
            rgb_paths,
            workers=io_workers,
            capacity=prefetch_frames,
            pin_memory=True,
        ):
            if frame_width is None:
                frame_width = int(frame.rgb.shape[-1])
            while len(pending) >= max_pending_writes:
                collect(pending.popleft())

            upload_start = torch.cuda.Event(enable_timing=True)
            upload_end = torch.cuda.Event(enable_timing=True)
            preprocess_start = torch.cuda.Event(enable_timing=True)
            preprocess_end = torch.cuda.Event(enable_timing=True)
            with torch.cuda.stream(upload_stream):
                upload_start.record()
                frame_cuda = frame.rgb.to(device=device, non_blocking=True)
                upload_end.record()
                preprocess_start.record()
                model_input = preprocess_frame(frame_cuda, precision=torch.float32)
                preprocess_end.record()

            current_stream.wait_event(preprocess_end)
            model_input.record_stream(current_stream)
            inference_start = torch.cuda.Event(enable_timing=True)
            inference_end = torch.cuda.Event(enable_timing=True)
            inference_start.record(current_stream)
            prediction = model.infer(model_input, f_px=focal_length_px)
            inference_end.record(current_stream)

            download_start = torch.cuda.Event(enable_timing=True)
            download_end = torch.cuda.Event(enable_timing=True)
            with torch.cuda.stream(download_stream):
                download_stream.wait_event(inference_end)
                download_start.record()
                depth_gpu = prediction["depth"].detach().float()
                depth_cpu = torch.empty(
                    depth_gpu.shape,
                    dtype=torch.float32,
                    device="cpu",
                    pin_memory=True,
                )
                depth_cpu.copy_(depth_gpu, non_blocking=True)
                download_end.record()
                depth_gpu.record_stream(download_stream)

            pending.append(
                output_executor.submit(
                    _write_depth_artifacts,
                    completion=download_end,
                    timing_events={
                        "upload": (upload_start, upload_end),
                        "preprocess": (preprocess_start, preprocess_end),
                        "inference": (inference_start, inference_end),
                        "download": (download_start, download_end),
                    },
                    depth_cpu=depth_cpu,
                    retained_rgb_cpu=frame.rgb,
                    index=frame.index,
                    rgb_path=frame.path,
                    depth_dir=depth_dir,
                    mask_dir=mask_dir,
                    inv_dir=inv_dir,
                    gt_dir=gt_dir,
                    gt_scale=gt_scale,
                    prefix=prefix,
                    focal_length_px=focal_length_px,
                    load_ms=frame.load_ms,
                )
            )

        while pending:
            collect(pending.popleft())

    torch.cuda.synchronize(device)
    wall_s = time.perf_counter() - started_at
    if frame_width is None:
        raise RuntimeError("No RGB frames were processed.")

    def stage(name: str) -> dict[str, float]:
        values = [float(getattr(result, f"{name}_ms")) for result in results]
        return {
            "mean_ms": float(np.mean(values)),
            "median_ms": float(np.median(values)),
            "p95_ms": float(np.percentile(values, 95)),
        }

    report = {
        "schema_version": "depth-pro-pipelined-pass-v1",
        "frame_count": len(results),
        "wall_time_s": wall_s,
        "throughput_fps": len(results) / wall_s,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        "pipeline": {
            "io_workers": io_workers,
            "prefetch_frames": prefetch_frames,
            "output_workers": output_workers,
            "max_pending_writes": max_pending_writes,
            "pinned_memory": True,
            "asynchronous_h2d": True,
            "asynchronous_d2h": True,
        },
        "stage_service_time": {
            name: stage(name)
            for name in ("load", "upload", "preprocess", "inference", "download", "output")
        },
    }
    focal_series = np.full(len(results), focal_length_px, dtype=np.float32)
    return focal_series, frame_width, report


def process_dataset_dir(
    rgb_dir: Path,
    out_dir: Path,
    gt_dir: Optional[Path],
    *,
    prefix: str,
    save_invdepth: bool,
    gt_scale: float,
    output_format: str,
    model: depth_pro.DepthPro,
    autocast_dtype: torch.dtype,
    device: torch.device,
    f_px: Optional[float],
    auto_focal: bool = False,
    focal_lock_mode: str = "none",
    zoom_window: int = 31,
    zoom_threshold_log: float = 0.08,
    zoom_min_run: int = 6,
    focal_clip_min_ratio: float = 0.25,
    focal_clip_max_ratio: float = 3.0,
    focal_calibration_samples: int = 32,
    focal_progress: Optional[tqdm] = None,
    progress: Optional[tqdm] = None,
    progress_label: Optional[str] = None,
    io_workers: int = min(4, os.cpu_count() or 1),
    prefetch_frames: int = 8,
    output_workers: int = 2,
    max_pending_writes: int = 8,
    pipelined_io: bool = True,
) -> dict[str, Any] | None:
    if output_format != "npy":
        raise ValueError("Dataset mode supports only --format npy.")

    if not rgb_dir.exists():
        raise FileNotFoundError(f"rgb-dir not found: {rgb_dir}")

    rgb_paths = sorted(
        [p for p in rgb_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
    )
    if not rgb_paths:
        raise ValueError(f"No RGB frames found in {rgb_dir}")
    lock_mode = str(focal_lock_mode).lower()
    locked_inference_focal: float | None = None
    focal_calibration: dict[str, Any] | None = None
    if auto_focal and lock_mode == "median":
        locked_inference_focal, focal_calibration = _estimate_recording_focal(
            rgb_paths,
            model=model,
            autocast_dtype=autocast_dtype,
            device=device,
            maximum_samples=focal_calibration_samples,
            focal_clip_min_ratio=focal_clip_min_ratio,
            focal_clip_max_ratio=focal_clip_max_ratio,
            progress=focal_progress,
        )
    if progress is not None:
        progress.reset(total=len(rgb_paths))
        progress.set_description_str("Depth estimation")
        if progress_label:
            progress.set_postfix_str(progress_label, refresh=False)
        progress.refresh()

    depth_dir = out_dir
    mask_dir = depth_dir / "m_gt"
    inv_dir = depth_dir / "invdepth" if save_invdepth else None
    depth_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    if inv_dir:
        inv_dir.mkdir(parents=True, exist_ok=True)

    has_gt = gt_dir is not None
    if has_gt and gt_dir is not None and not gt_dir.exists():
        raise FileNotFoundError(f"GT dir not found: {gt_dir}")

    inference_focal = (
        locked_inference_focal
        if locked_inference_focal is not None
        else None
        if auto_focal
        else float(cast(float, f_px))
    )
    performance_report: dict[str, Any] | None = None
    if pipelined_io and device.type == "cuda" and inference_focal is not None:
        torch.cuda.reset_peak_memory_stats(device)
        focal_pred_np, frame_width, performance_report = _fixed_focal_cuda_depth_pass(
            rgb_paths,
            depth_dir=depth_dir,
            mask_dir=mask_dir,
            inv_dir=inv_dir,
            gt_dir=gt_dir if has_gt else None,
            gt_scale=gt_scale,
            prefix=prefix,
            model=model,
            device=device,
            focal_length_px=inference_focal,
            io_workers=io_workers,
            prefetch_frames=prefetch_frames,
            output_workers=output_workers,
            max_pending_writes=max_pending_writes,
            progress=progress,
        )
    else:
        focal_pred_series: List[float] = []
        frame_width = None
        sequential_started_at = time.perf_counter()
        for idx, rgb_path in enumerate(rgb_paths):
            frame_uint8 = load_rgb_image(rgb_path, device=device)
            if frame_width is None:
                frame_width = int(frame_uint8.shape[-1])
            inp = preprocess_frame(frame_uint8, precision=torch.float32)
            with (
                torch.no_grad(),
                torch.autocast(
                    device_type=device.type,
                    dtype=autocast_dtype,
                    enabled=(device.type == "cuda" and autocast_dtype != torch.float32),
                ),
            ):
                pred = model.infer(inp, f_px=inference_focal)
            depth = pred["depth"].squeeze(0).detach().cpu().numpy()
            focal_pred_raw = pred.get("focallength_px")
            if focal_pred_raw is None:
                if auto_focal:
                    raise RuntimeError(
                        "DepthPro infer did not return focallength_px in auto-focal mode."
                    )
                focal_pred = float(cast(float, f_px))
            elif torch.is_tensor(focal_pred_raw):
                focal_pred = float(focal_pred_raw.detach().float().cpu().reshape(-1)[0].item())
            else:
                focal_pred = float(focal_pred_raw)
            if not np.isfinite(focal_pred) or focal_pred <= 0.0:
                raise ValueError(f"Invalid predicted focal at frame {idx}: {focal_pred}.")
            focal_pred_series.append(focal_pred)

            np.save(depth_dir / f"{prefix}_depth_{idx:06d}.npy", depth)
            np.save(
                depth_dir / f"{prefix}_focal_px_{idx:06d}.npy",
                np.array([focal_pred], dtype=np.float32),
            )
            inv = np.zeros_like(depth, dtype=np.float32)
            valid = np.isfinite(depth) & (depth > 0)
            inv[valid] = 1.0 / (depth[valid] + 1e-8)
            if inv_dir:
                np.save(inv_dir / f"{prefix}_invdepth_{idx:06d}.npy", inv)
            np.save(depth_dir / f"{prefix}_g_invdepth_{idx:06d}.npy", _grad_mag(inv))

            if has_gt:
                assert gt_dir is not None
                gt_path = find_matching_gt(rgb_path.stem, gt_dir, prefix=prefix)
                if gt_path is None:
                    tried = ", ".join(
                        path.name for path in _gt_candidates(rgb_path.stem, gt_dir, prefix)
                    )
                    raise FileNotFoundError(
                        f"Missing GT depth for frame {idx} ({rgb_path.name}) in {gt_dir}. "
                        f"Tried: {tried}"
                    )
                gt_depth = load_gt_depth(gt_path, scale=gt_scale)
                mask = (np.isfinite(gt_depth) & (gt_depth > 0)).astype(np.uint8)
                np.save(mask_dir / f"{prefix}_m_gt_{idx:06d}.npy", mask)

            if progress is not None:
                progress.update(1)
            elif (idx + 1) % 50 == 0:
                print(f"Processed {idx + 1}/{len(rgb_paths)} frames", end="\r")
        focal_pred_np = np.asarray(focal_pred_series, dtype=np.float32)
        sequential_wall_s = time.perf_counter() - sequential_started_at
        performance_report = {
            "schema_version": "depth-pro-sequential-pass-v1",
            "frame_count": len(rgb_paths),
            "wall_time_s": sequential_wall_s,
            "throughput_fps": len(rgb_paths) / sequential_wall_s,
            "pipeline": {
                "overlapped": False,
                "pinned_memory": device.type == "cuda",
                "asynchronous_output": False,
            },
        }
    if frame_width is None:
        raise RuntimeError("No RGB frames were processed.")
    focal_locked_np, segment_ids = _compute_focal_lock(
        focal_pred_np,
        width=int(frame_width),
        mode=lock_mode,
        zoom_window=int(zoom_window),
        zoom_threshold_log=float(zoom_threshold_log),
        zoom_min_run=int(zoom_min_run),
        clip_min_ratio=float(focal_clip_min_ratio),
        clip_max_ratio=float(focal_clip_max_ratio),
    )
    np.save(depth_dir / f"{prefix}_focal_px_series.npy", focal_pred_np)
    np.save(depth_dir / f"{prefix}_focal_locked_px_series.npy", focal_locked_np)
    np.save(depth_dir / f"{prefix}_focal_segment_id.npy", segment_ids)
    for idx, f_lock in enumerate(focal_locked_np):
        np.save(
            depth_dir / f"{prefix}_focal_locked_px_{idx:06d}.npy",
            np.array([float(f_lock)], dtype=np.float32),
        )

    if not np.allclose(focal_pred_np, focal_locked_np, rtol=0.0, atol=1e-6):
        for idx, (f_pred, f_lock) in enumerate(zip(focal_pred_np, focal_locked_np)):
            scale = float(f_lock / max(f_pred, 1e-6))
            if abs(scale - 1.0) < 1e-6:
                continue
            depth_path = depth_dir / f"{prefix}_depth_{idx:06d}.npy"
            depth = np.load(depth_path).astype(np.float32)
            depth = depth * scale
            np.save(depth_path, depth)
            inv = np.zeros_like(depth, dtype=np.float32)
            valid = np.isfinite(depth) & (depth > 0)
            inv[valid] = 1.0 / (depth[valid] + 1e-8)
            if inv_dir:
                np.save(inv_dir / f"{prefix}_invdepth_{idx:06d}.npy", inv)
            g_inv = _grad_mag(inv)
            np.save(depth_dir / f"{prefix}_g_invdepth_{idx:06d}.npy", g_inv)

    meta = {
        "mode": lock_mode,
        "zoom_window": int(zoom_window),
        "zoom_threshold_log": float(zoom_threshold_log),
        "zoom_min_run": int(zoom_min_run),
        "clip_min_ratio": float(focal_clip_min_ratio),
        "clip_max_ratio": float(focal_clip_max_ratio),
        "calibration": focal_calibration,
    }
    (depth_dir / f"{prefix}_focal_lock_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    if performance_report is not None:
        (depth_dir / f"{prefix}_performance.json").write_text(
            json.dumps(performance_report, indent=2) + "\n",
            encoding="utf-8",
        )

    if progress is None:
        print(f"Finished dataset mode: {len(rgb_paths)} frames → {depth_dir}")
    else:
        progress.refresh()
    return performance_report


def collect_sequence_dirs(roots: Sequence[Path]) -> List[Path]:
    seqs: List[Path] = []
    for root in roots:
        if not root.exists():
            raise FileNotFoundError(f"Prepared dataset root not found: {root}")
        if (root / "image").is_dir():
            seqs.append(root)
            continue
        for child in sorted(root.iterdir()):
            if child.is_dir() and (child / "image").is_dir():
                seqs.append(child)
    return seqs


def remux_raw_to_mp4(raw_path: Path, mp4_path: Path, codec: str) -> bool:
    """Remux raw stream to MP4."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        print("ffmpeg not found; cannot remux raw stream to mp4.")
        return False
    input_fmt = "hevc" if codec.lower() == "hevc" else "h264"
    cmd = [
        ffmpeg_bin,
        "-y",
        "-f",
        input_fmt,
        "-i",
        str(raw_path),
        "-c",
        "copy",
        str(mp4_path),
    ]
    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        if res.returncode != 0:
            print("ffmpeg remux failed:")
            print(res.stderr.decode(errors="ignore"))
            return False
        return True
    except Exception as exc:
        print(f"ffmpeg remux exception: {exc}")
        return False


def main() -> None:
    args = parse_args()
    if args.focal_only and (
        args.rgb_dir is None
        or args.out_dir is None
        or not args.auto_focal
        or args.focal_lock_mode != "median"
        or args.format != "npy"
    ):
        raise ValueError(
            "--focal-only requires --rgb-dir, --out-dir, --auto-focal, "
            "--focal-lock-mode median, and --format npy."
        )
    if args.video is None and args.rgb_dir is None and args.roots is None and args.manifest is None:
        raise SystemExit(
            "Provide --video, --rgb-dir, --roots, or --manifest (or set one in --config)."
        )
    if args.video is not None and not isinstance(args.video, Path):
        args.video = Path(args.video)
    if args.rgb_dir is not None and not isinstance(args.rgb_dir, Path):
        args.rgb_dir = Path(args.rgb_dir)
    if args.roots is not None:
        if isinstance(args.roots, (str, Path)):
            args.roots = [args.roots]
        args.roots = [Path(r) for r in args.roots]
    if args.manifest is not None and not isinstance(args.manifest, Path):
        args.manifest = Path(args.manifest)
    if args.out_dir is not None and not isinstance(args.out_dir, Path):
        args.out_dir = Path(args.out_dir)
    if args.gt_dir is not None and not isinstance(args.gt_dir, Path):
        args.gt_dir = Path(args.gt_dir)
    if args.intrinsics_npy is not None and not isinstance(args.intrinsics_npy, Path):
        args.intrinsics_npy = Path(args.intrinsics_npy)
    queue_settings = {
        "io_workers": args.io_workers,
        "prefetch_frames": args.prefetch_frames,
        "output_workers": args.output_workers,
        "max_pending_writes": args.max_pending_writes,
    }
    invalid_queue_settings = [name for name, value in queue_settings.items() if value < 1]
    if invalid_queue_settings:
        raise ValueError(
            "Depth pipeline worker and queue settings must be positive: "
            + ", ".join(invalid_queue_settings)
        )
    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device required for DepthPro inference.")

    device = torch.device(f"cuda:{args.gpu_id}")

    prec_map = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }
    if args.precision == "auto":
        autocast_dtype = torch.bfloat16
    else:
        autocast_dtype = prec_map[args.precision]

    print("Initializing Depth Pro model...", flush=True)
    setup_started_at = time.perf_counter()
    model, _ = depth_pro.create_model_and_transforms(
        device=device,
        precision=None,
        autocast_dtype=autocast_dtype,
        compile_model=args.compile and device.type == "cuda",
    )
    model = model.to(device).eval()
    print(
        f"Depth Pro model initialized in {time.perf_counter() - setup_started_at:.2f}s.",
        flush=True,
    )

    if args.focal_only:
        frames = sorted(
            path
            for path in args.rgb_dir.iterdir()
            if path.suffix.lower() in {".png", ".jpg", ".jpeg"}
        )
        save_recording_focal(
            frames,
            args.out_dir,
            prefix=args.prefix,
            model=model,
            autocast_dtype=autocast_dtype,
            device=device,
            maximum_samples=args.focal_calibration_samples,
            focal_clip_min_ratio=args.focal_clip_min_ratio,
            focal_clip_max_ratio=args.focal_clip_max_ratio,
            progress=tqdm(desc="Focal calibration", unit="frame"),
        )
        return

    if args.manifest is not None:
        if args.auto_focal:
            raise ValueError(
                "Canonical manifest preprocessing uses each sequence's known K.npy; "
                "auto_focal must be false."
            )
        manifest = load_training_manifest(args.manifest)
        checkpoint = Path("checkpoints/depth_pro.pt").resolve()
        actual_checkpoint_sha256 = sha256_file(checkpoint)
        if actual_checkpoint_sha256 != manifest.depth_provider.checkpoint_sha256:
            raise ValueError(
                "Depth Pro checkpoint identity does not match the training manifest: "
                f"expected {manifest.depth_provider.checkpoint_sha256}, "
                f"got {actual_checkpoint_sha256}."
            )
        splits = args.splits or ["train", "calibration", "validation", "test"]
        entries = [entry for split in splits for entry in manifest.entries(split)]
        provider = _DepthProCorpusProvider(
            model,
            autocast_dtype=autocast_dtype,
            device=device,
            compiled=bool(args.compile),
        )
        if provider.config_sha256() != manifest.depth_provider.config_sha256:
            raise ValueError(
                "Depth Pro configuration identity does not match the training manifest: "
                f"expected {manifest.depth_provider.config_sha256}, "
                f"got {provider.config_sha256()}."
            )
        counts = {"computed": 0, "reused": 0}
        with tqdm(
            total=sum(entry.frame_count for entry in entries),
            desc="Depth Pro corpus",
            unit="frame",
            dynamic_ncols=True,
            mininterval=0.2,
        ) as progress:
            for entry in entries:
                intrinsics_path = Path(entry.root) / "K.npy"
                if not intrinsics_path.is_file():
                    raise FileNotFoundError(
                        f"Canonical sequence has no known intrinsics: {intrinsics_path}."
                    )
                focal_length_px = _resolve_f_px(intrinsics_path, args.f_px)

                def update(status: str) -> None:
                    counts[status] += 1
                    progress.set_postfix(
                        sequence=entry.sequence_id,
                        computed=counts["computed"],
                        reused=counts["reused"],
                        refresh=False,
                    )
                    progress.update()

                precompute_depth_sequence(
                    entry,
                    provider,
                    manifest.depth_provider,
                    device=device,
                    focal_length_px=focal_length_px,
                    resume=args.resume,
                    progress=update,
                )
        print(
            f"Depth Pro corpus complete: {counts['computed']} computed, {counts['reused']} reused."
        )
        return

    # Prepared dataset mode
    if args.roots is not None:
        if args.out_dir is not None:
            raise ValueError("--out-dir is not used with --roots; outputs go to <seq>/depthpro.")
        seq_dirs = collect_sequence_dirs(args.roots)
        if not seq_dirs:
            raise SystemExit("No sequences found under --roots.")
        with (
            tqdm(
                total=len(seq_dirs),
                desc="Scenes",
                unit="scene",
                position=0,
                dynamic_ncols=True,
                leave=True,
            ) as macro_bar,
            tqdm(
                total=0,
                desc="Focal calibration",
                unit="frame",
                position=1,
                dynamic_ncols=True,
                leave=True,
                disable=not args.auto_focal,
                mininterval=0.2,
            ) as focal_bar,
            tqdm(
                total=0,
                desc="Depth estimation",
                unit="frame",
                position=2 if args.auto_focal else 1,
                dynamic_ncols=True,
                leave=True,
                mininterval=0.2,
            ) as micro_bar,
        ):
            for seq_dir in seq_dirs:
                rgb_dir = seq_dir / "image"
                out_dir = seq_dir / "depthpro"
                gt_dir = seq_dir / "depth"
                seq_intrinsics = seq_dir / "K.npy"
                if args.auto_focal:
                    f_px = None
                elif seq_intrinsics.exists():
                    f_px = _resolve_f_px(seq_intrinsics, args.f_px)
                else:
                    f_px = float(args.f_px)
                process_dataset_dir(
                    rgb_dir,
                    out_dir,
                    gt_dir,
                    prefix=args.prefix,
                    save_invdepth=args.save_invdepth,
                    gt_scale=args.gt_scale,
                    output_format=args.format,
                    model=model,
                    autocast_dtype=autocast_dtype,
                    device=device,
                    f_px=f_px,
                    auto_focal=bool(args.auto_focal),
                    focal_lock_mode=str(args.focal_lock_mode),
                    zoom_window=int(args.zoom_window),
                    zoom_threshold_log=float(args.zoom_threshold_log),
                    zoom_min_run=int(args.zoom_min_run),
                    focal_clip_min_ratio=float(args.focal_clip_min_ratio),
                    focal_clip_max_ratio=float(args.focal_clip_max_ratio),
                    focal_calibration_samples=int(args.focal_calibration_samples),
                    focal_progress=focal_bar if args.auto_focal else None,
                    progress=micro_bar,
                    progress_label=seq_dir.name,
                    io_workers=args.io_workers,
                    prefetch_frames=args.prefetch_frames,
                    output_workers=args.output_workers,
                    max_pending_writes=args.max_pending_writes,
                    pipelined_io=args.pipelined_io,
                )
                macro_bar.update(1)
        return

    # Dataset mode
    if args.rgb_dir is not None:
        if args.out_dir is None:
            raise ValueError("--out-dir is required with --rgb-dir.")
        f_px = None if args.auto_focal else _resolve_f_px(args.intrinsics_npy, args.f_px)
        with (
            tqdm(
                total=1,
                desc="Scenes",
                unit="scene",
                position=0,
                dynamic_ncols=True,
                leave=True,
            ) as macro_bar,
            tqdm(
                total=0,
                desc="Focal calibration",
                unit="frame",
                position=1,
                dynamic_ncols=True,
                leave=True,
                disable=not args.auto_focal,
                mininterval=0.2,
            ) as focal_bar,
            tqdm(
                total=0,
                desc="Depth estimation",
                unit="frame",
                position=2 if args.auto_focal else 1,
                dynamic_ncols=True,
                leave=True,
                mininterval=0.2,
            ) as micro_bar,
        ):
            process_dataset_dir(
                args.rgb_dir,
                args.out_dir,
                args.gt_dir,
                prefix=args.prefix,
                save_invdepth=args.save_invdepth,
                gt_scale=args.gt_scale,
                output_format=args.format,
                model=model,
                autocast_dtype=autocast_dtype,
                device=device,
                f_px=f_px,
                auto_focal=bool(args.auto_focal),
                focal_lock_mode=str(args.focal_lock_mode),
                zoom_window=int(args.zoom_window),
                zoom_threshold_log=float(args.zoom_threshold_log),
                zoom_min_run=int(args.zoom_min_run),
                focal_clip_min_ratio=float(args.focal_clip_min_ratio),
                focal_clip_max_ratio=float(args.focal_clip_max_ratio),
                focal_calibration_samples=int(args.focal_calibration_samples),
                focal_progress=focal_bar if args.auto_focal else None,
                progress=micro_bar,
                progress_label=args.rgb_dir.name,
                io_workers=args.io_workers,
                prefetch_frames=args.prefetch_frames,
                output_workers=args.output_workers,
                max_pending_writes=args.max_pending_writes,
                pipelined_io=args.pipelined_io,
            )
            macro_bar.update(1)
        return

    # Video mode (VPF path)
    if args.out_dir is None:
        raise ValueError("--out-dir is required with --video.")
    if cuda is None or nvc is None:
        raise ImportError("pycuda/PyNvVideoCodec not available; video mode requires VPF stack.")

    cuda_api = cast(Any, cuda)
    nvc_api = cast(Any, nvc)
    cuda_api.init()
    cuda_device = cuda_api.Device(args.gpu_id)
    cuda_ctx = cuda_device.retain_primary_context()
    encoder = None
    decoder = None
    outfile = None
    frame_idx = 0
    total_frames: Optional[int] = None
    npy_dir = None
    focal_pred_video: List[float] = []

    cuda_ctx.push()
    cuda_stream = cuda_api.Stream()

    try:
        decoder = nvc_api.SimpleDecoder(
            str(args.video),
            gpu_id=args.gpu_id,
            cuda_context=int(cuda_ctx.handle),
            cuda_stream=int(cuda_stream.handle),
            output_color_type=nvc_api.OutputColorType.RGB,
        )
        meta = decoder.get_stream_metadata()
        width, height = meta.width, meta.height
        fps = meta.average_fps if meta.average_fps > 0 else None
        total_frames = meta.num_frames if meta.num_frames > 0 else None
        print(
            f"Video info: {width}x{height} @ {fps or 'unknown'} fps, "
            f"total frames: {total_frames or 'unknown'}"
        )

        lut = create_lut(device)

        if args.format == "mp4":
            supported_presets = {f"p{i}" for i in range(1, 8)}
            preset = args.preset.strip().lower()
            if preset not in supported_presets:
                print(f"Preset {args.preset} is not one of p1..p7; using p4.")
                preset = "p4"
            preset = preset.upper()
            codec = "hevc"
            enc_params = {
                "codec": codec,
                "bitrate": args.bitrate,
                "fps": str(fps) if fps else None,
                "s": f"{width}x{height}",
                "rc": "cbr",
                "profile": "main",
                "gop": args.gop,
                "gpu": str(args.gpu_id),
                "preset": preset,
            }
            if args.surface_count > 0:
                enc_params["surfaces"] = str(args.surface_count)
            enc_params = {k: v for k, v in enc_params.items() if v is not None}

            # Use "ARGB" format.
            encoder = nvc_api.PyNvEncoder(
                width,
                height,
                "ARGB",
                int(cuda_ctx.handle),
                int(cuda_stream.handle),
                False,
                enc_params,
            )
            raw_ext = "h265" if codec.lower() == "hevc" else "h264"
            raw_path = args.out_dir / f"{args.video.stem}_depth.{raw_ext}"
            outfile = open(raw_path, "wb")

        frame_idx = 0
        npy_dir = args.out_dir / f"{args.video.stem}_npy" if args.format == "npy" else None
        if npy_dir:
            npy_dir.mkdir(parents=True, exist_ok=True)

        while True:
            if total_frames and frame_idx >= total_frames:
                break
            frames = decoder.get_batch_frames(1)
            if not frames:
                break

            frame_uint8 = tensor_from_decoded_frame(frames[0]).to(device, non_blocking=True)
            inp = preprocess_frame(frame_uint8, precision=torch.float32)

            with (
                torch.no_grad(),
                torch.autocast(
                    device_type=device.type,
                    dtype=autocast_dtype,
                    enabled=(autocast_dtype != torch.float32),
                ),
            ):
                pred = model.infer(inp, f_px=None)
            depth = pred["depth"]
            focal_pred_raw = pred.get("focallength_px")
            if focal_pred_raw is None:
                raise RuntimeError("DepthPro infer did not return focallength_px in video mode.")
            if torch.is_tensor(focal_pred_raw):
                focal_pred = float(focal_pred_raw.detach().float().cpu().reshape(-1)[0].item())
            else:
                focal_pred = float(focal_pred_raw)
            if not np.isfinite(focal_pred) or focal_pred <= 0.0:
                raise ValueError(
                    f"Invalid predicted focal at video frame {frame_idx}: {focal_pred}."
                )
            focal_pred_video.append(focal_pred)

            if args.format == "npy":
                assert npy_dir is not None
                np.save(npy_dir / f"depth_{frame_idx:06d}.npy", depth.cpu().numpy())
                np.save(
                    npy_dir / f"focal_px_{frame_idx:06d}.npy",
                    np.array([focal_pred], dtype=np.float32),
                )
            else:
                vis_chw = depth_to_colormap_cuda(depth, lut)
                vis_hwc = vis_chw.permute(1, 2, 0).contiguous()

                alpha = torch.full(
                    (vis_hwc.shape[0], vis_hwc.shape[1], 1),
                    255,
                    dtype=torch.uint8,
                    device=vis_hwc.device,
                )

                bgra = torch.cat(
                    [
                        vis_hwc[..., 2:3],
                        vis_hwc[..., 1:2],
                        vis_hwc[..., 0:1],
                        alpha,
                    ],
                    dim=2,
                )
                packet = encode_frame(encoder, bgra)
                if packet and outfile is not None:
                    outfile.write(packet)

            frame_idx += 1
            if frame_idx % 25 == 0:
                if total_frames:
                    ratio = min(max(frame_idx / total_frames, 0.0), 1.0)
                    bar = "#" * int(ratio * 30) + "-" * (30 - int(ratio * 30))
                    print(
                        f"\r[{bar}] {ratio * 100:5.1f}% ({frame_idx}/{total_frames})",
                        end="",
                        flush=True,
                    )
                else:
                    print(f"\r{frame_idx} frames", end="", flush=True)
    finally:
        if encoder and outfile:
            packet = flush_encoder(encoder, device)
            if packet:
                outfile.write(packet)
            outfile.close()
        elif outfile:
            outfile.close()
        cuda_stream.synchronize()
        encoder = None
        decoder = None
        cuda_ctx.pop()
        cuda_ctx.detach()

    if total_frames:
        ratio = min(max(frame_idx / total_frames, 0.0), 1.0)
        bar = "#" * int(ratio * 30) + "-" * (30 - int(ratio * 30))
        print(f"\r[{bar}] {ratio * 100:5.1f}% ({frame_idx}/{total_frames})")
    else:
        print(f"\rProcessed {frame_idx} frames")

    if args.format == "mp4" and outfile:
        final_mp4 = args.out_dir / f"{args.video.stem}_depth.mp4"
        raw_path = Path(outfile.name)
        if remux_raw_to_mp4(raw_path, final_mp4, codec="hevc"):
            print(f"Wrote depth visualization video: {final_mp4}")
        else:
            print(f"Remux to MP4 failed; raw stream left at: {raw_path}")
    elif args.format == "npy":
        assert npy_dir is not None
        focal_pred_np = np.asarray(focal_pred_video, dtype=np.float32)
        focal_locked_np, segment_ids = _compute_focal_lock(
            focal_pred_np,
            width=int(width),
            mode=str(args.focal_lock_mode).lower(),
            zoom_window=int(args.zoom_window),
            zoom_threshold_log=float(args.zoom_threshold_log),
            zoom_min_run=int(args.zoom_min_run),
            clip_min_ratio=float(args.focal_clip_min_ratio),
            clip_max_ratio=float(args.focal_clip_max_ratio),
        )
        np.save(npy_dir / "focal_px_series.npy", focal_pred_np)
        np.save(npy_dir / "focal_locked_px_series.npy", focal_locked_np)
        np.save(npy_dir / "focal_segment_id.npy", segment_ids)
        for idx, f_lock in enumerate(focal_locked_np):
            np.save(
                npy_dir / f"focal_locked_px_{idx:06d}.npy",
                np.array([float(f_lock)], dtype=np.float32),
            )
        if not np.allclose(focal_pred_np, focal_locked_np, rtol=0.0, atol=1e-6):
            for idx, (f_pred, f_lock) in enumerate(zip(focal_pred_np, focal_locked_np)):
                scale = float(f_lock / max(f_pred, 1e-6))
                if abs(scale - 1.0) < 1e-6:
                    continue
                path = npy_dir / f"depth_{idx:06d}.npy"
                depth_arr = np.load(path).astype(np.float32) * scale
                np.save(path, depth_arr)
        (npy_dir / "focal_lock_meta.json").write_text(
            json.dumps(
                {
                    "mode": str(args.focal_lock_mode).lower(),
                    "zoom_window": int(args.zoom_window),
                    "zoom_threshold_log": float(args.zoom_threshold_log),
                    "zoom_min_run": int(args.zoom_min_run),
                    "clip_min_ratio": float(args.focal_clip_min_ratio),
                    "clip_max_ratio": float(args.focal_clip_max_ratio),
                },
                indent=2,
            )
            + "\n"
        )
        print(f"Wrote per-frame depth .npy maps to: {npy_dir}")


if __name__ == "__main__":
    main()
