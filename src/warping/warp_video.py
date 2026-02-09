#!/usr/bin/env python3
"""Warp a monocular video into the opposite eye using metric depth maps."""

from __future__ import annotations

import argparse
import ctypes
import queue
import threading
from pathlib import Path
from typing import Any, Iterable, Optional, Tuple, cast

import imageio.v2 as imageio
import numpy as np
import PyNvVideoCodec as nvc
import torch
import torch.nn.functional as F
from matplotlib import colormaps
from tqdm import tqdm

try:
    from .warp import ForwardWarp
except ImportError:  # pragma: no cover - allow running as a script
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from warp import ForwardWarp  # type: ignore


_INFERNO_CMAP = colormaps["inferno"]


class NvVideoReader:
    """PyNvVideoCodec-backed video reader with a decord-like interface."""

    def __init__(
        self,
        path: Path,
        *,
        device: Optional[torch.device] = None,
        use_device_memory: bool = False,
        output_color_type: Any = cast(Any, nvc).OutputColorType.RGB,
    ) -> None:
        self._device = device
        self._use_device_memory = use_device_memory
        self._output_color_type = output_color_type

        gpu_id = 0
        if device is not None and device.type == "cuda":
            gpu_id = device.index if device.index is not None else 0
            if use_device_memory:
                with torch.cuda.device(gpu_id):
                    torch.cuda.init()

        nvc_api = cast(Any, nvc)
        self._decoder = nvc_api.CreateSimpleDecoder(
            str(path),
            gpuid=gpu_id,
            useDeviceMemory=use_device_memory,
            decoderCacheSize=1,
            outputColorType=output_color_type,
        )
        self._meta = self._decoder.get_stream_metadata()
        self.width = int(self._meta.width)
        self.height = int(self._meta.height)
        self._num_frames = int(self._meta.num_frames)
        self._fps = float(self._meta.average_fps) if self._meta.average_fps > 0 else 30.0

    def __len__(self) -> int:
        return self._num_frames

    def get_avg_fps(self) -> float:
        return self._fps

    def get_batch(self, indices: Iterable[int]) -> "np.ndarray | torch.Tensor":
        idx_list = [int(i) for i in indices]
        if not idx_list:
            raise ValueError("Empty frame index batch")
        frames = self._decoder.get_batch_frames_by_index(idx_list)
        if len(frames) != len(idx_list):
            raise RuntimeError("Decoder returned unexpected batch length")

        if self._use_device_memory:
            tensors = []
            for frame in frames:
                try:
                    tensor = torch.as_tensor(frame)
                except RuntimeError as exc:
                    raise RuntimeError(
                        "Failed to wrap decoded GPU frame. "
                        "Ensure CUDA is initialized before decoder creation."
                    ) from exc
                if tensor.ndim == 3 and tensor.shape[0] != 3 and tensor.shape[-1] == 3:
                    tensor = tensor.permute(2, 0, 1).contiguous()
                tensors.append(tensor)
            batch_tensor = torch.stack(tensors, dim=0)
            return batch_tensor.contiguous()

        batch = np.empty((len(frames), self.height, self.width, 3), dtype=np.uint8)
        for i, frame in enumerate(frames):
            batch[i] = _decoded_frame_to_numpy(frame, (self.height, self.width, 3))
        return batch

    def stop(self) -> None:
        self._decoder.stop()


def _decoded_frame_to_numpy(frame, fallback_shape: Tuple[int, int, int]) -> np.ndarray:
    shape = getattr(frame, "shape", None)
    if not shape:
        shape = fallback_shape
    shape = tuple(int(x) for x in shape)

    dtype = getattr(frame, "dtype", np.uint8)
    try:
        dtype = np.dtype(dtype)
    except TypeError:
        dtype = np.uint8

    try:
        arr = np.asarray(frame)
        if arr.dtype != object and arr.size:
            if arr.shape != shape:
                arr = arr.reshape(shape)
            return np.ascontiguousarray(arr, dtype=dtype)
    except Exception:
        pass

    nvcv_image = getattr(frame, "nvcv_image", None)
    if nvcv_image is not None:
        try:
            arr = np.asarray(nvcv_image)
            if arr.dtype != object and arr.size:
                if arr.shape != shape:
                    arr = arr.reshape(shape)
                return np.ascontiguousarray(arr, dtype=dtype)
        except Exception:
            pass

    ptr_func = getattr(frame, "GetPtrToPlane", None)
    if ptr_func is None:
        raise TypeError("Decoded frame does not expose a usable buffer interface")

    addr = ptr_func(0)
    if not addr:
        raise RuntimeError("Decoded frame pointer is null")

    nbytes = getattr(frame, "framesize", None)
    if nbytes is None:
        nbytes = int(np.prod(shape)) * int(getattr(dtype, "itemsize", 1))

    buf_type = ctypes.c_uint8 * int(nbytes)
    buf = buf_type.from_address(int(addr))

    strides = getattr(frame, "strides", None)
    if strides and len(strides) == len(shape):
        strides = tuple(int(s) for s in strides)
        arr = np.ndarray(shape, dtype=dtype, buffer=buf, strides=strides)
    else:
        arr = np.frombuffer(buf, dtype=dtype, count=int(np.prod(shape))).reshape(shape)

    return np.ascontiguousarray(arr, dtype=dtype)


class AsyncVideoWriter:
    """Background video writer that streams frames into save_video."""

    def __init__(self, output_path: Path, fps: float, *, queue_size: int = 4, **save_kwargs):
        self._output_path = Path(output_path)
        self._fps = float(fps)
        self._save_kwargs = dict(save_kwargs)
        self._queue: "queue.Queue[Optional[np.ndarray]]" = queue.Queue(maxsize=max(1, queue_size))
        self._exception: Optional[BaseException] = None
        self._closed = False
        self._thread = threading.Thread(target=self._run_writer, daemon=True)
        self._thread.start()

    def _frame_iterator(self):
        while True:
            item = self._queue.get()
            if item is None:
                break
            yield item

    def _run_writer(self):
        try:
            save_video(
                self._frame_iterator(), str(self._output_path), fps=self._fps, **self._save_kwargs
            )
        except BaseException as exc:  # pragma: no cover - surfaces in main thread on close
            self._exception = exc

    def _put(self, item: Optional[np.ndarray]) -> None:
        while True:
            if self._exception is not None:
                raise RuntimeError("Video writer failed") from self._exception
            try:
                self._queue.put(item, timeout=1.0)
                return
            except queue.Full:
                if not self._thread.is_alive():
                    if self._exception is not None:
                        raise RuntimeError("Video writer stopped early") from self._exception
                    raise RuntimeError("Video writer thread exited unexpectedly")

    def write(self, frame: np.ndarray) -> None:
        if self._closed:
            raise RuntimeError("Cannot write to a closed video writer")
        frame_uint8 = np.ascontiguousarray(frame)
        self._put(frame_uint8)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._put(None)
        self._thread.join()
        if self._exception is not None:
            raise RuntimeError("Video writer failed") from self._exception


def open_video(path: Path, *, device: torch.device) -> Tuple[NvVideoReader, float, int, int, int]:
    use_device_memory = device.type == "cuda"
    nvc_api = cast(Any, nvc)
    output_color_type = (
        nvc_api.OutputColorType.RGBP if use_device_memory else nvc_api.OutputColorType.RGB
    )
    vr = NvVideoReader(
        path,
        device=device,
        use_device_memory=use_device_memory,
        output_color_type=output_color_type,
    )
    total_frames = len(vr)
    if total_frames == 0:
        raise ValueError(f"Video {path} has no frames.")
    height, width = vr.height, vr.width
    fps = vr.get_avg_fps() if vr.get_avg_fps() > 0 else 30.0
    return vr, fps, total_frames, height, width


def save_video(
    frames: Iterable[np.ndarray],
    output_path: str,
    *,
    fps: float,
    codec: str = "libx264",
    quality: int = 8,
) -> None:
    writer = imageio.get_writer(output_path, fps=fps, codec=codec, quality=quality)
    try:
        for frame in frames:
            writer.append_data(np.asarray(frame, dtype=np.uint8))
    finally:
        writer.close()


def load_depth_array(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        return np.load(path, mmap_mode="r", allow_pickle=False)
    with np.load(path, mmap_mode="r", allow_pickle=False) as data:
        if "depths" in data:
            return data["depths"]
        if "depth" in data:
            return data["depth"]
        if len(data.files) == 1:
            return data[data.files[0]]
    raise ValueError(f"Depth NPZ must contain a 'depths' array or a single entry: {path}")


def inferno_depth_visual(depth: np.ndarray, mask: np.ndarray) -> np.ndarray:
    valid = mask > 0
    vis = np.asarray(depth, dtype=np.float32)
    if np.any(valid):
        v = vis[valid]
        d_min = float(v.min())
        d_max = float(v.max())
        if d_max > d_min:
            vis_norm = (vis - d_min) / (d_max - d_min)
        else:
            vis_norm = np.zeros_like(vis)
    else:
        vis_norm = np.zeros_like(vis)
    vis_rgb = (_INFERNO_CMAP(np.clip(vis_norm, 0.0, 1.0))[..., :3] * 255.0).astype(np.uint8)
    vis_rgb[~valid] = 255
    return vis_rgb


_BYTES_PER_PIXEL_EST = 48  # Rough per-pixel GPU footprint (inputs + outputs + flow buffers).


def _bytes_per_frame(height: int, width: int) -> int:
    return max(1, int(height) * int(width) * _BYTES_PER_PIXEL_EST)


def _resize_depth_to_frame(
    depth_chunk: torch.Tensor,
    frame_height: int,
    frame_width: int,
    mode: str,
) -> torch.Tensor:
    """Resize a depth tensor to match RGB resolution if needed."""
    if depth_chunk.shape[-2:] == (frame_height, frame_width):
        return depth_chunk

    mode = mode.lower()
    if mode not in {"nearest", "bilinear", "bicubic"}:
        raise ValueError(f"Unsupported depth resize mode: {mode}")

    depth_chunk = depth_chunk.unsqueeze(1)
    interpolate_kwargs: dict[str, Any] = {"size": (frame_height, frame_width), "mode": mode}
    if mode != "nearest":
        interpolate_kwargs["align_corners"] = False
    depth_chunk = F.interpolate(depth_chunk, **interpolate_kwargs)
    return depth_chunk.squeeze(1)


def _get_gpu_budget_bytes(device: torch.device, max_gpu_mem_gb: Optional[float]) -> Optional[int]:
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    index = device.index if device.index is not None else torch.cuda.current_device()
    try:
        with torch.cuda.device(index):
            free_bytes, _ = torch.cuda.mem_get_info()
    except (AttributeError, RuntimeError):
        return None
    budget = int(free_bytes * 0.85)
    if max_gpu_mem_gb is not None:
        limit_bytes = int(max_gpu_mem_gb * (1024**3))
        budget = min(budget, limit_bytes)
    return max(budget, 0)


def _create_memmap(path: Path, shape: Tuple[int, ...], dtype: np.dtype) -> np.memmap:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    return np.memmap(path, dtype=dtype, mode="w+", shape=shape)


def _rgb_to_uint8(rgb_chunk: np.ndarray) -> np.ndarray:
    rgb32 = np.asarray(rgb_chunk, dtype=np.float32)
    return np.clip(np.rint(rgb32 * 255.0), 0.0, 255.0).astype(np.uint8)


def depth_to_flow(
    depth: torch.Tensor,
    *,
    baseline: float,
    focal_length: float,
    direction: str,
) -> torch.Tensor:
    if depth.dim() != 3:
        raise ValueError(f"Expected depth with shape [N, H, W], got {tuple(depth.shape)}")
    if direction not in {"left-to-right", "right-to-left"}:
        raise ValueError(f"Unsupported direction: {direction}")

    disparity = baseline * focal_length / (depth + 1e-8)
    flow = torch.zeros((*depth.shape, 2), device=depth.device, dtype=depth.dtype)
    if direction == "left-to-right":
        flow[..., 0] = -disparity
    else:
        flow[..., 0] = disparity
    return flow


def resolve_chunk_size(
    total_frames: int,
    height: int,
    width: int,
    requested_chunk: Optional[int],
    device: torch.device,
    max_gpu_mem_gb: Optional[float],
) -> int:
    total_frames = max(1, total_frames)
    if requested_chunk is not None and requested_chunk > 0:
        return max(1, min(requested_chunk, total_frames))

    default_chunk = max(1, min(16, total_frames))
    budget_bytes = _get_gpu_budget_bytes(device, max_gpu_mem_gb)
    if budget_bytes is None:
        return default_chunk

    bytes_per_frame = _bytes_per_frame(height, width)
    est = budget_bytes // bytes_per_frame
    if est <= 0:
        return 1
    return max(1, min(int(est), total_frames))


@torch.no_grad()
def warp_sequence(
    video_reader: NvVideoReader,
    depth: np.ndarray,
    total_frames: int,
    frame_height: int,
    frame_width: int,
    baseline: float,
    focal_length: float,
    direction: str,
    device: torch.device,
    initial_chunk: int,
    requested_chunk: Optional[int],
    max_gpu_mem_gb: Optional[float],
    rgb_store: np.memmap,
    conf_store: np.memmap,
    depth_store: np.memmap,
    flow_store: np.memmap,
    rgb_writer: Optional[AsyncVideoWriter] = None,
    depth_vis_writer: Optional[AsyncVideoWriter] = None,
    *,
    depth_resize_mode: str = "bilinear",
) -> None:
    """Warp RGB and depth sequences; return numpy arrays."""
    warper_rgb = ForwardWarp(use_confidence=True, use_depth=True).to(device)
    warper_depth = ForwardWarp(use_confidence=False, use_depth=True).to(device)

    initial_chunk = max(1, min(initial_chunk, total_frames))
    bytes_per_frame_est = float(_bytes_per_frame(frame_height, frame_width))

    pbar = tqdm(total=total_frames, desc="Warping", unit="frame")
    start = 0

    def _pick_chunk_size(remaining: int, first_chunk: bool) -> int:
        if requested_chunk is not None:
            return max(1, min(requested_chunk, remaining))
        if first_chunk:
            return max(1, min(initial_chunk, remaining))
        budget_bytes = _get_gpu_budget_bytes(device, max_gpu_mem_gb)
        if budget_bytes is None:
            return max(1, min(initial_chunk, remaining))
        reserve = max(budget_bytes // 10, 512 * (1024**2))
        effective = max(budget_bytes - reserve, 1)
        per_frame = max(bytes_per_frame_est, 1.0)
        est = int(effective // per_frame)
        return max(1, min(est, remaining))

    while start < total_frames:
        remaining = total_frames - start
        current_chunk = _pick_chunk_size(remaining, first_chunk=start == 0)
        while True:
            try:
                if device.type == "cuda":
                    try:
                        torch.cuda.reset_peak_memory_stats()
                    except AttributeError:
                        pass
                frame_indices = np.arange(start, start + current_chunk)
                frames_batch = video_reader.get_batch(frame_indices)
                depth_np = depth[start : start + current_chunk]

                if torch.is_tensor(frames_batch):
                    frames_chunk = frames_batch
                    if frames_chunk.ndim == 4 and frames_chunk.shape[-1] == 3:
                        frames_chunk = frames_chunk.permute(0, 3, 1, 2)
                    if frames_chunk.dtype != torch.float32:
                        frames_chunk = frames_chunk.float().div_(255.0)
                    if frames_chunk.device != device:
                        frames_chunk = frames_chunk.to(device, non_blocking=True)
                    frames_chunk = frames_chunk.contiguous()
                else:
                    frames_chunk = (
                        torch.from_numpy(frames_batch)
                        .float()
                        .permute(0, 3, 1, 2)
                        .div_(255.0)
                        .contiguous()
                    )
                depth_chunk = torch.from_numpy(depth_np.astype(np.float32, copy=False)).contiguous()
                depth_chunk = _resize_depth_to_frame(
                    depth_chunk,
                    frame_height,
                    frame_width,
                    depth_resize_mode,
                )

                rgb_chunk = frames_chunk.to(device, non_blocking=True)
                depth_chunk = depth_chunk.to(device, non_blocking=True)
                flow_chunk = depth_to_flow(
                    depth_chunk,
                    baseline=baseline,
                    focal_length=focal_length,
                    direction=direction,
                ).contiguous()
                conf_chunk = torch.ones_like(depth_chunk)

                warped_rgb_chunk, warped_conf_chunk = warper_rgb(
                    rgb_chunk, flow_chunk, conf_chunk, depth_chunk
                )

                depth_input = depth_chunk.unsqueeze(1)
                warped_depth_chunk, _ = warper_depth(depth_input, flow_chunk, None, depth_chunk)

                rgb_np = (
                    warped_rgb_chunk.clamp(0, 1)
                    .permute(0, 2, 3, 1)
                    .contiguous()
                    .cpu()
                    .numpy()
                    .astype(np.float16)
                )
                conf_np = warped_conf_chunk.contiguous().cpu().numpy().astype(np.float16)
                depth_np_out = (
                    warped_depth_chunk.squeeze(1).contiguous().cpu().numpy().astype(np.float16)
                )
                flow_np = flow_chunk.contiguous().cpu().numpy().astype(np.float16)

                rgb_store[start : start + current_chunk] = rgb_np
                conf_store[start : start + current_chunk] = conf_np
                depth_store[start : start + current_chunk] = depth_np_out
                flow_store[start : start + current_chunk] = flow_np

                if rgb_writer is not None:
                    rgb_uint8_chunk = _rgb_to_uint8(rgb_np)
                    for frame in rgb_uint8_chunk:
                        rgb_writer.write(frame)
                    del rgb_uint8_chunk

                if depth_vis_writer is not None:
                    conf_mask_chunk = conf_np > np.float16(0.01)
                    for depth_frame, mask_frame in zip(depth_np_out, conf_mask_chunk):
                        depth_vis_writer.write(inferno_depth_visual(depth_frame, mask_frame))
                    del conf_mask_chunk

                if device.type == "cuda":
                    try:
                        torch.cuda.synchronize()
                    except (AttributeError, RuntimeError):
                        pass
                    try:
                        peak_bytes = torch.cuda.max_memory_allocated()
                    except AttributeError:
                        peak_bytes = 0
                    if peak_bytes > 0 and current_chunk > 0:
                        per_frame = peak_bytes / float(current_chunk)
                        bytes_per_frame_est = 0.5 * bytes_per_frame_est + 0.5 * per_frame

                del (
                    frames_batch,
                    depth_np,
                    frames_chunk,
                    depth_chunk,
                    rgb_chunk,
                    flow_chunk,
                    warped_rgb_chunk,
                    warped_conf_chunk,
                    warped_depth_chunk,
                    rgb_np,
                    conf_np,
                    depth_np_out,
                    flow_np,
                )
                if device.type == "cuda":
                    torch.cuda.empty_cache()

                pbar.update(current_chunk)
                start += current_chunk
                break
            except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                msg = str(exc).lower()
                if "out of memory" not in msg:
                    raise
                if current_chunk == 1:
                    raise
                bytes_per_frame_est *= 1.25
                current_chunk = max(1, current_chunk // 2)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                continue
    pbar.close()

    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Warp a video using metric depth maps.")
    parser.add_argument("--right-video", type=Path, help="Right-eye MP4 (source).")
    parser.add_argument("--left-video", type=Path, help="Left-eye MP4 (source).")
    parser.add_argument(
        "--depth-npz", required=True, type=Path, help="NPZ (depths) or NPY depth array."
    )
    parser.add_argument(
        "--output-dir", required=True, type=Path, help="Directory to store outputs."
    )
    parser.add_argument("--baseline", type=float, required=True, help="Stereo baseline in meters.")
    parser.add_argument(
        "--focal-length",
        default="auto",
        help="Camera focal length in pixels or 'auto' to use the frame width.",
    )
    parser.add_argument("--device", default="cuda", help="cuda or cpu")
    parser.add_argument("--fps", type=float, default=None, help="Override FPS for output video.")
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help="Frames per GPU chunk. Defaults to an auto-calculated safe value.",
    )
    parser.add_argument(
        "--max-gpu-mem-gb",
        type=float,
        default=None,
        help="Optional hard cap for GPU memory usage when auto-sizing chunks.",
    )
    parser.add_argument(
        "--depth-resize-mode",
        choices=["nearest", "bilinear", "bicubic"],
        default="bilinear",
        help="Resize mode when depth resolution differs from RGB frames.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    if device.type != "cuda":
        raise SystemExit(
            "warp_video requires CUDA for production performance. "
            f"Got --device={args.device!r}."
        )
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required but not available in this environment.")

    if bool(args.right_video) == bool(args.left_video):
        raise ValueError("Specify exactly one of --right-video or --left-video.")

    if args.right_video:
        video_reader, video_fps, total_frames, height, width = open_video(
            args.right_video,
            device=device,
        )
        direction = "right-to-left"
        src_eye, tgt_eye = "right", "left"
    else:
        video_reader, video_fps, total_frames, height, width = open_video(
            args.left_video,
            device=device,
        )
        direction = "left-to-right"
        src_eye, tgt_eye = "left", "right"

    depth_np = load_depth_array(args.depth_npz)
    if depth_np.shape[0] != total_frames:
        raise ValueError("Video frames and depth frames must have matching lengths.")

    fps = args.fps if args.fps is not None else video_fps

    requested_chunk = args.chunk_size if args.chunk_size and args.chunk_size > 0 else None

    initial_chunk = resolve_chunk_size(
        total_frames=total_frames,
        height=height,
        width=width,
        requested_chunk=requested_chunk,
        device=device,
        max_gpu_mem_gb=args.max_gpu_mem_gb,
    )
    est_chunk_mem = _bytes_per_frame(height, width) * initial_chunk / (1024**2)
    if requested_chunk is not None:
        print(
            f"Warping {total_frames} frames with fixed {initial_chunk}-frame "
            f"chunks (~{est_chunk_mem:.1f} MB) on {device}."
        )
    else:
        print(
            f"Warping {total_frames} frames with adaptive chunking (initial "
            f"{initial_chunk} frames, ~{est_chunk_mem:.1f} MB) on {device}."
        )

    focal_length = (
        width
        if str(args.focal_length).lower() in {"auto", "unknown", "width"}
        else float(args.focal_length)
    )

    cache_dir = output_dir / ".warp_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    rgb_store_path = cache_dir / "warped_rgb.dat"
    conf_store_path = cache_dir / "warped_conf.dat"
    depth_store_path = cache_dir / "warped_depth.dat"
    flow_store_path = cache_dir / "flow.dat"
    direction_label = f"{src_eye}_to_{tgt_eye}"
    rgb_path = output_dir / f"{direction_label}_warped_rgb.mp4"
    depth_vis_path = output_dir / f"{direction_label}_warped_depth.mp4"
    npz_path = output_dir / f"{direction_label}_warped_outputs.npz"

    fp16_dtype = np.dtype(np.float16)
    rgb_store = _create_memmap(rgb_store_path, (total_frames, height, width, 3), fp16_dtype)
    conf_store = _create_memmap(conf_store_path, (total_frames, height, width), fp16_dtype)
    depth_store = _create_memmap(depth_store_path, (total_frames, height, width), fp16_dtype)
    flow_store = _create_memmap(flow_store_path, (total_frames, height, width, 2), fp16_dtype)

    rgb_writer = AsyncVideoWriter(rgb_path, fps=fps)
    depth_writer = AsyncVideoWriter(depth_vis_path, fps=fps)
    try:
        warp_sequence(
            video_reader,
            depth_np,
            total_frames=total_frames,
            frame_height=height,
            frame_width=width,
            baseline=args.baseline,
            focal_length=focal_length,
            direction=direction,
            device=device,
            initial_chunk=initial_chunk,
            requested_chunk=requested_chunk,
            max_gpu_mem_gb=args.max_gpu_mem_gb,
            rgb_store=rgb_store,
            conf_store=conf_store,
            depth_store=depth_store,
            flow_store=flow_store,
            rgb_writer=rgb_writer,
            depth_vis_writer=depth_writer,
            depth_resize_mode=args.depth_resize_mode,
        )
    except Exception:
        try:
            rgb_writer.close()
        except Exception:
            pass
        try:
            depth_writer.close()
        except Exception:
            pass
        raise
    else:
        rgb_writer.close()
        depth_writer.close()
    del depth_np

    for store in (rgb_store, conf_store, depth_store, flow_store):
        store.flush()
    del rgb_store, conf_store, depth_store, flow_store

    rgb_mem = np.memmap(
        rgb_store_path, dtype=np.float16, mode="r", shape=(total_frames, height, width, 3)
    )
    conf_mem = np.memmap(
        conf_store_path, dtype=np.float16, mode="r", shape=(total_frames, height, width)
    )
    depth_mem = np.memmap(
        depth_store_path, dtype=np.float16, mode="r", shape=(total_frames, height, width)
    )
    flow_mem = np.memmap(
        flow_store_path, dtype=np.float16, mode="r", shape=(total_frames, height, width, 2)
    )

    np.savez_compressed(
        npz_path,
        warped_rgb=rgb_mem,
        warped_conf=conf_mem,
        warped_depth=depth_mem,
        flow=flow_mem,
        baseline=np.array(args.baseline, dtype=np.float32),
        focal_length=np.array(focal_length, dtype=np.float32),
        direction=np.array(direction),
    )

    del rgb_mem, conf_mem, depth_mem, flow_mem
    for path in (rgb_store_path, conf_store_path, depth_store_path, flow_store_path):
        path.unlink(missing_ok=True)
    try:
        cache_dir.rmdir()
    except OSError:
        pass

    print(f"Warped RGB saved to {rgb_path}")
    print(f"Warped depth vis saved to {depth_vis_path}")
    print(f"Numeric tensors saved to {npz_path}")


if __name__ == "__main__":
    main()
