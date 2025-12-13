"""DepthPro Phase 0 data generator for VR pipeline.

Decodes a video with NVIDIA VPF, runs DepthPro per frame, and saves:
  - Inverse depth (rho) as float16: `out_dir/depth/left_inv_depth_XXXXXX.npy`
  - Raw RGB frames as JPG:          `out_dir/rgb/left_rgb_XXXXXX.jpg`

Design notes (docs/confidence_todo.md):
  - Save inverse depth now: ρ = 1.0 / (D + 1e-5)
  - Persist RGB so later passes can compute luminance/texture features.
  - Store depth as float16 to halve disk usage.
"""

import argparse
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch

import pycuda.driver as cuda
import PyNvVideoCodec as nvc

import depth_pro


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run DepthPro on every frame of a video and save inverse depth + RGB."
    )
    parser.add_argument("--video", type=Path, required=True, help="Input video path.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory for outputs.")
    parser.add_argument("--gpu-id", type=int, default=0, help="CUDA GPU id to use.")
    parser.add_argument(
        "--precision",
        default="auto",
        choices=["auto", "float32", "bfloat16", "float16"],
        help="Autocast precision for inference. 'auto' picks bfloat16 on CUDA.",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Enable torch.compile for the depth model (CUDA only). First iteration will recompile.",
    )
    return parser.parse_args()


def preprocess_frame(frame_chw_uint8: torch.Tensor, precision: torch.dtype) -> torch.Tensor:
    """Normalize uint8 CHW to model input range [-1,1]."""
    frame = frame_chw_uint8.float().div_(255.0)
    frame = (frame - 0.5) / 0.5
    return frame.to(dtype=precision).unsqueeze(0)


def tensor_from_decoded_frame(frame) -> torch.Tensor:
    """Convert VPF DecodedFrame to CUDA uint8 tensor CHW."""
    t = torch.utils.dlpack.from_dlpack(frame)
    if t.dim() != 3:
        raise ValueError(f"Unexpected decoded frame dims: {t.shape}")
    if t.shape[0] in (3, 4):  # CHW
        return t[:3].contiguous()
    if t.shape[-1] in (3, 4):  # HWC
        return t[..., :3].permute(2, 0, 1).contiguous()
    raise ValueError(f"Cannot interpret decoded frame shape: {t.shape}")


def save_rgb(frame_chw_uint8: torch.Tensor, path: Path) -> None:
    """Save CUDA CHW uint8 tensor as JPG (BGR order for OpenCV)."""
    rgb_hwc = frame_chw_uint8.permute(1, 2, 0).contiguous().cpu().numpy()
    bgr = cv2.cvtColor(rgb_hwc, cv2.COLOR_RGB2BGR)
    # High quality JPEG to minimize compression artifacts for texture features.
    cv2.imwrite(str(path), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    depth_dir = args.out_dir / "depth"
    rgb_dir = args.out_dir / "rgb"
    depth_dir.mkdir(parents=True, exist_ok=True)
    rgb_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(f"cuda:{args.gpu_id}")

    cuda.init()
    cuda_device = cuda.Device(args.gpu_id)
    cuda_ctx = cuda_device.retain_primary_context()
    decoder = None
    frame_idx = 0
    total_frames: Optional[int] = None

    cuda_ctx.push()
    cuda_stream = cuda.Stream()

    try:
        decoder = nvc.SimpleDecoder(
            str(args.video),
            gpu_id=args.gpu_id,
            cuda_context=int(cuda_ctx.handle),
            cuda_stream=int(cuda_stream.handle),
            output_color_type=nvc.OutputColorType.RGB,
        )
        meta = decoder.get_stream_metadata()
        width, height = meta.width, meta.height
        fps = meta.average_fps if meta.average_fps > 0 else None
        total_frames = meta.num_frames if meta.num_frames > 0 else None
        print(f"Video info: {width}x{height} @ {fps or 'unknown'} fps, total frames: {total_frames or 'unknown'}")

        prec_map = {
            "float32": torch.float32,
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
        }
        autocast_dtype = (
            torch.bfloat16 if args.precision == "auto" and device.type == "cuda" else prec_map[args.precision]
        )

        model, _ = depth_pro.create_model_and_transforms(
            device=device,
            precision=None,  # keep weights in FP32 for stability
            autocast_dtype=autocast_dtype,
            compile_model=args.compile and device.type == "cuda",
        )
        model = model.to(device).eval()

        while True:
            if total_frames and frame_idx >= total_frames:
                break
            frames = decoder.get_batch_frames(1)
            if not frames:
                break

            frame_uint8 = tensor_from_decoded_frame(frames[0]).to(device, non_blocking=True)

            # Save RGB (CPU jpg) before further processing
            save_rgb(frame_uint8, rgb_dir / f"left_rgb_{frame_idx:06d}.jpg")

            inp = preprocess_frame(frame_uint8, precision=torch.float32)

            with torch.no_grad():
                pred = model.infer(inp, f_px=None)
            depth = pred["depth"]

            # Inverse depth in float16: rho = 1 / (D + 1e-5)
            inv_depth = (1.0 / (depth + 1e-5)).to(dtype=torch.float16)
            np.save(depth_dir / f"left_inv_depth_{frame_idx:06d}.npy", inv_depth.cpu().numpy())

            frame_idx += 1
            if frame_idx % 25 == 0:
                if total_frames:
                    ratio = min(max(frame_idx / total_frames, 0.0), 1.0)
                    bar = "#" * int(ratio * 30) + "-" * (30 - int(ratio * 30))
                    print(f"\r[{bar}] {ratio*100:5.1f}% ({frame_idx}/{total_frames})", end="", flush=True)
                else:
                    print(f"\r{frame_idx} frames", end="", flush=True)
    finally:
        cuda_stream.synchronize()
        decoder = None
        cuda_ctx.pop()
        cuda_ctx.detach()

    if total_frames:
        ratio = min(max(frame_idx / total_frames, 0.0), 1.0)
        bar = "#" * int(ratio * 30) + "-" * (30 - int(ratio * 30))
        print(f"\r[{bar}] {ratio*100:5.1f}% ({frame_idx}/{total_frames})")
    else:
        print(f"\rProcessed {frame_idx} frames")

    print(f"Saved inverse depth to: {depth_dir}")
    print(f"Saved RGB frames to:    {rgb_dir}")


if __name__ == "__main__":
    main()
