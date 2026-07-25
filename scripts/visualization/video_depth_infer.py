"""Streamed video depth estimation with DepthPro using NVIDIA VPF (all-GPU path)."""

import argparse
import shutil
import subprocess
from pathlib import Path
from typing import Any, Optional, cast

import depth_pro
import numpy as np
import pycuda.driver as cuda
import PyNvVideoCodec as nvc
import torch
from matplotlib import colormaps
from temporal_depth.config import load_config
from torch.utils import dlpack as torch_dlpack


def parse_args() -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, help="Optional YAML/JSON config.")
    pre_args, _ = pre.parse_known_args()
    defaults = load_config(pre_args.config)

    parser = argparse.ArgumentParser(
        description="Run DepthPro on every frame of a video (all-GPU VPF pipeline)."
    )
    parser.add_argument("--config", type=Path, help="Optional YAML/JSON config.")
    parser.add_argument("--video", type=Path, required=True, help="Input video path.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory for outputs.")
    parser.add_argument(
        "--format",
        choices=["npy", "mp4"],
        default="mp4",
        help="Output format: per-frame .npy depth maps or a colorized .mp4.",
    )
    parser.add_argument("--gpu-id", type=int, default=0, help="CUDA GPU id to use.")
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
    if defaults:
        parser.set_defaults(**defaults)
    return parser.parse_args()


def create_lut(device: torch.device) -> torch.Tensor:
    """Inferno colormap LUT as uint8 on the given device."""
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


def encode_frame(
    encoder: Any, frame_chw_uint8: torch.Tensor, pic_flags: int = 0
) -> bytes:
    """Encode a CHW uint8 tensor living on CUDA."""
    return encoder.Encode(frame_chw_uint8, pic_flags)


def flush_encoder(encoder: Any, device: torch.device) -> bytes:
    """Send EOS to encoder and return remaining bytes."""
    return encoder.EndEncode()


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
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu_id}")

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

        prec_map = {
            "float32": torch.float32,
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
        }
        if args.precision == "auto":
            autocast_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        else:
            autocast_dtype = prec_map[args.precision]

        model, _ = depth_pro.create_model_and_transforms(
            device=device,
            precision=None,  # keep weights in FP32 for stability
            autocast_dtype=autocast_dtype,
            compile_model=args.compile and device.type == "cuda",
        )
        model = model.to(device).eval()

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

            with torch.no_grad():
                pred = model.infer(inp, f_px=None)
            depth = pred["depth"]

            if args.format == "npy":
                assert npy_dir is not None
                np.save(npy_dir / f"depth_{frame_idx:06d}.npy", depth.cpu().numpy())
            else:
                vis_chw = depth_to_colormap_cuda(depth, lut)
                vis_hwc = vis_chw.permute(1, 2, 0).contiguous()

                # FIXED CHANNEL ORDER: B, G, R, A
                # "ARGB" format on Little Endian usually expects B-G-R-A memory layout.
                # Your previous R-G-B-A input produced a "rainbow" effect typical of BGR swap.

                alpha = torch.full(
                    (vis_hwc.shape[0], vis_hwc.shape[1], 1),
                    255,
                    dtype=torch.uint8,
                    device=vis_hwc.device,
                )

                bgra = torch.cat(
                    [
                        vis_hwc[..., 2:3],  # B
                        vis_hwc[..., 1:2],  # G
                        vis_hwc[..., 0:1],  # R
                        alpha,  # A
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
        print(f"Wrote per-frame depth .npy maps to: {npy_dir}")


if __name__ == "__main__":
    main()
