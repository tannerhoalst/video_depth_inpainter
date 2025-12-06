"""Streamed video depth estimation with DepthPro using NVIDIA VPF (all-GPU path)."""

import argparse
from pathlib import Path
from typing import Optional

import matplotlib.cm as cm
import numpy as np
import torch
import subprocess
import shutil

import pycuda.driver as cuda
import PyNvVideoCodec as nvc

import depth_pro


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run DepthPro on every frame of a video (all-GPU VPF pipeline).")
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
    return parser.parse_args()


def create_lut(device: torch.device) -> torch.Tensor:
    """Inferno colormap LUT as uint8 on the given device."""
    lut_np = (cm.inferno(np.linspace(0, 1, 256))[:, :3] * 255).astype("uint8")
    return torch.as_tensor(lut_np, device=device, dtype=torch.uint8)


def depth_to_colormap_cuda(depth: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
    """
    Convert depth (meters) to a uint8 RGB colormap image on CUDA.
    Uses the same non-inverted normalization logic as the working image script.
    """
    if depth.dim() == 2:
        depth = depth.unsqueeze(0)
    finite = torch.isfinite(depth)  # bool mask; avoids uint8 deprecation warning
    
    if not finite.any():
        H, W = depth.shape[-2], depth.shape[-1]
        return torch.zeros((3, H, W), device=depth.device, dtype=torch.uint8)

    d = depth[finite]
    # Robust normalization to reduce outlier influence.
    vmin = torch.quantile(d, 0.02)
    vmax = torch.quantile(d, 0.98)
    
    # Safety check
    if vmax <= vmin:
        vmin = torch.min(d)
        vmax = torch.max(d)
        
    # Calculate scale (0 for vmin (close), 1 for vmax (far)) - NO INVERSION.
    scale_raw = (depth - vmin) / (vmax - vmin + 1e-8)
    scale = torch.clamp(scale_raw, 0, 1)
    
    # Handle non-finite values (map to index 0, which is black/purple)
    scale[~finite] = 0.0 
    
    idx = (scale * 255).to(torch.long).squeeze(0)  # HxW long for safe indexing
    rgb = lut[idx]  # HxWx3
    return rgb.permute(2, 0, 1).contiguous()  # CHW uint8


def preprocess_frame(frame_chw_uint8: torch.Tensor, precision: torch.dtype) -> torch.Tensor:
    """Normalize uint8 CHW to model input range [-1,1]."""
    frame = frame_chw_uint8.float().div_(255.0)
    frame = (frame - 0.5) / 0.5
    return frame.to(dtype=precision).unsqueeze(0)  # 1x3xHxW


def tensor_from_decoded_frame(frame) -> torch.Tensor:
    """Convert VPF DecodedFrame (implements DLPack) to CUDA uint8 tensor CHW."""
    t = torch.utils.dlpack.from_dlpack(frame)
    if t.dim() != 3:
        raise ValueError(f"Unexpected decoded frame dims: {t.shape}")
    if t.shape[0] in (3, 4):  # likely CHW (RGBP)
        return t[:3].contiguous()
    if t.shape[-1] in (3, 4):  # HWC
        return t[..., :3].permute(2, 0, 1).contiguous()
    raise ValueError(f"Cannot interpret decoded frame shape: {t.shape}")


def encode_frame(encoder: nvc.PyNvEncoder, frame_chw_uint8: torch.Tensor, pic_flags: int = 0) -> bytes:
    """Encode a CHW uint8 tensor living on CUDA."""
    # NVENC expects __cuda_array_interface__; torch tensor provides it.
    return encoder.Encode(frame_chw_uint8, pic_flags)


def flush_encoder(encoder: nvc.PyNvEncoder, device: torch.device) -> bytes:
    """Send EOS to encoder and return remaining bytes."""
    return encoder.EndEncode()


def remux_raw_to_mp4(raw_path: Path, mp4_path: Path, codec: str) -> bool:
    """
    Remux a raw H.264/H.265 elementary stream into an MP4 container using ffmpeg.
    Returns True on success, False otherwise. Does not re-encode.
    """
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        print("ffmpeg not found; cannot remux raw stream to mp4.")
        return False
    # Input format flag based on codec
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
    except Exception as exc:  # pragma: no cover - defensive
        print(f"ffmpeg remux exception: {exc}")
        return False


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu_id}")

    # Init CUDA and bind to the primary context/stream for this GPU.
    cuda.init()
    cuda_device = cuda.Device(args.gpu_id)
    cuda_ctx = cuda_device.retain_primary_context()
    encoder = None
    decoder = None
    outfile = None
    frame_idx = 0
    total_frames: Optional[int] = None
    npy_dir = None

    # Activate context before creating any CUDA/VPF objects.
    cuda_ctx.push()
    cuda_stream = cuda.Stream()

    try:
        # Decoder: GPU, outputs interleaved RGB (HWC).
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

        lut = create_lut(device)

        model, _ = depth_pro.create_model_and_transforms(device=device)
        model = model.to(device).eval()

        # Encoder setup (only if mp4 output).
        if args.format == "mp4":
            supported_presets = {f"p{i}" for i in range(1, 8)}  # modern NVENC presets p1..p7
            preset = args.preset.strip().lower()
            if preset not in supported_presets:
                print(f"Preset {args.preset} is not one of p1..p7; using p4.")
                preset = "p4"
            preset = preset.upper()  # NVENC expects uppercase P1..P7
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
            encoder = nvc.PyNvEncoder(
                width,
                height,
                "ABGR",  # supported input format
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
            depth = pred["depth"]  # HxW float on CUDA

            if args.format == "npy":
                np.save(npy_dir / f"depth_{frame_idx:06d}.npy", depth.cpu().numpy())
            else:
                vis_chw = depth_to_colormap_cuda(depth, lut)  # CHW uint8
                vis_hwc = vis_chw.permute(1, 2, 0).contiguous()
                
                # NVENC expects ABGR. We PRE-SWAP R and B channels here 
                # so the downstream player (which swaps them back) displays them correctly as RGB.
                alpha = torch.full(
                    (vis_hwc.shape[0], vis_hwc.shape[1], 1),
                    255,
                    dtype=torch.uint8,
                    device=vis_hwc.device,
                )
                
                # vis_hwc is R,G,B (indices 0, 1, 2). 
                # Concatenate as A,R,G,B in the ABGR input slots:
                abgr = torch.cat(
                    [
                        alpha,                       # A
                        vis_hwc[..., 0:1],           # R -> sent to the encoder's B slot
                        vis_hwc[..., 1:2],           # G -> sent to the encoder's G slot
                        vis_hwc[..., 2:3]            # B -> sent to the encoder's R slot
                    ],
                    dim=2
                )
                packet = encode_frame(encoder, abgr)
                if packet:
                    outfile.write(packet)

            frame_idx += 1
            if frame_idx % 25 == 0:
                if total_frames:
                    ratio = min(max(frame_idx / total_frames, 0.0), 1.0)
                    bar = "#" * int(ratio * 30) + "-" * (30 - int(ratio * 30))
                    print(f"\r[{bar}] {ratio*100:5.1f}% ({frame_idx}/{total_frames})", end="", flush=True)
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
        # Teardown CUDA context/stream
        cuda_stream.synchronize()
        # Drop VPF objects before leaving the CUDA context.
        encoder = None
        decoder = None
        cuda_ctx.pop()
        cuda_ctx.detach()

    # Final progress line.
    if total_frames:
        ratio = min(max(frame_idx / total_frames, 0.0), 1.0)
        bar = "#" * int(ratio * 30) + "-" * (30 - int(ratio * 30))
        print(f"\r[{bar}] {ratio*100:5.1f}% ({frame_idx}/{total_frames})")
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
