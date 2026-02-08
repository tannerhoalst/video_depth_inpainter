"""Precompute DepthPro outputs for datasets or videos.

- Dataset mode: run DepthPro on a directory of RGB frames, save per-frame depth
  .npy, optional inverse depth, and m_gt masks derived from GT depth.
- Prepared dataset mode: run over roots containing per-sequence folders with
  image/ and depth/ subdirs; outputs go to each sequence's depthpro/.
- Video mode (existing): all-GPU VPF decode → DepthPro → optional MP4 viz.
"""

import argparse
import shutil
import subprocess
from pathlib import Path
from typing import Any, List, Optional, Sequence, cast

import numpy as np
import torch
from matplotlib import colormaps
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
from confidence.config_io import load_config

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
    img = Image.open(path).convert("RGB")
    arr = torch.from_numpy(np.array(img, copy=True)).to(device)
    if arr.dim() != 3 or arr.shape[2] != 3:
        raise ValueError(f"Unexpected RGB shape for {path}: {arr.shape}")
    return arr.permute(2, 0, 1).contiguous()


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
    f_px: float,
    progress: Optional[tqdm] = None,
    progress_label: Optional[str] = None,
) -> None:
    if output_format != "npy":
        raise ValueError("Dataset mode supports only --format npy.")

    if not rgb_dir.exists():
        raise FileNotFoundError(f"rgb-dir not found: {rgb_dir}")

    rgb_paths = sorted(
        [p for p in rgb_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
    )
    if not rgb_paths:
        raise ValueError(f"No RGB frames found in {rgb_dir}")
    if progress is not None:
        progress.reset(total=len(rgb_paths))
        if progress_label:
            progress.set_description_str(progress_label)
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

    for idx, rgb_path in enumerate(rgb_paths):
        frame_uint8 = load_rgb_image(rgb_path, device=device)
        inp = preprocess_frame(frame_uint8, precision=torch.float32)
        with (
            torch.no_grad(),
            torch.autocast(
                device_type=device.type,
                dtype=autocast_dtype,
                enabled=(autocast_dtype != torch.float32),
            ),
        ):
            pred = model.infer(inp, f_px=float(f_px))
        depth = pred["depth"].squeeze(0).detach().cpu().numpy()

        depth_fname = depth_dir / f"{prefix}_depth_{idx:06d}.npy"
        np.save(depth_fname, depth)

        inv = np.zeros_like(depth, dtype=np.float32)
        valid = np.isfinite(depth) & (depth > 0)
        inv[valid] = 1.0 / (depth[valid] + 1e-8)
        if inv_dir:
            np.save(inv_dir / f"{prefix}_invdepth_{idx:06d}.npy", inv)

        g_inv = _grad_mag(inv)
        np.save(depth_dir / f"{prefix}_g_invdepth_{idx:06d}.npy", g_inv)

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

    if progress is None:
        print(f"Finished dataset mode: {len(rgb_paths)} frames → {depth_dir}")
    else:
        progress.refresh()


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
    if args.video is None and args.rgb_dir is None and args.roots is None:
        raise SystemExit("Provide --video, --rgb-dir, or --roots (or set one in --config).")
    if args.video is not None and not isinstance(args.video, Path):
        args.video = Path(args.video)
    if args.rgb_dir is not None and not isinstance(args.rgb_dir, Path):
        args.rgb_dir = Path(args.rgb_dir)
    if args.roots is not None:
        if isinstance(args.roots, (str, Path)):
            args.roots = [args.roots]
        args.roots = [Path(r) for r in args.roots]
    if args.out_dir is not None and not isinstance(args.out_dir, Path):
        args.out_dir = Path(args.out_dir)
    if args.gt_dir is not None and not isinstance(args.gt_dir, Path):
        args.gt_dir = Path(args.gt_dir)
    if args.intrinsics_npy is not None and not isinstance(args.intrinsics_npy, Path):
        args.intrinsics_npy = Path(args.intrinsics_npy)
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

    model, _ = depth_pro.create_model_and_transforms(
        device=device,
        precision=None,
        autocast_dtype=autocast_dtype,
        compile_model=args.compile and device.type == "cuda",
    )
    model = model.to(device).eval()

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
                desc="Frames",
                unit="frame",
                position=1,
                dynamic_ncols=True,
                leave=False,
            ) as micro_bar,
        ):
            for seq_dir in seq_dirs:
                rgb_dir = seq_dir / "image"
                out_dir = seq_dir / "depthpro"
                gt_dir = seq_dir / "depth"
                seq_intrinsics = seq_dir / "K.npy"
                if seq_intrinsics.exists():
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
                    progress=micro_bar,
                    progress_label=seq_dir.name,
                )
                macro_bar.update(1)
        return

    # Dataset mode
    if args.rgb_dir is not None:
        if args.out_dir is None:
            raise ValueError("--out-dir is required with --rgb-dir.")
        f_px = _resolve_f_px(args.intrinsics_npy, args.f_px)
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
                desc="Frames",
                unit="frame",
                position=1,
                dynamic_ncols=True,
                leave=False,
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
                progress=micro_bar,
                progress_label=args.rgb_dir.name,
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

            if args.format == "npy":
                assert npy_dir is not None
                np.save(npy_dir / f"depth_{frame_idx:06d}.npy", depth.cpu().numpy())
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
        print(f"Wrote per-frame depth .npy maps to: {npy_dir}")


if __name__ == "__main__":
    main()
