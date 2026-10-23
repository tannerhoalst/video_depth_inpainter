"""Convert a rectangular photograph or illustration to a left-first full-SBS PNG."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from inpainter.pipeline import InpaintMaskConfig
from PIL import Image, ImageCms, ImageOps
from warping.baseline import AngularParallaxBaselineSelector, AngularParallaxConfig

from .depth import (
    VirtualDepthConfig,
    estimate_da3,
    estimate_depth_pro,
    model_manifest,
    relative_to_virtual_depth,
    validate_model_assets,
)
from .pipeline import StereoImagePipeline
from .stereogen import StereoGenConfig, StereoGenInpainter
from .text import apply_text_depth, detect_text, load_text_mask
from .visualization import colorize_depth, disparity_diagnostics, save_geometry_preview


def load_image(path: Path, max_size: int, focal_px: float | None) -> tuple[Image.Image, dict]:
    """Orient and convert to sRGB; focal overrides refer to the oriented original."""
    if max_size < 0 or (max_size and max_size < 8):
        raise ValueError("max_size must be zero (native resolution) or at least eight.")
    if focal_px is not None and (not math.isfinite(focal_px) or focal_px <= 0):
        raise ValueError("focal_px must be positive and finite.")
    if path.suffix.lower() in {".heic", ".heif"}:
        from pillow_heif import register_heif_opener

        register_heif_opener()
    with Image.open(path) as source:
        focal_35mm = source.getexif().get(41989)
        if focal_35mm is None:
            focal_35mm = source.getexif().get_ifd(34665).get(41989)
        profile = source.info.get("icc_profile")
        oriented = ImageOps.exif_transpose(source)
        alpha = oriented.convert("RGBA").getchannel("A") if "A" in oriented.getbands() else None
        if "transparency" in source.info and alpha is None:
            alpha = oriented.convert("RGBA").getchannel("A")
        if profile:
            # Retain CMYK/LAB channels until the ICC conversion has completed.
            color = (
                oriented
                if oriented.mode in {"RGB", "CMYK", "LAB", "L"}
                else oriented.convert("RGB")
            )
            rgb = ImageCms.profileToProfile(
                color,
                ImageCms.ImageCmsProfile(io.BytesIO(profile)),
                ImageCms.createProfile("sRGB"),
                outputMode="RGB",
            )
        else:
            rgb = oriented.convert("RGB")
        if alpha is not None:
            rgb = Image.composite(rgb, Image.new("RGB", rgb.size, "white"), alpha)
    original_width, original_height = rgb.size
    if min(rgb.size) < 8:
        raise ValueError("Input image dimensions must both be at least eight pixels.")
    focal_source = "override" if focal_px is not None else "depth-pro"
    if focal_px is None and focal_35mm is not None and float(focal_35mm) > 0:
        from depth_pro.utils import fpx_from_f35

        focal_px = fpx_from_f35(original_width, original_height, float(focal_35mm))
        focal_source = "exif-35mm"
    if max_size:
        rgb.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    if min(rgb.size) < 8:
        raise ValueError("The resized image is too narrow; increase --max-size.")
    sx, sy = rgb.width / original_width, rgb.height / original_height
    return rgb, {
        "original_size": [original_width, original_height],
        "processed_size": list(rgb.size),
        "focal_source": focal_source,
        "focal_px": None if focal_px is None else focal_px * sx,
        "fy_over_fx": sy / sx if focal_px is not None else 1.0,
        "color_space": "sRGB",
        "alpha_background": "white" if alpha is not None else None,
    }


def save_rgb(path: Path, value: torch.Tensor) -> None:
    pixels = (value.detach().float().cpu().clamp(0, 1) * 255).round().byte()
    pixels = pixels.permute(1, 2, 0).numpy()
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    Image.fromarray(pixels).save(path, format="PNG", icc_profile=profile)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--output", type=Path, help="Full-SBS PNG, [LEFT | RIGHT].")
    destination.add_argument(
        "--output-dir",
        type=Path,
        help="Save every stage, right.png, and stereo.png in this folder.",
    )
    parser.add_argument("--right-output", type=Path)
    parser.add_argument(
        "--work-dir", type=Path, help="Diagnostics; defaults to <output_stem>_work."
    )
    parser.add_argument("--backend", choices=("stereogen", "m2svid"), default="stereogen")
    parser.add_argument("--profile", choices=("photo", "illustration"), default="photo")
    parser.add_argument("--depth-backend", choices=("depth-pro", "da3"))
    parser.add_argument("--checkpoint", type=Path, help="Backend checkpoint directory/file.")
    parser.add_argument("--depth-checkpoint", type=Path, help="Depth Pro file or DA3 directory.")
    parser.add_argument(
        "--depth-resolution", type=int, default=1008, help="DA3 input long side; multiple of 14."
    )
    parser.add_argument("--virtual-near-m", type=float, default=1.0)
    parser.add_argument("--virtual-far-m", type=float, default=4.0)
    parser.add_argument("--depth-strength", type=float, default=1.0, help="DA3 relief in [0,1].")
    parser.add_argument(
        "--virtual-fov-deg", type=float, default=55.0, help="DA3 horizontal FOV if no focal/EXIF."
    )
    parser.add_argument("--text-mode", choices=("off", "preserve", "foreground"))
    parser.add_argument(
        "--text-mask", type=Path, help="White-on-black mask instead of automatic detection."
    )
    parser.add_argument("--text-checkpoint", type=Path, default=Path("checkpoints/pp-ocrv5"))
    parser.add_argument("--text-threshold", type=float, default=0.6)
    parser.add_argument(
        "--foreground-min-text-height",
        type=float,
        default=0.07,
        help="Foreground mode: minimum caption height / image height; 0 selects all.",
    )
    parser.add_argument(
        "--text-depth-m",
        type=float,
        help="Foreground caption depth; default 90%% of nearest scene depth.",
    )
    parser.add_argument(
        "--open-clip-checkpoint",
        type=Path,
        default=Path("checkpoints/m2svid/open_clip_pytorch_model.bin"),
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--max-size",
        type=int,
        default=1024,
        help="Maximum per-eye side length; 0 preserves native resolution.",
    )
    parser.add_argument(
        "--focal-px", type=float, help="Known focal length in pixels at oriented input resolution."
    )
    parser.add_argument("--baseline-m", type=float, default=0.065)
    parser.add_argument("--maximum-parallax-deg", type=float, default=2.0)
    parser.add_argument("--mask-dilation-px", type=int, default=2)
    parser.add_argument("--steps", type=int, default=50, help="StereoGen denoising steps.")
    parser.add_argument("--seed", type=int, default=666)
    parser.add_argument(
        "--composition",
        choices=("masked-exact", "generated-full"),
        help="Default: generated-full for photo, masked-exact for illustration.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser


def resolve_settings(args: argparse.Namespace) -> tuple[str, Path, str, str]:
    illustrated = args.profile == "illustration"
    depth_backend = args.depth_backend or ("da3" if illustrated else "depth-pro")
    checkpoint = args.depth_checkpoint or Path(
        "checkpoints/da3mono-large" if depth_backend == "da3" else "checkpoints/depth_pro.pt"
    )
    composition = args.composition or ("masked-exact" if illustrated else "generated-full")
    text_mode = args.text_mode or ("preserve" if illustrated or args.text_mask else "off")
    if args.text_mask and text_mode == "off":
        raise ValueError("--text-mask requires --text-mode preserve or foreground.")
    if args.text_depth_m is not None and text_mode != "foreground":
        raise ValueError("--text-depth-m requires --text-mode foreground.")
    if args.text_depth_m is not None and not 0.05 < args.text_depth_m <= 500:
        raise ValueError("--text-depth-m must lie in (0.05,500].")
    if not math.isfinite(args.text_threshold) or not 0 < args.text_threshold < 1:
        raise ValueError("--text-threshold must lie in (0,1).")
    if not 0 <= args.foreground_min_text_height <= 1:
        raise ValueError("--foreground-min-text-height must lie in [0,1].")
    if depth_backend == "da3":
        VirtualDepthConfig(args.virtual_near_m, args.virtual_far_m, args.depth_strength)
        if not 1 < args.virtual_fov_deg < 179:
            raise ValueError("--virtual-fov-deg must lie in (1,179).")
        if args.depth_resolution < 56 or args.depth_resolution % 14:
            raise ValueError("--depth-resolution must be a multiple of 14 and at least 56.")
    elif (args.virtual_near_m, args.virtual_far_m, args.depth_strength, args.virtual_fov_deg) != (
        1,
        4,
        1,
        55,
    ):
        raise ValueError("Virtual depth/FOV controls require --depth-backend da3.")
    return depth_backend, checkpoint, composition, text_mode


def resolve_output_paths(args: argparse.Namespace) -> tuple[Path, Path | None, Path]:
    if args.output_dir is not None:
        if args.right_output is not None or args.work_dir is not None:
            raise ValueError("--output-dir cannot be combined with --right-output or --work-dir.")
        return args.output_dir / "stereo.png", args.output_dir / "right.png", args.output_dir
    if args.output is None:
        raise ValueError("Specify --output-dir or --output.")
    work = args.work_dir or args.output.with_name(args.output.stem + "_work")
    return args.output, args.right_output, work


def validate_paths(args: argparse.Namespace) -> Path:
    if not args.input.is_file():
        raise FileNotFoundError(args.input)
    output_path, right_path, work = resolve_output_paths(args)
    exports = [output_path] + ([right_path] if right_path else [])
    resolved = [p.resolve() for p in exports]
    if len(set(resolved)) != len(resolved) or args.input.resolve() in resolved:
        raise ValueError("Input, SBS output, and right-eye output must be distinct paths.")
    diagnostics = [
        work / name
        for name in (
            "left.png",
            "warped_right.png",
            "right_generated.png",
            "right_masked.png",
            "mask.png",
            "depth.npy",
            "depth.png",
            "depth_raw.npy",
            "disparity.npy",
            "geometry.png",
            "text_mask.png",
            "text_target_mask.png",
            "report.json",
        )
    ]
    all_outputs = resolved + [p.resolve() for p in diagnostics]
    if len(set(all_outputs)) != len(all_outputs) or args.input.resolve() in all_outputs:
        raise ValueError("Diagnostic paths must not overlap the input or exported images.")
    if args.text_mask is not None:
        if not args.text_mask.is_file():
            raise FileNotFoundError(args.text_mask)
        if args.text_mask.resolve() in all_outputs:
            raise ValueError("Text-mask input must not overlap diagnostic or export paths.")
    for path in exports:
        if path.suffix.lower() != ".png":
            raise ValueError("Image exports must use the .png extension.")
    for path in exports + diagnostics:
        if path.exists() and (not args.overwrite or not path.is_file()):
            raise FileExistsError(f"Output exists: {path}; select a new path or use --overwrite.")
    return work


@torch.inference_mode()
def run(args: argparse.Namespace) -> dict:
    depth_backend, depth_checkpoint, composition, text_mode = resolve_settings(args)
    work = validate_paths(args)
    output_path, right_path, _ = resolve_output_paths(args)
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("The image pipeline requires an available CUDA device.")
    torch.cuda.set_device(device)
    if depth_backend == "depth-pro":
        if not depth_checkpoint.is_file():
            raise FileNotFoundError(f"Depth Pro checkpoint not found: {depth_checkpoint}")
    else:
        validate_model_assets(depth_checkpoint, "da3")
    if text_mode != "off" and args.text_mask is None:
        validate_model_assets(args.text_checkpoint, "ocr")
    if not math.isfinite(args.baseline_m) or args.baseline_m <= 0:
        raise ValueError("baseline_m must be positive and finite.")
    selector = AngularParallaxBaselineSelector(
        AngularParallaxConfig(
            maximum_angle_rad=math.radians(args.maximum_parallax_deg),
        )
    )
    mask_config = InpaintMaskConfig(confidence_threshold=0.0, dilation_px=args.mask_dilation_px)
    checkpoint = args.checkpoint or Path(
        "checkpoints/stereogen"
        if args.backend == "stereogen"
        else "checkpoints/m2svid/m2svid_weights.pt"
    )
    if args.backend == "stereogen":
        inpainter = StereoGenInpainter(
            StereoGenConfig(
                checkpoint=checkpoint,
                device=str(device),
                num_inference_steps=args.steps,
                seed=args.seed,
            )
        )
        inpainter.validate_assets()
    else:
        from inpainter.m2svid import M2SVideoConfig, M2SVideoInpainter

        for asset in (checkpoint, args.open_clip_checkpoint):
            if not asset.is_file():
                raise FileNotFoundError(asset)
        inpainter = M2SVideoInpainter(
            M2SVideoConfig(
                checkpoint=checkpoint,
                open_clip_checkpoint=args.open_clip_checkpoint,
                device=str(device),
                seed=args.seed,
                generate_all_tiles=True,
            )
        )
    image, metadata = load_image(args.input, args.max_size, args.focal_px)
    manual_mask = (
        load_text_mask(args.text_mask, image, metadata["original_size"]) if args.text_mask else None
    )
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    print(f"Estimating depth for {image.width} x {image.height} image...", flush=True)
    if depth_backend == "da3":
        raw_depth = estimate_da3(image, depth_checkpoint, device, args.depth_resolution)
        depth, calibration = relative_to_virtual_depth(
            raw_depth,
            VirtualDepthConfig(args.virtual_near_m, args.virtual_far_m, args.depth_strength),
        )
        focal = metadata["focal_px"]
        if focal is None:
            focal = image.width / (2 * math.tan(math.radians(args.virtual_fov_deg) / 2))
            metadata["focal_source"] = "virtual-horizontal-fov"
        depth_info = {
            "backend": depth_backend,
            "raw_units": "relative-depth",
            "calibration": calibration,
            "model_repository": model_manifest("da3")["repository"],
            "model_revision": model_manifest("da3")["revision"],
            "code_revision": "3d835ec1a5802d64a8b8b15f817a1ab54809bfe4",
            "process_resolution": args.depth_resolution,
        }
    else:
        depth, focal = estimate_depth_pro(image, depth_checkpoint, device, metadata["focal_px"])
        raw_depth = depth.clone()
        depth_info = {
            "backend": depth_backend,
            "raw_units": "metres",
            "calibration": {"units": "metres"},
        }
    depth_info["checkpoint"] = str(depth_checkpoint.resolve())
    metadata["focal_px"] = focal
    text_mask = torch.zeros_like(depth, dtype=torch.bool)
    text_info = {"mode": text_mode}
    if text_mode != "off":
        if manual_mask is not None:
            detected = manual_mask
            text_info["mask_source"] = str(args.text_mask.resolve())
            text_info["mask_sha256"] = hashlib.sha256(args.text_mask.read_bytes()).hexdigest()
        else:
            print("Detecting and refining text regions...", flush=True)
            detected, detection_info = detect_text(
                image,
                args.text_checkpoint,
                device,
                args.text_threshold,
                min_height_fraction=args.foreground_min_text_height
                if text_mode == "foreground"
                else 0,
            )
            text_info.update(detection_info)
            text_info["model_repository"] = model_manifest("ocr")["repository"]
            text_info["model_revision"] = model_manifest("ocr")["revision"]
            if detection_info["unresolved_regions"]:
                print(
                    f"Warning: {detection_info['unresolved_regions']} detected text regions "
                    "could not be refined; inspect text_mask.png or supply --text-mask.",
                    flush=True,
                )
        text_mask = torch.from_numpy(detected).to(device)
        text_info["source_fraction"] = float(text_mask.float().mean())
        if not text_mask.any():
            print(
                "Warning: no text survived detection/refinement; supply --text-mask if needed.",
                flush=True,
            )
        if text_mode == "foreground":
            foreground_m = args.text_depth_m or max(0.051, float(depth.min()) * 0.9)
            depth = apply_text_depth(depth, text_mask, foreground_m)
            text_info["foreground_depth_m"] = foreground_m
            text_info["minimum_caption_height_fraction"] = args.foreground_min_text_height
    intrinsics = torch.tensor(
        [
            [focal, 0, (image.width - 1) / 2],
            [0, focal * metadata["fy_over_fx"], (image.height - 1) / 2],
            [0, 0, 1],
        ],
        device=device,
        dtype=torch.float32,
    )
    baseline = selector.select(depth, intrinsics, args.baseline_m)
    transform = selector.right_from_left(
        baseline.selected_baseline_m,
        device=device,
        dtype=torch.float32,
    )
    left = torch.from_numpy(np.array(image)).permute(2, 0, 1).to(device).float() / 255
    pipeline = StereoImagePipeline(inpainter, mask_config=mask_config, composition_mode=composition)
    print(f"Rendering and completing right eye with {args.backend}...", flush=True)
    output = pipeline(
        left[None],
        depth[None],
        intrinsics,
        transform,
        text_mask=text_mask[None] if text_mode != "off" else None,
    )
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    masked = torch.where(output.inpaint_mask[:, None], output.generated_right, output.warped_right)
    for parent in {output_path.parent, work} | ({right_path.parent} if right_path else set()):
        parent.mkdir(parents=True, exist_ok=True)
    save_rgb(output_path, output.side_by_side[0])
    if right_path:
        save_rgb(right_path, output.right[0])
    for name, value in (
        ("left", output.left),
        ("warped_right", output.warped_right),
        ("right_generated", output.generated_right),
        ("right_masked", masked),
    ):
        save_rgb(work / f"{name}.png", value[0])
    Image.fromarray(output.inpaint_mask[0].cpu().numpy().astype(np.uint8) * 255).save(
        work / "mask.png"
    )
    depth_array = depth.cpu().numpy()
    disparity, disparity_info = disparity_diagnostics(
        depth_array, focal, baseline.selected_baseline_m
    )
    if disparity_info["near_flat"]:
        print(
            "Warning: depth-dependent disparity is below 0.2% of image width; "
            "geometry is nearly flat.",
            flush=True,
        )
    np.save(work / "depth_raw.npy", raw_depth.cpu().numpy(), allow_pickle=False)
    np.save(work / "depth.npy", depth_array, allow_pickle=False)
    np.save(work / "disparity.npy", disparity, allow_pickle=False)
    depth_rgb, depth_display = colorize_depth(depth_array)
    depth_display["units"] = depth_info["calibration"]["units"]
    save_rgb(work / "depth.png", torch.from_numpy(depth_rgb).permute(2, 0, 1).float() / 255)
    save_geometry_preview(
        work / "geometry.png", depth_array, disparity, depth_info["calibration"]["units"]
    )
    target_text = output.text_preserve_mask
    if target_text is None:
        target_text = torch.zeros_like(text_mask)[None]
    for filename, mask in (("text_mask", text_mask), ("text_target_mask", target_text[0])):
        Image.fromarray(mask.cpu().numpy().astype(np.uint8) * 255).save(work / f"{filename}.png")
    text_info["target_preserved_fraction"] = float(target_text.float().mean())
    known = ~output.inpaint_mask[:, None].expand_as(output.right)
    known_error = (output.right - output.warped_right).abs()[known]
    report = {
        "schema_version": "stereo-image-v2",
        "input": str(args.input.resolve()),
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "output": str(output_path.resolve()),
        "right_output": str(right_path.resolve()) if right_path else None,
        "diagnostics_directory": str(work.resolve()),
        "depth_visualization": depth_display,
        "profile": args.profile,
        "depth": depth_info,
        "disparity": disparity_info,
        "text": text_info,
        "backend": args.backend,
        "checkpoint": str(checkpoint.resolve()),
        "composition": composition,
        "seed": args.seed,
        "steps": args.steps if args.backend == "stereogen" else None,
        "image": metadata,
        "intrinsics": intrinsics.cpu().tolist(),
        "baseline": asdict(baseline),
        "mask_config": asdict(mask_config),
        "edit_fraction": float(output.inpaint_mask.float().mean()),
        "known_pixel_max_error": float(known_error.max()) if known_error.numel() else None,
        "known_pixel_mean_error": float(known_error.mean()) if known_error.numel() else None,
        "elapsed_seconds": elapsed,
        "peak_allocated_vram_gib": torch.cuda.max_memory_allocated(device) / 1024**3,
        "torch_version": torch.__version__,
        "device": torch.cuda.get_device_name(device),
    }
    if args.backend == "stereogen":
        manifest = json.loads(Path(__file__).with_name("stereogen_assets.json").read_text())
        report["model_repository"] = manifest["repository"]
        report["model_revision"] = manifest["revision"]
        report["scheduler"] = "PNDM (released checkpoint configuration)"
    (work / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Stereo image: {output_path}\nDiagnostics: {work}", flush=True)
    return report


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        run(args)
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
