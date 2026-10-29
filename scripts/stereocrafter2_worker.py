#!/usr/bin/env python3
"""Memory-managed StereoCrafter2 inference using pinned upstream conditioning helpers."""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from inpainter.stereocrafter2 import file_sha256, write_json
from PIL import Image
from tqdm import tqdm


def load_models(root: Path, device: torch.device, memory_mode: str):
    import inpainting_inference as upstream
    from diffusers import AutoencoderKLWan, WanVACETransformer3DModel
    from transformers import AutoTokenizer, UMT5EncoderModel

    upstream.DEVICE = device
    base = root / "base"
    tokenizer = AutoTokenizer.from_pretrained(base / "tokenizer", local_files_only=True)
    text_encoder = (
        UMT5EncoderModel.from_pretrained(
            base / "text_encoder", dtype=torch.bfloat16, local_files_only=True
        )
        .to(device)
        .eval()
        .requires_grad_(False)
    )
    with torch.inference_mode():
        prompt, _ = upstream.encode_prompt(
            [""],
            do_classifier_free_guidance=False,
            max_sequence_length=226,
            device=device,
            dtype=torch.bfloat16,
            tokenizer=tokenizer,
            text_encoder=text_encoder,
        )
    del text_encoder, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    print("Loading StereoCrafter2 transformer on CPU...", flush=True)
    transformer = (
        WanVACETransformer3DModel.from_pretrained(
            root / "transformer",
            torch_dtype=torch.bfloat16,
            local_files_only=True,
            low_cpu_mem_usage=True,
        )
        .eval()
        .requires_grad_(False)
    )
    if memory_mode == "fp8-storage":
        # Compute remains BF16. Only eligible weight storage is reduced; sensitive
        # normalization/embedding modules follow Diffusers' default exclusions.
        transformer.enable_layerwise_casting(
            storage_dtype=torch.float8_e4m3fn, compute_dtype=torch.bfloat16
        )
        transformer.to(device)
    else:
        transformer.enable_group_offload(
            onload_device=device,
            offload_device=torch.device("cpu"),
            offload_type="block_level",
            num_blocks_per_group=1,
            use_stream=False,
        )
    vae = (
        AutoencoderKLWan.from_pretrained(
            base / "vae", torch_dtype=torch.bfloat16, local_files_only=True
        )
        .to(device)
        .eval()
        .requires_grad_(False)
    )
    vae.enable_tiling()
    print(f"StereoCrafter2 ready: {memory_mode}", flush=True)
    return upstream, transformer, vae, prompt


def load_video(sequence: Path, folder: str, indices: list[int], size, *, mask=False):
    arrays = []
    for index in indices:
        with Image.open(sequence / folder / f"{index:06d}.png") as image:
            arrays.append(
                np.array(
                    image.convert("RGB").resize(
                        size, Image.Resampling.NEAREST if mask else Image.Resampling.BICUBIC
                    )
                )
            )
    return torch.from_numpy(np.stack(arrays)).permute(3, 0, 1, 2).unsqueeze(0).float() / 255


def infer_window(upstream, transformer, vae, prompt, cond, mask, steps, device):
    from diffusers.video_processor import VideoProcessor

    dtype = torch.bfloat16
    height, width, count = cond.shape[3], cond.shape[4], cond.shape[2]
    spatial, temporal = 2 ** len(vae.temperal_downsample), 2 ** sum(vae.temperal_downsample)
    patch = transformer.config.patch_size[1]
    processor = VideoProcessor(vae_scale_factor=vae.config.scale_factor_spatial)
    with torch.inference_mode():
        video, masks, references = upstream.preprocess_conditions(
            video=cond.permute(0, 2, 1, 3, 4),
            mask=mask.permute(0, 2, 1, 3, 4),
            reference_images=None,
            batch_size=1,
            height=height,
            width=width,
            num_frames=count,
            dtype=dtype,
            device=device,
            video_processor=processor,
            base=spatial * patch,
        )
        conditioned = upstream.prepare_video_latents(video, masks, references, device, vae)
        packed_mask = upstream.prepare_masks(masks, references, patch, temporal, spatial).to(
            device, dtype
        )
        control = torch.cat((conditioned, packed_mask), dim=1)
        del video, masks, conditioned, packed_mask
        noise = torch.randn(
            1,
            transformer.config.in_channels,
            (count - 1) // temporal + 1,
            height // spatial,
            width // spatial,
            device=device,
            dtype=dtype,
        )
        scheduler = upstream.FlowMatchScheduler()
        scheduler.set_timesteps(num_inference_steps=steps, denoising_strength=1.0)
        for timestep in tqdm(scheduler.timesteps, desc="StereoCrafter2 denoising", unit="step"):
            prediction = transformer(
                hidden_states=noise,
                timestep=timestep.unsqueeze(0).to(device, dtype),
                encoder_hidden_states=prompt,
                control_hidden_states=control,
                return_dict=False,
            )[0]
            noise = scheduler.step(prediction, timestep, noise)
        del control, prediction
        mean = torch.tensor(vae.config.latents_mean, device=device).view(
            1, vae.config.z_dim, 1, 1, 1
        )
        std = torch.tensor(vae.config.latents_std, device=device).view(1, vae.config.z_dim, 1, 1, 1)
        decoded = vae.decode((noise.float() * std + mean).to(dtype), return_dict=False)[0]
        return (decoded / 2 + 0.5).clamp(0, 1).float().cpu()


def main():
    torch.set_num_threads(8)
    job = json.loads(Path(sys.argv[1]).read_text())
    sequence, config = Path(job["sequence"]), job["config"]
    work, device = sequence / "stereocrafter2", torch.device(job["device"])
    size, native = tuple(job["size"]), tuple(job["native_size"])
    conditioning = job.get("conditioning") or {}
    rgb_folder = conditioning.get("rgb_folder", "warped_right")
    mask_folder = conditioning.get("mask_folder", "inpaint_mask")
    models, previous_stop, reports = None, 0, []
    started = time.perf_counter()
    for start, stop in job["windows"]:
        directory = work / f"window_{start:06d}_{stop:06d}"
        directory.mkdir(exist_ok=True)
        manifest_path = directory / "complete.json"
        cached = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        valid_cache = (
            job.get("resume", True)
            and cached.get("identity_sha256") == job["identity_sha256"]
            and (
                len(cached.get("frames", {})) == stop - start
                and all(
                    (directory / name).is_file() and file_sha256(directory / name) == digest
                    for name, digest in cached.get("frames", {}).items()
                )
            )
        )
        overlap = max(0, previous_stop - start)
        if not valid_cache:
            if models is None:
                models = load_models(Path(config["model_root"]), device, config["memory_mode"])
            torch.manual_seed(config["seed"] + start)
            torch.cuda.reset_peak_memory_stats(device)
            count = stop - start
            padded = 1 + 4 * ((count - 1 + 3) // 4)
            indices = list(range(start, stop)) + [stop - 1] * (padded - count)
            warp = load_video(sequence, rgb_folder, indices, size)
            mask = load_video(sequence, mask_folder, indices, size, mask=True)
            # Every window sees the original calibrated warp, including its overlap.
            # Feeding earlier predictions back here amplified small mask holes into
            # bright flecks. Original overlapping frames still supply temporal context.
            cond = warp * (1 - mask) + 0.5 * mask
            print(
                f"Frames {start}:{stop}; {padded} model frames; overlap context {overlap}",
                flush=True,
            )
            window_started = time.perf_counter()
            output = infer_window(*models, cond, mask, config["steps"], device)
            if output.shape != (1, 3, padded, size[1], size[0]):
                raise ValueError(f"Unexpected generated shape: {output.shape}")
            for index in range(start, stop):
                rgb = output[0, :, index - start].permute(1, 2, 0).mul(255).round().byte().numpy()
                destination = directory / f"{index:06d}.png"
                temporary = destination.with_suffix(".tmp.png")
                Image.fromarray(rgb).save(temporary)
                temporary.replace(destination)
            cached = {
                "identity_sha256": job["identity_sha256"],
                "padded_frames": padded,
                "frames": {p.name: file_sha256(p) for p in sorted(directory.glob("*.png"))},
                "seconds": time.perf_counter() - window_started,
                "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 1024**3,
                "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 1024**3,
                "overlap_context": overlap,
            }
            write_json(manifest_path, cached)
            del warp, mask, cond, output
        for index in range(max(start, previous_stop), stop):
            name = f"{index:06d}.png"
            with Image.open(directory / name) as image:
                right = np.array(image.convert("RGB").resize(native, Image.Resampling.LANCZOS))
            with Image.open(sequence / "image" / name) as image:
                left = np.array(image.convert("RGB"))
            destination = sequence / "stereo_frames" / name
            temporary = destination.with_suffix(".tmp.png")
            Image.fromarray(np.concatenate((left, right), axis=1)).save(temporary)
            temporary.replace(destination)
        previous_stop = stop
        reports.append({"start": start, "stop": stop, **cached})
    write_json(
        work / "worker_report.json",
        {
            "windows": reports,
            "seconds": time.perf_counter() - started,
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(device),
            "memory_mode": config["memory_mode"],
            "vae_tiling": True,
            "temporal_policy": (
                "original warped RGB and edit masks throughout overlapping windows; "
                "emit new suffix only; no generated-frame feedback"
            ),
            "conditioning": "gray-filled warped right RGB + white-edit mask; empty prompt",
            "conditioning_repair": job.get("conditioning"),
            "fps_conditioning": "not supported upstream",
        },
    )


if __name__ == "__main__":
    main()
