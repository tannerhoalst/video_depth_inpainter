#!/usr/bin/env python3
"""Run pinned DepthDirector with local weights; invoked by the stereo adapter."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image


def load_pipeline(root: Path, device: str):
    import torch
    from diffsynth.models.camera import CamVidEncoder
    from diffsynth.pipelines.wan_video_new import WanVideoPipeline
    from diffsynth.utils import ModelConfig
    from peft import LoraConfig, inject_adapter_in_model
    from safetensors.torch import load_file

    base = root / "base"
    shards = sorted(base.glob("diffusion_pytorch_model-*.safetensors"))
    if len(shards) != 3:
        raise ValueError("Expected the three pinned Wan2.2-TI2V-5B shards.")
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device="cpu",
        redirect_common_files=False,
        model_configs=[
            ModelConfig(path=[str(p) for p in shards]),
            ModelConfig(path=str(base / "models_t5_umt5-xxl-enc-bf16.pth")),
            ModelConfig(path=str(base / "Wan2.2_VAE.pth")),
        ],
        tokenizer_config=ModelConfig(path=str(base / "google/umt5-xxl")),
    )
    pipe.camera_encoder = CamVidEncoder(pipe.vae.z_dim, 1024, pipe.dit.dim, 2).to(
        dtype=torch.bfloat16
    )
    pipe.dit = inject_adapter_in_model(
        LoraConfig(r=32, lora_alpha=32, target_modules=["q", "k", "v", "o", "ffn.0", "ffn.2"]),
        pipe.dit,
    )
    state = load_file(str(root / "adapter/step-10000.safetensors"))
    camera, lora = {}, {}
    for name, value in state.items():
        if name.startswith("pipe.camera_encoder."):
            camera[name.removeprefix("pipe.camera_encoder.")] = value
        elif "lora_A" in name or "lora_B" in name:
            mapped = name.replace("lora_A.weight", "lora_A.default.weight").replace(
                "lora_B.weight", "lora_B.default.weight"
            )
            lora[mapped] = value
        else:
            raise ValueError(f"Unexpected trained checkpoint key: {name}")
    expected_lora = {name for name in pipe.dit.state_dict() if ".lora_" in name}
    if set(lora) != expected_lora:
        raise ValueError(f"LoRA key mismatch: {set(lora) ^ expected_lora}")
    result = pipe.dit.load_state_dict(lora, strict=False)
    if result.unexpected_keys or any(".lora_" in key for key in result.missing_keys):
        raise ValueError("DepthDirector LoRA was not fully loaded.")
    pipe.camera_encoder.load_state_dict(camera, strict=True)
    pipe.dit.to(dtype=torch.bfloat16)
    pipe.requires_grad_(False).eval()
    pipe.device = torch.device(device)
    pipe.enable_cpu_offload()
    return pipe, {"lora_tensors": len(lora), "camera_tensors": len(camera)}


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    import torch

    torch.set_num_threads(8)
    job = json.loads(Path(sys.argv[1]).read_text())
    sequence = Path(job["sequence"])
    config = job["config"]
    work = sequence / "depthdirector"
    size, native_size = tuple(job["size"]), tuple(job["native_size"])
    started = time.perf_counter()
    pipe = None
    reports = []
    previous_stop = 0
    for start, stop in job["windows"]:
        directory = work / f"window_{start:06d}_{stop:06d}"
        directory.mkdir(exist_ok=True)
        manifest_path = directory / "complete.json"
        cached = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        valid_cache = (
            cached.get("identity_sha256") == job["identity_sha256"]
            and all(
                (directory / name).is_file() and digest(directory / name) == checksum
                for name, checksum in cached.get("frames", {}).items()
            )
            and len(cached.get("frames", {})) == stop - start
        )
        if not valid_cache:
            if pipe is None:
                pipe, loaded = load_pipeline(Path(config["model_root"]), job["device"])
                print(f"Verified trained weights: {loaded}", flush=True)
            torch.cuda.reset_peak_memory_stats()
            count = stop - start
            padded = 1 + 4 * ((count + 3) // 4)
            indices = list(range(start, stop)) + [stop - 1] * (padded - count - 1)

            def frames(folder, nearest=False):
                result = []
                for index in indices:
                    with Image.open(sequence / folder / f"{index:06d}.png") as image:
                        result.append(
                            image.convert("RGB").resize(
                                size,
                                Image.Resampling.NEAREST if nearest else Image.Resampling.BICUBIC,
                            )
                        )
                return result

            left_frames = frames("image")
            depth_frames = frames("right_depth_condition")
            visibility_frames = frames("right_visibility", nearest=True)
            with Image.open(sequence / "source_depth_condition" / f"{start:06d}.png") as image:
                anchor_depth = image.convert("RGB").resize(size, Image.Resampling.BICUBIC)
            source_depth = np.load(
                Path(job["depth_dir"]) / job["depth_pattern"].format(index=start)
            )
            anchor_valid = (np.isfinite(source_depth) & (source_depth > 0)).astype(np.uint8) * 255
            anchor_mask = (
                Image.fromarray(anchor_valid).convert("RGB").resize(size, Image.Resampling.NEAREST)
            )
            print(f"DepthDirector frames {start}:{stop}, {padded} model frames, {size}", flush=True)
            window_started = time.perf_counter()
            with torch.inference_mode():
                output = pipe(
                    prompt=config["prompt"],
                    input_image=left_frames[0],
                    concat_video=[left_frames[0], *left_frames],
                    warp_video=[anchor_depth, *depth_frames],
                    warp_mask=[anchor_mask, *visibility_frames],
                    use_camera_encoder=True,
                    height=size[1],
                    width=size[0],
                    num_frames=padded,
                    cfg_scale=1.0,
                    num_inference_steps=config["steps"],
                    seed=config["seed"] + start,
                    rand_device="cpu",
                    tiled=True,
                )
            if len(output) != padded:
                raise ValueError("DepthDirector returned an unexpected frame count.")
            for index, frame in zip(range(start, stop), output[1:]):
                if frame.size != size:
                    raise ValueError("DepthDirector returned unexpected image dimensions.")
                frame.save(directory / f"{index:06d}.png")
            cached = {
                "identity_sha256": job["identity_sha256"],
                "frames": {p.name: digest(p) for p in sorted(directory.glob("*.png"))},
                "seconds": time.perf_counter() - window_started,
                "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
                "peak_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3,
                "weights_loaded": loaded,
                "padded_frames": padded,
            }
            temporary = manifest_path.with_suffix(".tmp.json")
            temporary.write_text(json.dumps(cached, indent=2) + "\n")
            temporary.replace(manifest_path)
        overlap = max(0, previous_stop - start)
        for index in range(start, stop):
            name = f"{index:06d}.png"
            with Image.open(directory / name) as image:
                right = np.array(image.resize(native_size, Image.Resampling.LANCZOS))
            destination = sequence / "stereo_frames" / name
            if index < previous_stop:
                with Image.open(destination) as image:
                    previous = np.asarray(image)[:, native_size[0] :].astype(np.float32)
                weight = (index - start + 1) / (overlap + 1)
                right = np.rint(previous * (1 - weight) + right * weight).astype(np.uint8)
            with Image.open(sequence / "image" / name) as image:
                left = np.array(image.convert("RGB"))
            temporary = destination.with_suffix(".tmp.png")
            Image.fromarray(np.concatenate((left, right), axis=1)).save(temporary)
            temporary.replace(destination)
        previous_stop = stop
        reports.append({"start": start, "stop": stop, **cached})
    (work / "worker_report.json").write_text(
        json.dumps(
            {
                "windows": reports,
                "seconds": time.perf_counter() - started,
                "torch": torch.__version__,
                "gpu": torch.cuda.get_device_name(),
                "conditioning": "left RGB + rendered right depth + white-valid visibility",
                "first_frame_policy": "prepend source-view anchor; discard anchor from output",
                "fps_conditioning": "not supported upstream",
                "overlap_policy": "linear RGB crossfade; separate diffusion windows",
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
