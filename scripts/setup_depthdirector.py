#!/usr/bin/env python3
"""Install the pinned experimental DepthDirector inference runtime and weights."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import venv
from pathlib import Path

SOURCE_REVISION = "086bf60c468151a4309ba1ef806ff77f160ca196"
BASE_REVISION = "921dbaf3f1674a56f47e83fb80a34bac8a8f203e"
ADAPTER_REVISION = "e4a3b161431b11d84f52b627d34a0b2e284f71bd"


def run(command: list[str], **kwargs) -> None:
    print("Running:", " ".join(command), flush=True)
    subprocess.run(command, check=True, **kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.home() / ".local/share/video_depth_inpainter/depthdirector",
    )
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    source = root / "source"
    if not source.exists():
        run(["git", "clone", "https://github.com/FREDZEL2020/DepthDirector.git", str(source)])
        run(["git", "-C", str(source), "checkout", "--detach", SOURCE_REVISION])
    revision = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != SOURCE_REVISION:
        raise ValueError("Existing installation has a different source revision.")
    python = root / ".venv/bin/python"
    if not python.exists():
        venv.EnvBuilder(with_pip=True).create(root / ".venv")
    environment = dict(os.environ, PIP_CACHE_DIR=str(root / "cache/pip"))
    run(
        [
            str(python),
            "-m",
            "pip",
            "install",
            "torch==2.9.0",
            "torchvision==0.24.0",
            "--index-url",
            "https://download.pytorch.org/whl/cu128",
        ],
        env=environment,
    )
    # Inference only: the upstream training/mesh-preprocessing stack is unnecessary
    # when conditioning is supplied by our existing calibrated stereo renderer.
    run(
        [
            str(python),
            "-m",
            "pip",
            "install",
            "transformers==4.57.3",
            "peft==0.17.1",
            "accelerate==1.11.0",
            "modelscope==1.31.0",
            "sentencepiece==0.2.1",
            "ftfy==6.3.1",
            "imageio==2.37.0",
            "imageio-ffmpeg==0.6.0",
            "av==16.0.1",
            "einops==0.8.1",
            "pandas==2.3.3",
            "numpy==2.2.6",
            "safetensors==0.6.2",
            "huggingface-hub==0.36.0",
            "tqdm==4.67.1",
            "Pillow==11.3.0",
            "scipy==1.16.3",
        ],
        env=environment,
    )
    # Download through the invoking project environment; never duplicate model files
    # into the project drive or silently resolve a newer checkpoint revision.
    from huggingface_hub import HfApi, snapshot_download

    assets = []
    specifications = (
        (
            "Wan-AI/Wan2.2-TI2V-5B",
            BASE_REVISION,
            "base",
            [
                "diffusion_pytorch_model*.safetensors",
                "diffusion_pytorch_model*.json",
                "Wan2.2_VAE.pth",
                "models_t5_umt5-xxl-enc-bf16.pth",
                "google/*",
                "config.json",
                "README.md",
            ],
        ),
        ("Fred24/DepthDirector", ADAPTER_REVISION, "adapter", ["step-10000.safetensors"]),
    )
    for repo, revision, folder, patterns in specifications:
        destination = root / folder
        print(f"Downloading {repo}@{revision} to {destination}", flush=True)
        snapshot_download(
            repo, revision=revision, allow_patterns=patterns, local_dir=destination, max_workers=3
        )
        metadata = HfApi().model_info(repo, revision=revision, files_metadata=True)
        for item in metadata.siblings:
            path = destination / item.rfilename
            if not path.is_file():
                continue
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if item.lfs and digest != item.lfs.sha256:
                raise ValueError(f"Checkpoint digest mismatch: {path}")
            assets.append(
                {
                    "path": str(path.relative_to(root)),
                    "size": path.stat().st_size,
                    "sha256": digest,
                    "repository": repo,
                    "revision": revision,
                }
            )
    run(
        [
            str(python),
            "-c",
            "from diffsynth.pipelines.wan_video_new import WanVideoPipeline; "
            "from diffsynth.utils import ModelConfig; import peft, torch; print(torch.__version__)",
        ],
        env=dict(environment, PYTHONPATH=str(source)),
    )
    frozen = subprocess.check_output([str(python), "-m", "pip", "freeze"], text=True)
    (root / "requirements.lock.txt").write_text(frozen)
    manifest = {
        "schema_version": "depthdirector-installation-v1",
        "source_revision": SOURCE_REVISION,
        "source_repository": "https://github.com/FREDZEL2020/DepthDirector",
        "assets": assets,
    }
    temporary = root / "installation.tmp.json"
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(root / "installation.json")
    print(f"Verified installation: {root}", flush=True)


if __name__ == "__main__":
    main()
