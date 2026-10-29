#!/usr/bin/env python3
"""Install pinned StereoCrafter2 assets without changing the project's ML environment."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
from pathlib import Path

SOURCE_REVISION = "6c6c700dbda139ee10a69a311b7d3a2a74ce165e"
MODEL_REVISION = "7cc4b0f6d95b841cdee6da8a635a739cd23fa165"
BASE_REVISION = "db79b90c60bbb45ceec9e41b9d5a4df934538ac4"
RUNTIME_PACKAGES = ("torch", "diffusers", "transformers", "accelerate", "safetensors")


def main():
    from huggingface_hub import HfApi, snapshot_download

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.home() / ".local/share/video_depth_inpainter/stereocrafter2",
    )
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    source = root / "source"
    if not source.exists():
        subprocess.run(
            [
                "git",
                "clone",
                "--branch",
                "v2",
                "--single-branch",
                "https://github.com/TencentARC/StereoCrafter.git",
                str(source),
            ],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(source), "checkout", "--detach", SOURCE_REVISION], check=True
        )
    revision = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != SOURCE_REVISION:
        raise ValueError("Existing StereoCrafter2 source has a different revision.")
    # The existing ML stack already supplies compatible CUDA/PyTorch/Diffusers.
    # These small import-only dependencies are local to this model, not installed
    # into or used to upgrade/downgrade the project's virtual environment.
    dependencies = root / "python"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--target",
            str(dependencies),
            "--no-deps",
            "fire==0.7.1",
            "decord==0.6.0",
            "termcolor==2.4.0",
        ],
        check=True,
        env=dict(os.environ, PIP_CACHE_DIR=str(root / "cache/pip")),
    )
    assets = []
    for repo, revision, folder, patterns in (
        (
            "TencentARC/StereoCrafter2",
            MODEL_REVISION,
            "transformer",
            ["*.safetensors", "config.json", "LICENSE", "NOTICE", "README.md"],
        ),
        (
            "Wan-AI/Wan2.1-VACE-14B-diffusers",
            BASE_REVISION,
            "base",
            [
                "text_encoder/*",
                "tokenizer/*",
                "vae/*",
                "scheduler/*",
                "model_index.json",
                "README.md",
            ],
        ),
    ):
        print(f"Downloading {repo}@{revision}", flush=True)
        destination = root / folder
        snapshot_download(
            repo, revision=revision, allow_patterns=patterns, local_dir=destination, max_workers=3
        )
        info = HfApi().model_info(repo, revision=revision, files_metadata=True)
        for item in info.siblings:
            path = destination / item.rfilename
            if not path.is_file():
                continue
            with path.open("rb") as stream:
                checksum = hashlib.file_digest(stream, "sha256").hexdigest()
            if item.lfs and checksum != item.lfs.sha256:
                raise ValueError(f"Model checksum mismatch: {path}")
            assets.append(
                {
                    "path": str(path.relative_to(root)),
                    "size": path.stat().st_size,
                    "sha256": checksum,
                    "repository": repo,
                    "revision": revision,
                }
            )
    environment = dict(os.environ, PYTHONPATH=os.pathsep.join((str(dependencies), str(source))))
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import inpainting_inference; from diffusers import WanVACETransformer3DModel; "
            "print('StereoCrafter2 runtime imports verified')",
        ],
        check=True,
        env=environment,
    )
    manifest = {
        "schema_version": "stereocrafter2-installation-v1",
        "source_revision": SOURCE_REVISION,
        "source_repository": "https://github.com/TencentARC/StereoCrafter/tree/v2",
        "runtime_python": sys.executable,
        "runtime_versions": {name: importlib.metadata.version(name) for name in RUNTIME_PACKAGES},
        "local_dependencies": {"fire": "0.7.1", "decord": "0.6.0", "termcolor": "2.4.0"},
        "assets": assets,
        "license": "Research and education only; no commercial or production use.",
    }
    temporary = root / "installation.tmp.json"
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(root / "installation.json")
    print(f"Verified StereoCrafter2 installation: {root}", flush=True)


if __name__ == "__main__":
    main()
