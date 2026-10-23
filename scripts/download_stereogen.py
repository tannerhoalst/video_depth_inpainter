#!/usr/bin/env python3
"""Download and verify the pinned StereoGen release (no Python ML dependencies)."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "src/image_inpainter/stereogen_assets.json"


def verify_file(path: Path, asset: dict) -> bool:
    if not path.is_file() or path.stat().st_size != asset["size"]:
        return False
    digest = hashlib.new(asset["algorithm"])
    if asset["algorithm"] == "sha1":
        digest.update(f"blob {asset['size']}\0".encode())
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest() == asset["digest"]


def download(
    destination: Path, *, manifest: dict | None = None, prefix: str = "StereoGen/"
) -> None:
    manifest = manifest or json.loads(MANIFEST.read_text())
    base = f"https://huggingface.co/{manifest['repository']}/resolve/{manifest['revision']}"
    for relative, asset in manifest["files"].items():
        path = destination / relative
        if path.exists():
            if not verify_file(path, asset):
                raise ValueError(f"Checksum mismatch: {path}. Move the corrupt file and retry.")
            print(f"Verified {path}", flush=True)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".part")
        if not verify_file(partial, asset):
            subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--location",
                    "--retry",
                    "5",
                    "--continue-at",
                    "-",
                    "--output",
                    str(partial),
                    f"{base}/{prefix}{relative}",
                ],
                check=True,
            )
        if not verify_file(partial, asset):
            raise ValueError(f"Checksum mismatch: {partial}. Move the partial file and retry.")
        partial.replace(path)
        print(f"Installed {path}", flush=True)
    (destination / "provenance.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "checkpoints/stereogen")
    args = parser.parse_args()
    download(args.output)


if __name__ == "__main__":
    main()
