#!/usr/bin/env python3
"""Download the pinned DA3 and text-detector weights; verify every file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from download_stereogen import ROOT, download


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("all", "da3", "ocr"), default="all")
    parser.add_argument("--output-root", type=Path, default=ROOT / "checkpoints")
    args = parser.parse_args()
    models = json.loads((ROOT / "src/image_inpainter/image_models.json").read_text())
    for name, manifest in models.items():
        if args.model in ("all", name):
            download(args.output_root / manifest["directory"], manifest=manifest, prefix="")


if __name__ == "__main__":
    main()
