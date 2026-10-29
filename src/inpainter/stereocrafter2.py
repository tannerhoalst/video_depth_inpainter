"""Research-only StereoCrafter2 runtime for retained calibrated RGB warps and masks."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .conditioning_repair import repair_isolated_holes
from .m2svid import temporal_window_starts


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


@dataclass(frozen=True)
class StereoCrafter2Config:
    model_root: Path
    width: int = 896
    window_size: int = 81
    overlap: int = 20
    steps: int = 10
    seed: int = 20261028
    memory_mode: str = "bf16-offload"
    repair_small_holes: bool = False

    def __post_init__(self):
        if self.width < 128 or self.width % 16:
            raise ValueError("StereoCrafter2 width must be a multiple of 16 >=128.")
        if not 5 <= self.window_size <= 81 or (self.window_size - 1) % 4:
            raise ValueError("StereoCrafter2 window must be 4*k+1, between 5 and 81.")
        if not 0 <= self.overlap < self.window_size or self.steps < 1:
            raise ValueError("Use positive steps and overlap smaller than the window.")
        if not 0 <= self.seed < 2**63 or self.memory_mode not in {"bf16-offload", "fp8-storage"}:
            raise ValueError("Invalid seed or memory mode.")

    def identity(self) -> dict:
        return {**asdict(self), "model_root": str(self.model_root.expanduser().resolve())}


def load_installation(root: Path, *, verify_hashes: bool = True) -> dict:
    root = root.expanduser().resolve()
    manifest = json.loads((root / "installation.json").read_text())
    if manifest.get("schema_version") != "stereocrafter2-installation-v1":
        raise ValueError("Unsupported StereoCrafter2 installation manifest.")
    revision = subprocess.check_output(
        ["git", "-C", str(root / "source"), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != manifest["source_revision"]:
        raise ValueError("StereoCrafter2 source differs from the installed revision.")
    for package, expected in manifest["runtime_versions"].items():
        if importlib.metadata.version(package) != expected:
            raise ValueError(f"Shared runtime changed: {package}. Revalidate the installation.")
    if not manifest.get("assets"):
        raise ValueError("Empty StereoCrafter2 installation.")
    for asset in manifest["assets"]:
        path = (root / asset["path"]).resolve()
        if (
            not path.is_relative_to(root)
            or not path.is_file()
            or path.stat().st_size != asset["size"]
        ):
            raise ValueError(f"Missing or invalid StereoCrafter2 asset: {path}")
        if verify_hashes and file_sha256(path) != asset["sha256"]:
            raise ValueError(f"StereoCrafter2 checkpoint checksum mismatch: {path}")
    return manifest


def windows_for_shots(boundaries: list[int], size: int, overlap: int) -> list[tuple[int, int]]:
    if (
        len(boundaries) < 2
        or boundaries[0] != 0
        or any(b <= a for a, b in zip(boundaries, boundaries[1:]))
    ):
        raise ValueError("Shot boundaries must start at zero and strictly increase.")
    return [
        (start + offset, min(start + offset + size, stop))
        for start, stop in zip(boundaries, boundaries[1:])
        for offset in temporal_window_starts(stop - start, size, overlap)
    ]


def run_inpainting(
    sequence: Path,
    config: StereoCrafter2Config,
    boundaries: list[int],
    *,
    fps: float,
    device: str = "cuda:0",
    resume: bool = True,
) -> tuple[Path, dict]:
    images = sorted((sequence / "image").glob("*.png"))
    names = [p.name for p in images]
    windows = windows_for_shots(boundaries, config.window_size, config.overlap)
    if not images or boundaries[-1] != len(images):
        raise ValueError("Shot boundaries do not cover the decoded video.")
    if names != [f"{index:06d}.png" for index in range(len(images))]:
        raise ValueError("Frames must use consecutive six-digit names starting at zero.")
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("FPS must be finite and positive.")
    for folder in ("warped_right", "inpaint_mask"):
        if sorted(p.name for p in (sequence / folder).glob("*.png")) != names:
            raise ValueError(f"Frame mismatch in {folder}.")
    print("Verifying local StereoCrafter2 weights and runtime...", flush=True)
    installation = load_installation(config.model_root)
    with Image.open(images[0]) as image:
        native = image.size
    scale = min(1.0, config.width / native[0])
    size = [max(16, round(value * scale / 16) * 16) for value in native]
    work = sequence / "stereocrafter2"
    work.mkdir(exist_ok=True)
    worker = Path(__file__).parents[2] / "scripts/stereocrafter2_worker.py"
    identity = {
        "schema": "stereocrafter2-stereo-v1",
        "installation": installation,
        "config": config.identity(),
        "boundaries": boundaries,
        "fps": fps,
        "native_size": list(native),
        "model_size": size,
        "inputs": {
            f"{folder}/{name}": file_sha256(sequence / folder / name)
            for folder in ("image", "warped_right", "inpaint_mask")
            for name in names
        },
        "source_code": {
            "adapter": file_sha256(Path(__file__)),
            "worker": file_sha256(worker),
            "conditioning_repair": file_sha256(Path(__file__).with_name("conditioning_repair.py")),
        },
        "prompt": "",
        "hole_value": 0.5,
        "mask_polarity": "white means inpaint",
        "right_composition": "generated-full",
        "conditioning": "warped right RGB + edit mask",
        "overlap_conditioning": "original warped RGB and edit mask; no generated-frame feedback",
    }
    identity_path = work / "identity.json"
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError("StereoCrafter2 inputs/settings changed; use a new work directory.")
    write_json(identity_path, identity)
    stereo = sequence / "stereo_frames"
    stereo.mkdir(exist_ok=True)
    report_path = work / "report.json"
    if resume and report_path.exists():
        report = json.loads(report_path.read_text())
        if len(report["output_sha256"]) == len(names) and all(
            (stereo / name).is_file() and file_sha256(stereo / name) == digest
            for name, digest in report["output_sha256"].items()
        ):
            return stereo, {**report, "resumed": True}
    report_path.unlink(missing_ok=True)
    conditioning = None
    if config.repair_small_holes:
        rgb_dir, mask_dir = work / "conditioning_rgb", work / "conditioning_mask"
        rgb_dir.mkdir(exist_ok=True)
        mask_dir.mkdir(exist_ok=True)
        counts = []
        for name in names:
            with Image.open(sequence / "warped_right" / name) as image:
                rgb = np.array(image.convert("RGB"))
            with Image.open(sequence / "inpaint_mask" / name) as image:
                mask = np.asarray(image.convert("L")) > 0
            filled, repaired = repair_isolated_holes(rgb, mask)
            Image.fromarray(filled).save(rgb_dir / name)
            Image.fromarray((mask & ~repaired).astype(np.uint8) * 255).save(mask_dir / name)
            counts.append(int(repaired.sum()))
        conditioning = {
            "rgb_folder": "stereocrafter2/conditioning_rgb",
            "mask_folder": "stereocrafter2/conditioning_mask",
            "repaired_pixels_per_frame": counts,
            "policy": "isolated native-pixel gaps; area <=256, span <=24, radius <=4, clearance 5",
            "method": "same-frame Telea radius 3; original render and edit mask retained",
        }
    job = {
        "sequence": str(sequence.resolve()),
        "config": config.identity(),
        "windows": windows,
        "native_size": list(native),
        "size": size,
        "device": device,
        "resume": resume,
        "identity_sha256": file_sha256(identity_path),
        "conditioning": conditioning,
    }
    job_path = work / "job.json"
    write_json(job_path, job)
    root = config.model_root.expanduser().resolve()
    subprocess.run(
        [sys.executable, str(worker), str(job_path)],
        check=True,
        env=dict(
            os.environ,
            PYTHONPATH=os.pathsep.join((str(root / "python"), str(root / "source"))),
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        ),
    )
    report = {
        "backend": "stereocrafter2-experimental",
        "config": config.identity(),
        "frame_count": len(images),
        "fps": fps,
        "model_size": size,
        "output_size": list(native),
        "windows": windows,
        "right_composition_mode": "generated-full",
        "saved_render_stages": True,
        "conditioning_repair": conditioning,
        "worker": json.loads((work / "worker_report.json").read_text()),
        "identity_path": str(identity_path.resolve()),
        "output_sha256": {p.name: file_sha256(p) for p in sorted(stereo.glob("*.png"))},
        "license": installation["license"],
    }
    if len(report["output_sha256"]) != len(images):
        raise ValueError("StereoCrafter2 did not produce every source frame.")
    write_json(report_path, report)
    return stereo, report
