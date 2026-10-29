"""Experimental depth-conditioned right-view synthesis in an isolated runtime.

Only same-frame pinhole rendering is used. DepthDirector receives the original
left video and target-view depth/visibility; it does not consume the RGB warp.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class DepthDirectorConfig:
    model_root: Path
    width: int = 1280
    window_size: int = 81
    overlap: int = 20
    steps: int = 30
    seed: int = 20261028
    prompt: str = "A realistic video. Preserve the scene, subjects, lighting and motion."

    def __post_init__(self):
        if self.width < 128 or self.width % 32:
            raise ValueError("DepthDirector width must be a multiple of 32, at least 128.")
        if self.window_size < 5 or self.window_size > 81 or (self.window_size - 1) % 4:
            raise ValueError("DepthDirector windows must have 4*k+1 frames, between 5 and 81.")
        if not 0 <= self.overlap < self.window_size - 1 or self.steps < 1:
            raise ValueError("Use positive steps and overlap smaller than the window.")
        if not 0 <= self.seed < 2**63 or not self.prompt.strip():
            raise ValueError("Use a nonempty prompt and a seed in [0, 2**63).")

    def identity(self) -> dict:
        return {**asdict(self), "model_root": str(self.model_root.resolve())}


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def load_installation(root: Path, *, verify_hashes: bool = False) -> dict:
    root = root.expanduser().resolve()
    manifest = json.loads((root / "installation.json").read_text())
    if manifest.get("schema_version") != "depthdirector-installation-v1":
        raise ValueError("Unsupported DepthDirector installation manifest.")
    revision = subprocess.check_output(
        ["git", "-C", str(root / "source"), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != manifest["source_revision"]:
        raise ValueError("DepthDirector source revision differs from the installation manifest.")
    if not (root / ".venv/bin/python").is_file() or not manifest.get("assets"):
        raise ValueError("Incomplete DepthDirector installation.")
    for asset in manifest["assets"]:
        path = (root / asset["path"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Invalid model asset path.")
        if not path.is_file() or path.stat().st_size != asset["size"]:
            raise ValueError(f"Missing or truncated DepthDirector asset: {path}")
        if verify_hashes and sha256(path) != asset["sha256"]:
            raise ValueError(f"Modified DepthDirector asset: {path}")
    return manifest


def depth_condition(depth: np.ndarray, near: float, far: float) -> np.ndarray:
    """Match upstream map_depth: log(depth+0.5), reversed-channel Spectral_r.

    The same near/far range must be used throughout a shot. Invalid depths use
    palette entry zero, exactly as upstream's nonfinite-to-uint8 conversion.
    The separate visibility mask identifies these pixels; black means missing.
    """
    from matplotlib import colormaps

    if depth.ndim != 2 or not 0 < near <= far or not math.isfinite(far):
        raise ValueError("Expected a 2D depth map and finite 0 < near <= far.")
    far = min(far, near * 50)
    valid = np.isfinite(depth) & (depth > 0)
    values = np.clip(np.where(valid, depth, near), near, far) + 0.5
    normalized = (np.log(values) - np.log(near)) / (np.log(far + 0.5) - np.log(near))
    indices = np.where(valid, np.clip(normalized, 0, 1) * 255, 0).astype(np.uint8)
    palette = (colormaps["Spectral_r"](np.arange(256))[:, :3][:, ::-1] * 255).astype(np.uint8)
    return palette[indices]


def model_size(width: int, height: int, maximum_width: int) -> tuple[int, int]:
    scale = min(1.0, maximum_width / width)
    return max(32, round(width * scale / 32) * 32), max(32, round(height * scale / 32) * 32)


def frame_windows(boundaries: list[int], window: int, overlap: int) -> list[tuple[int, int]]:
    from .m2svid import temporal_window_starts

    if boundaries[0] != 0 or any(b <= a for a, b in zip(boundaries, boundaries[1:])):
        raise ValueError("Shot boundaries must start at zero and strictly increase.")
    return [
        (start + offset, min(start + offset + window, stop))
        for start, stop in zip(boundaries, boundaries[1:])
        for offset in temporal_window_starts(stop - start, window, overlap)
    ]


def render_and_complete(
    sequence: Path,
    depth_dir: Path,
    depth_pattern: str,
    boundaries: list[int],
    config: DepthDirectorConfig,
    *,
    baseline_m: float,
    maximum_angle_deg: float,
    mask_config,
    device,
    fps: float,
    resume: bool,
) -> tuple[Path, dict]:
    import torch
    from tqdm import tqdm

    from warping import (
        AngularParallaxBaselineSelector,
        AngularParallaxConfig,
        RectilinearStereoRenderer,
    )

    from .pipeline import build_inpaint_mask

    installation = load_installation(config.model_root, verify_hashes=True)
    images = sorted((sequence / "image").glob("*.png"))
    depths = [depth_dir / depth_pattern.format(index=i) for i in range(len(images))]
    if not images or boundaries[-1] != len(images):
        raise ValueError("Shot boundaries must cover the entire decoded clip.")
    with Image.open(images[0]) as first:
        native_size = first.size
    size = model_size(*native_size, config.width)
    identity = {
        "schema": "depthdirector-stereo-v1",
        "config": config.identity(),
        "installation": installation,
        "images": [sha256(path) for path in images],
        "depths": [sha256(path) for path in depths],
        "intrinsics": sha256(sequence / "K.npy"),
        "boundaries": boundaries,
        "baseline_m": baseline_m,
        "maximum_angle_deg": maximum_angle_deg,
        "mask_config": asdict(mask_config),
        "model_size": list(size),
        "fps": fps,
        "first_frame_policy": "prepend source-view anchor; discard anchor from output",
        "source_code": {
            "adapter": sha256(Path(__file__)),
            "worker": sha256(Path(__file__).parents[2] / "scripts/depthdirector_worker.py"),
        },
    }
    work = sequence / "depthdirector"
    work.mkdir(exist_ok=True)
    identity_path = work / "identity.json"
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError("DepthDirector inputs/settings changed. Use a new work directory.")
    write_json(identity_path, identity)
    report_path = work / "report.json"
    stereo = sequence / "stereo_frames"
    if resume and report_path.exists():
        report = json.loads(report_path.read_text())
        if (
            all(
                (stereo / name).is_file() and sha256(stereo / name) == digest
                for name, digest in report["output_sha256"].items()
            )
            and len(report["output_sha256"]) == len(images)
            and all(
                (sequence / path).is_file() and sha256(sequence / path) == digest
                for path, digest in report.get("conditioning_sha256", {}).items()
            )
            and len(report.get("conditioning_sha256", {})) == 6 * len(images)
        ):
            return stereo, {**report, "resumed": True}
    report_path.unlink(missing_ok=True)
    for directory in (
        "warped_right",
        "inpaint_mask",
        "right_depth",
        "right_depth_condition",
        "source_depth_condition",
        "right_visibility",
        "stereo_frames",
    ):
        (sequence / directory).mkdir(exist_ok=True)
    renderer = RectilinearStereoRenderer().to(device)
    selector = AngularParallaxBaselineSelector(
        AngularParallaxConfig(maximum_angle_rad=np.deg2rad(maximum_angle_deg), sample_stride=8)
    )
    intrinsics = np.load(sequence / "K.npy").astype(np.float32)
    shots = []
    for start, stop in zip(boundaries, boundaries[1:]):
        sample = list(range(start, stop, max(1, (stop - start + 31) // 32)))
        sampled_depth = torch.from_numpy(np.stack([np.load(depths[i]) for i in sample])).to(device)
        selection = selector.select(
            sampled_depth, torch.from_numpy(intrinsics[sample]).to(device), baseline_m
        )
        del sampled_depth
        transform = selector.right_from_left(
            selection.selected_baseline_m, device=device, dtype=torch.float32
        )
        near, far = float("inf"), 0.0
        for index in tqdm(range(start, stop), desc="DepthDirector stereo conditioning"):
            with Image.open(images[index]) as image:
                rgb = np.array(image.convert("RGB"))
            left = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255).unsqueeze(0).to(device)
            depth = torch.from_numpy(np.load(depths[index])).unsqueeze(0).to(device)
            k = torch.from_numpy(intrinsics[index]).to(device)
            with torch.inference_mode():
                rendered = renderer(left, depth, k, k, transform)
                mask = build_inpaint_mask(
                    rendered.disocclusion,
                    rendered.confidence,
                    rendered.collision,
                    rendered.edge_uncertainty,
                    mask_config,
                )
            target = rendered.target_depth[0].cpu().numpy()
            valid = rendered.target_depth_valid[0].cpu().numpy().astype(bool)
            target = np.where(valid, target, 0).astype(np.float32)
            if valid.any():
                near = min(near, float(target[valid].min()))
                far = max(far, float(target[valid].max()))
            np.save(sequence / "right_depth" / f"{index:06d}.npy", target)
            warp = rendered.right_warped[0].permute(1, 2, 0).clamp(0, 1).mul(255).round()
            Image.fromarray(warp.byte().cpu().numpy()).save(
                sequence / "warped_right" / images[index].name
            )
            for directory, value in (
                ("inpaint_mask", mask[0].cpu().numpy()),
                ("right_visibility", valid),
            ):
                Image.fromarray((value * 255).astype(np.uint8)).save(
                    sequence / directory / images[index].name
                )
            del rendered, left, depth, mask, warp
        if not math.isfinite(near) or far <= 0:
            raise ValueError("Rendered shot has no valid target depth.")
        for index in range(start, stop):
            target = np.load(sequence / "right_depth" / f"{index:06d}.npy")
            Image.fromarray(depth_condition(target, near, far)).save(
                sequence / "right_depth_condition" / images[index].name
            )
            Image.fromarray(depth_condition(np.load(depths[index]), near, far)).save(
                sequence / "source_depth_condition" / images[index].name
            )
        shots.append(
            {
                "shot_start": start,
                "shot_stop": stop,
                "selected_baseline_m": selection.selected_baseline_m,
                "near_m": near,
                "far_m": min(far, near * 50),
            }
        )
    del renderer, selector
    gc.collect()
    torch.cuda.empty_cache()
    # Reserve a reference-view image anchor, then discard it from the prediction.
    windows = frame_windows(boundaries, config.window_size - 1, config.overlap)
    job = {
        "sequence": str(sequence.resolve()),
        "config": config.identity(),
        "size": list(size),
        "windows": windows,
        "native_size": list(native_size),
        "identity_sha256": sha256(identity_path),
        "device": str(device),
        "depth_dir": str(depth_dir.resolve()),
        "depth_pattern": depth_pattern,
    }
    job_path = work / "job.json"
    write_json(job_path, job)
    root = config.model_root.resolve()
    subprocess.run(
        [
            str(root / ".venv/bin/python"),
            str(Path(__file__).parents[2] / "scripts/depthdirector_worker.py"),
            str(job_path),
        ],
        check=True,
        env=dict(
            os.environ,
            PYTHONPATH=str(root / "source"),
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        ),
    )
    worker_report = json.loads((work / "worker_report.json").read_text())
    report = {
        "backend": "depthdirector-experimental",
        "config": config.identity(),
        "shot_baselines": shots,
        "frame_count": len(images),
        "fps": fps,
        "model_size": list(size),
        "output_size": list(native_size),
        "windows": windows,
        "first_frame_policy": identity["first_frame_policy"],
        "right_composition_mode": "generated-full",
        "saved_render_stages": True,
        "worker": worker_report,
        "identity_path": str(identity_path.resolve()),
        "output_sha256": {p.name: sha256(p) for p in sorted(stereo.glob("*.png"))},
        "conditioning_sha256": {
            str(path.relative_to(sequence)): sha256(path)
            for folder in (
                "right_depth",
                "right_depth_condition",
                "source_depth_condition",
                "right_visibility",
                "warped_right",
                "inpaint_mask",
            )
            for path in sorted((sequence / folder).iterdir())
            if path.suffix in {".png", ".npy"}
        },
    }
    write_json(report_path, report)
    return stereo, report
