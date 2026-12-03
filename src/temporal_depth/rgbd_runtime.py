"""Shot-local, bounded-memory inference with the two frozen RGB-D pilot checkpoints."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from filelock import FileLock
from tqdm import tqdm

from .artifacts import atomic_json_save, sha256_file
from .dataset import load_rgb_frame
from .rgbd_smoother import RGBDWindowSmoother

WEIGHTS = {
    "rgbd-symmetric": "6a6ef2662b41a0afd6fc4387a571f2e2872e0623f964f1a905377ab60fe96298",
    "rgbd-posthoc": "192a56bd416c71aa35317a76f6efab018e29f73ebf53d79d076a0215e97d2dc4",
}


def load_finalist(method: str, device: torch.device) -> RGBDWindowSmoother:
    path = Path(__file__).parent / "weights" / f"{method}.pt"
    if sha256_file(path) != WEIGHTS[method]:
        raise ValueError(f"Unexpected smoother weights: {path}")
    model = RGBDWindowSmoother(
        symmetric_depth_weights=True, mask_missing_delta=method != "rgbd-posthoc"
    )
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval().to(device)


@torch.inference_mode()
def _predict(
    model: RGBDWindowSmoother,
    rgb: torch.Tensor,
    depth: torch.Tensor,
    valid: torch.Tensor,
    device: torch.device,
    *,
    tile: int = 512,
) -> torch.Tensor:
    # The weighting CNN has two stride-one 3x3 convolutions. Two halo pixels reproduce
    # full-frame context exactly at interior tile seams.
    height, width = depth.shape[-2:]
    output = torch.empty((height, width), dtype=torch.float32)
    for y in range(0, height, tile):
        for x in range(0, width, tile):
            bottom, right = min(y + tile, height), min(x + tile, width)
            top, left = max(0, y - 2), max(0, x - 2)
            rows, cols = slice(top, bottom + 2), slice(left, right + 2)
            inputs = [v[..., rows, cols].unsqueeze(0).to(device) for v in (rgb, depth, valid)]
            prediction = model(*inputs)[0, y - top : bottom - top, x - left : right - left]
            output[y:bottom, x:right] = prediction.cpu()
    return output


def smooth_shots(
    images: Sequence[Path],
    raw_dir: Path,
    output_dir: Path,
    boundaries: Sequence[int],
    *,
    method: str,
    device: torch.device,
    resume: bool,
) -> dict:
    if (
        not images
        or not boundaries
        or boundaries[0] != 0
        or boundaries[-1] != len(images)
        or any(a >= b for a, b in zip(boundaries, boundaries[1:]))
    ):
        raise ValueError("Shot boundaries must partition the complete RGB sequence.")
    raw_paths = [raw_dir / f"mono_depth_{i:06d}.npy" for i in range(len(images))]
    source = hashlib.sha256()
    for image, depth in zip(images, raw_paths, strict=True):
        for path in (image, depth):
            source.update(bytes.fromhex(sha256_file(path)))
    report = {
        "schema_version": "rgbd-video-v1",
        "method": method,
        "checkpoint_sha256": WEIGHTS[method],
        "source_sha256": source.hexdigest(),
        "shot_boundaries": list(boundaries),
        "frame_count": len(images),
        "temporal_processing": True,
        "flow_processing": False,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = output_dir / "manifest.json"
    outputs = [output_dir / f"{i:06d}.npy" for i in range(len(images))]
    with FileLock(output_dir / ".lock"):
        if resume and manifest.is_file():
            saved = json.loads(manifest.read_text())
            if saved.get("identity") == report and all(p.is_file() for p in outputs):
                if saved.get("outputs") == [sha256_file(p) for p in outputs]:
                    return report
        model = load_finalist(method, device)

        @lru_cache(maxsize=5)
        def load(index):
            rgb = load_rgb_frame(images[index])
            depth = torch.from_numpy(np.load(raw_paths[index], allow_pickle=False)).float()
            if depth.shape != rgb.shape[-2:]:
                raise ValueError(f"Unaligned RGB/depth at frame {index}.")
            valid = depth.isfinite() & (depth >= 0.05) & (depth <= 500)
            return rgb, depth, valid

        manifest.unlink(missing_ok=True)
        with tqdm(total=len(images), desc="Smoothing RGB-D", unit="frame") as progress:
            for start, stop in zip(boundaries, boundaries[1:]):
                for i in range(start, stop):
                    # Mask missing endpoint slots so each available neighbor contributes once.
                    window = [load(min(max(j, start), stop - 1)) for j in range(i - 2, i + 3)]
                    rgb, depth, valid = (torch.stack(v) for v in zip(*window, strict=True))
                    valid[: max(0, start - i + 2)] = False
                    valid[min(5, stop - i + 2) :] = False
                    output = _predict(model, rgb, depth, valid, device)
                    np.save(outputs[i], output.numpy(), allow_pickle=False)
                    progress.update()
                load.cache_clear()
        atomic_json_save(
            manifest, {"identity": report, "outputs": [sha256_file(p) for p in outputs]}
        )
        return report
