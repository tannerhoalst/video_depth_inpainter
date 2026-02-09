from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
from PIL import Image

REFINER_SSM_SUBDIR = "refiner_ssm"


def list_rgb_frames(rgb_dir: Path) -> List[Path]:
    exts = {".png", ".jpg", ".jpeg"}
    files = sorted(path for path in rgb_dir.iterdir() if path.suffix.lower() in exts)
    if not files:
        raise ValueError(f"No RGB frames found in {rgb_dir}")
    return files


def load_depth_array(path: Path, *, use_imageio: bool = False) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        return np.load(path).astype(np.float32)
    if suffix == ".npz":
        with np.load(path) as data:
            return data[list(data.files)[0]].astype(np.float32)
    if use_imageio:
        import imageio.v2 as imageio

        return imageio.imread(path).astype(np.float32)
    return np.array(Image.open(path), dtype=np.float32)


def load_pose_array(path: Path) -> np.ndarray:
    poses = np.load(path)
    if isinstance(poses, np.lib.npyio.NpzFile):
        poses = poses[list(poses.files)[0]]
    poses = poses.astype(np.float32)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4):
        raise ValueError(f"Expected poses (N,4,4), got {poses.shape}")
    return poses


def camera_to_cv_transform() -> np.ndarray:
    """Map camera coords (+Z back, +Y up) to CV coords (+Z forward, +Y down)."""
    transform = np.eye(4, dtype=np.float32)
    transform[1, 1] = -1.0
    transform[2, 2] = -1.0
    return transform


def apply_camera_convention(poses: np.ndarray) -> np.ndarray:
    return poses @ camera_to_cv_transform()


def canonical_sequence_ssm_dir(seq_root: Path) -> Path:
    return seq_root / REFINER_SSM_SUBDIR


__all__ = [
    "apply_camera_convention",
    "canonical_sequence_ssm_dir",
    "camera_to_cv_transform",
    "list_rgb_frames",
    "load_depth_array",
    "load_pose_array",
]
