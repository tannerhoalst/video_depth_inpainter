"""Hypersim loader with intrinsics, virtual baseline, and poses (Phase 1).

This is intentionally parallel to the TartanAir loader so downstream tooling can
treat both datasets similarly.

Expected per-scene layout (recommended, but configurable by pointing dirs):
  image_left/            RGB frames
  image_right/           (optional) right RGB frames
  depth_left/            GT depth files (npy/npz/png)
  depth_right/           (optional) right GT depth files
  K.npy                  3x3 intrinsics
  poses.npy              (optional) (N,4,4) camera-to-world (T_wc)

Notes:
- Hypersim has no real stereo baseline; we use a virtual baseline for label scaling.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


@dataclass
class HypersimSequence:
    name: str
    rgb_left_dir: Path
    depth_left_dir: Path
    K_path: Optional[Path]
    baseline_virtual: float
    poses_path: Optional[Path] = None  # npy/npz with shape (N,4,4) T_wc
    rgb_right_dir: Optional[Path] = None
    depth_right_dir: Optional[Path] = None
    prefix_left: str = "left"
    prefix_right: str = "right"
    K_default: Optional[np.ndarray] = None


def _list_frames(rgb_dir: Path) -> List[Path]:
    files = sorted([p for p in rgb_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}])
    if not files:
        raise ValueError(f"No RGB frames in {rgb_dir}")
    return files


def _load_depth(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        return np.load(path).astype(np.float32)
    if path.suffix.lower() == ".npz":
        with np.load(path) as data:
            return data[list(data.files)[0]].astype(np.float32)
    arr = np.array(Image.open(path), dtype=np.float32)
    return arr


def _load_pose_array(path: Path) -> np.ndarray:
    poses = np.load(path)
    if isinstance(poses, np.lib.npyio.NpzFile):
        poses = poses[list(poses.files)[0]]
    poses = poses.astype(np.float32)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4):
        raise ValueError(f"Expected poses (N,4,4), got {poses.shape}")
    return poses


def build_splits(
    root: Path,
    train_scenes: Sequence[str],
    test_scenes: Sequence[str],
    baseline_virtual: float = 0.065,
) -> Dict[str, List[HypersimSequence]]:
    """Create train/test splits assuming a scene-per-folder layout."""

    def make_seq(scene: str) -> HypersimSequence:
        base = root / scene
        rgb_left_dir = base / "image_left"
        depth_left_dir = base / "depth_left"
        rgb_right_dir = base / "image_right"
        depth_right_dir = base / "depth_right"
        K_path = base / "K.npy"
        poses_path = base / "poses.npy"

        if not rgb_left_dir.exists() or not depth_left_dir.exists():
            raise FileNotFoundError(f"Missing left rgb/depth dir for scene {scene}: {rgb_left_dir} {depth_left_dir}")

        K_default = None
        if not K_path.exists():
            # fallback to a common 640x640-ish default; override in your prepared dataset if needed
            K_default = np.array([[320.0, 0.0, 320.0], [0.0, 320.0, 320.0], [0.0, 0.0, 1.0]], dtype=np.float32)
            K_path_val: Optional[Path] = None
        else:
            K_path_val = K_path

        return HypersimSequence(
            name=scene,
            rgb_left_dir=rgb_left_dir,
            depth_left_dir=depth_left_dir,
            rgb_right_dir=rgb_right_dir if rgb_right_dir.exists() else None,
            depth_right_dir=depth_right_dir if depth_right_dir.exists() else None,
            K_path=K_path_val,
            K_default=K_default,
            baseline_virtual=float(baseline_virtual),
            poses_path=poses_path if poses_path.exists() else None,
        )

    return {
        "train": [make_seq(s) for s in train_scenes],
        "test": [make_seq(s) for s in test_scenes],
    }


class HypersimFrameDataset(Dataset):
    """Frame-level dataset returning (optional stereo) RGB, GT depth, mask, intrinsics, baseline, pose."""

    def __init__(self, seq: HypersimSequence):
        self.seq = seq
        self.rgb_left_paths = _list_frames(seq.rgb_left_dir)
        self.depth_left_paths = self._match_depths(seq.depth_left_dir, side="left")

        if len(self.rgb_left_paths) != len(self.depth_left_paths):
            raise ValueError(
                f"Left RGB/depth count mismatch for {seq.name}: {len(self.rgb_left_paths)} vs {len(self.depth_left_paths)}"
            )

        self.rgb_right_paths: Optional[List[Path]] = None
        self.depth_right_paths: Optional[List[Path]] = None
        if seq.rgb_right_dir is not None:
            self.rgb_right_paths = _list_frames(seq.rgb_right_dir)
            if len(self.rgb_right_paths) != len(self.rgb_left_paths):
                raise ValueError(
                    f"Right/left RGB count mismatch for {seq.name}: {len(self.rgb_right_paths)} vs {len(self.rgb_left_paths)}"
                )
        if seq.depth_right_dir is not None:
            self.depth_right_paths = self._match_depths(seq.depth_right_dir, side="right")
            if len(self.depth_right_paths) != len(self.depth_left_paths):
                raise ValueError(
                    f"Right/left depth count mismatch for {seq.name}: {len(self.depth_right_paths)} vs {len(self.depth_left_paths)}"
                )

        if seq.K_path is not None and seq.K_path.exists():
            self.K = np.load(seq.K_path).astype(np.float32)
        elif seq.K_default is not None:
            self.K = seq.K_default
        else:
            raise FileNotFoundError(f"Missing intrinsics for {seq.name}")

        self.poses = _load_pose_array(seq.poses_path) if seq.poses_path else None

    def _match_depths(self, depth_dir: Path, side: str) -> List[Path]:
        paths: List[Path] = []
        for idx in range(len(self.rgb_left_paths)):
            fname = depth_dir / f"{side}_depth_{idx:06d}.npy"
            if fname.exists():
                paths.append(fname)
                continue
            alt = depth_dir / f"{idx:06d}.npy"
            if alt.exists():
                paths.append(alt)
                continue
            png = depth_dir / f"{idx:06d}.png"
            if png.exists():
                paths.append(png)
                continue
            raise FileNotFoundError(f"No depth file for frame {idx} in {depth_dir}")
        return paths

    def __len__(self) -> int:
        return len(self.rgb_left_paths)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rgb_left = np.array(Image.open(self.rgb_left_paths[idx]).convert("RGB"), dtype=np.uint8)
        depth_left = _load_depth(self.depth_left_paths[idx])

        sample: Dict[str, torch.Tensor] = {
            "rgb_left": torch.from_numpy(rgb_left).float().permute(2, 0, 1) / 255.0,
            "depth_left_gt": torch.from_numpy(depth_left).float(),
            "m_left_gt": (torch.isfinite(torch.from_numpy(depth_left)) & (torch.from_numpy(depth_left) > 0)).float(),
            "K": torch.from_numpy(self.K.copy()),
            "baseline": torch.tensor(float(self.seq.baseline_virtual), dtype=torch.float32),
            "index": torch.tensor(idx, dtype=torch.int32),
        }

        if self.rgb_right_paths is not None:
            rgb_right = np.array(Image.open(self.rgb_right_paths[idx]).convert("RGB"), dtype=np.uint8)
            sample["rgb_right"] = torch.from_numpy(rgb_right).float().permute(2, 0, 1) / 255.0
        if self.depth_right_paths is not None:
            depth_right = _load_depth(self.depth_right_paths[idx])
            depth_right_t = torch.from_numpy(depth_right).float()
            sample["depth_right_gt"] = depth_right_t
            sample["m_right_gt"] = (torch.isfinite(depth_right_t) & (depth_right_t > 0)).float()

        if self.poses is not None and idx < len(self.poses):
            sample["pose_Twc"] = torch.from_numpy(self.poses[idx])

        return sample


__all__ = ["HypersimSequence", "HypersimFrameDataset", "build_splits"]

