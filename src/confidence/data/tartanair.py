"""TartanAir V2 loader with intrinsics, baseline, and poses (Phase 1)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


@dataclass
class TartanAirSequence:
    name: str
    rgb_dir: Path
    depth_dir: Path
    K_path: Optional[Path]
    baseline: float
    poses_path: Optional[Path] = None  # npy/npz with shape (N,4,4) T_wc
    prefix: str = "left"
    K_default: Optional[np.ndarray] = None  # fallback if K_path missing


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
    train_envs: Sequence[str],
    test_envs: Sequence[str],
    prefix: str = "left",
    baseline_default: float = 0.25,
) -> Dict[str, List[TartanAirSequence]]:
    """Create train/test splits assuming default TartanAir layout per env.

    Expected layout under each env:
      image_left/          RGB frames
      depth_left/          GT depth npy/npz/png
      K.npy                3x3 intrinsics
      poses.npy            (optional) (N,4,4) camera-to-world
      baseline.txt         (optional) single float
    """
    def make_seq(env: str) -> TartanAirSequence:
        base = root / env
        rgb_dir = base / f"image_{prefix}"
        depth_dir = base / f"depth_{prefix}"
        K_path = base / "K.npy"
        poses_path = base / "poses.npy"
        baseline_path = base / "baseline.txt"
        if not rgb_dir.exists() or not depth_dir.exists():
            raise FileNotFoundError(f"Missing rgb/depth dir for env {env}: {rgb_dir} {depth_dir}")
        K_default = None
        if not K_path.exists():
            # fallback to provided defaults (fx=fy=320, cx=cy=320 for 640x640)
            K_default = np.array([[320.0, 0.0, 320.0], [0.0, 320.0, 320.0], [0.0, 0.0, 1.0]], dtype=np.float32)
            K_path_val: Optional[Path] = None
        else:
            K_path_val = K_path
        baseline = baseline_default
        if baseline_path.exists():
            baseline = float(baseline_path.read_text().strip().split()[0])
        return TartanAirSequence(
            name=env,
            rgb_dir=rgb_dir,
            depth_dir=depth_dir,
            K_path=K_path_val,
            baseline=baseline,
            poses_path=poses_path if poses_path.exists() else None,
            prefix=prefix,
            K_default=K_default,
        )

    train = [make_seq(e) for e in train_envs]
    test = [make_seq(e) for e in test_envs]
    return {"train": train, "test": test}


class TartanAirFrameDataset(Dataset):
    """Frame-level dataset returning RGB, GT depth, mask, intrinsics, baseline, pose."""

    def __init__(self, seq: TartanAirSequence):
        self.seq = seq
        self.rgb_paths = _list_frames(seq.rgb_dir)
        self.depth_paths = self._match_depths(seq.depth_dir, seq.prefix)
        if len(self.rgb_paths) != len(self.depth_paths):
            raise ValueError(f"RGB/depth count mismatch for {seq.name}: {len(self.rgb_paths)} vs {len(self.depth_paths)}")
        if seq.K_path is not None and seq.K_path.exists():
            self.K = np.load(seq.K_path).astype(np.float32)
        elif seq.K_default is not None:
            self.K = seq.K_default
        else:
            raise FileNotFoundError(f"Missing intrinsics for {seq.name}")
        self.poses = _load_pose_array(seq.poses_path) if seq.poses_path else None

    def _match_depths(self, depth_dir: Path, prefix: str) -> List[Path]:
        paths = []
        for idx, _ in enumerate(_list_frames(self.seq.rgb_dir)):
            fname = depth_dir / f"{prefix}_depth_{idx:06d}.npy"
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
        return len(self.rgb_paths)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rgb = np.array(Image.open(self.rgb_paths[idx]).convert("RGB"), dtype=np.uint8)
        depth = _load_depth(self.depth_paths[idx])

        rgb_t = torch.from_numpy(rgb).float().permute(2, 0, 1) / 255.0
        depth_t = torch.from_numpy(depth).float()
        m_gt = torch.isfinite(depth_t) & (depth_t > 0)

        sample = {
            "rgb": rgb_t,
            "depth_gt": depth_t,
            "m_gt": m_gt.float(),
            "K": torch.from_numpy(self.K.copy()),
            "baseline": torch.tensor(float(self.seq.baseline), dtype=torch.float32),
            "index": torch.tensor(idx, dtype=torch.int32),
        }

        if self.poses is not None and idx < len(self.poses):
            sample["pose_Twc"] = torch.from_numpy(self.poses[idx])

        return sample


__all__ = ["TartanAirSequence", "TartanAirFrameDataset", "build_splits"]
