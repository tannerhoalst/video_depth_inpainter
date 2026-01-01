"""TartanAir v2 loader with intrinsics, baseline, and poses (Phase 1)."""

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
    K_path: Path
    baseline: float = 0.065
    poses_path: Optional[Path] = None  # npy/npz with shape (N,4,4) T_wc
    prefix: str = "mono"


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
    train_sequences: Sequence[str],
    test_sequences: Sequence[str],
    baseline_default: float = 0.065,
) -> Dict[str, List[TartanAirSequence]]:
    """Create train/test splits assuming a prepared sequence-per-folder layout."""

    def make_seq(seq_name: str) -> TartanAirSequence:
        base = root / seq_name
        rgb_dir = base / "image"
        depth_dir = base / "depth"
        K_path = base / "K.npy"
        poses_path = base / "poses.npy"
        if not rgb_dir.exists() or not depth_dir.exists():
            raise FileNotFoundError(f"Missing rgb/depth dir for sequence {seq_name}: {rgb_dir} {depth_dir}")
        if not K_path.exists():
            raise FileNotFoundError(f"Missing K.npy for sequence {seq_name}: {K_path}")
        baseline_path = base / "baseline.txt"
        baseline = float(baseline_default)
        if baseline_path.exists():
            baseline = float(baseline_path.read_text().strip().split()[0])
        return TartanAirSequence(
            name=seq_name,
            rgb_dir=rgb_dir,
            depth_dir=depth_dir,
            K_path=K_path,
            baseline=baseline,
            poses_path=poses_path if poses_path.exists() else None,
        )

    return {
        "train": [make_seq(s) for s in train_sequences],
        "test": [make_seq(s) for s in test_sequences],
    }


class TartanAirFrameDataset(Dataset):
    """Frame-level dataset returning RGB, GT depth, mask, intrinsics, baseline, pose."""

    def __init__(self, seq: TartanAirSequence) -> None:
        self.seq = seq
        self.rgb_paths = _list_frames(seq.rgb_dir)
        self.depth_paths = self._match_depths(seq.depth_dir, prefix=seq.prefix)

        if len(self.rgb_paths) != len(self.depth_paths):
            raise ValueError(
                f"RGB/depth count mismatch for {seq.name}: {len(self.rgb_paths)} vs {len(self.depth_paths)}"
            )

        self.K = np.load(seq.K_path).astype(np.float32)
        self.poses = _load_pose_array(seq.poses_path) if seq.poses_path else None

    def _match_depths(self, depth_dir: Path, prefix: str) -> List[Path]:
        paths: List[Path] = []
        for idx in range(len(self.rgb_paths)):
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

        sample: Dict[str, torch.Tensor] = {
            "rgb": torch.from_numpy(rgb).float().permute(2, 0, 1) / 255.0,
            "depth_gt": torch.from_numpy(depth).float(),
            "m_gt": (torch.isfinite(torch.from_numpy(depth)) & (torch.from_numpy(depth) > 0)).float(),
            "K": torch.from_numpy(self.K.copy()),
            "baseline": torch.tensor(float(self.seq.baseline), dtype=torch.float32),
            "index": torch.tensor(idx, dtype=torch.int32),
        }

        if self.poses is not None and idx < len(self.poses):
            sample["pose_Twc"] = torch.from_numpy(self.poses[idx])

        return sample


__all__ = ["TartanAirSequence", "TartanAirFrameDataset", "build_splits"]
