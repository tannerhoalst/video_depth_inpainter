from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .geometry import relative_pose_vector
from .manifest_schema import load_pose_manifest_sequences


@dataclass(frozen=True)
class PoseSequenceSpec:
    name: str
    rgb_dir: Path
    depthpro_dir: Path
    confidence_dir: Optional[Path]
    prefix: str
    intrinsics: np.ndarray
    poses_path: Path


@dataclass(frozen=True)
class PosePairDatasetConfig:
    manifest: Path
    require_warp_teacher: bool = False


def _list_rgb_paths(rgb_dir: Path) -> List[Path]:
    exts = {".png", ".jpg", ".jpeg"}
    paths = sorted([p for p in rgb_dir.iterdir() if p.suffix.lower() in exts])
    if not paths:
        raise ValueError(f"No RGB frames found in {rgb_dir}")
    return paths


def _load_intrinsics(entry: Dict[str, Any], seq_name: str) -> np.ndarray:
    intrinsics_npy = entry.get("intrinsics_npy")
    if isinstance(intrinsics_npy, str) and intrinsics_npy.strip():
        path = Path(intrinsics_npy.strip())
        if not path.exists():
            raise FileNotFoundError(f"{seq_name}: intrinsics_npy missing at {path}")
        K = np.load(path).astype(np.float32)
    elif isinstance(entry.get("intrinsics"), (list, tuple)) and len(entry["intrinsics"]) == 4:
        fx, fy, cx, cy = [float(v) for v in entry["intrinsics"]]
        K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)
    else:
        raise ValueError(
            f"{seq_name}: pose pipeline requires 'intrinsics_npy' or 'intrinsics' in manifest."
        )
    if K.shape != (3, 3):
        raise ValueError(f"{seq_name}: intrinsics must be shape (3,3), got {K.shape}")
    return K


def _resolve_poses_path(entry: Dict[str, Any], rgb_dir: Path, seq_name: str) -> Path:
    for key in ("poses_npy", "poses_path"):
        raw = entry.get(key)
        if isinstance(raw, str) and raw.strip():
            path = Path(raw.strip())
            if not path.exists():
                raise FileNotFoundError(f"{seq_name}: {key} missing at {path}")
            return path
    inferred = rgb_dir.parent / "poses.npy"
    if inferred.exists():
        return inferred
    raise FileNotFoundError(
        f"{seq_name}: pose pipeline requires poses_npy/poses_path, or poses.npy at {inferred}."
    )


def load_pose_manifest(path: Path) -> List[PoseSequenceSpec]:
    entries = load_pose_manifest_sequences(path)
    specs: List[PoseSequenceSpec] = []
    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(f"Manifest entry {idx} must be a mapping.")

        name = str(entry.get("name") or entry.get("sequence") or f"seq_{idx:04d}")
        rgb_raw = entry.get("rgb_dir")
        depthpro_raw = entry.get("depthpro_dir")
        prefix_raw = entry.get("prefix")
        if not isinstance(rgb_raw, str) or not rgb_raw.strip():
            raise ValueError(f"{name}: missing required manifest field 'rgb_dir'.")
        if not isinstance(depthpro_raw, str) or not depthpro_raw.strip():
            raise ValueError(f"{name}: missing required manifest field 'depthpro_dir'.")
        if not isinstance(prefix_raw, str) or not prefix_raw.strip():
            raise ValueError(f"{name}: missing required manifest field 'prefix'.")

        rgb_dir = Path(rgb_raw.strip())
        depthpro_dir = Path(depthpro_raw.strip())
        if not rgb_dir.exists():
            raise FileNotFoundError(f"{name}: rgb_dir does not exist: {rgb_dir}")
        if not depthpro_dir.exists():
            raise FileNotFoundError(f"{name}: depthpro_dir does not exist: {depthpro_dir}")

        conf_dir = None
        conf_raw = entry.get("confidence_dir")
        if isinstance(conf_raw, str) and conf_raw.strip():
            conf_dir = Path(conf_raw.strip())

        K = _load_intrinsics(entry, name)
        poses_path = _resolve_poses_path(entry, rgb_dir, name)

        specs.append(
            PoseSequenceSpec(
                name=name,
                rgb_dir=rgb_dir,
                depthpro_dir=depthpro_dir,
                confidence_dir=conf_dir,
                prefix=prefix_raw.strip(),
                intrinsics=K,
                poses_path=poses_path,
            )
        )
    return specs


class PosePairDataset(Dataset):
    def __init__(self, cfg: PosePairDatasetConfig) -> None:
        self.cfg = cfg
        self.sequences = load_pose_manifest(cfg.manifest)

        self.rgb_paths: List[List[Path]] = []
        self.poses: List[np.ndarray] = []
        self.index_map: List[Tuple[int, int]] = []
        for seq_idx, seq in enumerate(self.sequences):
            rgb_paths = _list_rgb_paths(seq.rgb_dir)
            poses = np.load(seq.poses_path).astype(np.float32)
            if poses.ndim != 3 or poses.shape[1:] != (4, 4):
                raise ValueError(f"{seq.name}: expected poses shaped (N,4,4), got {poses.shape}")
            if poses.shape[0] < len(rgb_paths):
                raise ValueError(
                    f"{seq.name}: poses count {poses.shape[0]} < rgb frames {len(rgb_paths)}"
                )
            self.rgb_paths.append(rgb_paths)
            self.poses.append(poses)
            for frame_idx in range(1, len(rgb_paths)):
                self.index_map.append((seq_idx, frame_idx))

    def __len__(self) -> int:
        return len(self.index_map)

    @staticmethod
    def _load_rgb(path: Path) -> torch.Tensor:
        arr = np.array(Image.open(path).convert("RGB"), copy=True)
        return torch.from_numpy(arr).permute(2, 0, 1).float().div_(255.0)

    @staticmethod
    def _load_invdepth(depthpro_dir: Path, prefix: str, idx: int) -> torch.Tensor:
        path = depthpro_dir / "invdepth" / f"{prefix}_invdepth_{idx:06d}.npy"
        if not path.exists():
            raise FileNotFoundError(f"Missing invdepth artifact: {path}")
        arr = np.load(path).astype(np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Expected invdepth (H,W), got {arr.shape} at {path}")
        return torch.from_numpy(arr)

    def _load_warp_teacher(
        self,
        seq: PoseSequenceSpec,
        frame_idx: int,
        shape: Tuple[int, int],
    ) -> torch.Tensor:
        if seq.confidence_dir is None:
            raise FileNotFoundError(
                f"{seq.name}: require_warp_teacher=True needs confidence_dir in manifest entry."
            )
        path = seq.confidence_dir / "labels" / f"{seq.prefix}_r_warp_teacher_{frame_idx:06d}.npy"
        if not path.exists():
            raise FileNotFoundError(f"{seq.name}: missing warp teacher artifact at {path}")
        arr = np.load(path).astype(np.float32)
        if arr.shape != shape:
            raise ValueError(
                f"{seq.name}: warp teacher shape mismatch at frame {frame_idx}: "
                f"expected {shape}, got {arr.shape}"
            )
        return torch.from_numpy(arr)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        seq_idx, frame_idx = self.index_map[idx]
        seq = self.sequences[seq_idx]

        rgb_prev = self._load_rgb(self.rgb_paths[seq_idx][frame_idx - 1])
        rgb_curr = self._load_rgb(self.rgb_paths[seq_idx][frame_idx])
        inv_prev = self._load_invdepth(seq.depthpro_dir, seq.prefix, frame_idx - 1)
        inv_curr = self._load_invdepth(seq.depthpro_dir, seq.prefix, frame_idx)

        pose_vec = relative_pose_vector(
            self.poses[seq_idx][frame_idx - 1],
            self.poses[seq_idx][frame_idx],
        )
        sample: Dict[str, torch.Tensor] = {
            "rgb_prev": rgb_prev,
            "rgb_curr": rgb_curr,
            "invdepth_prev": inv_prev,
            "invdepth_curr": inv_curr,
            "pose_prev_to_curr": torch.from_numpy(pose_vec),
            "K": torch.from_numpy(seq.intrinsics.copy()),
            "frame_idx": torch.tensor(frame_idx, dtype=torch.int32),
            "sequence_idx": torch.tensor(seq_idx, dtype=torch.int32),
        }
        if self.cfg.require_warp_teacher:
            sample["r_warp_teacher"] = self._load_warp_teacher(
                seq,
                frame_idx,
                shape=(int(inv_curr.shape[-2]), int(inv_curr.shape[-1])),
            )
        return sample


__all__ = [
    "PoseSequenceSpec",
    "PosePairDatasetConfig",
    "PosePairDataset",
    "load_pose_manifest",
]
