"""PyTorch dataset for ConfidenceNet training on precomputed DepthPro outputs.

Loads triples (t-1, t, t+1) of RGB + DepthPro inverse depth, covisibility masks,
and confidence supervision labels produced by `scripts/confidence/precompute_dataset_confidence_labels.py`.

Outputs per sample include:
- feature stack (10ch) for frame t
- labels: c_depth, c_stereo, c_covis, w_text, w_disp, e_u
- masks: m_gt, m_covis_prev (optional)
- metadata: intrinsics K (fx, fy, cx, cy), baseline B, sigma_rho
- optional raw RGB / invdepth sequences for debugging or auxiliary losses
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from confidence.utils.conf_features import (
    build_confidence_feature_stack,
)


# ---------------------- utilities ---------------------- #


def _to_tensor(img: np.ndarray, normalize_uint8: bool = False) -> torch.Tensor:
    """Convert HxWxC or HxW numpy to torch float tensor, CHW if needed."""
    if not img.flags.writeable:
        img = np.array(img, copy=True)
    if img.ndim == 2:
        t = torch.from_numpy(img)  # HxW
    else:
        t = torch.from_numpy(img).permute(2, 0, 1)  # CxHxW
    if normalize_uint8 and t.dtype == torch.uint8:
        t = t.float() / 255.0
    else:
        t = t.float()
    return t


# ---------------------- config ---------------------- #


@dataclass
class ConfidenceDatasetConfig:
    rgb_dir: Path
    depthpro_dir: Path
    labels_dir: Path
    baseline: float
    rgb_right_dir: Optional[Path] = None
    intrinsics: Optional[Sequence[float]] = None  # (fx, fy, cx, cy)
    intrinsics_path: Optional[Path] = None
    invdepth_dir: Optional[Path] = None
    mgt_dir: Optional[Path] = None
    mcovis_dir: Optional[Path] = None
    gt_depth_right_dir: Optional[Path] = None  # optional right GT depth for stereo supervision
    prefix: str = "left"
    rho_scale: float = 2.0  # normalization clamp for inv depth
    include_rgb_seq: bool = True
    include_rgb_right_seq: bool = False
    include_inv_seq: bool = True
    sigma_rho_path: Optional[Path] = None
    delta_u_tol: Optional[float] = None  # used only if sigma_rho not provided
    local_norm_ksize: int = 5
    appearance_augment: Optional[Callable[[Sequence[torch.Tensor]], Sequence[torch.Tensor]]] = None
    transform: Optional[Callable[[Dict[str, torch.Tensor]], Dict[str, torch.Tensor]]] = None
    device: Optional[torch.device] = None  # if set, tensors moved here


# ---------------------- dataset ---------------------- #


class ConfidenceDataset(Dataset):
    """Returns center frame t with context (t-1, t, t+1) and precomputed confidence labels."""

    def __init__(self, cfg: ConfidenceDatasetConfig) -> None:
        self.cfg = cfg
        self.rgb_paths = self._list_rgb(cfg.rgb_dir)
        self.rgb_right_paths: Optional[List[Path]] = None
        if cfg.rgb_right_dir is not None:
            self.rgb_right_paths = self._list_rgb(cfg.rgb_right_dir)
            if len(self.rgb_right_paths) != len(self.rgb_paths):
                raise ValueError(
                    f"Right/left RGB count mismatch: {len(self.rgb_right_paths)} vs {len(self.rgb_paths)} "
                    f"({cfg.rgb_right_dir} vs {cfg.rgb_dir})"
                )
        if len(self.rgb_paths) < 3:
            raise ValueError("Need at least 3 frames to form temporal triples.")
        self.K = self._load_intrinsics()
        self.sigma_rho = self._load_sigma_rho()
        self.device = cfg.device

    def __len__(self) -> int:
        # indices 1 .. N-2 are valid centers
        return len(self.rgb_paths) - 2

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        t = idx + 1  # center frame
        ids = [t - 1, t, t + 1]

        rgb_seq = [self._load_rgb(self.rgb_paths[i]) for i in ids]
        if self.cfg.appearance_augment is not None:
            rgb_seq = list(self.cfg.appearance_augment(rgb_seq))
        rgb_right_seq = None
        if self.cfg.include_rgb_right_seq:
            if self.rgb_right_paths is None:
                raise ValueError("include_rgb_right_seq=True requires rgb_right_dir.")
            rgb_right_seq = [self._load_rgb(self.rgb_right_paths[i]) for i in ids]
        inv_seq = [self._load_invdepth(i) for i in ids]

        # central labels/masks
        labels = self._load_labels(t)
        m_gt = self._load_mask(self.cfg.mgt_dir, t, default_shape=inv_seq[1].shape[-2:])
        m_covis_prev = self._load_mask(self.cfg.mcovis_dir, t, name="m_covis_prev", default_shape=inv_seq[1].shape[-2:])

        feats = build_confidence_feature_stack(
            inv_prev=inv_seq[0],
            inv_t=inv_seq[1],
            inv_next=inv_seq[2],
            rgb_prev=rgb_seq[0],
            rgb_t=rgb_seq[1],
            rgb_next=rgb_seq[2],
            rho_scale=self.cfg.rho_scale,
            local_norm_ksize=self.cfg.local_norm_ksize,
        )

        sample: Dict[str, torch.Tensor] = {
            "features": feats,  # 10xHxW
            "labels_c_depth": labels["c_depth"],
            "labels_c_stereo": labels["c_stereo"],
            "labels_c_covis": labels["c_covis"],
            "labels_w_text": labels["w_text"],
            "labels_w_disp": labels["w_disp"],
            "labels_e_u": labels["e_u"],
            "m_gt": m_gt,
            "m_covis_prev": m_covis_prev,
            "K": torch.tensor(self.K, dtype=torch.float32),
            "baseline": torch.tensor(self.cfg.baseline, dtype=torch.float32),
            "sigma_rho": torch.tensor(self.sigma_rho, dtype=torch.float32),
            "index": torch.tensor(t, dtype=torch.int32),
        }

        if self.cfg.include_rgb_seq:
            sample["rgb_seq"] = torch.stack(rgb_seq, dim=0)  # 3x3xHxW
        if rgb_right_seq is not None:
            sample["rgb_right_seq"] = torch.stack(rgb_right_seq, dim=0)  # 3x3xHxW
        if self.cfg.include_inv_seq:
            sample["invdepth_seq"] = torch.stack(inv_seq, dim=0)  # 3xHxW

        if self.cfg.gt_depth_right_dir is not None:
            # optional per-frame right GT depth (center frame) for stereo/left↔right supervision
            right_path = self._find_gt_depth(t, self.cfg.gt_depth_right_dir)
            if right_path is None:
                raise FileNotFoundError(f"Missing right GT depth for frame {t} in {self.cfg.gt_depth_right_dir}")
            depth_right = self._load_depth_file(right_path)
            depth_right_t = _to_tensor(depth_right)
            sample["depth_right_gt"] = depth_right_t
            sample["m_right_gt"] = (torch.isfinite(depth_right_t) & (depth_right_t > 0)).float()

        if self.cfg.transform:
            sample = self.cfg.transform(sample)

        if self.device:
            sample = {k: (v.to(self.device) if isinstance(v, torch.Tensor) else v) for k, v in sample.items()}

        return sample

    # -------- loading helpers -------- #

    @staticmethod
    def _list_rgb(rgb_dir: Path) -> List[Path]:
        exts = {".png", ".jpg", ".jpeg"}
        files = sorted([p for p in Path(rgb_dir).iterdir() if p.suffix.lower() in exts])
        if not files:
            raise ValueError(f"No RGB frames found in {rgb_dir}")
        return files

    def _load_rgb(self, path: Path) -> torch.Tensor:
        rgb = Image.open(path).convert("RGB")
        arr = np.array(rgb, copy=False)
        return _to_tensor(arr, normalize_uint8=True)  # 3xHxW float in [0,1]

    @staticmethod
    def _load_depth_file(path: Path) -> np.ndarray:
        if path.suffix.lower() == ".npy":
            return np.load(path).astype(np.float32)
        if path.suffix.lower() == ".npz":
            with np.load(path) as data:
                return data[list(data.files)[0]].astype(np.float32)
        return np.array(Image.open(path), dtype=np.float32)

    @staticmethod
    def _find_gt_depth(idx: int, gt_dir: Path) -> Optional[Path]:
        # common patterns used across our preprocess scripts
        for cand in (
            gt_dir / f"{idx:06d}.npy",
            gt_dir / f"{idx:06d}.npz",
            gt_dir / f"{idx:06d}.png",
            gt_dir / f"left_depth_{idx:06d}.npy",
            gt_dir / f"right_depth_{idx:06d}.npy",
        ):
            if cand.exists():
                return cand
        return None

    def _load_invdepth(self, idx: int) -> torch.Tensor:
        # Prefer explicit invdepth dir; fallback to depth dir / invdepth; else compute from depth.
        fname = f"{self.cfg.prefix}_invdepth_{idx:06d}.npy"
        if self.cfg.invdepth_dir:
            path = self.cfg.invdepth_dir / fname
            if path.exists():
                inv = np.load(path).astype(np.float32)
                return _to_tensor(inv)
        # fallback: maybe invdepth saved alongside depthpro_dir/invdepth/
        alt_dir = self.cfg.depthpro_dir / "invdepth"
        alt_path = alt_dir / fname
        if alt_path.exists():
            inv = np.load(alt_path).astype(np.float32)
            return _to_tensor(inv)

        depth_path = self.cfg.depthpro_dir / f"{self.cfg.prefix}_depth_{idx:06d}.npy"
        if not depth_path.exists():
            raise FileNotFoundError(f"Missing invdepth and depth for frame {idx}: {depth_path}")
        depth = np.load(depth_path).astype(np.float32)
        inv = np.zeros_like(depth, dtype=np.float32)
        valid = np.isfinite(depth) & (depth > 0)
        inv[valid] = 1.0 / (depth[valid] + 1e-8)
        return _to_tensor(inv)

    def _load_labels(self, idx: int) -> Dict[str, torch.Tensor]:
        L = {}
        prefix = self.cfg.prefix
        names = ["c_depth", "c_stereo", "c_covis", "w_text", "w_disp", "e_u"]
        for n in names:
            path = self.cfg.labels_dir / f"{prefix}_{n}_{idx:06d}.npy"
            if not path.exists():
                raise FileNotFoundError(f"Label file missing: {path}")
            L[n] = _to_tensor(np.load(path).astype(np.float32))
        return L

    def _load_mask(
        self,
        root: Optional[Path],
        idx: int,
        name: str = "m_gt",
        default_shape: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        if root:
            path = root / f"{self.cfg.prefix}_{name}_{idx:06d}.npy"
            if path.exists():
                return _to_tensor(np.load(path).astype(np.float32))
        if default_shape is None:
            raise ValueError("default_shape must be provided when mask missing.")
        return torch.ones(default_shape, dtype=torch.float32)

    def _load_intrinsics(self) -> np.ndarray:
        if self.cfg.intrinsics_path:
            K = np.load(self.cfg.intrinsics_path)
            if K.shape == (3, 3):
                return K.astype(np.float32)
            if K.ndim == 3 and K.shape[0] == 1:
                return K[0].astype(np.float32)
            raise ValueError(f"Unexpected intrinsics shape {K.shape}")
        if self.cfg.intrinsics is None or len(self.cfg.intrinsics) != 4:
            raise ValueError("Provide intrinsics (fx, fy, cx, cy) or intrinsics_path.")
        fx, fy, cx, cy = [float(x) for x in self.cfg.intrinsics]
        return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)

    def _load_sigma_rho(self) -> float:
        if self.cfg.sigma_rho_path and self.cfg.sigma_rho_path.exists():
            arr = np.load(self.cfg.sigma_rho_path)
            return float(arr.reshape(-1)[0])
        # compute from delta_u_tol if provided
        if self.cfg.delta_u_tol is not None:
            fx = float(self.K[0, 0])
            return self.cfg.delta_u_tol / (fx * float(self.cfg.baseline) + 1e-8)
        # fallback: try meta file under labels_dir/meta
        meta_path = self.cfg.labels_dir.parent / "meta" / f"{self.cfg.prefix}_sigma_rho.npy"
        if meta_path.exists():
            arr = np.load(meta_path)
            return float(arr.reshape(-1)[0])
        raise FileNotFoundError("sigma_rho not found; provide sigma_rho_path or delta_u_tol.")

__all__ = ["ConfidenceDataset", "ConfidenceDatasetConfig"]
