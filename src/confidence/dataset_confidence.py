"""PyTorch dataset for ConfidenceNet training on precomputed DepthPro outputs.

Loads triples (t-1, t, t+1) of RGB + DepthPro inverse depth (and gradients),
covisibility masks, and confidence supervision labels produced by
`scripts/confidence/precompute_dataset_confidence_labels.py`.

Outputs per sample include:
- feature stack (10ch) for frame t
- labels: c_depth, c_covis, b_covis, d_covis, e_u, r_warp_teacher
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
    intrinsics: Optional[Sequence[float]] = None  # (fx, fy, cx, cy)
    intrinsics_path: Optional[Path] = None
    invdepth_dir: Optional[Path] = None
    ginvdepth_dir: Optional[Path] = None
    mgt_dir: Optional[Path] = None
    mcovis_dir: Optional[Path] = None
    prefix: str = "mono"
    rho_scale: float = 2.0  # normalization clamp for inv depth
    include_rgb_seq: bool = True
    include_inv_seq: bool = True
    sigma_rho_path: Optional[Path] = None
    delta_u_tol: Optional[float] = None  # used only if sigma_rho not provided
    lowres_factor: float = 1.0
    u_scale_path: Optional[Path] = None
    u_scale_value: Optional[float] = None
    local_norm_ksize: int = 5
    appearance_augment: Optional[Callable[[Sequence[torch.Tensor]], Sequence[torch.Tensor]]] = None
    transform: Optional[Callable[[Dict[str, torch.Tensor]], Dict[str, torch.Tensor]]] = None
    device: Optional[torch.device] = None  # if set, tensors moved here
    poses_path: Optional[Path] = None
    include_pose_labels: bool = False


# ---------------------- dataset ---------------------- #


class ConfidenceDataset(Dataset):
    """Returns center frame t with context (t-1, t, t+1) and precomputed confidence labels."""

    def __init__(self, cfg: ConfidenceDatasetConfig) -> None:
        self.cfg = cfg
        self.rgb_paths = self._list_rgb(cfg.rgb_dir)
        if len(self.rgb_paths) < 3:
            raise ValueError("Need at least 3 frames to form temporal triples.")
        self.K = self._load_intrinsics()
        self.poses = self._load_poses() if cfg.include_pose_labels else None
        self.sigma_rho = self._load_sigma_rho()
        self.u_scale = self._load_u_scale()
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
        inv_seq = [self._load_invdepth(i) for i in ids]
        g_inv_seq = [self._load_g_invdepth(i) for i in ids]

        # central labels/masks
        labels = self._load_labels(t)
        mask_shape = (int(inv_seq[1].shape[-2]), int(inv_seq[1].shape[-1]))
        m_gt = self._load_mask(self.cfg.mgt_dir, t, default_shape=mask_shape)
        m_covis_prev = self._load_mask(
            self.cfg.mcovis_dir, t, name="m_covis_prev", default_shape=mask_shape
        )

        feats = build_confidence_feature_stack(
            inv_prev=inv_seq[0],
            inv_t=inv_seq[1],
            inv_next=inv_seq[2],
            g_inv_prev=g_inv_seq[0],
            g_inv_t=g_inv_seq[1],
            g_inv_next=g_inv_seq[2],
            rgb_prev=rgb_seq[0],
            rgb_t=rgb_seq[1],
            rgb_next=rgb_seq[2],
            rho_scale=self.cfg.rho_scale,
            local_norm_ksize=self.cfg.local_norm_ksize,
        )

        sample: Dict[str, torch.Tensor] = {
            "features": feats,
            "labels_c_depth": labels["c_depth"],
            "labels_c_covis": labels["c_covis"],
            "labels_b_covis": labels["covis_boundary"],
            "labels_covis_dist": labels["covis_dist"],
            "labels_e_u": labels["e_u"],
            "labels_r_warp_teacher": labels["r_warp_teacher"],
            "m_gt": m_gt,
            "m_covis_prev": m_covis_prev,
            "K": torch.tensor(self.K, dtype=torch.float32),
            "baseline": torch.tensor(self.cfg.baseline, dtype=torch.float32),
            "sigma_rho": torch.tensor(self.sigma_rho, dtype=torch.float32),
            "u_scale": torch.tensor(self.u_scale, dtype=torch.float32),
            "index": torch.tensor(t, dtype=torch.int32),
        }

        if self.poses is not None:
            sample["pose_prev_to_curr"] = self._relative_pose_vector(t - 1, t)

        if self.cfg.include_rgb_seq:
            sample["rgb_seq"] = torch.stack(rgb_seq, dim=0)  # 3x3xHxW
        if self.cfg.include_inv_seq:
            sample["invdepth_seq"] = torch.stack(inv_seq, dim=0)  # 3xHxW

        if self.cfg.transform:
            sample = self.cfg.transform(sample)

        if self.device:
            sample = {
                k: (v.to(self.device) if isinstance(v, torch.Tensor) else v)
                for k, v in sample.items()
            }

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

    def _load_invdepth(self, idx: int) -> torch.Tensor:
        fname = f"{self.cfg.prefix}_invdepth_{idx:06d}.npy"
        if self.cfg.invdepth_dir is not None:
            path = self.cfg.invdepth_dir / fname
            if not path.exists():
                raise FileNotFoundError(f"Missing invdepth for frame {idx}: {path}")
            inv = np.load(path).astype(np.float32)
            return _to_tensor(inv)
        path = self.cfg.depthpro_dir / "invdepth" / fname
        if not path.exists():
            raise FileNotFoundError(f"Missing invdepth for frame {idx}: {path}")
        inv = np.load(path).astype(np.float32)
        return _to_tensor(inv)

    def _load_g_invdepth(self, idx: int) -> torch.Tensor:
        fname = f"{self.cfg.prefix}_g_invdepth_{idx:06d}.npy"
        if self.cfg.ginvdepth_dir:
            path = self.cfg.ginvdepth_dir / fname
            if path.exists():
                return _to_tensor(np.load(path).astype(np.float32))
            raise FileNotFoundError(f"Missing g_invdepth for frame {idx}: {path}")
        path = self.cfg.depthpro_dir / fname
        if not path.exists():
            raise FileNotFoundError(f"Missing g_invdepth for frame {idx}: {path}")
        return _to_tensor(np.load(path).astype(np.float32))

    def _load_labels(self, idx: int) -> Dict[str, torch.Tensor]:
        L = {}
        prefix = self.cfg.prefix
        names = ["c_depth", "c_covis", "covis_boundary", "covis_dist", "e_u", "r_warp_teacher"]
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
        if root is None:
            raise FileNotFoundError(f"Missing mask root for {name}; provide {name} directory.")
        path = root / f"{self.cfg.prefix}_{name}_{idx:06d}.npy"
        if not path.exists():
            raise FileNotFoundError(f"Missing mask file {name} at {path}")
        return _to_tensor(np.load(path).astype(np.float32))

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
        if self.cfg.sigma_rho_path is not None:
            if not self.cfg.sigma_rho_path.exists():
                raise FileNotFoundError(f"sigma_rho_path not found: {self.cfg.sigma_rho_path}")
            arr = np.load(self.cfg.sigma_rho_path)
            return float(arr.reshape(-1)[0])
        if self.cfg.delta_u_tol is not None:
            fx = float(self.K[0, 0])
            lowres_factor = max(float(self.cfg.lowres_factor), 1e-8)
            delta_u_tol = float(self.cfg.delta_u_tol) / lowres_factor
            return delta_u_tol / (fx * float(self.cfg.baseline) + 1e-8)
        raise FileNotFoundError("sigma_rho not found; provide sigma_rho_path or delta_u_tol.")

    def _load_u_scale(self) -> float:
        if self.cfg.u_scale_value is not None:
            return float(self.cfg.u_scale_value)
        if self.cfg.u_scale_path is not None:
            if not self.cfg.u_scale_path.exists():
                raise FileNotFoundError(f"u_scale_path not found: {self.cfg.u_scale_path}")
            arr = np.load(self.cfg.u_scale_path)
            return float(arr.reshape(-1)[0])
        meta_path = self.cfg.labels_dir.parent / "meta" / f"{self.cfg.prefix}_u_scale.npy"
        if meta_path.exists():
            arr = np.load(meta_path)
            return float(arr.reshape(-1)[0])
        raise FileNotFoundError("u_scale not found; provide u_scale_path or u_scale_value.")

    def _load_poses(self) -> np.ndarray:
        path = self.cfg.poses_path
        if path is None:
            inferred = self.cfg.rgb_dir.parent / "poses.npy"
            path = inferred
        if not path.exists():
            raise FileNotFoundError(
                "include_pose_labels=True requires poses.npy; missing at "
                f"{path}"
            )
        poses = np.load(path).astype(np.float32)
        if poses.ndim != 3 or poses.shape[1:] != (4, 4):
            raise ValueError(f"Unexpected poses shape {poses.shape}; expected (N,4,4).")
        if poses.shape[0] < len(self.rgb_paths):
            raise ValueError(
                f"Poses count {poses.shape[0]} < RGB frames {len(self.rgb_paths)}."
            )
        return poses

    @staticmethod
    def _rotation_matrix_to_axis_angle(R: np.ndarray) -> np.ndarray:
        trace = float(np.trace(R))
        cos_theta = np.clip((trace - 1.0) * 0.5, -1.0, 1.0)
        theta = float(np.arccos(cos_theta))
        if theta < 1e-7:
            return np.zeros(3, dtype=np.float32)
        if np.pi - theta < 1e-4:
            diag = np.diagonal(R)
            axis = np.sqrt(np.clip((diag + 1.0) * 0.5, 0.0, None))
            axis = axis.astype(np.float32)
            if axis[0] < 1e-5:
                axis[0] = np.copysign(axis[0], R[2, 1] - R[1, 2])
            if axis[1] < 1e-5:
                axis[1] = np.copysign(axis[1], R[0, 2] - R[2, 0])
            if axis[2] < 1e-5:
                axis[2] = np.copysign(axis[2], R[1, 0] - R[0, 1])
            norm = float(np.linalg.norm(axis))
            if norm < 1e-8:
                return np.zeros(3, dtype=np.float32)
            axis = axis / norm
            return axis.astype(np.float32) * np.float32(theta)
        skew = np.array(
            [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]],
            dtype=np.float32,
        )
        axis = skew / (2.0 * np.sin(theta))
        return axis.astype(np.float32) * np.float32(theta)

    def _relative_pose_vector(self, prev_idx: int, curr_idx: int) -> torch.Tensor:
        if self.poses is None:
            raise RuntimeError("Pose labels requested but poses were not loaded.")
        T_prev_wc = self.poses[prev_idx]
        T_curr_wc = self.poses[curr_idx]
        T_prev_to_curr = np.linalg.inv(T_curr_wc) @ T_prev_wc
        t = T_prev_to_curr[:3, 3].astype(np.float32)
        aa = self._rotation_matrix_to_axis_angle(T_prev_to_curr[:3, :3])
        vec = np.concatenate([t, aa], axis=0).astype(np.float32)
        return torch.from_numpy(vec)


__all__ = ["ConfidenceDataset", "ConfidenceDatasetConfig"]
