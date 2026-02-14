"""PyTorch dataset for ConfidenceNet training on precomputed DepthPro outputs.

Loads triples (t-1, t, t+1) of RGB + DepthPro inverse depth (and gradients),
covisibility masks, and confidence supervision labels produced by
`scripts/confidence/precompute_dataset_confidence_labels.py`.

Outputs per sample include:
- feature stack (10ch) for frame t
- labels: c_depth, c_covis_prev, c_covis_next, c_covis_bi, b_covis, d_covis, e_u
- masks: m_gt, m_covis_prev (optional)
- metadata: intrinsics K (fx, fy, cx, cy), baseline B, sigma_rho (legacy compatibility)
- optional raw RGB / invdepth sequences for debugging or auxiliary losses
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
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
    baseline: float = 0.065
    intrinsics: Optional[Sequence[float]] = None  # (fx, fy, cx, cy)
    intrinsics_path: Optional[Path] = None
    invdepth_dir: Optional[Path] = None
    ginvdepth_dir: Optional[Path] = None
    mgt_dir: Optional[Path] = None
    mcovis_dir: Optional[Path] = None
    mc_dir: Optional[Path] = None
    mprev_dir: Optional[Path] = None
    mnext_dir: Optional[Path] = None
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


# ---------------------- dataset ---------------------- #


class ConfidenceDataset(Dataset):
    """Returns center frame t with context (t-1, t, t+1) and precomputed confidence labels."""

    def __init__(self, cfg: ConfidenceDatasetConfig) -> None:
        self.cfg = cfg
        self.rgb_paths = self._list_rgb(cfg.rgb_dir)
        if len(self.rgb_paths) < 3:
            raise ValueError("Need at least 3 frames to form temporal triples.")
        self.K = self._load_intrinsics()
        self.sigma_rho = self._load_sigma_rho()
        self.u_scale = self._load_u_scale()
        self.mprev_dir, self.mnext_dir = self._resolve_motion_map_dirs()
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
        m_eu = labels["m_eu"]
        if m_eu.shape != m_gt.shape:
            raise ValueError(
                f"m_eu shape must match m_gt, got {tuple(m_eu.shape)} vs {tuple(m_gt.shape)}."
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
            rho_resid_prev_mc=self._load_optional_mc_map("rho_resid_prev_mc", t),
            rho_resid_next_mc=self._load_optional_mc_map("rho_resid_next_mc", t),
            y_resid_prev_mc=self._resolve_y_resid_prev_mc(rgb_seq, t),
            y_resid_next_mc=self._resolve_y_resid_next_mc(rgb_seq, t),
            rho_scale=self.cfg.rho_scale,
            local_norm_ksize=self.cfg.local_norm_ksize,
        )

        sample: Dict[str, torch.Tensor] = {
            "features": feats,
            "labels_c_depth": labels["c_depth"],
            "labels_c_covis_prev": labels["c_covis_prev"],
            "labels_c_covis_next": labels["c_covis_next"],
            "labels_c_covis_bi": labels["c_covis_bi"],
            # Compatibility alias for older training/eval paths.
            "labels_c_covis": labels["c_covis_bi"],
            "labels_b_covis": labels["covis_boundary"],
            "labels_covis_dist": labels["covis_dist"],
            "labels_e_u": labels["e_u"],
            "labels_m_eu": m_eu,
            "labels_r_warp_teacher": labels["r_warp_teacher"],
            "m_gt": m_gt,
            "m_covis_prev": m_covis_prev,
            "K": torch.tensor(self.K, dtype=torch.float32),
            "baseline": torch.tensor(self.cfg.baseline, dtype=torch.float32),
            "sigma_rho": torch.tensor(self.sigma_rho, dtype=torch.float32),
            "u_scale": torch.tensor(self.u_scale, dtype=torch.float32),
            "index": torch.tensor(t, dtype=torch.int32),
        }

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

    def _load_optional_mc_map(self, name: str, idx: int) -> Optional[torch.Tensor]:
        root = self.cfg.mc_dir
        if root is None:
            candidate = self.cfg.labels_dir.parent / "mc"
            if not candidate.exists():
                return None
            root = candidate
        path = root / f"{self.cfg.prefix}_{name}_{idx:06d}.npy"
        if not path.exists():
            return None
        return _to_tensor(np.load(path).astype(np.float32))

    def _resolve_motion_map_dirs(self) -> Tuple[Optional[Path], Optional[Path]]:
        explicit_prev = self.cfg.mprev_dir
        explicit_next = self.cfg.mnext_dir
        if explicit_prev is not None and not explicit_prev.exists():
            raise FileNotFoundError(f"mprev_dir not found: {explicit_prev}")
        if explicit_next is not None and not explicit_next.exists():
            raise FileNotFoundError(f"mnext_dir not found: {explicit_next}")
        if explicit_prev is not None or explicit_next is not None:
            return explicit_prev, explicit_next

        candidates: List[Path] = []
        if self.cfg.mcovis_dir is not None:
            candidates.append(self.cfg.mcovis_dir.parent / "maps")
        candidates.append(self.cfg.labels_dir.parent.parent / "geometry" / "maps")
        candidates.append(self.cfg.labels_dir.parent / "maps")

        for candidate in candidates:
            if candidate.exists():
                return candidate, candidate
        return None, None

    @staticmethod
    def _luma_from_rgb(rgb: torch.Tensor) -> torch.Tensor:
        if rgb.dim() != 3 or rgb.shape[0] != 3:
            raise ValueError(f"RGB tensor must be CxHxW with C=3, got {tuple(rgb.shape)}.")
        return 0.2989 * rgb[0] + 0.5870 * rgb[1] + 0.1140 * rgb[2]

    @staticmethod
    def _sample_map_bilinear(
        src: torch.Tensor,
        u: torch.Tensor,
        v: torch.Tensor,
        valid_hint: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if src.dim() != 2:
            raise ValueError(f"src must be HxW, got {tuple(src.shape)}.")
        if u.shape != src.shape or v.shape != src.shape or valid_hint.shape != src.shape:
            raise ValueError(
                "Sampling tensors must share HxW shape: "
                f"src={tuple(src.shape)} u={tuple(u.shape)} "
                f"v={tuple(v.shape)} valid={tuple(valid_hint.shape)}."
            )
        h, w = src.shape
        if w > 1:
            grid_x = 2.0 * (u / float(w - 1)) - 1.0
        else:
            grid_x = torch.zeros_like(u)
        if h > 1:
            grid_y = 2.0 * (v / float(h - 1)) - 1.0
        else:
            grid_y = torch.zeros_like(v)
        grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)
        sampled = F.grid_sample(
            src.unsqueeze(0).unsqueeze(0),
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )[0, 0]
        in_bounds = (u >= 0.0) & (u <= float(w - 1)) & (v >= 0.0) & (v <= float(h - 1))
        finite = torch.isfinite(u) & torch.isfinite(v) & torch.isfinite(src)
        valid = (valid_hint > 0.5) & in_bounds & finite
        return sampled, valid

    def _load_motion_map(
        self,
        name: str,
        idx: int,
        shape: Tuple[int, int],
    ) -> Optional[torch.Tensor]:
        root = self.mprev_dir if name == "M_prev" else self.mnext_dir
        if root is None:
            return None
        path = root / f"{self.cfg.prefix}_{name}_{idx:06d}.npy"
        if not path.exists():
            return None
        arr = np.load(path).astype(np.float32)
        if arr.ndim != 3 or arr.shape[-1] != 3:
            raise ValueError(f"{name} map must be HxWx3, got {arr.shape} at {path}")
        if tuple(arr.shape[:2]) != shape:
            raise ValueError(
                f"{name} shape mismatch at frame {idx}: got {arr.shape[:2]}, expected {shape}."
            )
        return torch.from_numpy(arr).float()

    def _compute_y_resid_from_motion_map(
        self,
        y_src: torch.Tensor,
        y_t: torch.Tensor,
        motion_map: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        if motion_map is None:
            return None
        u = motion_map[..., 0]
        v = motion_map[..., 1]
        valid_hint = motion_map[..., 2]
        y_src_warp, valid = self._sample_map_bilinear(y_src, u, v, valid_hint)
        resid = torch.zeros_like(y_t)
        resid[valid] = (y_t[valid] - y_src_warp[valid]).abs()
        return resid

    def _resolve_y_resid_prev_mc(
        self,
        rgb_seq: List[torch.Tensor],
        idx: int,
    ) -> Optional[torch.Tensor]:
        y_resid = self._load_optional_mc_map("Y_resid_prev_mc", idx)
        if self.mprev_dir is None and self.cfg.appearance_augment is None:
            return y_resid
        y_prev = self._luma_from_rgb(rgb_seq[0])
        y_t = self._luma_from_rgb(rgb_seq[1])
        motion_map = self._load_motion_map("M_prev", idx, shape=tuple(y_t.shape))
        online = self._compute_y_resid_from_motion_map(y_prev, y_t, motion_map)
        return online if online is not None else y_resid

    def _resolve_y_resid_next_mc(
        self,
        rgb_seq: List[torch.Tensor],
        idx: int,
    ) -> Optional[torch.Tensor]:
        y_resid = self._load_optional_mc_map("Y_resid_next_mc", idx)
        if self.mnext_dir is None and self.cfg.appearance_augment is None:
            return y_resid
        y_next = self._luma_from_rgb(rgb_seq[2])
        y_t = self._luma_from_rgb(rgb_seq[1])
        motion_map = self._load_motion_map("M_next", idx, shape=tuple(y_t.shape))
        online = self._compute_y_resid_from_motion_map(y_next, y_t, motion_map)
        return online if online is not None else y_resid

    def _load_labels(self, idx: int) -> Dict[str, torch.Tensor]:
        L = {}
        prefix = self.cfg.prefix
        required = ["c_depth", "covis_boundary", "covis_dist", "e_u", "r_warp_teacher"]
        optional = ["c_covis_prev", "c_covis_next", "c_covis_bi", "c_covis", "m_eu"]
        names = required + optional
        for n in names:
            path = self.cfg.labels_dir / f"{prefix}_{n}_{idx:06d}.npy"
            if not path.exists():
                if n in required:
                    raise FileNotFoundError(f"Label file missing: {path}")
                continue
            L[n] = _to_tensor(np.load(path).astype(np.float32))

        # New directional covis labels preferred; fallback to legacy single map.
        if "c_covis_prev" not in L or "c_covis_next" not in L or "c_covis_bi" not in L:
            if "c_covis" not in L:
                raise FileNotFoundError(
                    "Missing covis labels. Provide directional "
                    "c_covis_prev/c_covis_next/c_covis_bi or legacy c_covis."
                )
            c_bi = L["c_covis"]
            L["c_covis_prev"] = c_bi
            L["c_covis_next"] = c_bi
            L["c_covis_bi"] = c_bi
        if "m_eu" not in L:
            shape = tuple(int(v) for v in L["c_depth"].shape)
            L["m_eu"] = torch.ones(shape, dtype=torch.float32)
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

__all__ = ["ConfidenceDataset", "ConfidenceDatasetConfig"]
