"""Dataset for ConfidenceNet training/eval with upgraded label contract."""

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
    local_contrast_normalize,
)
from geometry_engine import GeometryFrameAccessor


def _to_tensor(arr: np.ndarray, normalize_uint8: bool = False) -> torch.Tensor:
    if not arr.flags.writeable:
        arr = np.array(arr, copy=True)
    if arr.ndim == 2:
        t = torch.from_numpy(arr)
    elif arr.ndim == 3:
        t = torch.from_numpy(arr).permute(2, 0, 1)
    else:
        raise ValueError(f"Expected 2D/3D array, got shape {arr.shape}.")
    if normalize_uint8 and t.dtype == torch.uint8:
        return t.float() / 255.0
    return t.float()


@dataclass
class ConfidenceDatasetConfig:
    rgb_dir: Path
    depthpro_dir: Path
    labels_dir: Path
    invdepth_dir: Optional[Path] = None
    ginvdepth_dir: Optional[Path] = None
    mgt_dir: Optional[Path] = None
    mc_dir: Optional[Path] = None
    mprev_dir: Optional[Path] = None
    mnext_dir: Optional[Path] = None
    geometry_pairs_dir: Optional[Path] = None
    geometry_artifact_id: str = "geometry-v2"
    prefix: str = "mono"
    rho_scale: float = 2.0
    rho_resid_scale: float = 1.0
    local_norm_ksize: int = 5
    include_rgb_seq: bool = True
    include_inv_seq: bool = True
    include_prev_center_features: bool = False
    appearance_augment: Optional[Callable[[Sequence[torch.Tensor]], Sequence[torch.Tensor]]] = None
    transform: Optional[Callable[[Dict[str, torch.Tensor]], Dict[str, torch.Tensor]]] = None
    device: Optional[torch.device] = None


class ConfidenceDataset(Dataset):
    """Returns center frame t with context (t-1, t, t+1) and confidence labels."""

    _REQUIRED_LABELS = (
        "c_covis_prev",
        "c_covis_next",
        "covis_boundary",
        "covis_dist",
        "e_u",
        "y_u",
        "e_rel",
        "y_m",
        "m_eu",
        "valid_prev",
        "valid_next",
        "valid_temporal",
        "e_u_prev",
        "e_u_next",
        "y_u_prev",
        "y_u_next",
        "m_eu_prev",
        "m_eu_next",
    )

    def __init__(self, cfg: ConfidenceDatasetConfig) -> None:
        self.cfg = cfg
        self.rgb_paths = self._list_rgb(cfg.rgb_dir)
        if len(self.rgb_paths) < 3:
            raise ValueError("Need at least 3 frames to form temporal triples.")
        if cfg.mgt_dir is None:
            raise ValueError("mgt_dir is required for upgraded confidence dataset.")
        if cfg.mc_dir is None:
            raise ValueError("mc_dir is required for upgraded confidence feature contract.")
        self.mprev_dir, self.mnext_dir = self._resolve_motion_map_dirs()
        self.geometry_accessor: GeometryFrameAccessor | None = None
        if cfg.geometry_pairs_dir is not None:
            shape = tuple(int(value) for value in self._load_invdepth(0).shape)
            self.geometry_accessor = GeometryFrameAccessor(
                cfg.geometry_pairs_dir, cfg.geometry_artifact_id, shape
            )
        self.device = cfg.device

    def __len__(self) -> int:
        return len(self.rgb_paths) - 2

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        t = idx + 1
        ids = [t - 1, t, t + 1]
        include_prev_center = bool(self.cfg.include_prev_center_features)
        has_prev_center = include_prev_center and t >= 2

        rgb_cache: Dict[int, torch.Tensor] = {}
        if has_prev_center:
            aug_ids = [t - 2, t - 1, t, t + 1]
        else:
            aug_ids = ids
        rgb_seq_aug = [self._load_rgb(self.rgb_paths[i]) for i in aug_ids]
        if self.cfg.appearance_augment is not None:
            rgb_seq_aug = list(self.cfg.appearance_augment(rgb_seq_aug))
        for i, rgb in zip(aug_ids, rgb_seq_aug):
            rgb_cache[i] = rgb

        rgb_seq = [rgb_cache[i] for i in ids]
        inv_seq = [self._load_invdepth(i) for i in ids]
        g_inv_t = self._load_g_invdepth(t)

        labels = self._load_labels(t)
        m_gt = self._load_mask(self.cfg.mgt_dir, t, name="m_gt")

        rho_resid_prev_filled = self._load_mc_map("rho_resid_prev_filled", t)
        rho_resid_next_filled = self._load_mc_map("rho_resid_next_filled", t)
        valid_prev_mc = self._load_mc_map("mc_valid_prev", t)
        valid_next_mc = self._load_mc_map("mc_valid_next", t)
        m_prev_curr = self._load_motion_map(
            prev=True,
            idx=t,
            shape=(int(inv_seq[1].shape[0]), int(inv_seq[1].shape[1])),
        )
        m_next_curr = self._load_motion_map(
            prev=False,
            idx=t,
            shape=(int(inv_seq[1].shape[0]), int(inv_seq[1].shape[1])),
        )
        y_resid_prev_filled, y_resid_next_filled = self._compute_online_y_residuals(
            rgb_prev=rgb_seq[0],
            rgb_t=rgb_seq[1],
            rgb_next=rgb_seq[2],
            idx=t,
            valid_prev_mc=valid_prev_mc,
            valid_next_mc=valid_next_mc,
            m_prev=m_prev_curr,
            m_next=m_next_curr,
        )

        feats = build_confidence_feature_stack(
            inv_t=inv_seq[1],
            g_inv_t=g_inv_t,
            rgb_t=rgb_seq[1],
            rho_resid_prev_filled=rho_resid_prev_filled,
            rho_resid_next_filled=rho_resid_next_filled,
            y_resid_prev_filled=y_resid_prev_filled,
            y_resid_next_filled=y_resid_next_filled,
            valid_prev_mc=valid_prev_mc,
            valid_next_mc=valid_next_mc,
            rho_scale=self.cfg.rho_scale,
            rho_resid_scale=self.cfg.rho_resid_scale,
        )

        sample: Dict[str, torch.Tensor] = {
            "features": feats,
            "labels_c_covis_prev": labels["c_covis_prev"],
            "labels_c_covis_next": labels["c_covis_next"],
            "labels_c_covis_bi": torch.maximum(labels["c_covis_prev"], labels["c_covis_next"]),
            "labels_b_covis": labels["covis_boundary"],
            "labels_covis_dist": labels["covis_dist"],
            "labels_e_u": labels["e_u"],
            "labels_y_u": labels["y_u"],
            "labels_e_rel": labels["e_rel"],
            "labels_y_m": labels["y_m"],
            "labels_m_eu": labels["m_eu"],
            "labels_e_u_prev": labels["e_u_prev"],
            "labels_e_u_next": labels["e_u_next"],
            "labels_y_u_prev": labels["y_u_prev"],
            "labels_y_u_next": labels["y_u_next"],
            "labels_m_eu_prev": labels["m_eu_prev"],
            "labels_m_eu_next": labels["m_eu_next"],
            "labels_valid_prev": labels["valid_prev"],
            "labels_valid_next": labels["valid_next"],
            "labels_valid_temporal": labels["valid_temporal"],
            "geometry_reliability_prev": self._load_geometry_map(
                "geometry_reliability_prev", t, fallback=valid_prev_mc
            ),
            "geometry_reliability_next": self._load_geometry_map(
                "geometry_reliability_next", t, fallback=valid_next_mc
            ),
            "static_probability_prev": self._load_geometry_map(
                "static_probability_prev", t, fallback=valid_prev_mc
            ),
            "static_probability_next": self._load_geometry_map(
                "static_probability_next", t, fallback=valid_next_mc
            ),
            "m_gt": m_gt,
            "index": torch.tensor(t, dtype=torch.int32),
        }
        if include_prev_center:
            if has_prev_center:
                t_prev = t - 1
                rgb_seq_prev = [rgb_cache[t - 2], rgb_cache[t - 1], rgb_cache[t]]
                inv_prev = self._load_invdepth(t_prev)
                g_inv_prev = self._load_g_invdepth(t_prev)
                rho_resid_prev_prev = self._load_mc_map("rho_resid_prev_filled", t_prev)
                rho_resid_next_prev = self._load_mc_map("rho_resid_next_filled", t_prev)
                valid_prev_mc_prev = self._load_mc_map("mc_valid_prev", t_prev)
                valid_next_mc_prev = self._load_mc_map("mc_valid_next", t_prev)
                m_prev_prev = self._load_motion_map(
                    prev=True,
                    idx=t_prev,
                    shape=(int(inv_prev.shape[0]), int(inv_prev.shape[1])),
                )
                m_next_prev = self._load_motion_map(
                    prev=False,
                    idx=t_prev,
                    shape=(int(inv_prev.shape[0]), int(inv_prev.shape[1])),
                )
                y_resid_prev_prev, y_resid_next_prev = self._compute_online_y_residuals(
                    rgb_prev=rgb_seq_prev[0],
                    rgb_t=rgb_seq_prev[1],
                    rgb_next=rgb_seq_prev[2],
                    idx=t_prev,
                    valid_prev_mc=valid_prev_mc_prev,
                    valid_next_mc=valid_next_mc_prev,
                    m_prev=m_prev_prev,
                    m_next=m_next_prev,
                )
                sample["features_prev_center"] = build_confidence_feature_stack(
                    inv_t=inv_prev,
                    g_inv_t=g_inv_prev,
                    rgb_t=rgb_seq_prev[1],
                    rho_resid_prev_filled=rho_resid_prev_prev,
                    rho_resid_next_filled=rho_resid_next_prev,
                    y_resid_prev_filled=y_resid_prev_prev,
                    y_resid_next_filled=y_resid_next_prev,
                    valid_prev_mc=valid_prev_mc_prev,
                    valid_next_mc=valid_next_mc_prev,
                    rho_scale=self.cfg.rho_scale,
                    rho_resid_scale=self.cfg.rho_resid_scale,
                )
            else:
                sample["features_prev_center"] = torch.zeros_like(feats)
            sample["tc_prev_u"] = m_prev_curr[..., 0]
            sample["tc_prev_v"] = m_prev_curr[..., 1]
            sample["tc_prev_valid"] = (m_prev_curr[..., 2] > 0.5).to(dtype=torch.float32)
        if self.cfg.include_rgb_seq:
            sample["rgb_seq"] = torch.stack(rgb_seq, dim=0)
        if self.cfg.include_inv_seq:
            sample["invdepth_seq"] = torch.stack(inv_seq, dim=0)
        if self.cfg.transform is not None:
            sample = self.cfg.transform(sample)
        if self.device is not None:
            sample = {
                k: (v.to(self.device) if isinstance(v, torch.Tensor) else v)
                for k, v in sample.items()
            }
        return sample

    @staticmethod
    def _list_rgb(rgb_dir: Path) -> List[Path]:
        exts = {".png", ".jpg", ".jpeg"}
        files = sorted([p for p in rgb_dir.iterdir() if p.suffix.lower() in exts])
        if not files:
            raise ValueError(f"No RGB frames found in {rgb_dir}.")
        return files

    def _load_rgb(self, path: Path) -> torch.Tensor:
        arr = np.array(Image.open(path).convert("RGB"), copy=False)
        return _to_tensor(arr, normalize_uint8=True)

    def _load_invdepth(self, idx: int) -> torch.Tensor:
        fname = f"{self.cfg.prefix}_invdepth_{idx:06d}.npy"
        if self.cfg.invdepth_dir is not None:
            path = self.cfg.invdepth_dir / fname
        else:
            path = self.cfg.depthpro_dir / "invdepth" / fname
        if not path.exists():
            raise FileNotFoundError(f"Missing invdepth for frame {idx}: {path}")
        return _to_tensor(np.load(path).astype(np.float32))

    def _load_g_invdepth(self, idx: int) -> torch.Tensor:
        fname = f"{self.cfg.prefix}_g_invdepth_{idx:06d}.npy"
        if self.cfg.ginvdepth_dir is not None:
            path = self.cfg.ginvdepth_dir / fname
        else:
            path = self.cfg.depthpro_dir / fname
        if not path.exists():
            raise FileNotFoundError(f"Missing g_invdepth for frame {idx}: {path}")
        return _to_tensor(np.load(path).astype(np.float32))

    def _load_labels(self, idx: int) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        directional = {
            "e_u_prev",
            "e_u_next",
            "y_u_prev",
            "y_u_next",
            "m_eu_prev",
            "m_eu_next",
        }
        for name in self._REQUIRED_LABELS:
            path = self.cfg.labels_dir / f"{self.cfg.prefix}_{name}_{idx:06d}.npy"
            if not path.exists():
                if name in directional:
                    continue
                raise FileNotFoundError(f"Missing required confidence label: {path}")
            out[name] = _to_tensor(np.load(path).astype(np.float32))
        # Transitional read compatibility for corpora generated before directional supervision.
        # New precompute jobs always write the six directional artifacts above.
        out.setdefault("e_u_prev", out["e_u"])
        out.setdefault("e_u_next", out["e_u"])
        out.setdefault("y_u_prev", out["y_u"])
        out.setdefault("y_u_next", out["y_u"])
        out.setdefault("m_eu_prev", out["valid_prev"])
        out.setdefault("m_eu_next", out["valid_next"])
        return out

    def _load_mask(self, root: Optional[Path], idx: int, name: str) -> torch.Tensor:
        if root is None:
            raise FileNotFoundError(f"Missing mask root for {name}.")
        path = root / f"{self.cfg.prefix}_{name}_{idx:06d}.npy"
        if not path.exists():
            raise FileNotFoundError(f"Missing mask file {path}")
        return _to_tensor(np.load(path).astype(np.float32))

    def _load_mc_map(self, name: str, idx: int) -> torch.Tensor:
        if self.cfg.mc_dir is None:
            raise FileNotFoundError(f"mc_dir is required to load {name}.")
        path = self.cfg.mc_dir / f"{self.cfg.prefix}_{name}_{idx:06d}.npy"
        if not path.exists():
            raise FileNotFoundError(f"Missing MC artifact {path}")
        return _to_tensor(np.load(path).astype(np.float32))

    def _load_optional_mc_map(
        self,
        name: str,
        idx: int,
        *,
        fallback: torch.Tensor,
    ) -> torch.Tensor:
        if self.cfg.mc_dir is None:
            return fallback.clone()
        path = self.cfg.mc_dir / f"{self.cfg.prefix}_{name}_{idx:06d}.npy"
        if not path.exists():
            return fallback.clone()
        return _to_tensor(np.load(path).astype(np.float32))

    def _load_geometry_map(
        self,
        name: str,
        idx: int,
        *,
        fallback: torch.Tensor,
    ) -> torch.Tensor:
        if self.cfg.mc_dir is not None:
            path = self.cfg.mc_dir / f"{self.cfg.prefix}_{name}_{idx:06d}.npy"
            if path.exists():
                return _to_tensor(np.load(path).astype(np.float32))
        if self.geometry_accessor is None:
            return fallback.clone()
        evidence = (
            self.geometry_accessor.previous(idx)
            if name.endswith("_prev")
            else self.geometry_accessor.next(idx)
        )
        value = (
            evidence.geometry_reliability
            if name.startswith("geometry_reliability")
            else evidence.static_probability
        )
        return torch.from_numpy(value).float()

    def _resolve_motion_map_dirs(self) -> Tuple[Optional[Path], Optional[Path]]:
        if self.cfg.geometry_pairs_dir is not None:
            if not self.cfg.geometry_pairs_dir.exists():
                raise FileNotFoundError(
                    f"geometry_pairs_dir not found: {self.cfg.geometry_pairs_dir}"
                )
            return self.cfg.mprev_dir, self.cfg.mnext_dir
        if self.cfg.mprev_dir is None or self.cfg.mnext_dir is None:
            raise FileNotFoundError("mprev_dir and mnext_dir are required for online Y residuals.")
        if not self.cfg.mprev_dir.exists():
            raise FileNotFoundError(f"mprev_dir not found: {self.cfg.mprev_dir}")
        if not self.cfg.mnext_dir.exists():
            raise FileNotFoundError(f"mnext_dir not found: {self.cfg.mnext_dir}")
        return self.cfg.mprev_dir, self.cfg.mnext_dir

    @staticmethod
    def _sample_map_bilinear(
        src: torch.Tensor,
        u: torch.Tensor,
        v: torch.Tensor,
        valid_hint: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if src.dim() != 2:
            raise ValueError(f"src must be HxW, got {tuple(src.shape)}.")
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
        finite = torch.isfinite(u) & torch.isfinite(v)
        valid = (valid_hint > 0.5) & in_bounds & finite
        return sampled, valid

    def _load_motion_map(self, prev: bool, idx: int, shape: Tuple[int, int]) -> torch.Tensor:
        name = "M_prev" if prev else "M_next"
        root = self.mprev_dir if prev else self.mnext_dir
        path = root / f"{self.cfg.prefix}_{name}_{idx:06d}.npy" if root else None
        if path is not None and path.exists():
            arr = np.load(path).astype(np.float32)
        elif self.geometry_accessor is not None:
            evidence = (
                self.geometry_accessor.previous(idx)
                if prev
                else self.geometry_accessor.next(idx)
            )
            arr = evidence.motion_map
        else:
            raise FileNotFoundError(f"Missing motion map {path}")
        if arr.ndim != 3 or arr.shape[-1] != 3:
            raise ValueError(f"{name} map must be HxWx3, got {arr.shape} at {path}")
        if tuple(arr.shape[:2]) != shape:
            raise ValueError(
                f"{name} shape mismatch at frame {idx}: got {arr.shape[:2]}, expected {shape}."
            )
        return torch.from_numpy(arr).float()

    @staticmethod
    def _luma(rgb: torch.Tensor) -> torch.Tensor:
        return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]

    def _compute_single_y_residual(
        self,
        *,
        y_src: torch.Tensor,
        y_t: torch.Tensor,
        motion_map: torch.Tensor,
        mc_valid: torch.Tensor,
    ) -> torch.Tensor:
        y_src_warp, valid_img = self._sample_map_bilinear(
            y_src,
            motion_map[..., 0],
            motion_map[..., 1],
            motion_map[..., 2],
        )
        valid = valid_img & (mc_valid > 0.5)
        resid = torch.ones_like(y_t)
        resid[valid] = (y_t[valid] - y_src_warp[valid]).abs()
        return torch.clamp(resid, 0.0, 1.0)

    def _compute_online_y_residuals(
        self,
        *,
        rgb_prev: torch.Tensor,
        rgb_t: torch.Tensor,
        rgb_next: torch.Tensor,
        idx: int,
        valid_prev_mc: torch.Tensor,
        valid_next_mc: torch.Tensor,
        m_prev: Optional[torch.Tensor] = None,
        m_next: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        y_prev = local_contrast_normalize(self._luma(rgb_prev), ksize=self.cfg.local_norm_ksize)
        y_t = local_contrast_normalize(self._luma(rgb_t), ksize=self.cfg.local_norm_ksize)
        y_next = local_contrast_normalize(self._luma(rgb_next), ksize=self.cfg.local_norm_ksize)
        h, w = y_t.shape
        if m_prev is None:
            m_prev = self._load_motion_map(prev=True, idx=idx, shape=(h, w))
        if m_next is None:
            m_next = self._load_motion_map(prev=False, idx=idx, shape=(h, w))
        y_resid_prev = self._compute_single_y_residual(
            y_src=y_prev,
            y_t=y_t,
            motion_map=m_prev,
            mc_valid=valid_prev_mc,
        )
        y_resid_next = self._compute_single_y_residual(
            y_src=y_next,
            y_t=y_t,
            motion_map=m_next,
            mc_valid=valid_next_mc,
        )
        return y_resid_prev, y_resid_next


__all__ = ["ConfidenceDataset", "ConfidenceDatasetConfig"]
