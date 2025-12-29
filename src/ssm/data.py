from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .corruption import SSMCorruptionConfig, apply_corruption
from .geometry import compute_r_warp, relative_transform


@dataclass
class SSMSequence:
    name: str
    rgb_dir: Path
    depthpro_dir: Path
    confidence_dir: Path
    ssm_dir: Optional[Path] = None
    geometry_dir: Optional[Path] = None
    depth_gt_dir: Optional[Path] = None
    K_path: Optional[Path] = None
    poses_path: Optional[Path] = None
    prefix: str = "mono"


@dataclass
class SSMClipDatasetConfig:
    clip_len: int = 8
    stride: int = 1
    random_start: bool = True
    max_samples: Optional[int] = None
    confidence_subdir: str = "labels"
    confidence_prefix: str = "mono"
    rho_diff_scale: float = 0.1
    occlusion_tol: float = 0.01
    min_depth: float = 1e-4
    include_rgb: bool = True
    include_depth_gt: bool = True
    include_masks: bool = True
    compute_r_warp: bool = True
    compute_f_flicker: bool = True
    use_precomputed_ssm: bool = False
    corruption: Optional[SSMCorruptionConfig] = None
    corruption_seed: Optional[int] = None
    device: Optional[torch.device] = None


@dataclass
class SSMStreamingDatasetConfig:
    window_len: int = 16
    stride: int = 1
    max_samples: Optional[int] = None
    confidence_subdir: str = "labels"
    confidence_prefix: str = "mono"
    rho_diff_scale: float = 0.1
    occlusion_tol: float = 0.01
    min_depth: float = 1e-4
    include_rgb: bool = True
    include_depth_gt: bool = True
    include_masks: bool = True
    compute_r_warp: bool = True
    compute_f_flicker: bool = True
    use_precomputed_ssm: bool = False
    corruption: Optional[SSMCorruptionConfig] = None
    corruption_seed: Optional[int] = None
    device: Optional[torch.device] = None


def _list_rgb(rgb_dir: Path) -> List[Path]:
    exts = {".png", ".jpg", ".jpeg"}
    files = sorted([p for p in rgb_dir.iterdir() if p.suffix.lower() in exts])
    if not files:
        raise ValueError(f"No RGB frames found in {rgb_dir}")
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


def _to_tensor(arr: np.ndarray) -> torch.Tensor:
    if arr.ndim == 2:
        return torch.from_numpy(arr.copy()).float()
    if arr.ndim == 3:
        return torch.from_numpy(arr.copy()).float().permute(2, 0, 1)
    raise ValueError(f"Unexpected array shape {arr.shape}")


class SSMClipDataset(Dataset):
    """Returns clips of consecutive frames with DepthPro + confidence inputs."""

    def __init__(self, seq: SSMSequence, cfg: SSMClipDatasetConfig) -> None:
        self.seq = seq
        self.cfg = cfg
        self.rgb_paths = _list_rgb(seq.rgb_dir)
        self.n_frames = len(self.rgb_paths)
        self.clip_len = min(cfg.clip_len, self.n_frames)

        self.depthpro_dir = seq.depthpro_dir
        self.conf_dir = seq.confidence_dir / cfg.confidence_subdir
        self.geometry_dir = seq.geometry_dir
        self.ssm_dir = self._resolve_ssm_dir(seq) if cfg.use_precomputed_ssm else None

        self.K = None
        if seq.K_path and seq.K_path.exists():
            self.K = np.load(seq.K_path).astype(np.float32)
        self.poses = _load_pose_array(seq.poses_path) if seq.poses_path else None

        if not cfg.random_start:
            self.starts = list(range(0, self.n_frames - self.clip_len + 1, cfg.stride))
        else:
            self.starts = list(range(self.n_frames))

        if cfg.max_samples is not None:
            self.starts = self.starts[: cfg.max_samples]

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if self.cfg.random_start:
            max_start = max(0, self.n_frames - self.clip_len)
            start = int(torch.randint(0, max_start + 1, (1,)).item())
        else:
            start = int(self.starts[idx])
        ids = list(range(start, start + self.clip_len))

        rho_pro = []
        conf_depth = []
        conf_covis = []
        err_u = []
        rgb = []
        depth_gt = []
        m_gt = []
        m_covis_prev = []
        r_warp = []
        f_flicker = []

        for i, frame_idx in enumerate(ids):
            rho_pro.append(self._load_invdepth(frame_idx))
            conf_depth.append(self._load_conf("c_depth", frame_idx))
            conf_covis.append(self._load_conf("c_covis", frame_idx))
            err_u.append(self._load_conf("e_u", frame_idx))

            if self.cfg.include_rgb:
                rgb.append(self._load_rgb(frame_idx))

            if self.cfg.include_depth_gt and self.seq.depth_gt_dir is not None:
                depth_gt.append(self._load_depth_gt(frame_idx))
                m_gt.append(self._load_m_gt(frame_idx, depth_gt[-1].shape[-2:]))

            if self.cfg.include_masks:
                m_covis_prev.append(self._load_m_covis_prev(frame_idx, rho_pro[-1].shape[-2:]))

            if self.cfg.compute_r_warp:
                r_warp.append(self._load_ssm("r_warp", frame_idx))
            if self.cfg.compute_f_flicker:
                f_flicker.append(self._load_ssm("f_flicker", frame_idx))

        rho_pro_t = torch.stack(rho_pro, dim=0)  # TxHxW
        conf_depth_t = torch.stack(conf_depth, dim=0)
        conf_covis_t = torch.stack(conf_covis, dim=0)
        err_u_t = torch.stack(err_u, dim=0)

        f_flicker_t = self._resolve_f_flicker(ids, rho_pro_t, conf_covis_t, f_flicker)
        r_warp_t = self._resolve_r_warp(ids, rho_pro_t, r_warp)

        rho_pro_t = self._maybe_corrupt_rho(rho_pro_t, idx)

        sample: Dict[str, torch.Tensor] = {
            "rho_pro": rho_pro_t,
            "conf_depth": conf_depth_t,
            "conf_covis": conf_covis_t,
            "err_u": err_u_t,
            "f_flicker": f_flicker_t,
            "r_warp": r_warp_t,
            "index_start": torch.tensor(start, dtype=torch.int32),
        }

        if self.cfg.include_rgb:
            sample["rgb"] = torch.stack(rgb, dim=0)  # Tx3xHxW
        if self.cfg.include_depth_gt and depth_gt:
            sample["depth_gt"] = torch.stack(depth_gt, dim=0)
            sample["m_gt"] = torch.stack(m_gt, dim=0)
        if self.cfg.include_masks and m_covis_prev:
            sample["m_covis_prev"] = torch.stack(m_covis_prev, dim=0)

        if self.K is not None:
            sample["K"] = torch.from_numpy(self.K.copy()).float()
        if self.poses is not None:
            sample["poses"] = torch.from_numpy(self.poses[ids]).float()

        if self.cfg.device is not None:
            sample = {
                k: (v.to(self.cfg.device) if isinstance(v, torch.Tensor) else v)
                for k, v in sample.items()
            }
        return sample

    def _load_rgb(self, idx: int) -> torch.Tensor:
        rgb = np.array(Image.open(self.rgb_paths[idx]).convert("RGB"), dtype=np.uint8)
        return _to_tensor(rgb).float() / 255.0

    def _load_invdepth(self, idx: int) -> torch.Tensor:
        fname = f"{self.seq.prefix}_invdepth_{idx:06d}.npy"
        inv_path = self.depthpro_dir / "invdepth" / fname
        if inv_path.exists():
            inv = np.load(inv_path).astype(np.float32)
            return _to_tensor(inv)
        depth_path = self.depthpro_dir / f"{self.seq.prefix}_depth_{idx:06d}.npy"
        if not depth_path.exists():
            raise FileNotFoundError(f"Missing DepthPro depth: {depth_path}")
        depth = _load_depth(depth_path)
        inv = np.zeros_like(depth, dtype=np.float32)
        valid = np.isfinite(depth) & (depth > 0)
        inv[valid] = 1.0 / (depth[valid] + 1e-8)
        return _to_tensor(inv)

    def _load_conf(self, name: str, idx: int) -> torch.Tensor:
        path = self.conf_dir / f"{self.cfg.confidence_prefix}_{name}_{idx:06d}.npy"
        if not path.exists():
            raise FileNotFoundError(f"Missing confidence map {name} at {path}")
        return _to_tensor(np.load(path).astype(np.float32))

    def _load_depth_gt(self, idx: int) -> torch.Tensor:
        if self.seq.depth_gt_dir is None:
            raise FileNotFoundError("depth_gt_dir is not set.")
        path = self.seq.depth_gt_dir / f"{idx:06d}.npy"
        if not path.exists():
            alt = self.seq.depth_gt_dir / f"{self.seq.prefix}_depth_{idx:06d}.npy"
            path = alt if alt.exists() else path
        if not path.exists():
            raise FileNotFoundError(f"Missing GT depth at {path}")
        return _to_tensor(_load_depth(path))

    def _load_m_gt(self, idx: int, shape: Tuple[int, int]) -> torch.Tensor:
        if self.seq.depth_gt_dir is None:
            return torch.ones(shape, dtype=torch.float32)
        m_dir = self.depthpro_dir / "m_gt"
        path = m_dir / f"{self.seq.prefix}_m_gt_{idx:06d}.npy"
        if path.exists():
            return _to_tensor(np.load(path).astype(np.float32))
        return torch.ones(shape, dtype=torch.float32)

    def _load_m_covis_prev(self, idx: int, shape: Tuple[int, int]) -> torch.Tensor:
        if self.geometry_dir is None:
            return torch.ones(shape, dtype=torch.float32)
        mask_dir = self.geometry_dir / "masks"
        path = mask_dir / f"{self.seq.prefix}_m_covis_prev_{idx:06d}.npy"
        if path.exists():
            return _to_tensor(np.load(path).astype(np.float32))
        return torch.ones(shape, dtype=torch.float32)

    def _resolve_ssm_dir(self, seq: SSMSequence) -> Optional[Path]:
        if seq.ssm_dir and seq.ssm_dir.exists():
            return seq.ssm_dir
        inferred = seq.depthpro_dir.parent / "ssm"
        if inferred.exists():
            return inferred
        return None

    def _load_ssm(self, name: str, idx: int) -> Optional[torch.Tensor]:
        if self.ssm_dir is None:
            return None
        path = self.ssm_dir / f"{self.seq.prefix}_{name}_{idx:06d}.npy"
        if not path.exists():
            return None
        return _to_tensor(np.load(path).astype(np.float32))

    def _resolve_f_flicker(
        self,
        ids: List[int],
        rho_seq: torch.Tensor,
        c_covis: torch.Tensor,
        precomputed: List[Optional[torch.Tensor]],
    ) -> torch.Tensor:
        if not self.cfg.compute_f_flicker:
            return torch.zeros_like(rho_seq)
        needs_compute = any(v is None for v in precomputed)
        computed = self._compute_f_flicker(rho_seq, c_covis) if needs_compute else None
        out = []
        for i, frame_idx in enumerate(ids):
            if precomputed and precomputed[i] is not None:
                out.append(precomputed[i])
            else:
                out.append(computed[i])
        return torch.stack(out, dim=0)

    def _resolve_r_warp(
        self,
        ids: List[int],
        rho_seq: torch.Tensor,
        precomputed: List[Optional[torch.Tensor]],
    ) -> torch.Tensor:
        if not self.cfg.compute_r_warp:
            return torch.zeros_like(rho_seq)
        needs_compute = any(v is None for v in precomputed)
        if needs_compute and self.K is not None and self.poses is not None:
            computed = self._compute_r_warp(ids, rho_seq)
        else:
            computed = torch.zeros_like(rho_seq)
        out = []
        for i, frame_idx in enumerate(ids):
            if precomputed and precomputed[i] is not None:
                out.append(precomputed[i])
            else:
                out.append(computed[i])
        return torch.stack(out, dim=0)

    def _compute_f_flicker(self, rho_seq: torch.Tensor, c_covis: torch.Tensor) -> torch.Tensor:
        diffs = torch.zeros_like(rho_seq)
        diffs[1:] = (rho_seq[1:] - rho_seq[:-1]).abs()
        scale = max(self.cfg.rho_diff_scale, 1e-6)
        flicker = torch.clamp(diffs / scale, 0.0, 1.0)
        return flicker * c_covis

    def _compute_r_warp(self, ids: List[int], rho_seq: torch.Tensor) -> torch.Tensor:
        r_warp = torch.zeros_like(rho_seq)
        K = torch.from_numpy(self.K.copy()).float()
        poses = torch.from_numpy(self.poses[ids]).float()
        for t in range(1, len(ids)):
            T_prev_to_curr = relative_transform(poses[t - 1], poses[t])
            r_warp[t] = compute_r_warp(
                rho_seq[t - 1].unsqueeze(0),
                rho_seq[t].unsqueeze(0),
                T_prev_to_curr,
                K,
                occlusion_tol=self.cfg.occlusion_tol,
                min_depth=self.cfg.min_depth,
            ).squeeze(0).squeeze(0)
        return r_warp

    def _maybe_corrupt_rho(self, rho_seq: torch.Tensor, index: int) -> torch.Tensor:
        if self.cfg.corruption is None or not self.cfg.corruption.enable:
            return rho_seq
        generator = None
        if self.cfg.corruption_seed is not None:
            generator = torch.Generator(device=rho_seq.device)
            generator.manual_seed(int(self.cfg.corruption_seed) + int(index))
        return apply_corruption(rho_seq, self.cfg.corruption, generator=generator)


class SSMStreamingDataset(SSMClipDataset):
    """Returns sequential windows with sequence metadata for streaming training."""

    def __init__(self, seq: SSMSequence, cfg: SSMStreamingDatasetConfig) -> None:
        self.streaming_cfg = cfg
        clip_cfg = SSMClipDatasetConfig(
            clip_len=cfg.window_len,
            stride=cfg.stride,
            random_start=False,
            max_samples=cfg.max_samples,
            confidence_subdir=cfg.confidence_subdir,
            confidence_prefix=cfg.confidence_prefix,
            rho_diff_scale=cfg.rho_diff_scale,
            occlusion_tol=cfg.occlusion_tol,
            min_depth=cfg.min_depth,
            include_rgb=cfg.include_rgb,
            include_depth_gt=cfg.include_depth_gt,
            include_masks=cfg.include_masks,
            compute_r_warp=cfg.compute_r_warp,
            compute_f_flicker=cfg.compute_f_flicker,
            use_precomputed_ssm=cfg.use_precomputed_ssm,
            corruption=cfg.corruption,
            corruption_seed=cfg.corruption_seed,
            device=cfg.device,
        )
        super().__init__(seq, clip_cfg)
        self.sequence_id = seq.name
        self.window_len = self.clip_len

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = super().__getitem__(idx)
        start = int(sample["index_start"].item())
        sample["sequence_id"] = self.sequence_id
        sample["is_start"] = torch.tensor(start == 0, dtype=torch.bool)
        return sample


__all__ = [
    "SSMSequence",
    "SSMClipDataset",
    "SSMClipDatasetConfig",
    "SSMStreamingDataset",
    "SSMStreamingDatasetConfig",
]
