from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import Dataset
from warping.stereo_renderer import (
    RectilinearStereoRenderer,
    RectilinearStereoRendererConfig,
)


@dataclass
class StereoSequence:
    name: str
    left_dir: Path
    right_dir: Path
    baseline_m: float
    intrinsics_path: Optional[Path] = None
    focal_length_px: Optional[float] = None
    prefix: str = "mono"


@dataclass
class RealStereoDatasetConfig:
    clip_len: int = 8
    stride: int = 1
    random_start: bool = True
    max_samples: Optional[int] = None
    depth_source: str = "refiner_ssm"
    depth_subdir: str = "refiner_ssm"
    depthpro_subdir: str = "depthpro"
    confidence_subdir: str = "confidence/labels"
    confidence_prefix: str = "mono"
    e_u_is_log: bool = False
    seed: Optional[int] = None


@dataclass
class WarpConfig:
    reproj_error_tau: float = 0.2
    dilate_px: int = 5
    random_block_prob: float = 0.3
    random_block_min_frac: float = 0.05
    random_block_max_frac: float = 0.3
    random_block_max_count: int = 3
    missing_conf_threshold: float = 0.1
    depth_min: float = 0.1
    depth_max: float = 50.0
    normalize_depth: bool = True
    normalize_eu: bool = True
    eu_scale: Optional[float] = None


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


def _to_tensor(arr: np.ndarray) -> torch.Tensor:
    if arr.ndim == 2:
        return torch.from_numpy(arr.copy()).float()
    if arr.ndim == 3:
        return torch.from_numpy(arr.copy()).float().permute(2, 0, 1)
    raise ValueError(f"Unexpected array shape {arr.shape}")


def _load_rgb(path: Path) -> torch.Tensor:
    rgb = np.array(Image.open(path).convert("RGB"), dtype=np.uint8)
    return _to_tensor(rgb).float() / 255.0


def _load_conf(path: Path) -> torch.Tensor:
    if not path.exists():
        raise FileNotFoundError(f"Missing confidence map at {path}")
    return _to_tensor(np.load(path).astype(np.float32))


def _load_u_scale(conf_dir: Path, prefix: str) -> Optional[float]:
    path = conf_dir / "meta" / f"{prefix}_u_scale.npy"
    if path.exists():
        arr = np.load(path)
        return float(arr.reshape(-1)[0])
    return None


def _resolve_focal_length(seq: StereoSequence) -> float:
    if seq.focal_length_px is not None:
        return float(seq.focal_length_px)
    if seq.intrinsics_path and seq.intrinsics_path.exists():
        K = np.load(seq.intrinsics_path).astype(np.float32)
        return float(K[0, 0])
    raise ValueError(f"Missing focal_length_px or intrinsics_path for sequence {seq.name}")


class RealStereoClipDataset(Dataset):
    def __init__(self, seq: StereoSequence, cfg: RealStereoDatasetConfig) -> None:
        self.seq = seq
        self.cfg = cfg
        self.left_rgb_paths = _list_rgb(seq.left_dir / "image")
        self.right_rgb_paths = _list_rgb(seq.right_dir / "image")
        self.n_frames = min(len(self.left_rgb_paths), len(self.right_rgb_paths))
        self.clip_len = min(cfg.clip_len, self.n_frames)
        self.focal_length_px = _resolve_focal_length(seq)

        if not cfg.random_start:
            self.starts = list(range(0, self.n_frames - self.clip_len + 1, cfg.stride))
        else:
            self.starts = list(range(self.n_frames))
        if cfg.max_samples is not None:
            self.starts = self.starts[: cfg.max_samples]

        self._rng = np.random.default_rng(cfg.seed)

        self.left_u_scale = _load_u_scale(seq.left_dir / "confidence", cfg.confidence_prefix)
        self.right_u_scale = _load_u_scale(seq.right_dir / "confidence", cfg.confidence_prefix)

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if self.cfg.random_start:
            max_start = max(0, self.n_frames - self.clip_len)
            start = int(self._rng.integers(0, max_start + 1))
        else:
            start = int(self.starts[idx])
        ids = list(range(start, start + self.clip_len))

        direction = "L2R" if self._rng.random() < 0.5 else "R2L"
        if direction == "L2R":
            src_dir = self.seq.left_dir
            tgt_dir = self.seq.right_dir
            src_paths = self.left_rgb_paths
            tgt_paths = self.right_rgb_paths
            u_scale = self.left_u_scale
            direction_idx = 0
        else:
            src_dir = self.seq.right_dir
            tgt_dir = self.seq.left_dir
            src_paths = self.right_rgb_paths
            tgt_paths = self.left_rgb_paths
            u_scale = self.right_u_scale
            direction_idx = 1

        src_rgb = []
        tgt_rgb = []
        src_depth = []
        src_c_depth = []
        src_e_u = []
        tgt_depth_pro = []

        for frame_idx in ids:
            src_rgb.append(_load_rgb(src_paths[frame_idx]))
            tgt_rgb.append(_load_rgb(tgt_paths[frame_idx]))

            src_depth.append(self._load_depth(src_dir, frame_idx))
            src_c_depth.append(self._load_conf(src_dir, "c_depth", frame_idx))
            src_e_u.append(self._load_conf(src_dir, "e_u", frame_idx))
            tgt_depth_pro.append(self._load_depthpro(tgt_dir, frame_idx))

        sample: Dict[str, torch.Tensor] = {
            "src_rgb": torch.stack(src_rgb, dim=0),
            "tgt_rgb": torch.stack(tgt_rgb, dim=0),
            "src_depth": torch.stack(src_depth, dim=0),
            "src_c_depth": torch.stack(src_c_depth, dim=0),
            "src_e_u": torch.stack(src_e_u, dim=0),
            "tgt_depth_pro": torch.stack(tgt_depth_pro, dim=0),
            "baseline_m": torch.tensor(self.seq.baseline_m, dtype=torch.float32),
            "focal_length_px": torch.tensor(self.focal_length_px, dtype=torch.float32),
            "direction": torch.tensor(direction_idx, dtype=torch.int64),
            "index_start": torch.tensor(start, dtype=torch.int64),
        }
        if u_scale is not None:
            sample["u_scale"] = torch.tensor(u_scale, dtype=torch.float32)
        return sample

    def _load_depth(self, seq_dir: Path, idx: int) -> torch.Tensor:
        subdir = (
            self.cfg.depth_subdir
            if self.cfg.depth_source == "refiner_ssm"
            else self.cfg.depthpro_subdir
        )
        fname = f"{self.cfg.confidence_prefix}_depth_{idx:06d}.npy"
        path = seq_dir / subdir / fname
        if not path.exists():
            raise FileNotFoundError(f"Missing depth map at {path}")
        return _to_tensor(_load_depth(path))

    def _load_depthpro(self, seq_dir: Path, idx: int) -> torch.Tensor:
        fname = f"{self.cfg.confidence_prefix}_depth_{idx:06d}.npy"
        path = seq_dir / self.cfg.depthpro_subdir / fname
        if not path.exists():
            raise FileNotFoundError(f"Missing DepthPro depth at {path}")
        return _to_tensor(_load_depth(path))

    def _load_conf(self, seq_dir: Path, name: str, idx: int) -> torch.Tensor:
        fname = f"{self.cfg.confidence_prefix}_{name}_{idx:06d}.npy"
        path = seq_dir / self.cfg.confidence_subdir / fname
        arr = _load_conf(path)
        if name == "e_u" and self.cfg.e_u_is_log:
            arr = torch.clamp(torch.exp(arr) - 1e-6, min=0.0)
        return arr


def _ensure_5d(x: torch.Tensor, channels: bool) -> torch.Tensor:
    if channels:
        if x.dim() == 5:
            return x
        if x.dim() == 4:
            return x.unsqueeze(0)
    else:
        if x.dim() == 4:
            return x
        if x.dim() == 3:
            return x.unsqueeze(0)
    raise ValueError("Unexpected tensor shape for batch input.")


def _compute_flow(
    depth: torch.Tensor,
    baseline_m: torch.Tensor,
    focal_length_px: torch.Tensor,
    direction: torch.Tensor,
) -> torch.Tensor:
    disparity = baseline_m * focal_length_px / (depth + 1e-6)
    sign = torch.where(direction == 0, -1.0, 1.0).view(-1, 1, 1, 1)
    disp = disparity * sign
    flow = torch.zeros(depth.shape + (2,), device=depth.device, dtype=depth.dtype)
    flow[..., 0] = disp
    return flow


def _dilate_mask(mask: torch.Tensor, kernel_size: int) -> torch.Tensor:
    if kernel_size <= 1:
        return mask
    if kernel_size % 2 == 0:
        kernel_size += 1
    bsz, time, height, width = mask.shape
    x = mask.float().view(bsz * time, 1, height, width)
    x = F.max_pool2d(x, kernel_size=kernel_size, stride=1, padding=kernel_size // 2)
    return (x > 0).view(bsz, time, height, width)


def _random_block_mask(
    shape: Tuple[int, int, int, int],
    prob: float,
    min_frac: float,
    max_frac: float,
    max_count: int,
    rng: np.random.Generator,
    device: torch.device,
) -> torch.Tensor:
    bsz, time, height, width = shape
    mask = torch.zeros(shape, dtype=torch.bool, device=device)
    if prob <= 0:
        return mask
    min_h = max(1, int(height * min_frac))
    max_h = max(min_h, int(height * max_frac))
    min_w = max(1, int(width * min_frac))
    max_w = max(min_w, int(width * max_frac))
    for b in range(bsz):
        for t in range(time):
            if rng.random() > prob:
                continue
            count = int(rng.integers(1, max(2, max_count + 1)))
            for _ in range(count):
                h = int(rng.integers(min_h, max_h + 1))
                w = int(rng.integers(min_w, max_w + 1))
                y0 = int(rng.integers(0, max(1, height - h + 1)))
                x0 = int(rng.integers(0, max(1, width - w + 1)))
                mask[b, t, y0 : y0 + h, x0 : x0 + w] = True
    return mask


def _normalize_depth(depth: torch.Tensor, cfg: WarpConfig) -> torch.Tensor:
    if not cfg.normalize_depth:
        return depth
    d_min = max(cfg.depth_min, 1e-6)
    d_max = max(cfg.depth_max, d_min + 1e-6)
    depth = torch.clamp(depth, d_min, d_max)
    return (depth - d_min) / (d_max - d_min)


def _normalize_eu(
    eu: torch.Tensor, cfg: WarpConfig, u_scale: Optional[torch.Tensor]
) -> torch.Tensor:
    if not cfg.normalize_eu:
        return eu
    scale = None
    if u_scale is not None:
        scale = u_scale
    elif cfg.eu_scale is not None:
        scale = torch.tensor(cfg.eu_scale, device=eu.device, dtype=eu.dtype)
    if scale is not None:
        if scale.dim() == 0:
            scale = scale.view(1, 1, 1, 1)
        eu = eu / (scale + 1e-8)
    return torch.clamp(eu, 0.0, 1.0)


def build_warped_inputs(
    batch: Dict[str, torch.Tensor],
    cfg: WarpConfig,
    *,
    device: Optional[torch.device] = None,
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, torch.Tensor]:
    src_rgb = _ensure_5d(batch["src_rgb"], channels=True)
    tgt_rgb = _ensure_5d(batch["tgt_rgb"], channels=True)
    src_depth = _ensure_5d(batch["src_depth"], channels=False)
    src_c_depth = _ensure_5d(batch["src_c_depth"], channels=False)
    src_eu = _ensure_5d(batch["src_e_u"], channels=False)
    tgt_depth_pro = _ensure_5d(batch["tgt_depth_pro"], channels=False)

    if device is not None:
        src_rgb = src_rgb.to(device)
        tgt_rgb = tgt_rgb.to(device)
        src_depth = src_depth.to(device)
        src_c_depth = src_c_depth.to(device)
        src_eu = src_eu.to(device)
        tgt_depth_pro = tgt_depth_pro.to(device)
    baseline = batch["baseline_m"].to(device=device or src_depth.device, dtype=src_depth.dtype)
    focal = batch["focal_length_px"].to(device=device or src_depth.device, dtype=src_depth.dtype)
    direction = batch["direction"].to(device=device or src_depth.device)
    u_scale = batch.get("u_scale")
    if u_scale is not None:
        u_scale = u_scale.to(device=device or src_depth.device, dtype=src_depth.dtype)

    bsz, time, height, width = src_depth.shape
    flat_batch = bsz * time
    src_depth_flat = src_depth.reshape(flat_batch, height, width)
    features = torch.cat(
        (
            src_rgb,
            src_depth.unsqueeze(2),
            src_c_depth.unsqueeze(2),
            src_eu.unsqueeze(2),
        ),
        dim=2,
    ).reshape(flat_batch, 6, height, width)
    focal_bt = focal.reshape(bsz, -1)[:, :1].expand(-1, time).reshape(-1)
    intrinsics = torch.zeros(
        (flat_batch, 3, 3), device=src_depth.device, dtype=src_depth.dtype
    )
    intrinsics[:, 0, 0] = focal_bt
    intrinsics[:, 1, 1] = focal_bt
    intrinsics[:, 0, 2] = (width - 1) / 2
    intrinsics[:, 1, 2] = (height - 1) / 2
    intrinsics[:, 2, 2] = 1
    transform = torch.eye(
        4, device=src_depth.device, dtype=src_depth.dtype
    ).unsqueeze(0).repeat(flat_batch, 1, 1)
    baseline_bt = baseline.reshape(bsz, -1)[:, :1].expand(-1, time).reshape(-1)
    direction_bt = direction.reshape(bsz, -1)[:, :1].expand(-1, time).reshape(-1)
    transform[:, 0, 3] = torch.where(
        direction_bt == 0, -baseline_bt, baseline_bt
    )
    renderer = RectilinearStereoRenderer(
        RectilinearStereoRendererConfig(
            min_depth_m=cfg.depth_min,
            max_depth_m=cfg.depth_max,
            edge_dilation_px=0,
        )
    ).to(src_depth.device)
    rendered = renderer(
        features,
        src_depth_flat,
        intrinsics,
        intrinsics,
        transform,
        src_c_depth.reshape(flat_batch, height, width),
    )
    warped_features = rendered.right_warped.reshape(
        bsz, time, 6, height, width
    )
    warp_rgb = warped_features[:, :, :3]
    warp_depth = rendered.target_depth.reshape(bsz, time, height, width)
    warp_c_depth = warped_features[:, :, 4]
    warp_eu = warped_features[:, :, 5]
    occ_conf = rendered.confidence.reshape(bsz, time, height, width)

    eu_norm = _normalize_eu(warp_eu, cfg, u_scale)
    mask_missing = rendered.disocclusion.reshape(bsz, time, height, width)
    mask_missing |= occ_conf <= cfg.missing_conf_threshold
    mask_geo = (eu_norm > cfg.reproj_error_tau) | mask_missing
    mask_dilated = _dilate_mask(mask_geo, cfg.dilate_px)
    rng = rng or np.random.default_rng()
    mask_blocks = _random_block_mask(
        mask_geo.shape,
        cfg.random_block_prob,
        cfg.random_block_min_frac,
        cfg.random_block_max_frac,
        cfg.random_block_max_count,
        rng,
        mask_geo.device,
    )
    mask = mask_dilated | mask_blocks
    mask_f = mask.float().unsqueeze(2)
    warp_rgb = warp_rgb * (1.0 - mask_f)

    outputs = {
        "warp_rgb": warp_rgb,
        "warp_depth": warp_depth,
        "warp_c_depth": warp_c_depth,
        "warp_e_u": warp_eu,
        "mask": mask.float(),
        "mask_geo": mask_geo.float(),
        "mask_blocks": mask_blocks.float(),
        "occ_conf": occ_conf,
        "tgt_rgb": tgt_rgb,
        "tgt_depth_pro": tgt_depth_pro,
    }
    if u_scale is not None:
        outputs["u_scale"] = u_scale
    return outputs


def build_context_tensor(
    warped: Dict[str, torch.Tensor],
    cfg: WarpConfig,
) -> torch.Tensor:
    warp_rgb = warped["warp_rgb"]
    warp_depth = warped["warp_depth"]
    warp_c_depth = warped["warp_c_depth"]
    warp_eu = warped["warp_e_u"]
    mask = warped["mask"]
    u_scale = warped.get("u_scale")

    depth_norm = _normalize_depth(warp_depth, cfg).unsqueeze(2)
    eu_norm = _normalize_eu(warp_eu, cfg, u_scale).unsqueeze(2)
    c_depth = torch.clamp(warp_c_depth, 0.0, 1.0).unsqueeze(2)
    mask = mask.unsqueeze(2)
    rgb = warp_rgb
    context = torch.cat([rgb, mask, depth_norm, eu_norm, c_depth], dim=2)
    return context


__all__ = [
    "RealStereoClipDataset",
    "RealStereoDatasetConfig",
    "StereoSequence",
    "WarpConfig",
    "build_context_tensor",
    "build_warped_inputs",
]
