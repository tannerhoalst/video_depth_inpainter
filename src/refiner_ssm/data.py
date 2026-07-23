from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, cast

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import Dataset

from geometry_engine import GeometryFrameAccessor

from .confidence_contract import require_finite, require_non_negative, require_prob_map
from .geometry import compute_r_warp, relative_transform, scale_intrinsics
from .io_common import (
    apply_camera_convention,
    list_rgb_frames,
    load_depth_array,
    load_pose_array,
)
from .pose_scale_alignment import (
    PoseScaleAlignmentConfig,
    align_pose_translation_scale_np,
    pose_vec_to_matrix_np,
)
from .streaming_common import resolve_per_frame_scale


@dataclass
class SSMSequence:
    name: str
    rgb_dir: Path
    depthpro_dir: Path
    confidence_dir: Path
    dataset: Optional[str] = None
    camera_forward_neg_z: Optional[bool] = None
    depth_is_euclidean: Optional[bool] = None
    ssm_dir: Optional[Path] = None
    geometry_dir: Optional[Path] = None
    depth_gt_dir: Optional[Path] = None
    K_path: Optional[Path] = None
    poses_path: Optional[Path] = None
    prefix: str = "mono"
    geometry_artifact_id: str = "geometry-v2"


@dataclass
class SSMClipDatasetConfig:
    clip_len: int = 8
    stride: int = 1
    random_start: bool = True
    max_samples: Optional[int] = None
    confidence_subdir: str = "labels"
    confidence_prefix: str = "mono"
    covis_sharp_beta: float = 0.5
    prefer_precomputed_covis_sharp: bool = True
    rho_diff_scale: float = 0.1
    rho_diff_scale_per_second: Optional[float] = None
    input_fps: Optional[float] = None
    occlusion_tol: float = 0.01
    min_depth: float = 1e-4
    include_rgb: bool = True
    include_depth_gt: bool = True
    include_masks: bool = True
    compute_r_warp: bool = True
    compute_f_flicker: bool = True
    recompute_f_flicker_with_runtime_covis: bool = False
    r_warp_lowres_factor: Optional[int] = None
    r_warp_downsample: str = "bilinear"
    r_warp_pool_percentile: float = 0.9
    r_warp_multiscale_pool: str = "max_pool"
    m_dyn_tau: float = 1.0
    m_dyn_k: float = 8.0
    m_dyn_quantile: float = 0.95
    use_pose_rel: bool = False
    pose_scale_align: bool = False
    pose_scale_align_on_external: bool = False
    pose_scale_conf_depth_min: float = 0.7
    pose_scale_covis_min: float = 0.7
    pose_scale_static_quantile: float = 0.5
    pose_scale_min_static_pixels: int = 128
    pose_scale_min: float = 0.25
    pose_scale_max: float = 4.0
    pose_scale_search_radius_log: float = 0.7
    pose_scale_num_candidates: int = 9
    use_precomputed_ssm: bool = True
    strict_refiner_pack: bool = True
    anchor_median_half_window: int = 5
    pose_noise_enable: bool = False
    pose_noise_rot_deg: float = 0.0
    pose_noise_trans: float = 0.0
    pose_noise_seed: int = 0
    device: Optional[torch.device] = None


@dataclass
class SSMStreamingDatasetConfig:
    window_len: int = 16
    stride: int = 1
    window_overlap: int = 0
    max_samples: Optional[int] = None
    confidence_subdir: str = "labels"
    confidence_prefix: str = "mono"
    covis_sharp_beta: float = 0.5
    prefer_precomputed_covis_sharp: bool = True
    rho_diff_scale: float = 0.1
    rho_diff_scale_per_second: Optional[float] = None
    input_fps: Optional[float] = None
    occlusion_tol: float = 0.01
    min_depth: float = 1e-4
    include_rgb: bool = True
    include_depth_gt: bool = True
    include_masks: bool = True
    compute_r_warp: bool = True
    compute_f_flicker: bool = True
    recompute_f_flicker_with_runtime_covis: bool = False
    r_warp_lowres_factor: Optional[int] = None
    r_warp_downsample: str = "bilinear"
    r_warp_pool_percentile: float = 0.9
    r_warp_multiscale_pool: str = "max_pool"
    m_dyn_tau: float = 1.0
    m_dyn_k: float = 8.0
    m_dyn_quantile: float = 0.95
    use_pose_rel: bool = False
    pose_scale_align: bool = False
    pose_scale_align_on_external: bool = False
    pose_scale_conf_depth_min: float = 0.7
    pose_scale_covis_min: float = 0.7
    pose_scale_static_quantile: float = 0.5
    pose_scale_min_static_pixels: int = 128
    pose_scale_min: float = 0.25
    pose_scale_max: float = 4.0
    pose_scale_search_radius_log: float = 0.7
    pose_scale_num_candidates: int = 9
    use_precomputed_ssm: bool = True
    strict_refiner_pack: bool = True
    anchor_median_half_window: int = 5
    pose_noise_enable: bool = False
    pose_noise_rot_deg: float = 0.0
    pose_noise_trans: float = 0.0
    pose_noise_seed: int = 0
    device: Optional[torch.device] = None


def _ray_norm_map(K_inv: np.ndarray, height: int, width: int) -> np.ndarray:
    u, v = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    ones = np.ones_like(u)
    pixels = np.stack([u, v, ones], axis=0).reshape(3, -1)
    dirs = K_inv @ pixels
    norms = np.linalg.norm(dirs, axis=0).reshape(height, width).astype(np.float32)
    return norms


def _euclidean_to_planar(depth: np.ndarray, ray_norm: np.ndarray, min_depth: float) -> np.ndarray:
    valid = np.isfinite(depth) & (depth > min_depth)
    planar = np.full_like(depth, np.nan, dtype=np.float32)
    planar[valid] = depth[valid] / ray_norm[valid]
    return planar


def _to_tensor(arr: np.ndarray) -> torch.Tensor:
    arr = np.ascontiguousarray(arr)
    if arr.ndim == 2:
        return torch.from_numpy(arr)
    if arr.ndim == 3:
        return torch.from_numpy(arr).permute(2, 0, 1)
    raise ValueError(f"Unexpected array shape {arr.shape}")


class SSMClipDataset(Dataset):
    """Returns clips of consecutive frames with DepthPro + confidence inputs."""

    def __init__(self, seq: SSMSequence, cfg: SSMClipDatasetConfig) -> None:
        self.seq = seq
        self.cfg = cfg
        if not cfg.use_precomputed_ssm:
            raise ValueError(
                "Canonical refiner dataset requires use_precomputed_ssm=True."
            )
        if not cfg.strict_refiner_pack:
            raise ValueError(
                "Canonical refiner dataset requires strict_refiner_pack=True."
            )
        if cfg.recompute_f_flicker_with_runtime_covis:
            raise ValueError(
                "Runtime recomputation of f_flicker is disabled by the canonical artifact contract."
            )
        self.rgb_paths = list_rgb_frames(seq.rgb_dir)
        self.n_frames = len(self.rgb_paths)
        self.clip_len = min(cfg.clip_len, self.n_frames)

        self.depthpro_dir = seq.depthpro_dir
        self.conf_dir = seq.confidence_dir / cfg.confidence_subdir
        self._is_pred_conf_subdir = str(cfg.confidence_subdir).strip().lower().startswith("pred")
        self.geometry_dir = seq.geometry_dir
        self._geometry_accessors: dict[Tuple[int, int], GeometryFrameAccessor] = {}
        self.ssm_dir = self._resolve_ssm_dir(seq)
        self.u_scale = self._load_u_scale()
        self._pose_scale_cfg = PoseScaleAlignmentConfig(
            enabled=bool(cfg.pose_scale_align),
            align_external_poses=bool(cfg.pose_scale_align_on_external),
            conf_depth_min=float(cfg.pose_scale_conf_depth_min),
            covis_min=float(cfg.pose_scale_covis_min),
            static_quantile=float(cfg.pose_scale_static_quantile),
            min_static_pixels=int(cfg.pose_scale_min_static_pixels),
            scale_min=float(cfg.pose_scale_min),
            scale_max=float(cfg.pose_scale_max),
            search_radius_log=float(cfg.pose_scale_search_radius_log),
            num_candidates=int(cfg.pose_scale_num_candidates),
        )

        self.K = None
        if seq.K_path and seq.K_path.exists():
            self.K = np.load(seq.K_path).astype(np.float32)
        self.poses = (
            load_pose_array(seq.poses_path)
            if (seq.poses_path and seq.poses_path.exists())
            else None
        )

        dataset_name = (seq.dataset or "").lower()
        if dataset_name and dataset_name not in {"tartanair", "tartanairv2"}:
            raise ValueError(f"SSM sequences must be TartanAir-only; got dataset='{seq.dataset}'.")
        self.camera_forward_neg_z = (
            bool(seq.camera_forward_neg_z) if seq.camera_forward_neg_z is not None else False
        )
        self.depth_is_euclidean = (
            bool(seq.depth_is_euclidean) if seq.depth_is_euclidean is not None else False
        )

        if self.camera_forward_neg_z and self.poses is not None:
            self.poses = apply_camera_convention(self.poses)

        self._K_torch = torch.from_numpy(self.K.copy()).float() if self.K is not None else None
        self._poses_torch = (
            torch.from_numpy(self.poses.copy()).float() if self.poses is not None else None
        )

        self._ray_norm = None
        self._K_inv = None
        if self.depth_is_euclidean:
            if self.K is None:
                raise ValueError(
                    "depth_is_euclidean requires intrinsics (K.npy) for planar conversion."
                )
            self._K_inv = np.linalg.inv(self.K).astype(np.float32)
        if bool(cfg.pose_noise_enable) and (self.K is None or self.poses is None):
            raise ValueError(
                "pose_noise_enable=True requires geometry-backed sequences with "
                "K.npy and poses.npy."
            )

        if not cfg.random_start:
            self.starts = list(range(0, self.n_frames - self.clip_len + 1, cfg.stride))
        else:
            self.starts = list(range(self.n_frames))

        if cfg.max_samples is not None:
            self.starts = self.starts[: cfg.max_samples]

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if self.cfg.device is not None and torch.utils.data.get_worker_info() is not None:
            raise ValueError(
                "SSMClipDataset cfg.device must be None when using DataLoader workers."
            )
        if self.cfg.random_start:
            max_start = max(0, self.n_frames - self.clip_len)
            start = int(torch.randint(0, max_start + 1, (1,)).item())
        else:
            start = int(self.starts[idx])
        end = min(start + self.clip_len, self.n_frames)
        ids = list(range(start, end))
        poses_override = self._resolve_poses_for_ids(ids)

        rho_pro = []
        metric_risk = []
        reprojection_risk_prev = []
        reprojection_risk_next = []
        support_prev = []
        support_next = []
        rigid_residual_prev = []
        rigid_residual_next = []
        flow_confidence = []
        conf_depth = []
        conf_covis_sharp = []
        b_covis = []
        err_u = []
        e_m_risk_norm = []
        p_metric_safe = []
        z_u_risk = []
        support = []
        r_temporal = []
        r_temporal_max = []
        valid_prev = []
        valid_next = []
        r_warp_hat = []
        pose_rel = []
        w_pose = []
        rgb = []
        depth_gt = []
        m_gt = []
        m_covis_prev = []
        m_covis_next = []
        m_prev = []
        m_next = []
        m_dyn = []
        f_flicker = []
        rho_pro_median = []

        for frame_idx in ids:
            rho_pro.append(self._load_invdepth(frame_idx))
            (
                conf_depth_i,
                conf_covis_sharp_i,
                b_covis_i,
                err_u_i,
                e_m_risk_norm_i,
                p_metric_safe_i,
                z_u_risk_i,
                support_i,
                r_temporal_i,
                r_temporal_max_i,
                valid_prev_i,
                valid_next_i,
                r_warp_hat_i,
                pose_rel_i,
                w_pose_i,
            ) = self._load_confidence_bundle(frame_idx)
            conf_depth.append(conf_depth_i)
            conf_covis_sharp.append(conf_covis_sharp_i)
            b_covis.append(b_covis_i)
            err_u.append(err_u_i)
            e_m_risk_norm.append(e_m_risk_norm_i)
            p_metric_safe.append(p_metric_safe_i)
            z_u_risk.append(z_u_risk_i)
            support.append(support_i)
            r_temporal.append(r_temporal_i)
            r_temporal_max.append(r_temporal_max_i)
            valid_prev.append(valid_prev_i)
            valid_next.append(valid_next_i)
            r_warp_hat.append(r_warp_hat_i)
            pose_rel.append(pose_rel_i)
            w_pose.append(w_pose_i)

            def canonical_map(name: str, fallback: torch.Tensor) -> torch.Tensor:
                value = self._load_conf_array(name, frame_idx, required=False)
                return _to_tensor(value).float() if value is not None else fallback.clone()

            metric_risk.append(
                e_m_risk_norm_i
                if e_m_risk_norm_i is not None
                else torch.clamp(1.0 - conf_depth_i, 0.0, 1.0)
            )
            reprojection_risk_prev.append(
                canonical_map(
                    "z_u_risk_prev",
                    z_u_risk_i if z_u_risk_i is not None else err_u_i,
                )
            )
            reprojection_risk_next.append(
                canonical_map(
                    "z_u_risk_next",
                    z_u_risk_i if z_u_risk_i is not None else err_u_i,
                )
            )
            support_fallback = (
                support_i
                if support_i is not None
                else torch.maximum(valid_prev_i, valid_next_i)
            )
            support_prev.append(canonical_map("support_prev", support_fallback))
            support_next.append(canonical_map("support_next", support_fallback))
            rigid_residual_prev.append(
                canonical_map(
                    "rigid_residual_prev",
                    r_temporal_i if r_temporal_i is not None else torch.zeros_like(err_u_i),
                )
            )
            rigid_residual_next.append(
                canonical_map(
                    "rigid_residual_next",
                    (
                        r_temporal_max_i
                        if r_temporal_max_i is not None
                        else torch.zeros_like(err_u_i)
                    ),
                )
            )
            flow_confidence.append(
                canonical_map(
                    "flow_confidence",
                    torch.maximum(valid_prev_i, valid_next_i),
                )
            )

            if self.cfg.include_rgb:
                rgb.append(self._load_rgb(frame_idx))

            if self.cfg.include_depth_gt and self.seq.depth_gt_dir is not None:
                depth_gt.append(self._load_depth_gt(frame_idx))
                m_gt.append(self._load_m_gt(frame_idx, depth_gt[-1].shape[-2:]))

            if self.cfg.include_masks:
                m_covis_prev.append(self._load_m_covis_prev(frame_idx, rho_pro[-1].shape[-2:]))
                m_covis_next.append(self._load_m_covis_next(frame_idx, rho_pro[-1].shape[-2:]))
                m_prev_map = self._load_m_prev(frame_idx, rho_pro[-1].shape[-2:])
                m_next_map = self._load_m_next(frame_idx, rho_pro[-1].shape[-2:])
                if bool(self.cfg.pose_noise_enable):
                    m_prev_map = self._jitter_correspondence_map(m_prev_map, frame_idx=frame_idx)
                    m_next_map = self._jitter_correspondence_map(m_next_map, frame_idx=frame_idx)
                m_prev.append(m_prev_map)
                m_next.append(m_next_map)

            dynamic = self._load_conf_array("dynamic_probability", frame_idx, required=False)
            m_dyn.append(
                _to_tensor(dynamic).float()
                if dynamic is not None
                else self._load_ssm("m_dyn", frame_idx)
            )
            f_flicker.append(self._load_ssm("f_flicker", frame_idx))
            rho_pro_median.append(self._load_ssm("rho_pro_median", frame_idx))

        rho_pro_t = torch.stack(rho_pro, dim=0)  # TxHxW
        conf_depth_t = torch.stack(conf_depth, dim=0)
        conf_covis_sharp_t = torch.stack(conf_covis_sharp, dim=0)
        b_covis_t = torch.stack(b_covis, dim=0)
        err_u_t = torch.stack(err_u, dim=0)
        e_m_risk_norm_t = self._stack_optional_maps(ids, e_m_risk_norm, name="e_m_risk_norm")
        p_metric_safe_t = self._stack_optional_maps(ids, p_metric_safe, name="p_metric_safe")

        f_flicker_t = self._resolve_f_flicker(ids, rho_pro_t, conf_covis_sharp_t, f_flicker)
        m_dyn_t = self._resolve_m_dyn(
            ids,
            rho_pro_t,
            conf_depth_t,
            conf_covis_sharp_t,
            m_dyn,
        )
        z_u_risk_t = self._resolve_z_u_risk(ids, err_u_t, z_u_risk)
        valid_prev_t, valid_next_t = self._resolve_temporal_validity(
            ids,
            valid_prev,
            valid_next,
        )
        w_pose_t_complete: Optional[torch.Tensor] = None
        if all(v is not None for v in w_pose):
            w_pose_t_complete = torch.stack([cast(torch.Tensor, v) for v in w_pose], dim=0)
        support_t = self._resolve_support(
            ids,
            conf_depth_t,
            conf_covis_sharp_t,
            valid_prev_t,
            valid_next_t,
            support,
            w_pose=w_pose_t_complete,
        )
        r_temporal_t, r_temporal_max_t = self._resolve_temporal_disagreement(
            ids,
            r_temporal,
            r_temporal_max,
            valid_prev_t,
            valid_next_t,
        )
        rho_pro_median_t = self._resolve_rho_anchor_target(ids, rho_pro_t, rho_pro_median)

        sample: Dict[str, torch.Tensor] = {
            "rho_pro": rho_pro_t,
            "metric_risk": torch.stack(metric_risk, dim=0),
            "reprojection_risk_prev": torch.stack(reprojection_risk_prev, dim=0),
            "reprojection_risk_next": torch.stack(reprojection_risk_next, dim=0),
            "support_prev": torch.stack(support_prev, dim=0),
            "support_next": torch.stack(support_next, dim=0),
            "rigid_residual_prev": torch.stack(rigid_residual_prev, dim=0),
            "rigid_residual_next": torch.stack(rigid_residual_next, dim=0),
            "rigid_valid_prev": valid_prev_t,
            "rigid_valid_next": valid_next_t,
            "flow_confidence": torch.stack(flow_confidence, dim=0),
            "dynamic_probability": m_dyn_t,
            "conf_depth": conf_depth_t,
            "conf_covis_sharp": conf_covis_sharp_t,
            "b_covis": b_covis_t,
            "err_u": err_u_t,
            "z_u_risk": z_u_risk_t,
            "support": support_t,
            "r_temporal": r_temporal_t,
            "r_temporal_max": r_temporal_max_t,
            "valid_prev": valid_prev_t,
            "valid_next": valid_next_t,
            "f_flicker": f_flicker_t,
            "m_dyn": m_dyn_t,
            "index_start": torch.tensor(start, dtype=torch.int32),
        }
        if rho_pro_median_t is not None:
            sample["rho_pro_median"] = rho_pro_median_t
        if e_m_risk_norm_t is not None:
            sample["e_m_risk_norm"] = e_m_risk_norm_t
        if p_metric_safe_t is not None:
            sample["p_metric_safe"] = p_metric_safe_t
        if any(v is not None for v in r_warp_hat):
            if any(v is None for v in r_warp_hat):
                missing = [ids[i] for i, v in enumerate(r_warp_hat) if v is None]
                preview = ", ".join(str(i) for i in missing[:8])
                suffix = " ..." if len(missing) > 8 else ""
                raise FileNotFoundError(
                    "Incomplete r_warp_hat coverage in confidence maps; "
                    f"missing frame indices: {preview}{suffix}"
                )
            sample["r_warp_hat"] = torch.stack(
                [cast(torch.Tensor, v) for v in r_warp_hat],
                dim=0,
            )
        if any(v is not None for v in pose_rel):
            if any(v is None for v in pose_rel):
                missing = [ids[i] for i, v in enumerate(pose_rel) if v is None]
                preview = ", ".join(str(i) for i in missing[:8])
                suffix = " ..." if len(missing) > 8 else ""
                raise FileNotFoundError(
                    "Incomplete pose_rel coverage in confidence maps; "
                    f"missing frame indices: {preview}{suffix}"
                )
            sample["pose_rel"] = torch.stack(
                [cast(torch.Tensor, v) for v in pose_rel],
                dim=0,
            )
        if any(v is not None for v in w_pose):
            if any(v is None for v in w_pose):
                missing = [ids[i] for i, v in enumerate(w_pose) if v is None]
                preview = ", ".join(str(i) for i in missing[:8])
                suffix = " ..." if len(missing) > 8 else ""
                raise FileNotFoundError(
                    "Incomplete w_pose coverage in confidence maps; "
                    f"missing frame indices: {preview}{suffix}"
                )
            sample["w_pose"] = torch.stack(
                [cast(torch.Tensor, v) for v in w_pose],
                dim=0,
            )
        if self.u_scale is not None:
            sample["u_scale"] = torch.tensor(self.u_scale, dtype=torch.float32)

        if self.cfg.include_rgb:
            sample["rgb"] = torch.stack(rgb, dim=0)  # Tx3xHxW
        if self.cfg.include_depth_gt and depth_gt:
            sample["depth_gt"] = torch.stack(depth_gt, dim=0)
            sample["m_gt"] = torch.stack(m_gt, dim=0)
        if self.cfg.include_masks and m_covis_prev:
            sample["m_covis_prev"] = torch.stack(m_covis_prev, dim=0)
        if self.cfg.include_masks and m_covis_next:
            sample["m_covis_next"] = torch.stack(m_covis_next, dim=0)
        if self.cfg.include_masks and m_prev:
            sample["M_prev"] = torch.stack(m_prev, dim=0)
        if self.cfg.include_masks and m_next:
            sample["M_next"] = torch.stack(m_next, dim=0)

        if self._K_torch is not None:
            sample["K"] = self._K_torch.clone()
        if self._poses_torch is not None:
            sample["poses"] = (
                poses_override if poses_override is not None else self._poses_torch[ids]
            )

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
        raise FileNotFoundError(f"Missing DepthPro invdepth: {inv_path}")

    def _load_conf(self, name: str, idx: int) -> torch.Tensor:
        arr = self._load_conf_array(name, idx, required=True)
        if arr is None:
            raise FileNotFoundError(f"Missing confidence map {name} for frame {idx}.")
        return _to_tensor(arr)

    def _load_conf_array(
        self,
        name: str,
        idx: int,
        *,
        required: bool = True,
    ) -> Optional[np.ndarray]:
        path = self.conf_dir / f"{self.cfg.confidence_prefix}_{name}_{idx:06d}.npy"
        if path.exists():
            arr = np.load(path).astype(np.float32)
            if name == "pose_rel":
                if arr.ndim not in {1, 2}:
                    raise ValueError(
                        "Confidence map "
                        f"{name} must be 1D/2D, got shape {tuple(arr.shape)} at {path}."
                    )
                return arr
            if arr.ndim != 2:
                raise ValueError(
                    "Confidence map "
                    f"{name} must be 2D (H,W), got shape {tuple(arr.shape)} at {path}."
                )
            return arr
        if required:
            raise FileNotFoundError(f"Missing confidence map: {path}")
        return None

    def _load_conf_array_candidates(
        self,
        idx: int,
        names: Tuple[str, ...],
        *,
        required: bool = False,
    ) -> Optional[np.ndarray]:
        for name in names:
            arr = self._load_conf_array(name, idx, required=False)
            if arr is not None:
                return arr
        if required:
            primary = self.conf_dir / f"{self.cfg.confidence_prefix}_{names[0]}_{idx:06d}.npy"
            if len(names) == 1:
                raise FileNotFoundError(f"Missing confidence map: {primary}")
            aliases = ", ".join(
                str(self.conf_dir / f"{self.cfg.confidence_prefix}_{name}_{idx:06d}.npy")
                for name in names[1:]
            )
            raise FileNotFoundError(
                f"Missing confidence map: {primary} (accepted aliases: {aliases})"
            )
        return None

    def _load_quantile_conf_array(self, stem: str, idx: int) -> Optional[np.ndarray]:
        pattern = f"{self.cfg.confidence_prefix}_{stem}_q*_{idx:06d}.npy"
        candidates = sorted(self.conf_dir.glob(pattern))
        if not candidates:
            return None

        best_path: Optional[Path] = None
        best_q = -1
        token = f"_{stem}_q"
        for path in candidates:
            name = path.name
            start = name.find(token)
            if start < 0:
                continue
            start += len(token)
            end = name.find("_", start)
            if end < 0:
                continue
            q_str = name[start:end]
            if not re.fullmatch(r"\d+", q_str):
                continue
            q_val = int(q_str)
            if q_val > best_q:
                best_q = q_val
                best_path = path
        if best_path is None:
            best_path = candidates[-1]

        arr = np.load(best_path).astype(np.float32)
        if arr.ndim != 2:
            raise ValueError(
                f"Confidence map {best_path.name} must be 2D (H,W), got shape {tuple(arr.shape)}."
            )
        return arr

    def _load_confidence_bundle(
        self,
        idx: int,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        if self._is_pred_conf_subdir:
            c_depth = self._load_conf_array_candidates(
                idx, ("p_metric_safe", "p_safe"), required=True
            )
            c_covis_prev = None
            c_covis_next = None
            c_covis_bi = self._load_conf_array("c_covis_sharp_bi", idx, required=True)
            c_covis = None
            c_covis_sharp_bi_pre = c_covis_bi
            c_covis_sharp_pre = None
            b_covis = self._load_conf_array("b_covis", idx, required=True)
            e_u = self._load_quantile_conf_array("e_u_risk", idx)
            if e_u is None:
                e_u_prev = self._load_conf_array("e_u_med_prev", idx, required=False)
                e_u_next = self._load_conf_array("e_u_med_next", idx, required=False)
                if e_u_prev is not None and e_u_next is not None:
                    e_u = np.maximum(e_u_prev, e_u_next).astype(np.float32, copy=False)
                else:
                    pattern = (
                        self.conf_dir
                        / f"{self.cfg.confidence_prefix}_e_u_risk*_q*_{idx:06d}.npy"
                    )
                    raise FileNotFoundError(
                        "Missing directional confidence risk maps required by pred schema: "
                        f"{pattern}"
                    )
        else:
            c_depth = self._load_conf_array_candidates(idx, ("c_depth", "p_safe"), required=True)
            c_covis_prev = self._load_conf_array_candidates(
                idx,
                ("c_covis_prev", "c_covis_sharp_prev"),
                required=False,
            )
            c_covis_next = self._load_conf_array_candidates(
                idx,
                ("c_covis_next", "c_covis_sharp_next"),
                required=False,
            )
            c_covis_bi = self._load_conf_array_candidates(
                idx,
                ("c_covis_bi", "c_covis_sharp_bi"),
                required=False,
            )
            c_covis = self._load_conf_array_candidates(
                idx,
                ("c_covis", "c_covis_sharp"),
                required=False,
            )
            b_covis = self._load_conf_array("b_covis", idx, required=True)
            c_covis_sharp_bi_pre = self._load_conf_array("c_covis_sharp_bi", idx, required=False)
            c_covis_sharp_pre = self._load_conf_array("c_covis_sharp", idx, required=False)
            e_u = self._load_conf_array("e_u", idx, required=False)
            if e_u is None:
                e_u = self._load_quantile_conf_array("e_u_risk", idx)
            if e_u is None:
                e_u = self._load_conf_array("e_u_med", idx, required=False)
            if e_u is None:
                expected = self.conf_dir / f"{self.cfg.confidence_prefix}_e_u_{idx:06d}.npy"
                raise FileNotFoundError(
                    "Missing confidence map: "
                    f"{expected} (accepted aliases: *_e_u_risk_qXX_*.npy, *_e_u_med_*.npy)"
                )
        e_m_risk_norm = self._load_conf_array("e_m_risk_norm", idx, required=False)
        p_metric_safe = self._load_conf_array("p_metric_safe", idx, required=False)
        z_u_risk = self._load_conf_array(
            "z_u_risk", idx, required=not self._is_pred_conf_subdir
        )
        z_u_prev = self._load_conf_array("z_u_risk_prev", idx, required=False)
        z_u_next = self._load_conf_array("z_u_risk_next", idx, required=False)
        if z_u_risk is None and z_u_prev is not None and z_u_next is not None:
            z_u_risk = np.maximum(z_u_prev, z_u_next).astype(np.float32, copy=False)
        support = self._load_conf_array(
            "support", idx, required=not self._is_pred_conf_subdir
        )
        support_prev = self._load_conf_array("support_prev", idx, required=False)
        support_next = self._load_conf_array("support_next", idx, required=False)
        if support is None and support_prev is not None and support_next is not None:
            support = np.maximum(support_prev, support_next).astype(np.float32, copy=False)
        residual_prev = self._load_conf_array("rigid_residual_prev", idx, required=False)
        residual_next = self._load_conf_array("rigid_residual_next", idx, required=False)
        r_temporal = self._load_conf_array(
            "r_temporal", idx, required=not self._is_pred_conf_subdir
        )
        r_temporal_max = self._load_conf_array(
            "r_temporal_max", idx, required=not self._is_pred_conf_subdir
        )
        if residual_prev is not None and residual_next is not None:
            if r_temporal is None:
                r_temporal = np.minimum(residual_prev, residual_next).astype(
                    np.float32, copy=False
                )
            if r_temporal_max is None:
                r_temporal_max = np.maximum(residual_prev, residual_next).astype(
                    np.float32, copy=False
                )
        valid_prev = self._load_conf_array_candidates(
            idx, ("rigid_valid_prev", "warp_valid_prev"), required=True
        )
        valid_next = self._load_conf_array_candidates(
            idx, ("rigid_valid_next", "warp_valid_next"), required=True
        )
        r_warp_hat = None
        if not self._is_pred_conf_subdir:
            r_warp_hat = self._load_conf_array("r_warp_hat", idx, required=False)
        r_warp_hat_prev = self._load_conf_array("r_warp_hat_prev", idx, required=False)
        r_warp_hat_next = self._load_conf_array("r_warp_hat_next", idx, required=False)
        if r_warp_hat is None and (r_warp_hat_prev is not None or r_warp_hat_next is not None):
            if r_warp_hat_prev is None:
                r_warp_hat = cast(np.ndarray, r_warp_hat_next)
            elif r_warp_hat_next is None:
                r_warp_hat = r_warp_hat_prev
            else:
                valid_prev_arr = (
                    valid_prev
                    if valid_prev is not None
                    else np.ones_like(r_warp_hat_prev, dtype=np.float32)
                )
                valid_next_arr = (
                    valid_next
                    if valid_next is not None
                    else np.ones_like(r_warp_hat_next, dtype=np.float32)
                )
                valid_prev_b = valid_prev_arr > 0.5
                valid_next_b = valid_next_arr > 0.5
                both = valid_prev_b & valid_next_b
                only_prev = valid_prev_b & (~valid_next_b)
                only_next = valid_next_b & (~valid_prev_b)
                merged = np.zeros_like(r_warp_hat_prev, dtype=np.float32)
                merged = np.where(both, np.maximum(r_warp_hat_prev, r_warp_hat_next), merged)
                merged = np.where(only_prev, r_warp_hat_prev, merged)
                merged = np.where(only_next, r_warp_hat_next, merged)
                r_warp_hat = merged.astype(np.float32, copy=False)
        w_pose = self._load_conf_array("w_pose", idx, required=False)
        pose_rel = self._load_conf_array("pose_rel", idx, required=False)
        if c_depth is None or b_covis is None or e_u is None:
            raise FileNotFoundError(f"Missing required confidence maps for frame {idx}.")
        if c_covis_bi is None:
            if c_covis_prev is not None and c_covis_next is not None:
                c_covis_bi = np.maximum(c_covis_prev, c_covis_next).astype(np.float32, copy=False)
            else:
                c_covis_bi = c_covis
        if c_covis_bi is None:
            expected = self.conf_dir / f"{self.cfg.confidence_prefix}_c_covis_{idx:06d}.npy"
            raise FileNotFoundError(f"Missing confidence map: {expected}")

        c_depth_t = _to_tensor(c_depth).float()
        c_covis_t = _to_tensor(c_covis_bi).float()
        b_covis_t = _to_tensor(b_covis).float()
        e_u_t = _to_tensor(e_u).float()
        if c_depth_t.shape != c_covis_t.shape or c_depth_t.shape != b_covis_t.shape:
            raise ValueError(
                "Confidence map shape mismatch: "
                f"c_depth={tuple(c_depth_t.shape)}, "
                f"c_covis={tuple(c_covis_t.shape)}, "
                f"b_covis={tuple(b_covis_t.shape)}."
            )
        if c_depth_t.shape != e_u_t.shape:
            raise ValueError(
                "Confidence map shape mismatch: "
                f"c_depth={tuple(c_depth_t.shape)} vs e_u={tuple(e_u_t.shape)}."
            )
        require_prob_map("c_depth", c_depth_t)
        require_prob_map("c_covis", c_covis_t)
        require_prob_map("b_covis", b_covis_t)
        require_non_negative("e_u", e_u_t)
        r_warp_hat_t: Optional[torch.Tensor] = None
        if r_warp_hat is not None:
            r_warp_hat_t = _to_tensor(r_warp_hat).float()
            if r_warp_hat_t.shape != c_depth_t.shape:
                raise ValueError(
                    "Confidence map shape mismatch: "
                    "c_depth="
                    f"{tuple(c_depth_t.shape)} vs r_warp_hat={tuple(r_warp_hat_t.shape)}."
                )
            require_non_negative("r_warp_hat", r_warp_hat_t)
        pose_rel_t: Optional[torch.Tensor] = None
        if pose_rel is not None:
            if pose_rel.ndim not in {1, 2}:
                raise ValueError(
                    f"pose_rel must be 1D/2D, got shape {tuple(pose_rel.shape)}."
                )
            pose_flat = pose_rel.reshape(-1).astype(np.float32)
            if pose_flat.shape[0] != 6:
                raise ValueError(
                    f"pose_rel must have 6 values, got shape {tuple(pose_rel.shape)}."
                )
            pose_rel_t = torch.from_numpy(pose_flat)
        w_pose_t: Optional[torch.Tensor] = None
        if w_pose is not None:
            w_pose_t = _to_tensor(w_pose).float()
            if w_pose_t.shape != c_depth_t.shape:
                raise ValueError(
                    "Confidence map shape mismatch: "
                    f"c_depth={tuple(c_depth_t.shape)} vs w_pose={tuple(w_pose_t.shape)}."
                )
            require_prob_map("w_pose", w_pose_t)

        def _optional_conf_map(
            arr: Optional[np.ndarray],
            *,
            name: str,
            expect_prob: bool = False,
            expect_non_negative: bool = False,
        ) -> Optional[torch.Tensor]:
            if arr is None:
                return None
            out = _to_tensor(arr).float()
            if out.shape != c_depth_t.shape:
                raise ValueError(
                    "Confidence map shape mismatch: "
                    f"c_depth={tuple(c_depth_t.shape)} vs {name}={tuple(out.shape)}."
                )
            if expect_prob:
                require_prob_map(name, out)
            elif expect_non_negative:
                require_non_negative(name, out)
            else:
                require_finite(name, out)
            return out

        z_u_risk_t = _optional_conf_map(z_u_risk, name="z_u_risk")
        e_m_risk_norm_t = _optional_conf_map(
            e_m_risk_norm,
            name="e_m_risk_norm",
            expect_non_negative=True,
        )
        p_metric_safe_t = _optional_conf_map(
            p_metric_safe,
            name="p_metric_safe",
            expect_prob=True,
        )
        support_t = _optional_conf_map(support, name="support", expect_prob=True)
        r_temporal_t = _optional_conf_map(
            r_temporal,
            name="r_temporal",
            expect_non_negative=True,
        )
        r_temporal_max_t = _optional_conf_map(
            r_temporal_max,
            name="r_temporal_max",
            expect_non_negative=True,
        )
        valid_prev_t = _optional_conf_map(valid_prev, name="warp_valid_prev", expect_prob=True)
        valid_next_t = _optional_conf_map(valid_next, name="warp_valid_next", expect_prob=True)

        if self._is_pred_conf_subdir:
            sharp_src = c_covis_sharp_bi_pre
            if sharp_src is None:
                expected = (
                    self.conf_dir / f"{self.cfg.confidence_prefix}_c_covis_sharp_bi_{idx:06d}.npy"
                )
                raise FileNotFoundError(
                    "Missing required confidence map for strict pred schema: "
                    f"{expected}"
                )
        else:
            sharp_src = (
                c_covis_sharp_bi_pre if c_covis_sharp_bi_pre is not None else c_covis_sharp_pre
            )
            if sharp_src is None:
                expected = (
                    self.conf_dir / f"{self.cfg.confidence_prefix}_c_covis_sharp_bi_{idx:06d}.npy"
                )
                raise FileNotFoundError(
                    "Missing required confidence map for canonical refiner pack: "
                    f"{expected}"
                )
        c_covis_sharp_t = _to_tensor(cast(np.ndarray, sharp_src)).float()
        if c_covis_sharp_t.shape != c_depth_t.shape:
            raise ValueError(
                "Confidence map shape mismatch: "
                f"c_depth={tuple(c_depth_t.shape)} vs c_covis_sharp={tuple(c_covis_sharp_t.shape)}."
            )
        require_prob_map("c_covis_sharp", c_covis_sharp_t)
        require_finite("c_covis_sharp", c_covis_sharp_t)

        if self.cfg.use_pose_rel and pose_rel_t is None:
            expected = self.conf_dir / f"{self.cfg.confidence_prefix}_pose_rel_{idx:06d}.npy"
            raise FileNotFoundError(
                f"use_pose_rel=True requires pose_rel artifact for frame {idx}: {expected}"
            )

        return (
            c_depth_t,
            c_covis_sharp_t,
            b_covis_t,
            e_u_t,
            e_m_risk_norm_t,
            p_metric_safe_t,
            z_u_risk_t,
            support_t,
            r_temporal_t,
            r_temporal_max_t,
            valid_prev_t,
            valid_next_t,
            r_warp_hat_t,
            pose_rel_t,
            w_pose_t,
        )

    def _load_depth_gt(self, idx: int) -> torch.Tensor:
        if self.seq.depth_gt_dir is None:
            raise FileNotFoundError("depth_gt_dir is not set.")
        path = self.seq.depth_gt_dir / f"{idx:06d}.npy"
        if not path.exists():
            raise FileNotFoundError(f"Missing GT depth at {path}")
        depth = load_depth_array(path)
        if self.depth_is_euclidean:
            depth = self._convert_depth(depth)
        return _to_tensor(depth)

    def _convert_depth(self, depth: np.ndarray) -> np.ndarray:
        if self._K_inv is None:
            raise ValueError("depth conversion requires intrinsics (K.npy).")
        if self._ray_norm is None or self._ray_norm.shape != depth.shape:
            self._ray_norm = _ray_norm_map(self._K_inv, depth.shape[0], depth.shape[1])
        return _euclidean_to_planar(depth, self._ray_norm, self.cfg.min_depth)

    def _load_m_gt(self, idx: int, shape: Tuple[int, int]) -> torch.Tensor:
        if self.seq.depth_gt_dir is None:
            raise FileNotFoundError("depth_gt_dir is required for m_gt.")
        m_dir = self.depthpro_dir / "m_gt"
        path = m_dir / f"{self.seq.prefix}_m_gt_{idx:06d}.npy"
        if not path.exists():
            raise FileNotFoundError(f"Missing m_gt at {path}")
        arr = np.load(path).astype(np.float32)
        if arr.ndim != 2 or arr.shape != shape:
            raise ValueError(f"m_gt shape {arr.shape} does not match expected {shape}")
        return _to_tensor(arr)

    def _load_m_covis_prev(self, idx: int, shape: Tuple[int, int]) -> torch.Tensor:
        if self.geometry_dir is None:
            raise FileNotFoundError("geometry_dir is required for m_covis_prev.")
        mask_dir = self.geometry_dir / "masks"
        path = mask_dir / f"{self.seq.prefix}_m_covis_prev_{idx:06d}.npy"
        if path.exists():
            arr = np.load(path).astype(np.float32)
            if arr.ndim != 2 or arr.shape != shape:
                raise ValueError(f"m_covis_prev shape {arr.shape} does not match expected {shape}")
            return _to_tensor(arr)
        if idx > 0:
            self._require_geometry_pair(idx - 1, idx)
        return _to_tensor(self._geometry_accessor(shape).previous(idx).valid.astype(np.float32))

    def _load_m_covis_next(self, idx: int, shape: Tuple[int, int]) -> torch.Tensor:
        if self.geometry_dir is None:
            raise FileNotFoundError("geometry_dir is required for m_covis_next.")
        mask_dir = self.geometry_dir / "masks"
        path = mask_dir / f"{self.seq.prefix}_m_covis_next_{idx:06d}.npy"
        if path.exists():
            arr = np.load(path).astype(np.float32)
            if arr.ndim != 2 or arr.shape != shape:
                raise ValueError(f"m_covis_next shape {arr.shape} does not match expected {shape}")
            return _to_tensor(arr)
        if idx + 1 < self.n_frames:
            self._require_geometry_pair(idx, idx + 1)
        return _to_tensor(self._geometry_accessor(shape).next(idx).valid.astype(np.float32))

    def _load_m_prev(self, idx: int, shape: Tuple[int, int]) -> torch.Tensor:
        if self.geometry_dir is None:
            raise FileNotFoundError("geometry_dir is required for M_prev.")
        maps_dir = self.geometry_dir / "maps"
        path = maps_dir / f"{self.seq.prefix}_M_prev_{idx:06d}.npy"
        arr = (
            np.load(path).astype(np.float32)
            if path.exists()
            else self._geometry_motion_map(idx, shape, previous=True)
        )
        if arr.ndim != 3 or arr.shape[-1] != 3:
            raise ValueError(f"Expected M_prev shaped (H,W,3) at {path}, got {arr.shape}")
        if arr.shape[:2] != shape:
            raise ValueError(f"M_prev shape {arr.shape[:2]} does not match expected {shape}")
        return _to_tensor(arr)

    def _load_m_next(self, idx: int, shape: Tuple[int, int]) -> torch.Tensor:
        if self.geometry_dir is None:
            raise FileNotFoundError("geometry_dir is required for M_next.")
        maps_dir = self.geometry_dir / "maps"
        path = maps_dir / f"{self.seq.prefix}_M_next_{idx:06d}.npy"
        arr = (
            np.load(path).astype(np.float32)
            if path.exists()
            else self._geometry_motion_map(idx, shape, previous=False)
        )
        if arr.ndim != 3 or arr.shape[-1] != 3:
            raise ValueError(f"Expected M_next shaped (H,W,3) at {path}, got {arr.shape}")
        if arr.shape[:2] != shape:
            raise ValueError(f"M_next shape {arr.shape[:2]} does not match expected {shape}")
        return _to_tensor(arr)

    def _geometry_motion_map(
        self, idx: int, shape: Tuple[int, int], *, previous: bool
    ) -> np.ndarray:
        if previous:
            if idx > 0:
                self._require_geometry_pair(idx - 1, idx)
            return self._geometry_accessor(shape).previous(idx).motion_map
        if idx + 1 < self.n_frames:
            self._require_geometry_pair(idx, idx + 1)
        return self._geometry_accessor(shape).next(idx).motion_map

    def _require_geometry_pair(self, source: int, target: int) -> None:
        if self.geometry_dir is None:
            raise FileNotFoundError("geometry_dir is required for geometry evidence.")
        stem = f"{source:06d}_{target:06d}_{self.seq.geometry_artifact_id}"
        arrays = self.geometry_dir / "pairs" / f"{stem}.npz"
        metadata = self.geometry_dir / "pairs" / f"{stem}.json"
        if not arrays.exists() or not metadata.exists():
            raise FileNotFoundError(f"Missing immutable geometry pair {arrays}.")

    def _geometry_accessor(self, shape: Tuple[int, int]) -> GeometryFrameAccessor:
        if self.geometry_dir is None:
            raise FileNotFoundError("geometry_dir is required for geometry evidence.")
        key = (int(shape[0]), int(shape[1]))
        accessor = self._geometry_accessors.get(key)
        if accessor is None:
            accessor = GeometryFrameAccessor(
                self.geometry_dir / "pairs",
                self.seq.geometry_artifact_id,
                key,
            )
            self._geometry_accessors[key] = accessor
        return accessor

    def _resolve_ssm_dir(self, seq: SSMSequence) -> Optional[Path]:
        if seq.ssm_dir is None:
            raise FileNotFoundError(
                "use_precomputed_ssm=True requires an explicit sequence ssm_dir; "
                "implicit depthpro/../refiner_ssm inference is disabled."
            )
        if not seq.ssm_dir.exists():
            raise FileNotFoundError(f"Configured ssm_dir does not exist: {seq.ssm_dir}")
        return seq.ssm_dir

    def _load_ssm(self, name: str, idx: int) -> Optional[torch.Tensor]:
        if self.ssm_dir is None:
            return None
        path = self.ssm_dir / f"{self.seq.prefix}_{name}_{idx:06d}.npy"
        if not path.exists():
            return None
        return _to_tensor(np.load(path).astype(np.float32))

    def _load_u_scale(self) -> Optional[float]:
        meta_dir = self.seq.confidence_dir / "meta"
        path = meta_dir / f"{self.cfg.confidence_prefix}_u_scale.npy"
        if path.exists():
            arr = np.load(path)
            if arr.size == 0:
                raise ValueError(f"u_scale file is empty: {path}")
            value = float(arr.reshape(-1)[0])
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"u_scale must be finite and > 0 at {path}, got {value}.")
            return value
        raise FileNotFoundError(f"Missing u_scale at {path}")

    def _resolve_poses_for_ids(self, ids: List[int]) -> Optional[torch.Tensor]:
        if self._poses_torch is None:
            return None
        poses = self._poses_torch[ids].clone()
        if not bool(self.cfg.pose_noise_enable):
            return poses
        rot_std = abs(float(self.cfg.pose_noise_rot_deg))
        trans_std = abs(float(self.cfg.pose_noise_trans))
        if rot_std <= 0.0 and trans_std <= 0.0:
            return poses
        seed = int(self.cfg.pose_noise_seed) ^ (int(ids[0]) * 73856093) ^ (len(ids) * 19349663)
        generator = torch.Generator(device=poses.device)
        generator.manual_seed(seed)
        for t in range(poses.shape[0]):
            noise = self._sample_small_pose_noise(
                device=poses.device,
                dtype=poses.dtype,
                generator=generator,
            )
            poses[t] = poses[t] @ noise
        return poses

    def _sample_small_pose_noise(
        self,
        *,
        device: torch.device,
        dtype: torch.dtype,
        generator: torch.Generator,
    ) -> torch.Tensor:
        rot_std_rad = math.radians(abs(float(self.cfg.pose_noise_rot_deg)))
        trans_std = abs(float(self.cfg.pose_noise_trans))
        rot = torch.randn((3,), generator=generator, device=device, dtype=dtype) * rot_std_rad
        tx, ty, tz = torch.randn((3,), generator=generator, device=device, dtype=dtype) * trans_std
        rx, ry, rz = rot[0], rot[1], rot[2]

        cx, sx = torch.cos(rx), torch.sin(rx)
        cy, sy = torch.cos(ry), torch.sin(ry)
        cz, sz = torch.cos(rz), torch.sin(rz)
        rx_mat = torch.tensor(
            [[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]],
            device=device,
            dtype=dtype,
        )
        ry_mat = torch.tensor(
            [[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]],
            device=device,
            dtype=dtype,
        )
        rz_mat = torch.tensor(
            [[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]],
            device=device,
            dtype=dtype,
        )
        rot_mat = rz_mat @ ry_mat @ rx_mat
        T = torch.eye(4, device=device, dtype=dtype)
        T[:3, :3] = rot_mat
        T[:3, 3] = torch.stack([tx, ty, tz], dim=0)
        return T

    def _jitter_correspondence_map(self, m_map: torch.Tensor, *, frame_idx: int) -> torch.Tensor:
        if m_map.ndim != 3 or m_map.shape[0] != 3:
            return m_map
        rot_std = abs(float(self.cfg.pose_noise_rot_deg))
        trans_std = abs(float(self.cfg.pose_noise_trans))
        if rot_std <= 0.0 and trans_std <= 0.0:
            return m_map
        _, height, width = m_map.shape
        jitter_px = max(0.0, trans_std * 120.0 + rot_std * 0.08)
        if jitter_px <= 0.0:
            return m_map
        seed = int(self.cfg.pose_noise_seed) ^ (int(frame_idx) * 2654435761)
        generator = torch.Generator(device=m_map.device)
        generator.manual_seed(seed)
        out = m_map.clone()
        valid = out[2] > 0.0
        noise_u = torch.randn(out[0].shape, device=out.device, generator=generator) * jitter_px
        noise_v = torch.randn(out[1].shape, device=out.device, generator=generator) * jitter_px
        out[0] = torch.where(valid, out[0] + noise_u, out[0])
        out[1] = torch.where(valid, out[1] + noise_v, out[1])
        in_bounds = (
            (out[0] >= 0.0)
            & (out[0] <= float(width - 1))
            & (out[1] >= 0.0)
            & (out[1] <= float(height - 1))
        )
        new_valid = valid & in_bounds
        out[2] = new_valid.to(dtype=out.dtype)
        out[0] = torch.where(new_valid, out[0], out[0].new_full(out[0].shape, -1.0))
        out[1] = torch.where(new_valid, out[1], out[1].new_full(out[1].shape, -1.0))
        return out

    def _resolve_f_flicker(
        self,
        ids: List[int],
        rho_seq: torch.Tensor,
        c_covis: torch.Tensor,
        precomputed: List[Optional[torch.Tensor]],
    ) -> torch.Tensor:
        del c_covis
        expected_hw = (int(rho_seq.shape[-2]), int(rho_seq.shape[-1]))
        self._validate_precomputed_shape("f_flicker", ids, precomputed, expected_hw)
        stacked = self._stack_optional_maps(ids, precomputed, name="f_flicker")
        if stacked is None:
            raise FileNotFoundError(
                "Canonical refiner pack requires complete precomputed f_flicker coverage."
            )
        return stacked

    def _compute_f_flicker_with_runtime_covis(
        self,
        ids: List[int],
        rho_seq: torch.Tensor,
        c_covis: torch.Tensor,
    ) -> torch.Tensor:
        return self._compute_f_flicker(ids, rho_seq, c_covis)

    def _compute_f_flicker(
        self,
        ids: List[int],
        rho_seq: torch.Tensor,
        c_covis: torch.Tensor,
    ) -> torch.Tensor:
        if rho_seq.numel() == 0:
            return torch.zeros_like(rho_seq)

        diffs = torch.zeros_like(rho_seq)
        if rho_seq.shape[0] > 1:
            diffs[1:] = (rho_seq[1:] - rho_seq[:-1]).abs()

        first_idx = int(ids[0])
        if first_idx > 0:
            prev_rho = self._load_invdepth(first_idx - 1).to(
                dtype=rho_seq.dtype,
                device=rho_seq.device,
            )
            if prev_rho.shape != rho_seq[0].shape:
                raise ValueError(
                    "Previous-frame invdepth shape mismatch while recomputing f_flicker: "
                    f"got {tuple(prev_rho.shape)}, expected {tuple(rho_seq[0].shape)}."
                )
            diffs[0] = (rho_seq[0] - prev_rho).abs()

        scale = resolve_per_frame_scale(
            scale_per_frame=float(self.cfg.rho_diff_scale),
            scale_per_second=self.cfg.rho_diff_scale_per_second,
            fps=self.cfg.input_fps,
            name="rho_diff_scale",
        )
        flicker = torch.clamp(diffs / scale, 0.0, 1.0)
        return flicker * c_covis

    def _resolve_rho_anchor_target(
        self,
        ids: List[int],
        rho_seq: torch.Tensor,
        precomputed: List[Optional[torch.Tensor]],
    ) -> Optional[torch.Tensor]:
        expected_hw = (int(rho_seq.shape[-2]), int(rho_seq.shape[-1]))
        self._validate_precomputed_shape("rho_pro_median", ids, precomputed, expected_hw)
        if not any(value is not None for value in precomputed):
            return None
        stacked = self._stack_optional_maps(ids, precomputed, name="rho_pro_median")
        if stacked is None:
            raise FileNotFoundError(
                "rho_pro_median is optional, but partial per-frame coverage is invalid."
            )
        return stacked

    @staticmethod
    def _validate_precomputed_shape(
        name: str,
        ids: List[int],
        values: List[Optional[torch.Tensor]],
        expected_hw: Tuple[int, int],
    ) -> None:
        mismatches: List[str] = []
        expected = tuple(expected_hw)
        for i, value in enumerate(values):
            if value is None:
                continue
            got = tuple(int(dim) for dim in value.shape)
            if value.ndim != 2 or got != expected:
                mismatches.append(f"{name}[frame={ids[i]}]: got {got}, expected {expected}")
            if len(mismatches) >= 4:
                break
        if mismatches:
            details = "; ".join(mismatches)
            raise ValueError(f"Shape mismatch for precomputed {name} maps: {details}")

    def _resolve_r_warp(
        self,
        ids: List[int],
        rho_seq: torch.Tensor,
        conf_depth: torch.Tensor,
        c_covis: torch.Tensor,
        proxy_raw: List[Optional[torch.Tensor]],
        pose_rel: List[Optional[torch.Tensor]],
        precomputed_feat: List[Optional[torch.Tensor]],
        precomputed_raw: List[Optional[torch.Tensor]],
        *,
        poses_override: Optional[torch.Tensor] = None,
        force_online_geometry: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        del proxy_raw, pose_rel
        expected_hw = (int(rho_seq.shape[-2]), int(rho_seq.shape[-1]))
        if force_online_geometry:
            if poses_override is None and self._poses_torch is None:
                raise FileNotFoundError(
                    "Online r_warp recompute requires poses (poses.npy)."
                )
            if self._K_torch is None:
                raise FileNotFoundError(
                    "Online r_warp recompute requires intrinsics (K.npy)."
                )
            r_warp_raw_full = self._compute_r_warp_full(
                ids,
                rho_seq,
                conf_depth=conf_depth,
                c_covis=c_covis,
                poses_override=poses_override,
            )
            r_warp_feat_full = self._apply_covis_gate(r_warp_raw_full, c_covis, ids)
        else:
            self._validate_precomputed_shape("r_warp", ids, precomputed_feat, expected_hw)
            self._validate_precomputed_shape("r_warp_raw", ids, precomputed_raw, expected_hw)
            r_warp_feat_full = self._stack_optional_maps(ids, precomputed_feat, name="r_warp")
            r_warp_raw_full = self._stack_optional_maps(ids, precomputed_raw, name="r_warp_raw")
            if r_warp_feat_full is None or r_warp_raw_full is None:
                raise FileNotFoundError(
                    "Canonical refiner pack requires complete precomputed "
                    "r_warp and r_warp_raw coverage."
                )

        height, width = rho_seq.shape[-2], rho_seq.shape[-1]
        height_low, width_low = self._lowres_size(height, width)
        r_warp_raw_low = self._downsample_r_warp(r_warp_raw_full, height_low, width_low)
        c_covis_low = self._pool_hw(c_covis, (height_low, width_low), mode="min")
        r_warp_feat_low = self._apply_covis_gate(r_warp_raw_low, c_covis_low, ids)
        if not force_online_geometry:
            self._validate_precomputed_r_warp_feat_consistency(
                ids,
                precomputed_feat,
                self._apply_covis_gate(r_warp_raw_full, c_covis, ids),
            )

        return r_warp_raw_full, r_warp_raw_low, r_warp_feat_full, r_warp_feat_low

    @staticmethod
    def _stack_optional_maps(
        ids: List[int],
        values: List[Optional[torch.Tensor]],
        *,
        name: str,
    ) -> Optional[torch.Tensor]:
        if not any(v is not None for v in values):
            return None
        if any(v is None for v in values):
            missing = [ids[i] for i, v in enumerate(values) if v is None]
            preview = ", ".join(str(i) for i in missing[:8])
            suffix = " ..." if len(missing) > 8 else ""
            raise FileNotFoundError(
                f"Incomplete {name} coverage in confidence maps; "
                f"missing frame indices: {preview}{suffix}"
            )
        return torch.stack([cast(torch.Tensor, v) for v in values], dim=0)

    def _resolve_z_u_risk(
        self,
        ids: List[int],
        err_u: torch.Tensor,
        precomputed: List[Optional[torch.Tensor]],
    ) -> torch.Tensor:
        del err_u
        stacked = self._stack_optional_maps(ids, precomputed, name="z_u_risk")
        if stacked is None:
            raise FileNotFoundError(
                "Canonical refiner pack requires complete precomputed z_u_risk coverage."
            )
        return stacked

    def _resolve_temporal_validity(
        self,
        ids: List[int],
        precomputed_prev: List[Optional[torch.Tensor]],
        precomputed_next: List[Optional[torch.Tensor]],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        prev = self._stack_optional_maps(ids, precomputed_prev, name="warp_valid_prev")
        next_ = self._stack_optional_maps(ids, precomputed_next, name="warp_valid_next")
        if prev is None or next_ is None:
            raise FileNotFoundError(
                "Canonical refiner pack requires complete warp_valid_prev/warp_valid_next coverage."
            )
        return prev, next_

    def _resolve_support(
        self,
        ids: List[int],
        conf_depth: torch.Tensor,
        conf_covis_sharp: torch.Tensor,
        valid_prev: torch.Tensor,
        valid_next: torch.Tensor,
        precomputed: List[Optional[torch.Tensor]],
        w_pose: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        del conf_depth, conf_covis_sharp, w_pose
        support = self._stack_optional_maps(ids, precomputed, name="support")
        if support is None:
            raise FileNotFoundError(
                "Canonical refiner pack requires complete precomputed support coverage."
            )
        valid_temporal = ((valid_prev > 0.5) | (valid_next > 0.5)).to(dtype=support.dtype)
        return torch.clamp(support * valid_temporal, 0.0, 1.0)

    def _resolve_temporal_disagreement(
        self,
        ids: List[int],
        precomputed_min: List[Optional[torch.Tensor]],
        precomputed_max: List[Optional[torch.Tensor]],
        valid_prev: torch.Tensor,
        valid_next: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        r_min = self._stack_optional_maps(ids, precomputed_min, name="r_temporal")
        r_max = self._stack_optional_maps(ids, precomputed_max, name="r_temporal_max")
        if r_min is None or r_max is None:
            raise FileNotFoundError(
                "Canonical refiner pack requires complete r_temporal/r_temporal_max coverage."
            )
        r_min = torch.clamp(r_min, min=0.0)
        r_max = torch.clamp(r_max, min=0.0)
        valid_temporal = ((valid_prev > 0.5) | (valid_next > 0.5)).to(dtype=r_min.dtype)
        r_min = torch.where(valid_temporal > 0.5, r_min, torch.zeros_like(r_min))
        r_max = torch.where(valid_temporal > 0.5, r_max, torch.zeros_like(r_max))
        return r_min, r_max

    def _resolve_m_dyn(
        self,
        ids: List[int],
        rho_seq: torch.Tensor,
        conf_depth: torch.Tensor,
        conf_covis_sharp: torch.Tensor,
        precomputed: List[Optional[torch.Tensor]],
    ) -> torch.Tensor:
        del conf_depth, conf_covis_sharp
        expected_hw = (int(rho_seq.shape[-2]), int(rho_seq.shape[-1]))
        self._validate_precomputed_shape("m_dyn", ids, precomputed, expected_hw)
        stacked = self._stack_optional_maps(ids, precomputed, name="m_dyn")
        if stacked is None:
            raise FileNotFoundError(
                "Canonical refiner pack requires complete precomputed m_dyn coverage."
            )
        require_prob_map("m_dyn", stacked)
        return stacked

    def _compute_m_dyn(
        self,
        r_warp_raw: torch.Tensor,
        conf_depth: torch.Tensor,
        conf_covis_sharp: torch.Tensor,
    ) -> torch.Tensor:
        if (
            r_warp_raw.shape != conf_depth.shape
            or r_warp_raw.shape != conf_covis_sharp.shape
        ):
            raise ValueError(
                "m_dyn computation requires matching shapes for "
                "r_warp_raw/conf_depth/conf_covis_sharp, "
                f"got {tuple(r_warp_raw.shape)}, {tuple(conf_depth.shape)}, "
                f"{tuple(conf_covis_sharp.shape)}."
            )
        r = torch.clamp(r_warp_raw, min=0.0)
        q = float(np.clip(self.cfg.m_dyn_quantile, 0.5, 0.999))
        flat = r.reshape(r.shape[0], -1)
        qv = torch.quantile(flat, q, dim=-1, keepdim=True).clamp_min(1e-6)
        r_norm = (flat / qv).reshape_as(r)
        m_dyn = torch.sigmoid(float(self.cfg.m_dyn_k) * (r_norm - float(self.cfg.m_dyn_tau)))
        m_dyn = m_dyn * conf_depth * conf_covis_sharp
        return torch.clamp(m_dyn, 0.0, 1.0)

    def _match_covis_shape(
        self,
        c_prev: torch.Tensor,
        target_hw: Tuple[int, int],
    ) -> torch.Tensor:
        if c_prev.dim() != 2:
            raise ValueError(
                "Expected previous-frame c_covis_sharp shaped "
                f"(H,W), got {c_prev.shape}."
            )
        source_hw = (int(c_prev.shape[-2]), int(c_prev.shape[-1]))
        if source_hw == target_hw:
            return c_prev
        c_prev_3d = c_prev.unsqueeze(0)
        if target_hw[0] <= source_hw[0] and target_hw[1] <= source_hw[1]:
            # Preserve conservative occlusion semantics when reducing resolution.
            return self._pool_hw(c_prev_3d, target_hw, mode="min")[0]
        return self._resize_hw(c_prev_3d, target_hw)[0]

    def _apply_covis_gate(
        self, r_warp: torch.Tensor, c_covis: torch.Tensor, ids: List[int]
    ) -> torch.Tensor:
        if r_warp.shape != c_covis.shape:
            raise ValueError(
                "r_warp and c_covis must have matching shapes for gating, "
                f"got {tuple(r_warp.shape)} vs {tuple(c_covis.shape)}."
            )
        c_covis_prev = torch.zeros_like(c_covis)
        c_covis_prev[1:] = c_covis[:-1]
        if c_covis.shape[0] > 0:
            first_idx = int(ids[0])
            if first_idx > 0:
                c_prev = self._load_confidence_bundle(first_idx - 1)[1].to(
                    dtype=c_covis.dtype,
                    device=c_covis.device,
                )
                c_prev = self._match_covis_shape(
                    c_prev,
                    (int(c_covis.shape[-2]), int(c_covis.shape[-1])),
                )
                c_covis_prev[0] = c_prev
        return r_warp * c_covis_prev

    @staticmethod
    def _validate_precomputed_r_warp_feat_consistency(
        ids: List[int],
        precomputed_feat: List[Optional[torch.Tensor]],
        recomputed_feat: torch.Tensor,
        *,
        atol: float = 1e-5,
    ) -> None:
        mismatches: List[str] = []
        for i, precomputed in enumerate(precomputed_feat):
            if precomputed is None:
                continue
            diff = (
                precomputed.to(device=recomputed_feat.device, dtype=recomputed_feat.dtype)
                - recomputed_feat[i]
            ).abs()
            max_abs = float(diff.max().item()) if diff.numel() > 0 else 0.0
            if max_abs > atol:
                mismatches.append(f"frame={ids[i]} max_abs_diff={max_abs:.3e}")
            if len(mismatches) >= 4:
                break
        if mismatches:
            details = "; ".join(mismatches)
            raise ValueError(
                "Precomputed r_warp feature maps are inconsistent with "
                "r_warp_raw * previous-frame c_covis_sharp: "
                f"{details}"
            )

    def _compute_r_warp_full(
        self,
        ids: List[int],
        rho_seq: torch.Tensor,
        *,
        conf_depth: torch.Tensor,
        c_covis: torch.Tensor,
        poses_override: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        r_warp = torch.zeros_like(rho_seq)

        if self._K_torch is None or (self._poses_torch is None and poses_override is None):
            raise FileNotFoundError("r_warp requires K.npy and poses.npy.")
        K = self._K_torch
        poses = poses_override if poses_override is not None else self._poses_torch[ids]
        if poses is None:
            raise FileNotFoundError("r_warp requires poses for the current window.")
        if len(ids) > 0 and int(ids[0]) > 0:
            prev_idx = int(ids[0]) - 1
            rho_prev = self._load_invdepth(prev_idx).to(dtype=rho_seq.dtype, device=rho_seq.device)
            if rho_prev.shape != rho_seq[0].shape:
                raise ValueError(
                    "Previous-frame invdepth shape mismatch while computing boundary r_warp: "
                    f"got {tuple(rho_prev.shape)}, expected {tuple(rho_seq[0].shape)}."
                )
            T_prev_to_curr = relative_transform(self._poses_torch[prev_idx], poses[0])
            if bool(self.cfg.pose_scale_align) and bool(self.cfg.pose_scale_align_on_external):
                T_prev_to_curr = self._align_pose_transform(
                    rho_prev=rho_prev,
                    rho_curr=rho_seq[0],
                    conf_depth_curr=conf_depth[0],
                    c_covis_curr=c_covis[0],
                    T_raw=T_prev_to_curr,
                    K=K,
                )
            r_warp[0] = (
                compute_r_warp(
                    rho_prev.unsqueeze(0),
                    rho_seq[0].unsqueeze(0),
                    T_prev_to_curr,
                    K,
                    occlusion_tol=self.cfg.occlusion_tol,
                    min_depth=self.cfg.min_depth,
                )
                .squeeze(0)
                .squeeze(0)
            )
        for t in range(1, len(ids)):
            T_prev_to_curr = relative_transform(poses[t - 1], poses[t])
            if bool(self.cfg.pose_scale_align) and bool(self.cfg.pose_scale_align_on_external):
                T_prev_to_curr = self._align_pose_transform(
                    rho_prev=rho_seq[t - 1],
                    rho_curr=rho_seq[t],
                    conf_depth_curr=conf_depth[t],
                    c_covis_curr=c_covis[t],
                    T_raw=T_prev_to_curr,
                    K=K,
                )
            r_warp[t] = (
                compute_r_warp(
                    rho_seq[t - 1].unsqueeze(0),
                    rho_seq[t].unsqueeze(0),
                    T_prev_to_curr,
                    K,
                    occlusion_tol=self.cfg.occlusion_tol,
                    min_depth=self.cfg.min_depth,
                )
                .squeeze(0)
                .squeeze(0)
            )
        return r_warp

    def _compute_r_warp_from_pose_rel(
        self,
        ids: List[int],
        rho_seq: torch.Tensor,
        pose_rel_seq: List[torch.Tensor],
        *,
        conf_depth: torch.Tensor,
        c_covis: torch.Tensor,
    ) -> torch.Tensor:
        if self._K_torch is None:
            raise FileNotFoundError(
                "Pose-rel fallback with alignment requires intrinsics (K.npy)."
            )
        K = self._K_torch
        r_warp = torch.zeros_like(rho_seq)
        for t in range(len(ids)):
            frame_idx = int(ids[t])
            if frame_idx == 0:
                continue
            if t == 0:
                rho_prev = self._load_invdepth(frame_idx - 1).to(
                    dtype=rho_seq.dtype,
                    device=rho_seq.device,
                )
                if rho_prev.shape != rho_seq[0].shape:
                    raise ValueError(
                        "Previous-frame invdepth shape mismatch while computing aligned "
                        "pose-rel r_warp: "
                        f"got {tuple(rho_prev.shape)}, expected {tuple(rho_seq[0].shape)}."
                    )
            else:
                rho_prev = rho_seq[t - 1]
            rho_curr = rho_seq[t]
            pose_vec = pose_rel_seq[t].to(dtype=torch.float32).reshape(-1)
            if pose_vec.shape[0] != 6:
                raise ValueError(f"pose_rel must contain 6 values, got {tuple(pose_vec.shape)}.")
            T_raw = torch.from_numpy(
                pose_vec_to_matrix_np(pose_vec.detach().cpu().numpy().astype(np.float32))
            ).to(device=rho_seq.device, dtype=rho_seq.dtype)
            if bool(self.cfg.pose_scale_align):
                T_use = self._align_pose_transform(
                    rho_prev=rho_prev,
                    rho_curr=rho_curr,
                    conf_depth_curr=conf_depth[t],
                    c_covis_curr=c_covis[t],
                    T_raw=T_raw,
                    K=K,
                )
            else:
                T_use = T_raw
            r_warp[t] = (
                compute_r_warp(
                    rho_prev.unsqueeze(0),
                    rho_curr.unsqueeze(0),
                    T_use,
                    K,
                    occlusion_tol=self.cfg.occlusion_tol,
                    min_depth=self.cfg.min_depth,
                )
                .squeeze(0)
                .squeeze(0)
            )
        return r_warp

    def _align_pose_transform(
        self,
        *,
        rho_prev: torch.Tensor,
        rho_curr: torch.Tensor,
        conf_depth_curr: torch.Tensor,
        c_covis_curr: torch.Tensor,
        T_raw: torch.Tensor,
        K: torch.Tensor,
    ) -> torch.Tensor:
        rho_prev_np = rho_prev.detach().cpu().numpy().astype(np.float32, copy=False)
        rho_curr_np = rho_curr.detach().cpu().numpy().astype(np.float32, copy=False)
        conf_depth_np = conf_depth_curr.detach().cpu().numpy().astype(np.float32, copy=False)
        c_covis_np = c_covis_curr.detach().cpu().numpy().astype(np.float32, copy=False)
        depth_prev = np.zeros_like(rho_prev_np, dtype=np.float32)
        valid = rho_prev_np > 0
        depth_prev[valid] = 1.0 / (rho_prev_np[valid] + 1e-8)
        T_raw_np = T_raw.detach().cpu().numpy().astype(np.float32, copy=False)
        K_np = K.detach().cpu().numpy().astype(np.float32, copy=False)
        T_aligned_np, _, _ = align_pose_translation_scale_np(
            rho_prev=rho_prev_np,
            rho_curr=rho_curr_np,
            depth_prev=depth_prev,
            T_raw=T_raw_np,
            K=K_np,
            c_depth=conf_depth_np,
            c_covis_sharp=c_covis_np,
            cfg=self._pose_scale_cfg,
            occlusion_tol=self.cfg.occlusion_tol,
            min_depth=self.cfg.min_depth,
        )
        return torch.from_numpy(T_aligned_np).to(device=T_raw.device, dtype=T_raw.dtype)

    def _compute_r_warp_low(
        self,
        ids: List[int],
        rho_seq: torch.Tensor,
        height_low: int,
        width_low: int,
        *,
        poses_override: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        r_warp = torch.zeros((rho_seq.shape[0], height_low, width_low), dtype=rho_seq.dtype)
        height, width = rho_seq.shape[-2], rho_seq.shape[-1]
        rho_low = self._resize_hw(rho_seq, (height_low, width_low))

        if self._K_torch is None or (self._poses_torch is None and poses_override is None):
            raise FileNotFoundError("r_warp requires K.npy and poses.npy.")
        K = self._K_torch
        if (height_low, width_low) != (height, width):
            scale_y = height_low / float(height)
            scale_x = width_low / float(width)
            K = scale_intrinsics(K, scale_y=scale_y, scale_x=scale_x, align_corners=False)
        poses = poses_override if poses_override is not None else self._poses_torch[ids]
        if poses is None:
            raise FileNotFoundError("r_warp requires poses for the current window.")
        if len(ids) > 0 and int(ids[0]) > 0:
            prev_idx = int(ids[0]) - 1
            rho_prev = self._load_invdepth(prev_idx).to(dtype=rho_seq.dtype, device=rho_seq.device)
            if rho_prev.shape != rho_seq[0].shape:
                raise ValueError(
                    "Previous-frame invdepth shape mismatch while computing boundary r_warp_low: "
                    f"got {tuple(rho_prev.shape)}, expected {tuple(rho_seq[0].shape)}."
                )
            rho_prev_low = self._resize_hw(rho_prev.unsqueeze(0), (height_low, width_low))[0]
            T_prev_to_curr = relative_transform(self._poses_torch[prev_idx], poses[0])
            r_warp[0] = (
                compute_r_warp(
                    rho_prev_low.unsqueeze(0),
                    rho_low[0].unsqueeze(0),
                    T_prev_to_curr,
                    K,
                    occlusion_tol=self.cfg.occlusion_tol,
                    min_depth=self.cfg.min_depth,
                )
                .squeeze(0)
                .squeeze(0)
            )
        for t in range(1, len(ids)):
            T_prev_to_curr = relative_transform(poses[t - 1], poses[t])
            r_warp[t] = (
                compute_r_warp(
                    rho_low[t - 1].unsqueeze(0),
                    rho_low[t].unsqueeze(0),
                    T_prev_to_curr,
                    K,
                    occlusion_tol=self.cfg.occlusion_tol,
                    min_depth=self.cfg.min_depth,
                )
                .squeeze(0)
                .squeeze(0)
            )
        return r_warp

    def _downsample_r_warp(
        self, r_warp_full: torch.Tensor, height_low: int, width_low: int
    ) -> torch.Tensor:
        mode = str(self.cfg.r_warp_downsample).lower()
        if mode == "bilinear":
            return self._resize_hw(r_warp_full, (height_low, width_low))
        if mode in {"max_pool", "max"}:
            return self._pool_r_warp(r_warp_full, (height_low, width_low), mode="max_pool")
        if mode in {"percentile", "quantile"}:
            return self._pool_r_warp(r_warp_full, (height_low, width_low), mode="percentile")
        if mode == "multiscale":
            pool_mode = str(self.cfg.r_warp_multiscale_pool).lower()
            return self._pool_r_warp(r_warp_full, (height_low, width_low), mode=pool_mode)
        raise ValueError(f"Unsupported r_warp_downsample mode: {self.cfg.r_warp_downsample}")

    def _pool_r_warp(
        self,
        r_warp_full: torch.Tensor,
        size: Tuple[int, int],
        mode: str,
    ) -> torch.Tensor:
        x4d = r_warp_full.unsqueeze(1)
        if mode == "max_pool":
            pooled = F.adaptive_max_pool2d(x4d, output_size=size)
            return pooled.squeeze(1)
        if mode == "percentile":
            return self._percentile_pool(x4d, size)
        raise ValueError(f"Unsupported r_warp pool mode: {mode}")

    def _percentile_pool(self, x4d: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
        factor = self.cfg.r_warp_lowres_factor or 1
        if factor <= 1:
            return x4d.squeeze(1)
        height, width = x4d.shape[-2:]
        pad_h = (factor - (height % factor)) % factor
        pad_w = (factor - (width % factor)) % factor
        if pad_h or pad_w:
            x4d = F.pad(x4d, (0, pad_w, 0, pad_h), mode="replicate")
        unfold = F.unfold(x4d, kernel_size=factor, stride=factor)
        q = float(np.clip(self.cfg.r_warp_pool_percentile, 0.0, 1.0))
        pooled = torch.quantile(unfold, q, dim=1)
        out_h = int(math.ceil(height / float(factor)))
        out_w = int(math.ceil(width / float(factor)))
        pooled = pooled.view(x4d.shape[0], out_h, out_w)
        if (out_h, out_w) != size:
            pooled = F.interpolate(
                pooled.unsqueeze(1), size=size, mode="bilinear", align_corners=False
            ).squeeze(1)
        return pooled

    def _lowres_size(self, height: int, width: int) -> Tuple[int, int]:
        factor = self.cfg.r_warp_lowres_factor
        if factor is None or factor <= 1:
            return height, width
        return max(1, int(math.ceil(height / float(factor)))), max(
            1, int(math.ceil(width / float(factor)))
        )

    @staticmethod
    def _resize_hw(x: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
        if x.dim() != 3:
            raise ValueError("Expected tensor shaped (T,H,W) for resize.")
        x4d = x.unsqueeze(1)
        x4d = F.interpolate(x4d, size=size, mode="bilinear", align_corners=False)
        return x4d.squeeze(1)

    @staticmethod
    def _pool_hw(x: torch.Tensor, size: Tuple[int, int], mode: str) -> torch.Tensor:
        if x.dim() != 3:
            raise ValueError("Expected tensor shaped (T,H,W) for pooling.")
        x4d = x.unsqueeze(1)
        if mode == "avg":
            pooled = F.adaptive_avg_pool2d(x4d, output_size=size)
        elif mode == "min":
            pooled = -F.adaptive_max_pool2d(-x4d, output_size=size)
        else:
            raise ValueError(f"Unsupported pool mode: {mode}")
        return pooled.squeeze(1)


class SSMStreamingDataset(SSMClipDataset):
    """Returns sequential windows with sequence metadata for streaming training."""

    def __init__(self, seq: SSMSequence, cfg: SSMStreamingDatasetConfig) -> None:
        if cfg.window_len < 1:
            raise ValueError("window_len must be >= 1.")
        if cfg.window_overlap < 0 or cfg.window_overlap >= cfg.window_len:
            raise ValueError(
                "window_overlap must be in [0, window_len), "
                f"got overlap={cfg.window_overlap}, window_len={cfg.window_len}."
            )
        window_stride = int(cfg.window_len - cfg.window_overlap)
        if window_stride < 1:
            raise ValueError("window stride resolved to < 1.")
        if int(cfg.stride) > 0 and int(cfg.stride) != window_stride:
            raise ValueError(
                "SSMStreamingDataset stride must equal (window_len - window_overlap); "
                f"got stride={cfg.stride}, expected={window_stride}."
            )
        if not cfg.use_precomputed_ssm:
            raise ValueError(
                "SSMStreamingDataset requires use_precomputed_ssm=True."
            )
        if not cfg.strict_refiner_pack:
            raise ValueError("SSMStreamingDataset requires strict_refiner_pack=True.")
        self.streaming_cfg = cfg
        self.window_stride = window_stride
        clip_cfg = SSMClipDatasetConfig(
            clip_len=cfg.window_len,
            stride=self.window_stride,
            random_start=False,
            max_samples=cfg.max_samples,
            confidence_subdir=cfg.confidence_subdir,
            confidence_prefix=cfg.confidence_prefix,
            covis_sharp_beta=cfg.covis_sharp_beta,
            prefer_precomputed_covis_sharp=cfg.prefer_precomputed_covis_sharp,
            rho_diff_scale=cfg.rho_diff_scale,
            rho_diff_scale_per_second=cfg.rho_diff_scale_per_second,
            input_fps=cfg.input_fps,
            occlusion_tol=cfg.occlusion_tol,
            min_depth=cfg.min_depth,
            include_rgb=cfg.include_rgb,
            include_depth_gt=cfg.include_depth_gt,
            include_masks=cfg.include_masks,
            compute_r_warp=cfg.compute_r_warp,
            compute_f_flicker=cfg.compute_f_flicker,
            recompute_f_flicker_with_runtime_covis=cfg.recompute_f_flicker_with_runtime_covis,
            r_warp_lowres_factor=cfg.r_warp_lowres_factor,
            r_warp_downsample=cfg.r_warp_downsample,
            r_warp_pool_percentile=cfg.r_warp_pool_percentile,
            r_warp_multiscale_pool=cfg.r_warp_multiscale_pool,
            m_dyn_tau=cfg.m_dyn_tau,
            m_dyn_k=cfg.m_dyn_k,
            m_dyn_quantile=cfg.m_dyn_quantile,
            use_pose_rel=cfg.use_pose_rel,
            pose_scale_align=cfg.pose_scale_align,
            pose_scale_align_on_external=cfg.pose_scale_align_on_external,
            pose_scale_conf_depth_min=cfg.pose_scale_conf_depth_min,
            pose_scale_covis_min=cfg.pose_scale_covis_min,
            pose_scale_static_quantile=cfg.pose_scale_static_quantile,
            pose_scale_min_static_pixels=cfg.pose_scale_min_static_pixels,
            pose_scale_min=cfg.pose_scale_min,
            pose_scale_max=cfg.pose_scale_max,
            pose_scale_search_radius_log=cfg.pose_scale_search_radius_log,
            pose_scale_num_candidates=cfg.pose_scale_num_candidates,
            use_precomputed_ssm=cfg.use_precomputed_ssm,
            strict_refiner_pack=cfg.strict_refiner_pack,
            anchor_median_half_window=cfg.anchor_median_half_window,
            pose_noise_enable=cfg.pose_noise_enable,
            pose_noise_rot_deg=cfg.pose_noise_rot_deg,
            pose_noise_trans=cfg.pose_noise_trans,
            pose_noise_seed=cfg.pose_noise_seed,
            device=cfg.device,
        )
        super().__init__(seq, clip_cfg)
        self._validate_streaming_precomputed_coverage()
        self.sequence_id = seq.name
        self.window_len = self.clip_len
        # Cover full sequences in windowed mode (with optional overlap), including tail frames.
        starts: List[int] = []
        cursor = 0
        while cursor < self.n_frames:
            starts.append(cursor)
            if cursor + self.window_len >= self.n_frames:
                break
            cursor += self.window_stride
            if cursor + self.window_len > self.n_frames:
                cursor = max(0, self.n_frames - self.window_len)
                if starts and starts[-1] == cursor:
                    break
        self.starts = starts
        if cfg.max_samples is not None:
            self.starts = self.starts[: cfg.max_samples]

    def _validate_streaming_precomputed_coverage(self) -> None:
        if self.ssm_dir is None:
            raise FileNotFoundError(
                "use_precomputed_ssm=True requires an existing SSM directory "
                "with precomputed features."
            )
        missing: List[str] = []
        prefix = self.seq.prefix
        required_names = ("f_flicker", "m_dyn")
        for idx in range(self.n_frames):
            for name in required_names:
                artifact_path = self.ssm_dir / f"{prefix}_{name}_{idx:06d}.npy"
                if not artifact_path.exists():
                    missing.append(str(artifact_path))
                    if len(missing) >= 8:
                        break
            if len(missing) >= 8:
                break
        if missing:
            details = "\n".join(missing)
            raise FileNotFoundError(
                "Streaming mode requires complete canonical precomputed SSM inputs "
                "(missing paths shown below):\n"
                f"{details}"
            )

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = super().__getitem__(idx)
        start = int(sample["index_start"].item())
        sample_with_meta: Dict[str, Any] = dict(sample)
        sample_with_meta["sequence_id"] = self.sequence_id
        sample_with_meta["is_start"] = torch.tensor(start == 0, dtype=torch.bool)
        return cast(Dict[str, torch.Tensor], sample_with_meta)


__all__ = [
    "SSMSequence",
    "SSMClipDataset",
    "SSMClipDatasetConfig",
    "SSMStreamingDataset",
    "SSMStreamingDatasetConfig",
]
