"""Precompute SSM-specific inputs (f_flicker, r_warp, c_final, m_dyn) for a sequence."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from geometry_engine import GeometryArtifactStore

from .io_common import (
    apply_camera_convention,
    canonical_sequence_ssm_dir,
    list_rgb_frames,
    load_depth_array,
    load_pose_array,
)
from .pose_scale_alignment import (
    PoseScaleAlignmentConfig,
    align_pose_translation_scale_np,
    forward_warp_rho_np,
    pose_vec_to_matrix_np,
)
from .streaming_common import resolve_per_frame_scale


@dataclass(frozen=True)
class PrecomputeSSMInputsConfig:
    prefix: str = "mono"
    confidence_subdir: str = "pred"
    out_dir: Optional[Path] = None
    rho_diff_scale: float = 0.1
    rho_diff_scale_per_second: Optional[float] = None
    input_fps: Optional[float] = None
    compute_r_warp: bool = True
    compute_f_flicker: bool = False
    compute_c_final: bool = False
    compute_m_dyn: bool = True
    compute_rho_pro_median: bool = False
    rho_median_half_window: int = 5
    save_r_warp_raw: bool = True
    m_dyn_tau: float = 1.0
    m_dyn_k: float = 8.0
    m_dyn_quantile: float = 0.95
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
    save_pose_scale: bool = True
    occlusion_tol: float = 0.01
    min_depth: float = 1e-4
    camera_forward_neg_z: bool = False
    motion_source: str = "auto"
    geometry_artifact_id: str = "geometry-v2"


def list_frames(rgb_dir: Path) -> list[Path]:
    return list_rgb_frames(rgb_dir)


def load_depth(path: Path) -> np.ndarray:
    return load_depth_array(path, use_imageio=True)


def load_invdepth(depthpro_dir: Path, prefix: str, idx: int) -> np.ndarray:
    inv_path = depthpro_dir / "invdepth" / f"{prefix}_invdepth_{idx:06d}.npy"
    if inv_path.exists():
        return np.load(inv_path).astype(np.float32)
    raise FileNotFoundError(f"Missing invdepth at {inv_path}")


def load_conf(conf_dir: Path, prefix: str, name: str, idx: int) -> np.ndarray:
    candidates = [conf_dir / f"{prefix}_{name}_{idx:06d}.npy"]
    if name == "c_depth":
        candidates = [
            conf_dir / f"{prefix}_p_metric_safe_{idx:06d}.npy",
            conf_dir / f"{prefix}_p_safe_{idx:06d}.npy",
            *candidates,
        ]
    if name == "c_covis":
        candidates.insert(0, conf_dir / f"{prefix}_c_covis_bi_{idx:06d}.npy")
    if name == "c_covis_sharp":
        candidates.insert(0, conf_dir / f"{prefix}_c_covis_sharp_bi_{idx:06d}.npy")
    path = None
    for cand in candidates:
        if cand.exists():
            path = cand
            break
    if path is None:
        path = candidates[0]
    if not path.exists():
        if name == "c_covis_sharp":
            raise FileNotFoundError(
                f"Missing confidence map {name} at {path}. "
                "Generate c_covis_sharp outputs to avoid raw c_covis."
            )
        raise FileNotFoundError(f"Missing confidence map {name} at {path}")
    arr = np.load(path).astype(np.float32)
    if name == "pose_rel":
        if arr.ndim not in {1, 2}:
            raise ValueError(
                f"Confidence map {name} must be 1D/2D, got {arr.shape} at {path}."
            )
        return arr
    if arr.ndim != 2:
        raise ValueError(f"Confidence map {name} must be 2D (H,W), got {arr.shape} at {path}.")
    if not np.isfinite(arr).all():
        raise ValueError(f"Confidence map {name} contains non-finite values at {path}.")
    if name in {"c_depth", "c_covis", "b_covis", "c_covis_sharp"}:
        arr_min = float(arr.min())
        arr_max = float(arr.max())
        if arr_min < 0.0 or arr_max > 1.0:
            raise ValueError(
                f"Confidence map {name} must be in [0,1], got min={arr_min:.6g}, "
                f"max={arr_max:.6g} at {path}."
            )
    if name == "e_u":
        arr_min = float(arr.min())
        if arr_min < 0.0:
            raise ValueError(
                f"Confidence map {name} must be >= 0, got min={arr_min:.6g} at {path}."
            )
    if name == "r_warp_hat":
        arr_min = float(arr.min())
        if arr_min < 0.0:
            raise ValueError(
                f"Confidence map {name} must be >= 0, got min={arr_min:.6g} at {path}."
            )
    return arr


def load_poses(path: Path) -> np.ndarray:
    return load_pose_array(path)


def compute_rel(prev_Twc: np.ndarray, curr_Twc: np.ndarray) -> np.ndarray:
    return np.linalg.inv(curr_Twc) @ prev_Twc


def load_geometry_transform(
    seq_dir: Path,
    source_index: int,
    target_index: int,
    artifact_id: str,
) -> np.ndarray:
    pair_root = seq_dir / "geometry" / "pairs"
    stem = f"{source_index:06d}_{target_index:06d}_{artifact_id}"
    arrays_path = pair_root / f"{stem}.npz"
    metadata_path = pair_root / f"{stem}.json"
    if not arrays_path.exists() or not metadata_path.exists():
        return np.eye(4, dtype=np.float32)
    pair = GeometryArtifactStore(pair_root).read_pair(arrays_path, metadata_path)
    if not pair.transform_valid:
        return np.eye(4, dtype=np.float32)
    return pair.transform_target_from_source.astype(np.float32)


def forward_warp_rho(
    rho_prev: np.ndarray,
    depth_prev: np.ndarray,
    T_prev_to_curr: np.ndarray,
    K: np.ndarray,
    occlusion_tol: float,
    min_depth: float,
) -> Tuple[np.ndarray, np.ndarray]:
    out, mask, _ = forward_warp_rho_np(
        rho_prev,
        depth_prev,
        T_prev_to_curr,
        K,
        occlusion_tol=occlusion_tol,
        min_depth=min_depth,
        return_flow=False,
    )
    return out, mask


def precompute_sequence(seq_dir: Path, cfg: PrecomputeSSMInputsConfig) -> Path:
    rgb_dir = seq_dir / "image"
    depthpro_dir = seq_dir / "depthpro"
    conf_dir = seq_dir / "confidence" / cfg.confidence_subdir
    if not rgb_dir.exists():
        raise SystemExit(f"Missing {rgb_dir}")
    if not depthpro_dir.exists():
        raise SystemExit(f"Missing {depthpro_dir}")
    if not conf_dir.exists():
        raise SystemExit(f"Missing {conf_dir}")
    if cfg.compute_r_warp and not cfg.save_r_warp_raw:
        raise ValueError("compute_r_warp requires save_r_warp_raw=True for strict SSM format.")
    if cfg.compute_m_dyn and not cfg.compute_r_warp:
        raise ValueError("compute_m_dyn=True requires compute_r_warp=True.")

    out_dir = cfg.out_dir or canonical_sequence_ssm_dir(seq_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    frames = list_frames(rgb_dir)
    n = len(frames)

    K_path = seq_dir / "K.npy"
    poses_path = seq_dir / "poses.npy"
    K = np.load(K_path).astype(np.float32) if K_path.exists() else None
    poses = load_poses(poses_path) if poses_path.exists() else None
    if cfg.compute_r_warp and K is None:
        raise FileNotFoundError("compute_r_warp requires intrinsics (K.npy).")
    if poses is not None and cfg.camera_forward_neg_z:
        poses = apply_camera_convention(poses)
    motion_source = str(cfg.motion_source).lower()
    if motion_source not in {"auto", "geometry", "poses", "pose_rel"}:
        raise ValueError(
            "motion_source must be one of: auto, geometry, poses, pose_rel."
        )

    rho_prev = None
    rho_cache: dict[int, np.ndarray] = {}

    def _rho_at(frame_idx: int) -> np.ndarray:
        value = rho_cache.get(frame_idx)
        if value is None:
            value = load_invdepth(depthpro_dir, cfg.prefix, frame_idx)
            rho_cache[frame_idx] = value
        return value
    align_cfg = PoseScaleAlignmentConfig(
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
    flicker_scale = resolve_per_frame_scale(
        scale_per_frame=float(cfg.rho_diff_scale),
        scale_per_second=cfg.rho_diff_scale_per_second,
        fps=cfg.input_fps,
        name="rho_diff_scale",
    )
    for idx in range(n):
        rho = _rho_at(idx)
        if bool(cfg.compute_rho_pro_median):
            half = max(0, int(cfg.rho_median_half_window))
            if half <= 0:
                rho_median = rho
            else:
                lo = max(0, idx - half)
                hi = min(n - 1, idx + half)
                window = np.stack([_rho_at(j) for j in range(lo, hi + 1)], axis=0)
                rho_median = np.median(window, axis=0).astype(np.float32, copy=False)
            np.save(
                out_dir / f"{cfg.prefix}_rho_pro_median_{idx:06d}.npy",
                rho_median.astype(np.float32),
            )
        pose_scale = 1.0
        r_warp_raw_curr: Optional[np.ndarray] = None
        if cfg.compute_f_flicker:
            c_covis = load_conf(conf_dir, cfg.prefix, "c_covis_sharp", idx)
            if rho_prev is None:
                flicker = np.zeros_like(rho, dtype=np.float32)
            else:
                diff = np.abs(rho - rho_prev)
                flicker = np.clip(diff / flicker_scale, 0.0, 1.0)
                flicker = flicker * c_covis
            np.save(out_dir / f"{cfg.prefix}_f_flicker_{idx:06d}.npy", flicker.astype(np.float32))

        if cfg.compute_c_final:
            c_depth = load_conf(conf_dir, cfg.prefix, "c_depth", idx)
            c_covis = load_conf(conf_dir, cfg.prefix, "c_covis_sharp", idx)
            c_final = c_depth * c_covis
            np.save(out_dir / f"{cfg.prefix}_c_final_{idx:06d}.npy", c_final.astype(np.float32))

        if cfg.compute_r_warp and idx > 0:
            if rho_prev is None:
                raise RuntimeError("Internal error: previous frame rho is missing.")
            depth_prev = np.zeros_like(rho_prev, dtype=np.float32)
            valid = rho_prev > 0
            depth_prev[valid] = 1.0 / (rho_prev[valid] + 1e-8)
            pair_path = (
                seq_dir
                / "geometry"
                / "pairs"
                / f"{idx - 1:06d}_{idx:06d}_{cfg.geometry_artifact_id}.npz"
            )
            use_geometry = motion_source == "geometry" or (
                motion_source == "auto" and pair_path.exists()
            )
            use_poses = motion_source == "poses" or (
                motion_source == "auto" and not use_geometry and poses is not None
            )
            if use_geometry:
                T_raw = load_geometry_transform(
                    seq_dir,
                    idx - 1,
                    idx,
                    cfg.geometry_artifact_id,
                )
            elif use_poses:
                if poses is None:
                    raise FileNotFoundError(
                        f"motion_source=poses requires {poses_path}."
                    )
                T_raw = compute_rel(poses[idx - 1], poses[idx]).astype(np.float32)
            else:
                pose_rel = load_conf(conf_dir, cfg.prefix, "pose_rel", idx)
                pose_rel_flat = pose_rel.reshape(-1)
                if pose_rel_flat.shape[0] != 6:
                    raise ValueError(
                        "pose_rel fallback contract requires 6-DoF vectors; "
                        f"got shape {tuple(pose_rel.shape)} at frame {idx}."
                    )
                T_raw = pose_vec_to_matrix_np(pose_rel_flat.astype(np.float32))
            use_scale_align = bool(cfg.pose_scale_align) and (
                poses is None or bool(cfg.pose_scale_align_on_external)
            )
            if use_scale_align:
                c_depth = load_conf(conf_dir, cfg.prefix, "c_depth", idx)
                c_covis_sharp = load_conf(conf_dir, cfg.prefix, "c_covis_sharp", idx)
                _, pose_scale, r_warp_raw = align_pose_translation_scale_np(
                    rho_prev=rho_prev,
                    rho_curr=rho,
                    depth_prev=depth_prev,
                    T_raw=T_raw,
                    K=K,
                    c_depth=c_depth,
                    c_covis_sharp=c_covis_sharp,
                    cfg=align_cfg,
                    occlusion_tol=cfg.occlusion_tol,
                    min_depth=cfg.min_depth,
                )
            else:
                rho_warp, warp_mask = forward_warp_rho(
                    rho_prev,
                    depth_prev,
                    T_raw,
                    K,
                    occlusion_tol=cfg.occlusion_tol,
                    min_depth=cfg.min_depth,
                )
                r_warp_raw = np.abs(rho - rho_warp)
                r_warp_raw = np.where(warp_mask > 0, r_warp_raw, 0.0)
            r_warp_raw_curr = r_warp_raw.astype(np.float32, copy=False)

            if cfg.save_r_warp_raw:
                np.save(
                    out_dir / f"{cfg.prefix}_r_warp_raw_{idx:06d}.npy",
                    r_warp_raw_curr.astype(np.float32),
                )
            c_covis_prev = load_conf(conf_dir, cfg.prefix, "c_covis_sharp", idx - 1)
            if c_covis_prev.shape != r_warp_raw_curr.shape:
                raise ValueError(
                    "r_warp/c_covis_prev shape mismatch at frame "
                    f"{idx}: {r_warp_raw_curr.shape} vs {c_covis_prev.shape}."
                )
            r_warp = r_warp_raw_curr * c_covis_prev
            np.save(out_dir / f"{cfg.prefix}_r_warp_{idx:06d}.npy", r_warp.astype(np.float32))
        elif cfg.compute_r_warp and idx == 0:
            zero = np.zeros_like(rho, dtype=np.float32)
            np.save(out_dir / f"{cfg.prefix}_r_warp_{idx:06d}.npy", zero)
            if cfg.save_r_warp_raw:
                np.save(out_dir / f"{cfg.prefix}_r_warp_raw_{idx:06d}.npy", zero)
            r_warp_raw_curr = zero

        if cfg.save_pose_scale:
            np.save(
                out_dir / f"{cfg.prefix}_pose_scale_{idx:06d}.npy",
                np.array([pose_scale], dtype=np.float32),
            )

        if cfg.compute_m_dyn:
            if r_warp_raw_curr is None:
                if idx == 0:
                    r_warp_raw_curr = np.zeros_like(rho, dtype=np.float32)
                else:
                    raise RuntimeError(
                        "compute_m_dyn requires r_warp_raw for all non-boundary frames; "
                        "enable compute_r_warp."
                    )
            c_depth = load_conf(conf_dir, cfg.prefix, "c_depth", idx)
            c_covis_sharp = load_conf(conf_dir, cfg.prefix, "c_covis_sharp", idx)
            if (
                r_warp_raw_curr.shape != c_depth.shape
                or r_warp_raw_curr.shape != c_covis_sharp.shape
            ):
                raise ValueError(
                    "m_dyn shape mismatch at frame "
                    f"{idx}: r_warp_raw={r_warp_raw_curr.shape}, "
                    f"c_depth={c_depth.shape}, c_covis_sharp={c_covis_sharp.shape}."
                )
            q = float(np.clip(cfg.m_dyn_quantile, 0.5, 0.999))
            qv = float(np.quantile(r_warp_raw_curr.reshape(-1), q))
            denom = max(qv, 1e-6)
            r_norm = r_warp_raw_curr / denom
            m_dyn = 1.0 / (1.0 + np.exp(-cfg.m_dyn_k * (r_norm - cfg.m_dyn_tau)))
            m_dyn = np.clip(m_dyn * c_depth * c_covis_sharp, 0.0, 1.0).astype(np.float32)
            np.save(out_dir / f"{cfg.prefix}_m_dyn_{idx:06d}.npy", m_dyn)

        rho_prev = rho

    return out_dir


__all__ = ["PrecomputeSSMInputsConfig", "precompute_sequence"]
