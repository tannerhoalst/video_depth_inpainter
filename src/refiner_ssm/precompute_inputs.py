"""Precompute SSM-specific inputs (f_flicker, r_warp, c_final) for a sequence."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from .io_common import (
    apply_camera_convention,
    canonical_sequence_ssm_dir,
    list_rgb_frames,
    load_depth_array,
    load_pose_array,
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
    save_r_warp_raw: bool = True
    allow_r_warp_hat_fallback: bool = True
    require_pose_rel_on_fallback: bool = False
    occlusion_tol: float = 0.01
    min_depth: float = 1e-4
    camera_forward_neg_z: bool = False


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
    path = conf_dir / f"{prefix}_{name}_{idx:06d}.npy"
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


def forward_warp_rho(
    rho_prev: np.ndarray,
    depth_prev: np.ndarray,
    T_prev_to_curr: np.ndarray,
    K: np.ndarray,
    occlusion_tol: float,
    min_depth: float,
) -> Tuple[np.ndarray, np.ndarray]:
    H, W = depth_prev.shape
    u, v = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    ones = np.ones_like(u)
    pix = np.stack([u, v, ones], axis=0).reshape(3, -1)
    K_inv = np.linalg.inv(K)
    valid = np.isfinite(depth_prev) & (depth_prev > min_depth)
    z = np.where(valid, depth_prev, 0.0).reshape(-1)
    xyz_prev = (K_inv @ pix) * z.reshape(1, -1)

    R = T_prev_to_curr[:3, :3]
    t = T_prev_to_curr[:3, 3:4]
    xyz_curr = R @ xyz_prev + t
    z_curr = xyz_curr[2]
    valid_z = np.isfinite(z_curr) & (z_curr > min_depth)

    x = xyz_curr[0] / (z_curr + 1e-8)
    y = xyz_curr[1] / (z_curr + 1e-8)
    u_proj = K[0, 0] * x + K[0, 2]
    v_proj = K[1, 1] * y + K[1, 2]

    valid_proj = np.isfinite(u_proj) & np.isfinite(v_proj)
    in_bounds_float = (
        valid_proj & (u_proj >= 0.0) & (u_proj <= (W - 1)) & (v_proj >= 0.0) & (v_proj <= (H - 1))
    )
    u_int = np.full(u_proj.shape, -1, dtype=np.int32)
    v_int = np.full(v_proj.shape, -1, dtype=np.int32)
    if np.any(in_bounds_float):
        u_int[in_bounds_float] = np.round(u_proj[in_bounds_float]).astype(np.int32)
        v_int[in_bounds_float] = np.round(v_proj[in_bounds_float]).astype(np.int32)
    in_bounds_int = (u_int >= 0) & (u_int < W) & (v_int >= 0) & (v_int < H)
    keep = valid.reshape(-1) & valid_z & in_bounds_float & in_bounds_int

    if not np.any(keep):
        return np.zeros_like(rho_prev, dtype=np.float32), np.zeros_like(rho_prev, dtype=np.uint8)

    idx = v_int[keep] * W + u_int[keep]
    z_keep = z_curr[keep]
    rho_keep = rho_prev.reshape(-1)[keep]

    min_z = np.full(H * W, np.inf, dtype=np.float32)
    np.minimum.at(min_z, idx, z_keep)
    visible = z_keep <= (min_z[idx] + occlusion_tol)

    out = np.zeros(H * W, dtype=np.float32)
    np.maximum.at(out, idx[visible], rho_keep[visible])
    mask = np.zeros(H * W, dtype=np.uint8)
    mask[idx[visible]] = 1
    return out.reshape(H, W), mask.reshape(H, W)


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

    out_dir = cfg.out_dir or canonical_sequence_ssm_dir(seq_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    frames = list_frames(rgb_dir)
    n = len(frames)

    K_path = seq_dir / "K.npy"
    poses_path = seq_dir / "poses.npy"
    K = np.load(K_path).astype(np.float32) if K_path.exists() else None
    poses = load_poses(poses_path) if poses_path.exists() else None
    if cfg.compute_r_warp and not cfg.allow_r_warp_hat_fallback and (K is None or poses is None):
        raise FileNotFoundError(
            "compute_r_warp with allow_r_warp_hat_fallback=False requires K.npy and poses.npy."
        )
    if poses is not None and cfg.camera_forward_neg_z:
        poses = apply_camera_convention(poses)

    rho_prev = None
    flicker_scale = resolve_per_frame_scale(
        scale_per_frame=float(cfg.rho_diff_scale),
        scale_per_second=cfg.rho_diff_scale_per_second,
        fps=cfg.input_fps,
        name="rho_diff_scale",
    )
    for idx in range(n):
        rho = load_invdepth(depthpro_dir, cfg.prefix, idx)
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
            if K is not None and poses is not None:
                depth_prev = np.zeros_like(rho_prev, dtype=np.float32)
                valid = rho_prev > 0
                depth_prev[valid] = 1.0 / (rho_prev[valid] + 1e-8)
                T_prev_to_curr = compute_rel(poses[idx - 1], poses[idx])
                rho_warp, warp_mask = forward_warp_rho(
                    rho_prev,
                    depth_prev,
                    T_prev_to_curr,
                    K,
                    occlusion_tol=cfg.occlusion_tol,
                    min_depth=cfg.min_depth,
                )
                r_warp_raw = np.abs(rho - rho_warp)
                r_warp_raw = np.where(warp_mask > 0, r_warp_raw, 0.0)
            else:
                if not cfg.allow_r_warp_hat_fallback:
                    raise FileNotFoundError(
                        "Missing geometry for r_warp computation and "
                        "allow_r_warp_hat_fallback=False."
                    )
                # Pose-estimated inference path: consume MambaPose warp disagreement output.
                r_warp_raw = load_conf(conf_dir, cfg.prefix, "r_warp_hat", idx)
                if cfg.require_pose_rel_on_fallback:
                    pose_rel = load_conf(conf_dir, cfg.prefix, "pose_rel", idx)
                    if pose_rel.reshape(-1).shape[0] != 6:
                        raise ValueError(
                            "pose_rel fallback contract requires 6-DoF vectors; "
                            f"got shape {tuple(pose_rel.shape)} at frame {idx}."
                        )

            if cfg.save_r_warp_raw:
                np.save(
                    out_dir / f"{cfg.prefix}_r_warp_raw_{idx:06d}.npy",
                    r_warp_raw.astype(np.float32),
                )
            c_covis_prev = load_conf(conf_dir, cfg.prefix, "c_covis_sharp", idx - 1)
            if c_covis_prev.shape != r_warp_raw.shape:
                raise ValueError(
                    "r_warp/c_covis_prev shape mismatch at frame "
                    f"{idx}: {r_warp_raw.shape} vs {c_covis_prev.shape}."
                )
            r_warp = r_warp_raw * c_covis_prev
            np.save(out_dir / f"{cfg.prefix}_r_warp_{idx:06d}.npy", r_warp.astype(np.float32))
        elif cfg.compute_r_warp and idx == 0:
            zero = np.zeros_like(rho, dtype=np.float32)
            np.save(out_dir / f"{cfg.prefix}_r_warp_{idx:06d}.npy", zero)
            if cfg.save_r_warp_raw:
                np.save(out_dir / f"{cfg.prefix}_r_warp_raw_{idx:06d}.npy", zero)

        rho_prev = rho

    return out_dir


__all__ = ["PrecomputeSSMInputsConfig", "precompute_sequence"]
