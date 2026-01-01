"""Precompute SSM-specific inputs (f_flicker, r_warp, c_final) for a sequence."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Precompute SSM inputs for one prepared sequence.")
    p.add_argument("--seq-dir", type=Path, required=True)
    p.add_argument("--prefix", default="mono")
    p.add_argument("--confidence-subdir", default="labels", help="Subdir under confidence/ with c_depth/c_covis/e_u.")
    p.add_argument("--out-dir", type=Path, help="Output dir (default: <seq>/ssm).")
    p.add_argument("--rho-diff-scale", type=float, default=0.1)
    p.add_argument("--compute-r-warp", action="store_true")
    p.add_argument("--compute-f-flicker", action="store_true")
    p.add_argument("--compute-c-final", action="store_true")
    p.add_argument(
        "--save-r-warp-raw",
        action="store_true",
        help="Also save unweighted r_warp_raw (before covis weighting).",
    )
    p.add_argument("--occlusion-tol", type=float, default=0.01)
    p.add_argument("--min-depth", type=float, default=1e-4)
    return p.parse_args()


def list_frames(rgb_dir: Path) -> List[Path]:
    exts = {".png", ".jpg", ".jpeg"}
    files = sorted([p for p in rgb_dir.iterdir() if p.suffix.lower() in exts])
    if not files:
        raise ValueError(f"No RGB frames found in {rgb_dir}")
    return files


def load_depth(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        return np.load(path).astype(np.float32)
    if path.suffix.lower() == ".npz":
        with np.load(path) as data:
            return data[list(data.files)[0]].astype(np.float32)
    import imageio.v2 as imageio

    return imageio.imread(path).astype(np.float32)


def load_invdepth(depthpro_dir: Path, prefix: str, idx: int) -> np.ndarray:
    inv_path = depthpro_dir / "invdepth" / f"{prefix}_invdepth_{idx:06d}.npy"
    if inv_path.exists():
        return np.load(inv_path).astype(np.float32)
    depth_path = depthpro_dir / f"{prefix}_depth_{idx:06d}.npy"
    if not depth_path.exists():
        raise FileNotFoundError(f"Missing depth at {depth_path}")
    depth = load_depth(depth_path)
    inv = np.zeros_like(depth, dtype=np.float32)
    valid = np.isfinite(depth) & (depth > 0)
    inv[valid] = 1.0 / (depth[valid] + 1e-8)
    return inv


def load_conf(conf_dir: Path, prefix: str, name: str, idx: int) -> np.ndarray:
    path = conf_dir / f"{prefix}_{name}_{idx:06d}.npy"
    if not path.exists():
        raise FileNotFoundError(f"Missing confidence map {name} at {path}")
    return np.load(path).astype(np.float32)


def load_poses(path: Path) -> np.ndarray:
    poses = np.load(path)
    if isinstance(poses, np.lib.npyio.NpzFile):
        poses = poses[list(poses.files)[0]]
    poses = poses.astype(np.float32)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4):
        raise ValueError(f"Expected poses (N,4,4), got {poses.shape}")
    return poses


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

    in_bounds_float = (u_proj >= 0.0) & (u_proj <= (W - 1)) & (v_proj >= 0.0) & (v_proj <= (H - 1))
    u_int = np.round(u_proj).astype(np.int32)
    v_int = np.round(v_proj).astype(np.int32)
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


def main() -> None:
    args = parse_args()
    seq_dir = args.seq_dir
    rgb_dir = seq_dir / "image"
    depthpro_dir = seq_dir / "depthpro"
    conf_dir = seq_dir / "confidence" / args.confidence_subdir
    if not rgb_dir.exists():
        raise SystemExit(f"Missing {rgb_dir}")
    if not depthpro_dir.exists():
        raise SystemExit(f"Missing {depthpro_dir}")
    if not conf_dir.exists():
        raise SystemExit(f"Missing {conf_dir}")

    out_dir = args.out_dir or (seq_dir / "ssm")
    out_dir.mkdir(parents=True, exist_ok=True)

    frames = list_frames(rgb_dir)
    n = len(frames)

    K_path = seq_dir / "K.npy"
    poses_path = seq_dir / "poses.npy"
    K = np.load(K_path).astype(np.float32) if K_path.exists() else None
    poses = load_poses(poses_path) if poses_path.exists() else None

    rho_prev = None
    for idx in range(n):
        rho = load_invdepth(depthpro_dir, args.prefix, idx)
        if args.compute_f_flicker:
            c_covis = load_conf(conf_dir, args.prefix, "c_covis", idx)
            if rho_prev is None:
                flicker = np.zeros_like(rho, dtype=np.float32)
            else:
                diff = np.abs(rho - rho_prev)
                flicker = np.clip(diff / max(args.rho_diff_scale, 1e-6), 0.0, 1.0)
                flicker = flicker * c_covis
            np.save(out_dir / f"{args.prefix}_f_flicker_{idx:06d}.npy", flicker.astype(np.float32))

        if args.compute_c_final:
            c_depth = load_conf(conf_dir, args.prefix, "c_depth", idx)
            c_covis = load_conf(conf_dir, args.prefix, "c_covis", idx)
            c_final = c_depth * c_covis
            np.save(out_dir / f"{args.prefix}_c_final_{idx:06d}.npy", c_final.astype(np.float32))

        if args.compute_r_warp and idx > 0:
            if K is None or poses is None:
                raise SystemExit("r_warp requires K.npy and poses.npy.")
            depth_prev = np.zeros_like(rho_prev, dtype=np.float32)
            valid = rho_prev > 0
            depth_prev[valid] = 1.0 / (rho_prev[valid] + 1e-8)
            T_prev_to_curr = compute_rel(poses[idx - 1], poses[idx])
            rho_warp, warp_mask = forward_warp_rho(
                rho_prev,
                depth_prev,
                T_prev_to_curr,
                K,
                occlusion_tol=args.occlusion_tol,
                min_depth=args.min_depth,
            )
            r_warp = np.abs(rho - rho_warp)
            r_warp = np.where(warp_mask > 0, r_warp, 0.0)
            if args.save_r_warp_raw:
                np.save(out_dir / f"{args.prefix}_r_warp_raw_{idx:06d}.npy", r_warp.astype(np.float32))
            c_covis_prev = load_conf(conf_dir, args.prefix, "c_covis", idx - 1)
            r_warp = r_warp * c_covis_prev
            np.save(out_dir / f"{args.prefix}_r_warp_{idx:06d}.npy", r_warp.astype(np.float32))
        elif args.compute_r_warp and idx == 0:
            np.save(out_dir / f"{args.prefix}_r_warp_{idx:06d}.npy", np.zeros_like(rho, dtype=np.float32))

        rho_prev = rho

    print(f"Saved SSM inputs to {out_dir}")


if __name__ == "__main__":
    main()
