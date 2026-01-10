"""Precompute covisibility masks m_covis for a frame sequence using GT depth and poses.

Outputs (per docs):
- masks/<prefix>_m_covis_prev_XXXXXX.npy : covisible pixels in frame t when warping from t-1 → t.
- optionally masks/<prefix>_m_covis_next_XXXXXX.npy : covisible pixels in frame t when warping from t+1 → t.
- vis/<prefix>_vis_disc_prev_XXXXXX.npy : visibility discontinuity mask from z-buffer (if enabled).
- vis/<prefix>_vis_disc_next_XXXXXX.npy : same for t+1 → t (if enabled).
"""

import argparse
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Precompute covisibility masks using GT depth + poses + intrinsics.")
    p.add_argument("--depth-dir", type=Path, required=True, help="Directory with per-frame GT depth files (npy/npz/png).")
    poses = p.add_mutually_exclusive_group(required=True)
    poses.add_argument("--poses-npz", type=Path, help="NPZ/NPY with shape (N,4,4) camera-to-world (T_wc).")
    poses.add_argument("--poses-txt", type=Path, help="TXT with one 12/16-number pose per line (row-major 3x4 or 4x4).")
    poses.add_argument("--poses-dir", type=Path, help="Directory of per-frame pose files (npy/npz/txt, 3x4 or 4x4).")
    p.add_argument("--intrinsics-npy", type=Path, help="NPY/NPZ containing 3x3 K. If not set, use fx/fy/cx/cy args.")
    p.add_argument("--fx", type=float, help="Focal length fx (pixels).")
    p.add_argument("--fy", type=float, help="Focal length fy (pixels).")
    p.add_argument("--cx", type=float, help="Principal point cx (pixels).")
    p.add_argument("--cy", type=float, help="Principal point cy (pixels).")
    p.add_argument("--out-dir", type=Path, required=True, help="Root output directory (masks/ will be created inside).")
    p.add_argument("--prefix", default="mono", help="Filename prefix, e.g., mono.")
    p.add_argument("--also-next", action="store_true", help="Also compute m_covis_next (t → t+1).")
    p.add_argument(
        "--no-vis-discontinuity",
        action="store_true",
        help="Disable saving visibility discontinuity masks.",
    )
    p.add_argument("--occlusion-tol", type=float, default=0.01, help="Meters. Allowance for z-buffer test (default 1 cm).")
    p.add_argument("--min-depth", type=float, default=1e-4, help="Clamp invalid/non-positive depth.")
    p.add_argument(
        "--hypersim-convention",
        action="store_true",
        help="Apply Hypersim conventions: camera +Z backward/+Y up and Euclidean depth.",
    )
    p.add_argument(
        "--camera-forward-neg-z",
        action="store_true",
        help="Convert camera coords from +Z backward/+Y up to +Z forward/+Y down.",
    )
    p.add_argument(
        "--depth-is-euclidean",
        action="store_true",
        help="Treat depth as Euclidean range and convert to planar z using intrinsics.",
    )
    return p.parse_args()


# ---------- IO helpers ----------


def list_depth_files(depth_dir: Path) -> List[Path]:
    exts = {".npy", ".npz", ".png"}
    files = [p for p in depth_dir.iterdir() if p.suffix.lower() in exts]
    files = sorted(files)
    if not files:
        raise ValueError(f"No depth files found in {depth_dir}")
    return files


def load_depth(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        return np.load(path).astype(np.float32)
    if path.suffix.lower() == ".npz":
        with np.load(path) as data:
            return data[list(data.files)[0]].astype(np.float32)
    # png
    import imageio.v2 as imageio  # lazy import

    arr = imageio.imread(path)
    return arr.astype(np.float32)


def load_intrinsics(args: argparse.Namespace) -> np.ndarray:
    if args.intrinsics_npy:
        K = np.load(args.intrinsics_npy)
        if K.shape == (3, 3):
            return K.astype(np.float32)
        raise ValueError(f"Expected intrinsics 3x3, got {K.shape}")
    required = [args.fx, args.fy, args.cx, args.cy]
    if any(v is None for v in required):
        raise ValueError("Must provide --intrinsics-npy or fx/fy/cx/cy.")
    K = np.array([[args.fx, 0, args.cx], [0, args.fy, args.cy], [0, 0, 1]], dtype=np.float32)
    return K


def load_poses(args: argparse.Namespace, n: int) -> Optional[np.ndarray]:
    """Return poses as (N,4,4) T_wc (camera to world)."""
    if args.poses_npz:
        poses = np.load(args.poses_npz)
        if isinstance(poses, np.lib.npyio.NpzFile):
            poses = poses[list(poses.files)[0]]
        poses = poses.astype(np.float32)
    elif args.poses_txt:
        lines = Path(args.poses_txt).read_text().strip().splitlines()
        poses_list = [pose_from_line(l) for l in lines if l.strip()]
        poses = np.stack(poses_list, axis=0)
    elif args.poses_dir:
        files = sorted(args.poses_dir.iterdir())
        poses_list = [pose_from_file(p) for p in files]
        poses = np.stack(poses_list, axis=0)
    else:
        return None

    if poses.shape[0] < n:
        raise ValueError(f"Poses count {poses.shape[0]} < depth frames {n}")
    return poses


def pose_from_line(line: str) -> np.ndarray:
    vals = [float(x) for x in line.strip().split()]
    if len(vals) == 16:
        M = np.array(vals, dtype=np.float32).reshape(4, 4)
    elif len(vals) == 12:
        M = np.array(vals, dtype=np.float32).reshape(3, 4)
        M = np.vstack([M, np.array([0, 0, 0, 1], dtype=np.float32)])
    else:
        raise ValueError(f"Unsupported pose line with {len(vals)} numbers. Expect 12 or 16.")
    return M


def pose_from_file(path: Path) -> np.ndarray:
    if path.suffix.lower() in {".npy", ".npz"}:
        M = np.load(path)
        if isinstance(M, np.lib.npyio.NpzFile):
            M = M[list(M.files)[0]]
    else:
        text = path.read_text().strip()
        M = pose_from_line(text)
    if M.shape == (3, 4):
        M = np.vstack([M, np.array([0, 0, 0, 1], dtype=np.float32)])
    if M.shape != (4, 4):
        raise ValueError(f"Pose file {path} has shape {M.shape}, expected 4x4")
    return M.astype(np.float32)


# ---------- Geometry ----------


def _camera_to_cv_transform() -> np.ndarray:
    """Return 4x4 transform mapping camera coords (+Z back, +Y up) to CV (+Z forward, +Y down)."""
    T = np.eye(4, dtype=np.float32)
    T[1, 1] = -1.0
    T[2, 2] = -1.0
    return T


def _apply_camera_convention(poses: np.ndarray) -> np.ndarray:
    """Convert camera-to-world poses from OpenGL-style camera axes to CV axes."""
    T_cam = _camera_to_cv_transform()
    return poses @ T_cam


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


def compute_rel(prev_Twc: np.ndarray, curr_Twc: np.ndarray) -> np.ndarray:
    """Return T_prev_to_curr (maps prev camera coords to curr camera coords)."""
    return np.linalg.inv(curr_Twc) @ prev_Twc


def backproject(depth: np.ndarray, K_inv: np.ndarray, min_depth: float) -> Tuple[np.ndarray, np.ndarray]:
    H, W = depth.shape
    u, v = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    valid = np.isfinite(depth) & (depth > min_depth)
    z = np.where(valid, depth, np.nan).astype(np.float32)
    ones = np.ones_like(z)
    pixels = np.stack([u, v, ones], axis=0).reshape(3, -1)  # 3xN
    xyz = (K_inv @ pixels) * z.reshape(1, -1)
    return xyz, valid  # 3xN, HxW


def project_and_mask(
    xyz_prev: np.ndarray,
    T_prev_to_curr: np.ndarray,
    depth_curr: np.ndarray,
    K: np.ndarray,
    occlusion_tol: float,
    return_vis: bool = False,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    H, W = depth_curr.shape
    R = T_prev_to_curr[:3, :3]
    t = T_prev_to_curr[:3, 3:4]

    xyz_curr = (R @ xyz_prev) + t  # 3xN
    z = xyz_curr[2]
    valid_z = np.isfinite(z) & (z > 0)
    if not np.any(valid_z):
        vis = np.zeros((H, W), dtype=np.uint8) if return_vis else None
        return np.zeros((H, W), dtype=np.uint8), vis

    z_valid = z[valid_z]
    x = xyz_curr[0, valid_z] / (z_valid + 1e-8)
    y = xyz_curr[1, valid_z] / (z_valid + 1e-8)
    u = K[0, 0] * x + K[0, 2]
    v = K[1, 1] * y + K[1, 2]

    finite = np.isfinite(u) & np.isfinite(v)
    if not np.any(finite):
        vis = np.zeros((H, W), dtype=np.uint8) if return_vis else None
        return np.zeros((H, W), dtype=np.uint8), vis

    u = u[finite]
    v = v[finite]
    z_valid = z_valid[finite]

    in_bounds_float = (u >= 0.0) & (u <= (W - 1)) & (v >= 0.0) & (v <= (H - 1))
    if not np.any(in_bounds_float):
        vis = np.zeros((H, W), dtype=np.uint8) if return_vis else None
        return np.zeros((H, W), dtype=np.uint8), vis

    u_round = np.round(u[in_bounds_float]).astype(np.int32)
    v_round = np.round(v[in_bounds_float]).astype(np.int32)
    z_keep = z_valid[in_bounds_float]

    in_bounds_int = (u_round >= 0) & (u_round < W) & (v_round >= 0) & (v_round < H)
    if not np.any(in_bounds_int):
        vis = np.zeros((H, W), dtype=np.uint8) if return_vis else None
        return np.zeros((H, W), dtype=np.uint8), vis

    u_int = u_round[in_bounds_int]
    v_int = v_round[in_bounds_int]
    z_keep = z_keep[in_bounds_int]

    flat_idx = v_int * W + u_int
    depth_curr_flat = depth_curr.reshape(-1)

    # z-buffer: keep nearest along each pixel
    min_z = np.full_like(depth_curr_flat, np.inf)
    np.minimum.at(min_z, flat_idx, z_keep)
    visible = z_keep <= (min_z[flat_idx] + occlusion_tol)

    mask_flat = np.zeros_like(depth_curr_flat, dtype=np.uint8)
    mask_flat[flat_idx[visible]] = 1
    vis_disc = None
    if return_vis:
        if flat_idx.size > 0:
            hit_count = np.zeros_like(depth_curr_flat, dtype=np.int32)
            np.add.at(hit_count, flat_idx, 1)
            vis_count = np.zeros_like(depth_curr_flat, dtype=np.int32)
            np.add.at(vis_count, flat_idx[visible], 1)
            vis_disc = (hit_count > vis_count).astype(np.uint8)
        else:
            vis_disc = np.zeros_like(depth_curr_flat, dtype=np.uint8)
    return mask_flat.reshape(H, W), vis_disc.reshape(H, W) if vis_disc is not None else None


def compute_covisibility(
    depth_prev: np.ndarray,
    depth_curr: np.ndarray,
    T_prev_to_curr: np.ndarray,
    K: np.ndarray,
    min_depth: float,
    occlusion_tol: float,
    K_inv: Optional[np.ndarray] = None,
    return_vis: bool = False,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    if K_inv is None:
        K_inv = np.linalg.inv(K)
    xyz_prev, _ = backproject(depth_prev, K_inv, min_depth)
    mask, vis_disc = project_and_mask(
        xyz_prev,
        T_prev_to_curr,
        depth_curr,
        K,
        occlusion_tol,
        return_vis=return_vis,
    )
    valid_curr = np.isfinite(depth_curr) & (depth_curr > min_depth)
    if not np.any(valid_curr):
        vis = np.zeros_like(mask, dtype=np.uint8) if return_vis else None
        return np.zeros_like(mask, dtype=np.uint8), vis
    mask = (mask * valid_curr.astype(np.uint8)).astype(np.uint8)
    if vis_disc is not None:
        vis_disc = (vis_disc * valid_curr.astype(np.uint8)).astype(np.uint8)
    return (mask, vis_disc) if return_vis else (mask, None)


# ---------- Main ----------


def precompute_geometry(
    *,
    depth_dir: Path,
    poses: np.ndarray,
    K: np.ndarray,
    out_dir: Path,
    prefix: str = "mono",
    also_next: bool = False,
    occlusion_tol: float = 0.01,
    min_depth: float = 1e-4,
    hypersim_convention: bool = False,
    camera_forward_neg_z: bool = False,
    depth_is_euclidean: bool = False,
    save_vis: bool = True,
    progress: Optional[tqdm] = None,
    progress_desc: Optional[str] = None,
) -> None:
    depth_files = list_depth_files(depth_dir)

    out_masks = out_dir / "masks"
    out_masks.mkdir(parents=True, exist_ok=True)
    out_vis = None
    if save_vis:
        out_vis = out_dir / "vis"
        out_vis.mkdir(parents=True, exist_ok=True)

    K = K.astype(np.float32)
    poses = poses.astype(np.float32)
    K_inv = np.linalg.inv(K).astype(np.float32)

    camera_forward_neg_z = bool(camera_forward_neg_z or hypersim_convention)
    depth_is_euclidean = bool(depth_is_euclidean or hypersim_convention)

    if camera_forward_neg_z:
        poses = _apply_camera_convention(poses)

    ray_norm = None
    total = max(0, len(depth_files) - 1)

    if progress is None:
        desc = progress_desc or f"{depth_dir.parent.name}"
        frame_iter = tqdm(
            range(1, len(depth_files)),
            desc=desc,
            unit="frame",
            position=0,
            leave=False,
            dynamic_ncols=True,
        )
        owns_progress = True
    else:
        if progress_desc:
            progress.set_description(progress_desc)
        progress.reset(total=total)
        frame_iter = range(1, len(depth_files))
        owns_progress = False

    try:
        for i in frame_iter:
            depth_prev = load_depth(depth_files[i - 1]).astype(np.float32)
            depth_curr = load_depth(depth_files[i]).astype(np.float32)
            if depth_is_euclidean:
                if ray_norm is None or ray_norm.shape != depth_prev.shape:
                    ray_norm = _ray_norm_map(K_inv, depth_prev.shape[0], depth_prev.shape[1])
                depth_prev = _euclidean_to_planar(depth_prev, ray_norm, min_depth)
                if ray_norm.shape != depth_curr.shape:
                    ray_norm = _ray_norm_map(K_inv, depth_curr.shape[0], depth_curr.shape[1])
                depth_curr = _euclidean_to_planar(depth_curr, ray_norm, min_depth)
            T_prev_to_curr = compute_rel(poses[i - 1], poses[i])

            m_prev, vis_prev = compute_covisibility(
                depth_prev,
                depth_curr,
                T_prev_to_curr,
                K,
                min_depth=min_depth,
                occlusion_tol=occlusion_tol,
                K_inv=K_inv,
                return_vis=save_vis,
            )
            np.save(out_masks / f"{prefix}_m_covis_prev_{i:06d}.npy", m_prev)
            if save_vis and out_vis is not None and vis_prev is not None:
                np.save(out_vis / f"{prefix}_vis_disc_prev_{i:06d}.npy", vis_prev)

            if also_next and i < len(depth_files) - 1:
                T_next_to_curr = compute_rel(poses[i + 1], poses[i])
                depth_next = load_depth(depth_files[i + 1]).astype(np.float32)
                if depth_is_euclidean:
                    if ray_norm is None or ray_norm.shape != depth_next.shape:
                        ray_norm = _ray_norm_map(K_inv, depth_next.shape[0], depth_next.shape[1])
                    depth_next = _euclidean_to_planar(depth_next, ray_norm, min_depth)
                m_next, vis_next = compute_covisibility(
                    depth_next,
                    depth_curr,
                    T_next_to_curr,
                    K,
                    min_depth=min_depth,
                    occlusion_tol=occlusion_tol,
                    K_inv=K_inv,
                    return_vis=save_vis,
                )
                np.save(out_masks / f"{prefix}_m_covis_next_{i:06d}.npy", m_next)
                if save_vis and out_vis is not None and vis_next is not None:
                    np.save(out_vis / f"{prefix}_vis_disc_next_{i:06d}.npy", vis_next)
            if progress is not None:
                progress.update(1)
    finally:
        if owns_progress:
            frame_iter.close()


def main() -> None:
    args = parse_args()
    depth_files = list_depth_files(args.depth_dir)
    K = load_intrinsics(args)
    poses = load_poses(args, n=len(depth_files))
    if poses is None:
        raise SystemExit("Poses are required to compute covisibility masks.")

    precompute_geometry(
        depth_dir=args.depth_dir,
        poses=poses,
        K=K,
        out_dir=args.out_dir,
        prefix=args.prefix,
        also_next=bool(args.also_next),
        occlusion_tol=float(args.occlusion_tol),
        min_depth=float(args.min_depth),
        hypersim_convention=bool(args.hypersim_convention),
        camera_forward_neg_z=bool(args.camera_forward_neg_z),
        depth_is_euclidean=bool(args.depth_is_euclidean),
        save_vis=not args.no_vis_discontinuity,
    )


if __name__ == "__main__":
    main()
