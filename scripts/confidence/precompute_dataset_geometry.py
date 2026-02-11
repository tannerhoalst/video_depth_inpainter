"""Precompute dense correspondence maps (M_prev/M_next) for covisibility."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Precompute M_prev/M_next maps using GT depth + poses + intrinsics."
    )
    targets = p.add_mutually_exclusive_group(required=True)
    targets.add_argument(
        "--depth-dir", type=Path, help="Directory with per-frame GT depth files (npy/npz/png)."
    )
    targets.add_argument(
        "--root",
        "--roots",
        dest="roots",
        type=Path,
        nargs="+",
        help="Prepared dataset root(s) containing per-sequence folders.",
    )
    poses = p.add_mutually_exclusive_group(required=False)
    poses.add_argument(
        "--poses-npz", type=Path, help="NPZ/NPY with shape (N,4,4) camera-to-world (T_wc)."
    )
    poses.add_argument(
        "--poses-txt",
        type=Path,
        help="TXT with one 12/16-number pose per line (row-major 3x4 or 4x4).",
    )
    poses.add_argument(
        "--poses-dir",
        type=Path,
        help="Directory of per-frame pose files (npy/npz/txt, 3x4 or 4x4).",
    )
    p.add_argument(
        "--intrinsics-npy",
        type=Path,
        help="NPY/NPZ containing 3x3 K. If not set, use fx/fy/cx/cy args.",
    )
    p.add_argument("--fx", type=float, help="Focal length fx (pixels).")
    p.add_argument("--fy", type=float, help="Focal length fy (pixels).")
    p.add_argument("--cx", type=float, help="Principal point cx (pixels).")
    p.add_argument("--cy", type=float, help="Principal point cy (pixels).")
    p.add_argument("--out-dir", type=Path, help="Root output directory (maps/ and masks/ inside).")
    p.add_argument("--prefix", default="mono", help="Filename prefix, e.g., mono.")
    p.add_argument(
        "--occlusion-tol", type=float, default=0.0, help="Meters. Allowance for occlusion test."
    )
    p.add_argument(
        "--min-depth", type=float, default=1e-4, help="Clamp invalid/non-positive depth."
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
        poses_list = [pose_from_line(line) for line in lines if line.strip()]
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


def load_intrinsics_file(path: Path) -> np.ndarray:
    if not path.exists():
        raise ValueError(f"Intrinsics file not found: {path}")
    K = np.load(path)
    if isinstance(K, np.lib.npyio.NpzFile):
        K = K[list(K.files)[0]]
    if K.ndim == 3 and K.shape[0] == 1:
        K = K[0]
    if K.shape != (3, 3):
        raise ValueError(f"Expected intrinsics 3x3, got {K.shape} from {path}")
    return K.astype(np.float32)


def load_poses_file(path: Path) -> np.ndarray:
    if not path.exists():
        raise ValueError(f"Poses file not found: {path}")
    if path.suffix.lower() in {".npy", ".npz"}:
        poses = np.load(path)
        if isinstance(poses, np.lib.npyio.NpzFile):
            poses = poses[list(poses.files)[0]]
    else:
        lines = path.read_text().strip().splitlines()
        poses_list = [pose_from_line(line) for line in lines if line.strip()]
        poses = np.stack(poses_list, axis=0)

    poses = poses.astype(np.float32)
    if poses.ndim == 2:
        if poses.shape == (4, 4):
            poses = poses[None, ...]
        elif poses.shape == (3, 4):
            poses = np.vstack([poses, np.array([0, 0, 0, 1], dtype=np.float32)])[None, ...]
    if poses.ndim == 3 and poses.shape[1:] == (3, 4):
        pad = np.array([0, 0, 0, 1], dtype=np.float32).reshape(1, 1, 4)
        pad = np.repeat(pad, poses.shape[0], axis=0)
        poses = np.concatenate([poses, pad], axis=1)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4):
        raise ValueError(f"Poses in {path} have shape {poses.shape}, expected (N,4,4).")
    return poses


# ---------- Geometry ----------


def compute_rel(curr_Twc: np.ndarray, prev_Twc: np.ndarray) -> np.ndarray:
    """Return T_curr_to_prev (maps curr camera coords to prev camera coords)."""
    return np.linalg.inv(prev_Twc) @ curr_Twc


def _pixel_grid(height: int, width: int) -> np.ndarray:
    u, v = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    ones = np.ones_like(u)
    return np.stack([u, v, ones], axis=0).reshape(3, -1)


def _bilinear_sample(
    depth: np.ndarray, u: np.ndarray, v: np.ndarray, min_depth: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample depth at subpixel coords (u, v). Returns sampled depth and valid mask."""
    H, W = depth.shape
    u0 = np.floor(u).astype(np.int32)
    v0 = np.floor(v).astype(np.int32)
    u1 = np.clip(u0 + 1, 0, W - 1)
    v1 = np.clip(v0 + 1, 0, H - 1)
    u0 = np.clip(u0, 0, W - 1)
    v0 = np.clip(v0, 0, H - 1)

    du = u - u0.astype(np.float32)
    dv = v - v0.astype(np.float32)

    w00 = (1.0 - du) * (1.0 - dv)
    w01 = (1.0 - du) * dv
    w10 = du * (1.0 - dv)
    w11 = du * dv

    d00 = depth[v0, u0]
    d01 = depth[v1, u0]
    d10 = depth[v0, u1]
    d11 = depth[v1, u1]

    valid00 = np.isfinite(d00) & (d00 > min_depth)
    valid01 = np.isfinite(d01) & (d01 > min_depth)
    valid10 = np.isfinite(d10) & (d10 > min_depth)
    valid11 = np.isfinite(d11) & (d11 > min_depth)

    wsum = w00 * valid00 + w01 * valid01 + w10 * valid10 + w11 * valid11
    valid = wsum > 0
    wsum = np.where(valid, wsum, 1.0)

    depth_sample = (w00 * d00 + w01 * d01 + w10 * d10 + w11 * d11) / wsum
    depth_sample = depth_sample.astype(np.float32)
    return depth_sample, valid


def compute_m_prev(
    depth_curr: np.ndarray,
    depth_prev: np.ndarray,
    T_curr_to_prev: np.ndarray,
    K: np.ndarray,
    K_inv: np.ndarray,
    min_depth: float,
    occlusion_tol: float,
    pixel_grid: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    H, W = depth_curr.shape
    valid_curr = np.isfinite(depth_curr) & (depth_curr > min_depth)
    z = np.where(valid_curr, depth_curr, 0.0).reshape(-1)
    xyz_curr = (K_inv @ pixel_grid) * z.reshape(1, -1)

    R = T_curr_to_prev[:3, :3]
    t = T_curr_to_prev[:3, 3:4]
    xyz_prev = (R @ xyz_curr) + t

    z_prev = xyz_prev[2]
    valid_z = np.isfinite(z_prev) & (z_prev > min_depth)
    z_safe = np.where(valid_z, z_prev, 1.0)

    x = xyz_prev[0] / z_safe
    y = xyz_prev[1] / z_safe
    u_prev = (K[0, 0] * x + K[0, 2]).reshape(H, W)
    v_prev = (K[1, 1] * y + K[1, 2]).reshape(H, W)

    in_bounds = (u_prev >= 0.0) & (u_prev <= (W - 1)) & (v_prev >= 0.0) & (v_prev <= (H - 1))

    z_prev_img = z_prev.reshape(H, W)
    z_prev_proj = z_prev_img

    sample_depth = np.zeros_like(z_prev_proj, dtype=np.float32)
    sample_valid = np.zeros_like(z_prev_proj, dtype=bool)
    if np.any(in_bounds):
        u_flat = u_prev[in_bounds].reshape(-1)
        v_flat = v_prev[in_bounds].reshape(-1)
        depth_samp, depth_valid = _bilinear_sample(depth_prev, u_flat, v_flat, min_depth)
        sample_depth[in_bounds] = depth_samp
        sample_valid[in_bounds] = depth_valid

    occ_ok = z_prev_proj <= (sample_depth + occlusion_tol)
    vflag = valid_curr & valid_z.reshape(H, W) & in_bounds & sample_valid & occ_ok

    M_prev = np.zeros((H, W, 3), dtype=np.float32)
    M_prev[..., 0] = np.where(vflag, u_prev, -1.0)
    M_prev[..., 1] = np.where(vflag, v_prev, -1.0)
    M_prev[..., 2] = vflag.astype(np.float32)

    return M_prev, vflag.astype(np.uint8)


# ---------- Main ----------


def precompute_geometry(
    *,
    depth_dir: Path,
    poses: np.ndarray,
    K: np.ndarray,
    out_dir: Path,
    prefix: str = "mono",
    occlusion_tol: float = 0.0,
    min_depth: float = 1e-4,
    progress: Optional[tqdm] = None,
    progress_desc: Optional[str] = None,
) -> None:
    depth_files = list_depth_files(depth_dir)

    out_maps = out_dir / "maps"
    out_masks = out_dir / "masks"
    out_maps.mkdir(parents=True, exist_ok=True)
    out_masks.mkdir(parents=True, exist_ok=True)

    K = K.astype(np.float32)
    poses = poses.astype(np.float32)
    K_inv = np.linalg.inv(K).astype(np.float32)

    H, W = load_depth(depth_files[0]).shape
    pixel_grid = _pixel_grid(H, W)

    total = max(0, len(depth_files))
    if progress is None:
        desc = progress_desc or f"{depth_dir.parent.name}"
        progress = tqdm(
            total=total,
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
        owns_progress = False

    try:
        for i in range(len(depth_files)):
            depth_curr = load_depth(depth_files[i]).astype(np.float32)
            if depth_curr.shape != (H, W):
                raise ValueError("All depth frames must have the same resolution.")

            if i == 0:
                M_prev = np.zeros((H, W, 3), dtype=np.float32)
                M_prev[..., 0] = -1.0
                M_prev[..., 1] = -1.0
                vflag_prev = np.zeros((H, W), dtype=np.uint8)
            else:
                depth_prev = load_depth(depth_files[i - 1]).astype(np.float32)
                if depth_prev.shape != (H, W):
                    raise ValueError("All depth frames must have the same resolution.")
                T_curr_to_prev = compute_rel(poses[i], poses[i - 1])
                M_prev, vflag_prev = compute_m_prev(
                    depth_curr,
                    depth_prev,
                    T_curr_to_prev,
                    K,
                    K_inv,
                    min_depth=min_depth,
                    occlusion_tol=occlusion_tol,
                    pixel_grid=pixel_grid,
                )

            if i == len(depth_files) - 1:
                M_next = np.zeros((H, W, 3), dtype=np.float32)
                M_next[..., 0] = -1.0
                M_next[..., 1] = -1.0
                vflag_next = np.zeros((H, W), dtype=np.uint8)
            else:
                depth_next = load_depth(depth_files[i + 1]).astype(np.float32)
                if depth_next.shape != (H, W):
                    raise ValueError("All depth frames must have the same resolution.")
                T_curr_to_next = compute_rel(poses[i], poses[i + 1])
                M_next, vflag_next = compute_m_prev(
                    depth_curr,
                    depth_next,
                    T_curr_to_next,
                    K,
                    K_inv,
                    min_depth=min_depth,
                    occlusion_tol=occlusion_tol,
                    pixel_grid=pixel_grid,
                )

            np.save(out_maps / f"{prefix}_M_prev_{i:06d}.npy", M_prev)
            np.save(out_masks / f"{prefix}_m_covis_prev_{i:06d}.npy", vflag_prev)
            np.save(out_maps / f"{prefix}_M_next_{i:06d}.npy", M_next)
            np.save(out_masks / f"{prefix}_m_covis_next_{i:06d}.npy", vflag_next)
            if progress is not None:
                progress.update(1)
    finally:
        if owns_progress:
            if progress is not None:
                progress.close()


def main() -> None:
    args = parse_args()
    if args.depth_dir:
        if args.roots:
            raise SystemExit("Use either --depth-dir or --root/--roots, not both.")
        if args.out_dir is None:
            raise SystemExit("--out-dir is required when using --depth-dir.")
        depth_files = list_depth_files(args.depth_dir)
        K = load_intrinsics(args)
        poses = load_poses(args, n=len(depth_files))
        if poses is None:
            raise SystemExit("Poses are required to compute correspondence maps.")

        precompute_geometry(
            depth_dir=args.depth_dir,
            poses=poses,
            K=K,
            out_dir=args.out_dir,
            prefix=args.prefix,
            occlusion_tol=float(args.occlusion_tol),
            min_depth=float(args.min_depth),
        )
        return

    if args.out_dir is not None:
        raise SystemExit(
            "When using --root/--roots, outputs are written to each sequence's geometry/ "
            "directory; --out-dir is only valid with --depth-dir."
        )
    disallowed = [
        args.poses_npz,
        args.poses_txt,
        args.poses_dir,
        args.intrinsics_npy,
        args.fx,
        args.fy,
        args.cx,
        args.cy,
    ]
    if any(v is not None for v in disallowed):
        raise SystemExit(
            "When using --root/--roots, poses/intrinsics are loaded "
            "per sequence (K.npy, poses.npy)."
        )

    failures: List[Tuple[str, str]] = []
    total_sequences = 0
    roots = [Path(r) for r in args.roots]

    for root in roots:
        if not root.exists():
            failures.append((str(root), f"Root not found: {root}"))
            print(f"[error] Root not found: {root}")
            continue
        if (root / "image").is_dir():
            seq_dirs = [root]
        else:
            seq_dirs = [p for p in sorted(root.iterdir()) if p.is_dir() and (p / "image").is_dir()]
        if not seq_dirs:
            failures.append((str(root), f"No sequence dirs with image/ under {root}"))
            print(f"[error] No sequence dirs with image/ under {root}")
            continue

        seq_iter = tqdm(
            seq_dirs, desc=str(root), unit="seq", position=0, leave=True, dynamic_ncols=True
        )
        for seq_dir in seq_iter:
            seq_progress = tqdm(
                total=0,
                desc=seq_dir.name,
                unit="frame",
                position=1,
                leave=False,
                dynamic_ncols=True,
            )
            try:
                depth_dir = seq_dir / "depth"
                poses_path = seq_dir / "poses.npy"
                intr_path = seq_dir / "K.npy"
                out_dir = seq_dir / "geometry"

                missing = []
                if not depth_dir.exists():
                    missing.append(str(depth_dir))
                if not poses_path.exists():
                    missing.append(str(poses_path))
                if not intr_path.exists():
                    missing.append(str(intr_path))
                if missing:
                    failures.append((str(seq_dir), f"Missing: {', '.join(missing)}"))
                    print(f"[error] {seq_dir}: missing {', '.join(missing)}")
                    continue
                total_sequences += 1

                depth_files = list_depth_files(depth_dir)
                K = load_intrinsics_file(intr_path)
                poses = load_poses_file(poses_path)
                if poses.shape[0] < len(depth_files):
                    raise ValueError(
                        f"Poses count {poses.shape[0]} < depth frames {len(depth_files)}"
                    )

                precompute_geometry(
                    depth_dir=depth_dir,
                    poses=poses,
                    K=K,
                    out_dir=out_dir,
                    prefix=args.prefix,
                    occlusion_tol=float(args.occlusion_tol),
                    min_depth=float(args.min_depth),
                    progress=seq_progress,
                    progress_desc=f"{seq_dir.name}: geometry",
                )
            except Exception as exc:  # noqa: BLE001
                failures.append((str(seq_dir), repr(exc)))
                print(f"[error] {seq_dir}: {exc}")
            finally:
                seq_progress.close()

    if failures:
        print(f"Finished with {len(failures)} failures (showing up to 20):")
        for name, err in failures[:20]:
            print(f"  - {name}: {err}")
        raise SystemExit(1)

    print(f"Finished preprocessing {total_sequences} sequences under {len(roots)} root(s)")


if __name__ == "__main__":
    main()
