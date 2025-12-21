"""Prepare TartanAir-V2 sequences into a simple frame sequence layout.

TartanAir-V2 is organized as:
  <root>/<env>/{Easy,Hard}/P000/...

Each trajectory typically contains:
  image_left/ , image_right/         (may include multiple cameras like lcam_front)
  depth_left/ , depth_right/
  pose_left.txt , pose_right.txt     (tx ty tz qx qy qz qw per line)

This script extracts a single camera stream into the same "prepared sequence" layout
used by ConfidenceNet tooling in this repo:

  <out-root>/<env>_<difficulty>_<traj>_<camera>/
    image_left/000000.png ...
    depth_left/000000.npy ...
    (optional) image_right/000000.png ...
    (optional) depth_right/000000.npy ...
    K.npy
    poses.npy
    baseline.txt

Notes:
- Intrinsics are not standardized across all TartanAir distributions. This script
  looks for common intrinsics files; if none are found you can pass --fx/--fy/--cx/--cy.
- Pose quaternions are assumed to represent camera orientation in world coordinates
  (R_wc), producing camera-to-world T_wc.
"""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import math
import os
import re
import shutil
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image


_TRAJ_RE = re.compile(r"^P\\d{3}$")
_IMG_EXTS = {".png", ".jpg", ".jpeg"}
_DEPTH_EXTS = {".npy", ".npz", ".png"}


def _resolve_difficulty_dir(env_dir: Path, diff: str) -> Optional[Path]:
    diff_lower = diff.lower()
    candidates = {diff_lower}
    if diff_lower.startswith("data_"):
        candidates.add(diff_lower[len("data_") :])
    else:
        candidates.add(f"data_{diff_lower}")
    for child in env_dir.iterdir():
        if child.is_dir() and child.name.lower() in candidates:
            return child
    return None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare TartanAir-V2 sequences into image_left/depth_left layout.")
    p.add_argument("--tartanair-root", type=Path, required=True)
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--difficulties", type=str, default="Easy,Hard", help="Comma list (default: Easy,Hard).")
    p.add_argument("--envs", type=str, default="*", help="Glob pattern for environment folders (default: *).")
    p.add_argument("--trajs", type=str, default="P*", help="Glob pattern for trajectories (default: P*).")
    p.add_argument("--camera", type=str, default="lcam_front", help="Camera stream name (default: lcam_front).")
    p.add_argument("--baseline", type=float, default=0.25, help="Stereo baseline meters (default: 0.25).")
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--max-frames", type=int)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--fail-fast", action="store_true")
    p.add_argument("--include-right", action="store_true", help="Also prepare right RGB/depth if present.")
    p.add_argument(
        "--mode",
        choices=["symlink", "hardlink", "copy"],
        default="symlink",
        help="How to materialize RGB/depth files (default: symlink).",
    )

    intr = p.add_mutually_exclusive_group()
    intr.add_argument("--intrinsics-npy", type=Path, help="Explicit 3x3 K to use for all outputs.")
    intr.add_argument("--fx", type=float, help="Override fx (pixels), requires fy/cx/cy.")
    p.add_argument("--fy", type=float)
    p.add_argument("--cx", type=float)
    p.add_argument("--cy", type=float)
    p.add_argument(
        "--fov-x-deg",
        type=float,
        help="If no intrinsics found and fx/fy/cx/cy not provided, infer K from this HFOV and image size.",
    )
    return p.parse_args()


def _safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s)


def _numeric_sort_key(path: Path) -> Tuple[int, str]:
    m = re.search(r"(\\d+)", path.stem)
    if m:
        return int(m.group(1)), path.name
    return 10**18, path.name


def _list_files(dir_path: Path, exts: set[str]) -> List[Path]:
    if not dir_path.exists():
        return []
    files = [p for p in dir_path.iterdir() if p.is_file() and p.suffix.lower() in exts]
    return sorted(files, key=_numeric_sort_key)


def _find_stream(
    traj_dir: Path,
    side: str,
    camera: str,
    exts: set[str],
) -> Tuple[Path, List[Path]]:
    # caller passes full folder name e.g. image_left/depth_left; so just use side directly
    base = traj_dir / side
    if not base.exists():
        # TartanAir V2 layout uses image_lcam_front / depth_lcam_front per camera
        v2_base = traj_dir / f"{side.split('_')[0]}_{camera}"
        if v2_base.exists():
            base = v2_base
    if not base.exists():
        raise FileNotFoundError(f"Missing {side} in {traj_dir}")

    # 1) subdir named camera
    cam_dir = base / camera
    if cam_dir.exists() and cam_dir.is_dir():
        files = _list_files(cam_dir, exts)
        if files:
            return cam_dir, files

    # 2) files directly under base, filter by camera substring if any match
    files = _list_files(base, exts)
    camera_matches = [p for p in files if camera in p.name]
    if camera_matches:
        return base, camera_matches
    if files:
        return base, files

    # 3) fallback: pick first subdir that has files
    for sub in sorted([p for p in base.iterdir() if p.is_dir()]):
        sub_files = _list_files(sub, exts)
        if sub_files:
            return sub, sub_files

    raise FileNotFoundError(f"No {side} files found for camera={camera} in {base}")


def _read_pose_txt(path: Path) -> np.ndarray:
    lines = path.read_text().strip().splitlines()
    rows: List[List[float]] = []
    for ln in lines:
        ln = ln.strip()
        if not ln:
            continue
        vals = [float(x) for x in ln.split()]
        if len(vals) != 7:
            raise ValueError(f"Expected 7 vals per pose line (tx ty tz qx qy qz qw), got {len(vals)} in {path}")
        rows.append(vals)
    return np.array(rows, dtype=np.float32)


def _quat_to_R(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    # normalize
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n <= 0:
        return np.eye(3, dtype=np.float32)
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz
    R = np.array(
        [
            [1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)],
            [2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)],
            [2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)],
        ],
        dtype=np.float32,
    )
    return R


def _poses_from_pose_txt(pose_txt: Path) -> np.ndarray:
    arr = _read_pose_txt(pose_txt)  # Nx7
    N = arr.shape[0]
    out = np.zeros((N, 4, 4), dtype=np.float32)
    out[:, 3, 3] = 1.0
    for i in range(N):
        tx, ty, tz, qx, qy, qz, qw = [float(v) for v in arr[i]]
        out[i, :3, :3] = _quat_to_R(qx, qy, qz, qw)
        out[i, :3, 3] = np.array([tx, ty, tz], dtype=np.float32)
    return out


def _find_pose_file(traj_dir: Path, side: str) -> Optional[Path]:
    cand = traj_dir / f"pose_{side}.txt"
    if cand.exists():
        return cand
    # sometimes nested under pose_left/pose_left.txt
    cand2 = traj_dir / f"pose_{side}" / f"pose_{side}.txt"
    if cand2.exists():
        return cand2
    return None


def _load_intrinsics_from_txt(path: Path) -> np.ndarray:
    text = path.read_text().strip().replace(",", " ")
    parts = [p for p in text.split() if p]
    nums: List[float] = []
    for p in parts:
        try:
            nums.append(float(p))
        except ValueError:
            # support "fx=..." style
            if "=" in p:
                try:
                    nums.append(float(p.split("=", 1)[1]))
                except Exception:
                    continue
    if len(nums) >= 9:
        K = np.array(nums[:9], dtype=np.float32).reshape(3, 3)
        return K
    if len(nums) >= 4:
        fx, fy, cx, cy = [float(x) for x in nums[:4]]
        return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)
    raise ValueError(f"Could not parse intrinsics from {path}")


def _infer_K_from_fov(H: int, W: int, fov_x_deg: float) -> np.ndarray:
    cx = (W - 1) * 0.5
    cy = (H - 1) * 0.5
    fx = (W * 0.5) / math.tan(math.radians(fov_x_deg) * 0.5)
    fy = fx
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)


def _find_intrinsics(traj_dir: Path) -> Optional[np.ndarray]:
    candidates = [
        traj_dir / "K.npy",
        traj_dir / "intrinsics.npy",
        traj_dir / "intrinsics" / "K.npy",
        traj_dir / "intrinsics.txt",
        traj_dir / "K.txt",
        traj_dir / "camera_intrinsics.txt",
    ]
    for p in candidates:
        if p.exists() and p.suffix.lower() == ".npy":
            K = np.load(p)
            if K.shape == (3, 3):
                return K.astype(np.float32)
        if p.exists() and p.suffix.lower() == ".txt":
            return _load_intrinsics_from_txt(p)
    return None


def _materialize(src: Path, dst: Path, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    if mode == "copy":
        shutil.copy2(src, dst)
        return
    if mode == "hardlink":
        os.link(src, dst)
        return
    # symlink
    os.symlink(src, dst)


def _write_depth(dst: Path, depth_path: Path, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    if depth_path.suffix.lower() == ".npy":
        _materialize(depth_path, dst, mode=mode)
        return
    if depth_path.suffix.lower() == ".npz":
        with np.load(depth_path) as data:
            arr = data[list(data.files)[0]].astype(np.float32)
        np.save(dst, arr)
        return
    # png -> npy
    arr = np.array(Image.open(depth_path), dtype=np.float32)
    np.save(dst, arr)


def _prepare_one_traj(
    *,
    traj_dir: Path,
    env: str,
    difficulty: str,
    traj: str,
    camera: str,
    out_root: Path,
    baseline: float,
    stride: int,
    max_frames: Optional[int],
    include_right: bool,
    mode: str,
    skip_existing: bool,
    intrinsics_override: Optional[np.ndarray],
    fx: Optional[float],
    fy: Optional[float],
    cx: Optional[float],
    cy: Optional[float],
    fov_x_deg: Optional[float],
) -> None:
    out_dir = out_root / f"{_safe_name(env)}_{_safe_name(difficulty)}_{_safe_name(traj)}_{_safe_name(camera)}"
    if skip_existing and (out_dir / "image_left").exists() and (out_dir / "depth_left").exists() and (out_dir / "K.npy").exists():
        return

    img_src_dir, img_files = _find_stream(traj_dir, "image_left", camera, _IMG_EXTS)
    depth_src_dir, depth_files = _find_stream(traj_dir, "depth_left", camera, _DEPTH_EXTS)
    n = min(len(img_files), len(depth_files))
    if n <= 0:
        raise RuntimeError(f"No frames found in {traj_dir}")

    img_files = img_files[:n]
    depth_files = depth_files[:n]

    # subset
    idxs = list(range(0, n, max(1, int(stride))))
    if max_frames is not None:
        idxs = idxs[: int(max_frames)]

    # infer K
    if intrinsics_override is not None:
        K = intrinsics_override.astype(np.float32)
    elif fx is not None and fy is not None and cx is not None and cy is not None:
        K = np.array([[float(fx), 0.0, float(cx)], [0.0, float(fy), float(cy)], [0.0, 0.0, 1.0]], dtype=np.float32)
    else:
        K = _find_intrinsics(traj_dir)
        if K is None:
            # infer from image size if fov is provided
            if fov_x_deg is None:
                raise RuntimeError(
                    f"Missing intrinsics for {traj_dir}; provide --intrinsics-npy or --fx/--fy/--cx/--cy or --fov-x-deg."
                )
            sample = Image.open(img_files[0]).convert("RGB")
            W, H = sample.size
            K = _infer_K_from_fov(H, W, float(fov_x_deg))

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "K.npy", K.astype(np.float32))
    (out_dir / "baseline.txt").write_text(f"{float(baseline):.8f}\n")

    # poses
    pose_path = _find_pose_file(traj_dir, "left")
    if pose_path is not None:
        poses_all = _poses_from_pose_txt(pose_path)
        if poses_all.shape[0] < n:
            raise RuntimeError(f"Pose count {poses_all.shape[0]} < frames {n} for {traj_dir}")
        poses = poses_all[idxs]
        np.save(out_dir / "poses.npy", poses.astype(np.float32))

    # write frame links/copies
    out_img = out_dir / "image_left"
    out_depth = out_dir / "depth_left"
    out_img.mkdir(parents=True, exist_ok=True)
    out_depth.mkdir(parents=True, exist_ok=True)

    for out_i, src_i in enumerate(idxs):
        _materialize(img_files[src_i], out_img / f"{out_i:06d}.png", mode=mode)
        _write_depth(out_depth / f"{out_i:06d}.npy", depth_files[src_i], mode=mode)

    if include_right:
        try:
            _, img_r = _find_stream(traj_dir, "image_right", camera, _IMG_EXTS)
            _, depth_r = _find_stream(traj_dir, "depth_right", camera, _DEPTH_EXTS)
            nr = min(len(img_r), len(depth_r))
            img_r = img_r[:nr]
            depth_r = depth_r[:nr]
            if nr >= n:
                out_img_r = out_dir / "image_right"
                out_depth_r = out_dir / "depth_right"
                out_img_r.mkdir(parents=True, exist_ok=True)
                out_depth_r.mkdir(parents=True, exist_ok=True)
                for out_i, src_i in enumerate(idxs):
                    _materialize(img_r[src_i], out_img_r / f"{out_i:06d}.png", mode=mode)
                    _write_depth(out_depth_r / f"{out_i:06d}.npy", depth_r[src_i], mode=mode)
        except Exception:
            # right is optional; ignore if not found
            pass


def _iter_trajs(root: Path, env_glob: str, difficulties: Sequence[str], traj_glob: str) -> Iterable[Tuple[str, str, str, Path]]:
    for env_dir in sorted([p for p in root.glob(env_glob) if p.is_dir()]):
        env = env_dir.name
        for diff in difficulties:
            diff_dir = _resolve_difficulty_dir(env_dir, diff)
            if diff_dir is None or not diff_dir.exists():
                continue
            for traj_dir in sorted([p for p in diff_dir.glob(traj_glob) if p.is_dir()]):
                traj = traj_dir.name
                if _TRAJ_RE.match(traj) is None and not traj.startswith("P"):
                    continue
                yield env, diff, traj, traj_dir


def main() -> None:
    args = parse_args()
    if args.stride <= 0:
        raise SystemExit("--stride must be > 0")
    if args.intrinsics_npy is None:
        if args.fx is not None or args.fy is not None or args.cx is not None or args.cy is not None:
            missing = [k for k in ("fx", "fy", "cx", "cy") if getattr(args, k) is None]
            if missing:
                raise SystemExit(f"--fx/--fy/--cx/--cy must be all provided (missing {missing})")

    intr_override = None
    if args.intrinsics_npy is not None:
        K = np.load(args.intrinsics_npy)
        if K.shape != (3, 3):
            raise SystemExit(f"--intrinsics-npy must be 3x3, got {K.shape}")
        intr_override = K.astype(np.float32)

    diffs = [d.strip() for d in str(args.difficulties).split(",") if d.strip()]
    if not diffs:
        raise SystemExit("--difficulties must not be empty")

    tasks = list(_iter_trajs(args.tartanair_root, args.envs, diffs, args.trajs))
    if not tasks:
        raise SystemExit(f"No trajectories found under {args.tartanair_root}")

    failures: List[Tuple[str, str, str, str]] = []
    total = len(tasks)
    done = 0

    def run_one(env: str, diff: str, traj: str, traj_dir: Path) -> None:
        _prepare_one_traj(
            traj_dir=traj_dir,
            env=env,
            difficulty=diff,
            traj=traj,
            camera=str(args.camera),
            out_root=args.out_root,
            baseline=float(args.baseline),
            stride=int(args.stride),
            max_frames=args.max_frames,
            include_right=bool(args.include_right),
            mode=str(args.mode),
            skip_existing=bool(args.skip_existing),
            intrinsics_override=intr_override,
            fx=args.fx,
            fy=args.fy,
            cx=args.cx,
            cy=args.cy,
            fov_x_deg=args.fov_x_deg,
        )

    with futures.ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
        fut_map = {ex.submit(run_one, *t): t for t in tasks}
        for fut in futures.as_completed(fut_map):
            env, diff, traj, traj_dir = fut_map[fut]
            done += 1
            try:
                fut.result()
            except Exception as exc:  # noqa: BLE001
                failures.append((env, diff, traj, repr(exc)))
                print(f"[error] {env}/{diff}/{traj}: {exc}")
                if args.fail_fast:
                    break
            if done % 25 == 0 or done == total:
                print(f"Progress: {done}/{total}")

    if failures:
        print(f"Finished with {len(failures)} failures (showing up to 20):")
        for env, diff, traj, err in failures[:20]:
            print(f"  - {env}/{diff}/{traj}: {err}")
        raise SystemExit(1)

    print(f"Finished preparing {total} TartanAir sequences under {args.out_root}")


if __name__ == "__main__":
    main()
