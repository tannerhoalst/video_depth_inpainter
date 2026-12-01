#!/usr/bin/env python3
"""Prepare TartanAir v2 sequences into the repo's simple layout."""

from __future__ import annotations

import argparse
import json
import math
import queue
import re
import shutil
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from temporal_depth.config import load_config
from tqdm import tqdm

_FRAME_PREFIX = re.compile(r"^(\d+)(?:_|$)")


def _apply_config_defaults(parser: argparse.ArgumentParser, defaults: Dict[str, object]) -> None:
    if not defaults:
        return
    valid = {action.dest for action in parser._actions}
    unknown = sorted(set(defaults) - valid)
    if unknown:
        raise SystemExit(f"Unknown config keys: {', '.join(unknown)}")
    parser.set_defaults(**defaults)


def _ensure_path(value: object) -> Path:
    if isinstance(value, Path):
        return value
    if value is None:
        raise SystemExit("Missing required path value.")
    return Path(str(value))


def _ensure_optional_path(value: object) -> Optional[Path]:
    if value is None:
        return None
    if isinstance(value, Path):
        return value
    text = str(value).strip()
    if not text:
        return None
    return Path(text)


def _parse_csv_list(value: object) -> List[str]:
    if value is None or value == "":
        return []
    if isinstance(value, (list, tuple)):
        return [str(v).strip() for v in value if str(v).strip()]
    if isinstance(value, str):
        return [v.strip() for v in value.split(",") if v.strip()]
    raise SystemExit(f"Expected string or list for CSV fields, got {type(value).__name__}")


def _normalize_difficulty(name: str) -> str:
    if name.startswith("Data_"):
        return name
    return f"Data_{name}"


def _index_files(dir_path: Path, exts: Tuple[str, ...]) -> Dict[int, Path]:
    indexed: Dict[int, Path] = {}
    for path in sorted(dir_path.iterdir()):
        if path.suffix.lower() not in exts or not path.is_file():
            continue
        prefix = _FRAME_PREFIX.match(path.stem)
        if prefix:
            index = int(prefix[1])
        else:
            # Some exports use names like frame000123 instead of a numeric prefix.
            tokens = re.findall(r"\d+", path.stem)
            if len(tokens) != 1:
                raise ValueError(f"Cannot identify the source frame number in {path}.")
            index = int(tokens[0])
        if index in indexed:
            raise ValueError(f"Duplicate frame ID {index}: {indexed[index]} and {path}.")
        indexed[index] = path
    return indexed


def _resolve_pose_file(seq_dir: Path, camera_name: str) -> Path:
    pose_path = seq_dir / f"pose_{camera_name}.txt"
    if pose_path.exists():
        return pose_path
    if "fish" in camera_name or "equirect" in camera_name:
        side = "lcam" if camera_name.startswith("lcam") else "rcam"
        pose_front = seq_dir / f"pose_{side}_front.txt"
        if pose_front.exists():
            return pose_front
    raise FileNotFoundError(f"Missing pose file for camera '{camera_name}' in {seq_dir}")


def _find_sequence_dirs(diff_dir: Path, env: str, diff: str, trajs: List[str]) -> List[Path]:
    """Return trajectory directories under the normal or nested TartanAir v2 layout."""
    candidates = [diff_dir]
    nested = diff_dir / env / diff
    if nested.is_dir():
        candidates.append(nested)

    seq_dirs: List[Path] = []
    seen = set()
    for root in candidates:
        if not root.is_dir():
            continue
        for p in root.iterdir():
            if not p.is_dir() or not p.name.startswith("P"):
                continue
            if trajs and p.name not in trajs:
                continue
            resolved = p.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            seq_dirs.append(p)
    return seq_dirs


@dataclass(frozen=True)
class PrepareTask:
    seq_dir: Path
    out_dir: Path
    label: str


def _quat_to_rot(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    n = qx * qx + qy * qy + qz * qz + qw * qw
    if n < 1e-8:
        return np.eye(3, dtype=np.float32)
    s = 2.0 / n
    x = qx * s
    y = qy * s
    z = qz * s
    wx = qw * x
    wy = qw * y
    wz = qw * z
    xx = qx * x
    xy = qx * y
    xz = qx * z
    yy = qy * y
    yz = qy * z
    zz = qz * z
    return np.array(
        [
            [1.0 - (yy + zz), xy - wz, xz + wy],
            [xy + wz, 1.0 - (xx + zz), yz - wx],
            [xz - wy, yz + wx, 1.0 - (xx + yy)],
        ],
        dtype=np.float32,
    )


def _pose_from_line(line: str) -> np.ndarray:
    vals = [float(v) for v in line.strip().split()]
    if len(vals) == 7:
        x, y, z, qx, qy, qz, qw = vals
        R = _quat_to_rot(qx, qy, qz, qw)
        T = np.eye(4, dtype=np.float32)
        T[:3, :3] = R
        T[:3, 3] = np.array([x, y, z], dtype=np.float32)
        return T
    if len(vals) == 12:
        M = np.array(vals, dtype=np.float32).reshape(3, 4)
        return np.vstack([M, np.array([0, 0, 0, 1], dtype=np.float32)])
    if len(vals) == 16:
        return np.array(vals, dtype=np.float32).reshape(4, 4)
    raise ValueError(f"Unsupported pose line with {len(vals)} numbers.")


def _load_poses(path: Path) -> np.ndarray:
    lines = [line for line in path.read_text().splitlines() if line.strip()]
    poses = np.stack([_pose_from_line(line) for line in lines], axis=0)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4):
        raise ValueError(f"Pose file {path} produced shape {poses.shape}")
    return poses.astype(np.float32)


def _cv_to_tartanair_camera() -> np.ndarray:
    """Return a 4x4 transform mapping CV camera coords to TartanAir NED camera coords.

    TartanAir v2 camera axes are FRD/NED-style: +X forward, +Y right, +Z down.
    Our pipeline expects CV axes: +X right, +Y down, +Z forward.
    Mapping: x_ta = z_cv, y_ta = x_cv, z_ta = y_cv.
    """
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = np.array(
        [
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    return T


def _apply_tartanair_convention(poses: np.ndarray) -> np.ndarray:
    """Convert TartanAir camera-to-world poses to CV camera axes (keep world frame).

    This right-multiplies by a constant rotation to reinterpret the camera axes.
    """
    T_cam = _cv_to_tartanair_camera()
    return poses @ T_cam


def _read_depth_png(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        if im.mode == "RGBA":
            # TartanAir packs each float in OpenCV's BGRA byte order.
            packed = im.tobytes("raw", "BGRA")
            return np.frombuffer(packed, dtype="<f4").reshape(im.height, im.width)
        return np.array(im, dtype=np.float32)


def _load_depth(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        return np.load(path).astype(np.float32)
    if path.suffix.lower() == ".npz":
        with np.load(path) as data:
            return data[list(data.files)[0]].astype(np.float32)
    return _read_depth_png(path)


def _ray_norm_map(K: np.ndarray, height: int, width: int) -> np.ndarray:
    fx = float(K[0, 0])
    fy = float(K[1, 1])
    cx = float(K[0, 2])
    cy = float(K[1, 2])
    u, v = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    x = (u - cx) / fx
    y = (v - cy) / fy
    return np.sqrt(x * x + y * y + 1.0).astype(np.float32)


def _compute_intrinsics(width: int, height: int, args: argparse.Namespace) -> np.ndarray:
    if args.fx is not None:
        fx = float(args.fx)
        fy = float(args.fy) if args.fy is not None else fx
        cx = float(args.cx) if args.cx is not None else (width - 1) * 0.5
        cy = float(args.cy) if args.cy is not None else (height - 1) * 0.5
    else:
        cx = (width - 1) * 0.5
        cy = (height - 1) * 0.5
        fx = (width * 0.5) / math.tan(math.radians(args.fov_x_deg) * 0.5)
        fy = fx
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)
    return K


def _load_intrinsics(args: argparse.Namespace, image_dir: Path, sample_image: Path) -> np.ndarray:
    if args.intrinsics_json:
        payload = json.loads(Path(args.intrinsics_json).read_text())
        params = payload.get("params", payload)
        return _K_from_params(params)

    json_files = list(image_dir.glob("camera_model_params_*.json"))
    if json_files:
        payload = json.loads(json_files[0].read_text())
        params = payload.get("params", payload)
        return _K_from_params(params)

    with Image.open(sample_image) as img:
        width, height = img.size
    return _compute_intrinsics(width, height, args)


def _K_from_params(params: Dict[str, object]) -> np.ndarray:
    def _get_float(key: str) -> float:
        value = params.get(key)
        if value is None:
            raise ValueError(f"Missing '{key}' in intrinsics params.")
        if isinstance(value, (int, float, np.integer, np.floating)):
            return float(value)
        if isinstance(value, str):
            return float(value.strip())
        raise ValueError(f"Unsupported non-numeric value for '{key}': {type(value).__name__}")

    fx = _get_float("fx")
    fy = _get_float("fy")
    cx = _get_float("cx")
    cy = _get_float("cy")
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)


def _link_or_copy(src: Path, dst: Path, mode: str) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if mode == "copy":
        shutil.copy2(src, dst)
        return
    rel = src if src.is_absolute() else src.resolve()
    dst.symlink_to(rel)


def _prepare_sequence(
    *,
    seq_dir: Path,
    out_dir: Path,
    camera_name: str,
    image_mode: str,
    depth_mode: str,
    stride: int,
    max_frames: Optional[int],
    args: argparse.Namespace,
    progress: Optional[tqdm] = None,
) -> None:

    image_dir = seq_dir / f"image_{camera_name}"
    depth_dir = seq_dir / f"depth_{camera_name}"
    if not image_dir.exists():
        raise FileNotFoundError(f"Missing {image_dir}")
    if not depth_dir.exists():
        raise FileNotFoundError(f"Missing {depth_dir}")

    img_map = _index_files(image_dir, (".png", ".jpg", ".jpeg"))
    depth_map = _index_files(depth_dir, (".png", ".npy", ".npz"))
    if img_map.keys() != depth_map.keys():
        raise ValueError(
            f"Unpaired source frames in {seq_dir}: missing depth for "
            f"{sorted(img_map.keys() - depth_map.keys())[:5]}, missing RGB for "
            f"{sorted(depth_map.keys() - img_map.keys())[:5]}."
        )
    if stride <= 0 or (max_frames is not None and max_frames <= 0):
        raise ValueError("stride and max_frames must be positive.")
    if depth_mode != "npy":
        raise ValueError("TartanAir preparation requires depth_mode=npy.")
    frame_ids = sorted(img_map)[::stride][:max_frames]
    img_paths = [img_map[i] for i in frame_ids]
    depth_paths = [depth_map[i] for i in frame_ids]

    if not img_paths:
        raise ValueError(f"No frames found in {image_dir}")

    if progress is not None:
        progress.reset(total=len(img_paths))

    poses = _load_poses(_resolve_pose_file(seq_dir, camera_name))
    if poses.shape[0] <= max(frame_ids):
        raise ValueError(f"Pose count {poses.shape[0]} < max frame index {max(frame_ids)}")
    poses = poses[frame_ids]
    poses = _apply_tartanair_convention(poses)

    K = _load_intrinsics(args, image_dir, img_paths[0])
    # Native cube faces store optical-axis Z. The TartanAir customizer resamples ray distance.
    is_native_camera = re.fullmatch(r"[lr]cam_(front|back|left|right|top|bottom)", camera_name)
    ray_norm: Optional[np.ndarray] = None

    out_image_dir = out_dir / "image"
    out_depth_dir = out_dir / "depth"
    image_names = [f"{i:06d}{path.suffix.lower()}" for i, path in enumerate(img_paths)]
    depth_names = [f"{i:06d}.npy" for i in range(len(img_paths))]
    for directory, names, extensions in (
        (out_image_dir, image_names, {".png", ".jpg", ".jpeg"}),
        (out_depth_dir, depth_names, {".npy"}),
    ):
        if directory.exists():
            existing = {p.name for p in directory.iterdir() if p.suffix.lower() in extensions}
            stale = existing.difference(names)
            if stale:
                raise ValueError(
                    f"Existing frame {directory / min(stale)} falls outside the requested "
                    "output. Choose a fresh output directory for this selection."
                )
    out_image_dir.mkdir(parents=True, exist_ok=True)
    out_depth_dir.mkdir(parents=True, exist_ok=True)

    for img_path, depth_path, image_name, depth_name in zip(
        img_paths, depth_paths, image_names, depth_names, strict=True
    ):
        out_img = out_image_dir / image_name
        _link_or_copy(img_path, out_img, image_mode)

        depth = _load_depth(depth_path)
        if depth.ndim != 2:
            raise ValueError(f"Expected a 2D depth map in {depth_path}, got {depth.shape}")
        if is_native_camera is None:
            if ray_norm is None or ray_norm.shape != depth.shape:
                ray_norm = _ray_norm_map(K, *depth.shape)
            depth = depth / ray_norm
        np.save(out_depth_dir / depth_name, depth)
        if progress is not None:
            progress.update(1)

    np.save(out_dir / "K.npy", K.astype(np.float32))
    np.save(out_dir / "poses.npy", poses.astype(np.float32))
    (out_dir / "baseline.txt").write_text(f"{args.baseline}\n")


def _worker_loop(
    task_queue: queue.Queue,
    args: argparse.Namespace,
    macro_bar: tqdm,
    worker_bar: tqdm,
    errors: List[BaseException],
    lock: threading.Lock,
    stop_event: threading.Event,
) -> None:
    try:
        while True:
            task = task_queue.get()
            if task is None:
                task_queue.task_done()
                break
            if stop_event.is_set():
                worker_bar.set_description_str("idle")
                worker_bar.reset(total=0)
                worker_bar.refresh()
                task_queue.task_done()
                continue
            worker_bar.set_description_str(task.label)
            worker_bar.reset(total=0)
            worker_bar.refresh()
            try:
                _prepare_sequence(
                    seq_dir=task.seq_dir,
                    out_dir=task.out_dir,
                    camera_name=args.camera_name,
                    image_mode=args.image_mode,
                    depth_mode=args.depth_mode,
                    stride=args.stride,
                    max_frames=args.max_frames,
                    args=args,
                    progress=worker_bar,
                )
            except Exception as exc:
                with lock:
                    errors.append(exc)
                stop_event.set()
            else:
                macro_bar.update(1)
            finally:
                worker_bar.set_description_str("idle")
                worker_bar.reset(total=0)
                worker_bar.refresh()
                task_queue.task_done()
    finally:
        worker_bar.close()


def parse_args() -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, help="Optional YAML/JSON config.")
    pre_args, _ = pre.parse_known_args()
    defaults = load_config(pre_args.config)

    p = argparse.ArgumentParser(
        description="Prepare TartanAir v2 sequences for temporal-depth training."
    )
    p.add_argument("--config", type=Path, help="Optional YAML/JSON config.")
    p.add_argument("--tartanair-root", type=Path, help="Root containing env/Data_* folders.")
    p.add_argument("--out-root", type=Path, help="Output root for prepared sequences.")
    p.add_argument("--env", type=str, default="", help="Comma-separated env names (empty = all).")
    p.add_argument(
        "--difficulty",
        type=str,
        default="",
        help="Comma-separated difficulties: easy,hard (empty = all).",
    )
    p.add_argument(
        "--trajectory-id",
        type=str,
        default="",
        help="Comma-separated trajectory IDs (empty = all).",
    )
    p.add_argument("--camera-name", type=str, default="lcam_front")
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--max-frames", type=int)
    p.add_argument("--image-mode", choices=["link", "copy"], default="link")
    p.add_argument(
        "--depth-mode",
        choices=["npy"],
        default="npy",
        help="Save metric optical-axis depth as float32 .npy files.",
    )
    p.add_argument("--workers", type=int, default=1, help="Parallel workers over sequences.")

    p.add_argument(
        "--intrinsics-json", type=Path, help="Optional camera_model_params JSON override."
    )
    p.add_argument("--fx", type=float, help="Focal length fx (pixels).")
    p.add_argument("--fy", type=float, help="Focal length fy (pixels).")
    p.add_argument("--cx", type=float, help="Principal point cx (pixels).")
    p.add_argument("--cy", type=float, help="Principal point cy (pixels).")
    p.add_argument(
        "--fov-x-deg", type=float, default=90.0, help="Fallback horizontal FOV (degrees)."
    )
    p.add_argument(
        "--baseline", type=float, default=0.065, help="Baseline (meters) to store in baseline.txt."
    )
    _apply_config_defaults(p, defaults)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.tartanair_root is None:
        raise SystemExit("Provide --tartanair-root (or set tartanair_root in --config).")
    if args.out_root is None:
        raise SystemExit("Provide --out-root (or set out_root in --config).")
    args.tartanair_root = _ensure_path(args.tartanair_root)
    args.out_root = _ensure_path(args.out_root)
    args.intrinsics_json = _ensure_optional_path(args.intrinsics_json)
    tartanair_root = args.tartanair_root
    out_root = args.out_root
    out_root.mkdir(parents=True, exist_ok=True)

    envs = _parse_csv_list(args.env)
    diffs = [_normalize_difficulty(d) for d in _parse_csv_list(args.difficulty)]
    trajs = _parse_csv_list(args.trajectory_id)

    if not envs:
        envs = [p.name for p in tartanair_root.iterdir() if p.is_dir()]

    tasks: List[PrepareTask] = []
    for env in envs:
        env_dir = tartanair_root / env
        if not env_dir.exists():
            raise FileNotFoundError(f"Missing environment: {env_dir}")
        available_diffs = [
            p.name for p in env_dir.iterdir() if p.is_dir() and p.name.startswith("Data_")
        ]
        if diffs:
            available_diffs = [d for d in available_diffs if d in diffs]
        for diff in available_diffs:
            diff_dir = env_dir / diff
            if not diff_dir.exists():
                continue
            seq_dirs = _find_sequence_dirs(diff_dir, env, diff, trajs)
            for seq_dir in seq_dirs:
                diff_tag = diff.replace("Data_", "")
                out_name = f"{env}_{diff_tag}_{seq_dir.name}_{args.camera_name}"
                out_dir = out_root / out_name
                label = f"{env}/{diff_tag}/{seq_dir.name}"
                tasks.append(PrepareTask(seq_dir=seq_dir, out_dir=out_dir, label=label))

    if not tasks:
        raise SystemExit("No sequences found to prepare.")

    worker_count = max(1, min(args.workers, len(tasks)))
    with tqdm(
        total=len(tasks),
        desc="Scenes",
        unit="scene",
        position=0,
        dynamic_ncols=True,
        leave=True,
    ) as macro_bar:
        worker_bars = [
            tqdm(
                total=0,
                desc="idle",
                unit="frame",
                position=idx + 1,
                dynamic_ncols=True,
                leave=False,
            )
            for idx in range(worker_count)
        ]
        try:
            if worker_count == 1:
                worker_bar = worker_bars[0]
                for task in tasks:
                    worker_bar.set_description_str(task.label)
                    worker_bar.reset(total=0)
                    worker_bar.refresh()
                    _prepare_sequence(
                        seq_dir=task.seq_dir,
                        out_dir=task.out_dir,
                        camera_name=args.camera_name,
                        image_mode=args.image_mode,
                        depth_mode=args.depth_mode,
                        stride=args.stride,
                        max_frames=args.max_frames,
                        args=args,
                        progress=worker_bar,
                    )
                    worker_bar.set_description_str("idle")
                    worker_bar.reset(total=0)
                    worker_bar.refresh()
                    macro_bar.update(1)
            else:
                task_queue: queue.Queue = queue.Queue()
                for task in tasks:
                    task_queue.put(task)
                for _ in range(worker_count):
                    task_queue.put(None)

                errors: List[BaseException] = []
                lock = threading.Lock()
                stop_event = threading.Event()
                threads = []
                tqdm.set_lock(threading.RLock())
                for idx in range(worker_count):
                    thread = threading.Thread(
                        target=_worker_loop,
                        args=(
                            task_queue,
                            args,
                            macro_bar,
                            worker_bars[idx],
                            errors,
                            lock,
                            stop_event,
                        ),
                        daemon=True,
                    )
                    thread.start()
                    threads.append(thread)

                task_queue.join()
                for thread in threads:
                    thread.join()
                if errors:
                    raise errors[0]
        finally:
            for bar in worker_bars:
                bar.close()
    tqdm.write(f"Finished preparing TartanAir v2: {len(tasks)} sequences written under {out_root}")


if __name__ == "__main__":
    main()
