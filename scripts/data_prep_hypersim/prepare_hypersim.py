"""Prepare Hypersim scenes into a simple frame sequence layout for this repo.

This works directly on the on-disk structure produced by
`scripts/data_prep_hypersim/improved_hypersim_download.py` (per-frame HDF5 files).

Output layout (per scene/camera):
  <out-dir>/
    image/000000.png
    image/000001.png
    ...
    depth/000000.npy               # float32 planar depth (meters)
    depth/000001.npy
    ...
    K.npy                          # 3x3 float32 intrinsics
    poses.npy                      # (N,4,4) float32 camera-to-world (optional)
    baseline.txt                   # virtual baseline, meters

Intrinsics:
- By default, uses `metadata_camera_parameters.csv` (either at <hypersim-root>/ or
  bundled next to this script) to compute a consistent K at the raw resolution.
- You can override with --fx/--fy, or fallback to --fov-x-deg.

After preparing, run:
  1) scripts/confidence/precompute_dataset_depthpro.py
  2) scripts/confidence/precompute_dataset_geometry.py
  3) scripts/confidence/precompute_dataset_confidence_labels.py
  4) scripts/build_stage_manifests.py + scripts/train_confidence_net.py
"""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import csv
import math
import queue
import re
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from tqdm import tqdm

try:
    import h5py  # type: ignore
except Exception as exc:  # noqa: BLE001
    h5py = None  # type: ignore
    _H5PY_IMPORT_ERROR = exc


_COLOR_RE = re.compile(r"frame\.(\d{4})\.color\.hdf5$")
_DEPTH_RE = re.compile(r"frame\.(\d{4})\.depth_meters\.hdf5$")


def _write(msg: str) -> None:
    tqdm.write(msg)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Extract Hypersim HDF5 frames into png/npy sequences.")
    p.add_argument("--hypersim-root", type=Path, required=True, help="Root containing ai_*/ scenes.")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--scene", type=str, help="Scene folder name, e.g. ai_001_002.")
    mode.add_argument("--all-scenes", action="store_true", help="Prepare all scenes under --hypersim-root.")

    p.add_argument("--cam", type=str, default="cam_00", help="Camera name for single-scene mode.")
    p.add_argument(
        "--cams",
        type=str,
        default="cam_00",
        help="Comma-separated camera names for --all-scenes mode (default: cam_00).",
    )

    p.add_argument("--out-dir", type=Path, help="Output directory for single-scene mode.")
    p.add_argument(
        "--out-root",
        type=Path,
        help="Output root for --all-scenes mode; writes <out-root>/<scene>_<cam>/",
    )
    p.add_argument("--stride", type=int, default=1, help="Take every Nth frame.")
    p.add_argument("--max-frames", type=int, help="Optional max frames to write.")
    p.add_argument("--write-poses", action="store_true", help="Write poses.npy from _detail keyframes.")
    p.add_argument("--baseline-virtual", type=float, default=0.065, help="Virtual baseline (meters).")
    p.add_argument("--workers", type=int, default=4, help="Parallel workers for --all-scenes mode.")
    p.add_argument("--skip-existing", action="store_true", help="Skip outputs that already exist.")
    p.add_argument("--fail-fast", action="store_true", help="Stop on first error in --all-scenes mode.")

    p.add_argument("--metadata-csv", type=Path, help="Optional explicit metadata_camera_parameters.csv path.")
    p.add_argument(
        "--no-metadata-intrinsics",
        action="store_true",
        help="Disable intrinsics from metadata_camera_parameters.csv and use --fx or --fov-x-deg instead.",
    )

    intr = p.add_mutually_exclusive_group()
    intr.add_argument("--fx", type=float, help="Override focal length fx in pixels (fy defaults to fx).")
    intr.add_argument("--fov-x-deg", type=float, default=60.0, help="Fallback horizontal FOV (degrees).")
    p.add_argument("--fy", type=float, help="Override focal length fy in pixels (requires --fx).")
    return p.parse_args()


def _read_hdf5_dataset(path: Path) -> np.ndarray:
    if h5py is None:
        raise RuntimeError(
            f"h5py is required to read Hypersim .hdf5 files (import error: {_H5PY_IMPORT_ERROR!r})."
        )
    with h5py.File(path, "r") as f:
        if "dataset" not in f:
            raise KeyError(f"Expected 'dataset' key in {path}, found {list(f.keys())[:10]}")
        return f["dataset"][...]


def _list_frame_numbers(dir_path: Path, regex: re.Pattern[str]) -> Dict[int, Path]:
    out: Dict[int, Path] = {}
    for p in dir_path.iterdir():
        if not p.is_file():
            continue
        m = regex.search(p.name)
        if m is None:
            continue
        out[int(m.group(1))] = p
    return out


def _load_meters_per_asset_unit(scene_detail_dir: Path) -> float:
    meta = scene_detail_dir / "metadata_scene.csv"
    if not meta.exists():
        return 1.0
    lines = meta.read_text().strip().splitlines()
    for line in lines[1:]:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and parts[0] == "meters_per_asset_unit":
            return float(parts[1])
    return 1.0


def _compute_default_K_from_fov(H: int, W: int, fov_x_deg: float) -> np.ndarray:
    cx = (W - 1) * 0.5
    cy = (H - 1) * 0.5
    fx = (W * 0.5) / math.tan(math.radians(fov_x_deg) * 0.5)
    fy = fx
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)


def _ray_norm_map(K: np.ndarray, height: int, width: int) -> np.ndarray:
    fx = float(K[0, 0])
    fy = float(K[1, 1])
    cx = float(K[0, 2])
    cy = float(K[1, 2])
    u, v = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    x = (u - cx) / fx
    y = (v - cy) / fy
    return np.sqrt(x * x + y * y + 1.0).astype(np.float32)


def _distance_to_planar(depth: np.ndarray, ray_norm: np.ndarray) -> np.ndarray:
    if depth.shape != ray_norm.shape:
        raise ValueError(f"Depth shape {depth.shape} does not match ray norm {ray_norm.shape}")
    return depth / ray_norm


def _load_K_from_metadata(metadata_csv: Path, scene: str, *, H: int, W: int) -> Optional[np.ndarray]:
    if not metadata_csv.exists():
        return None
    with metadata_csv.open(newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            if row.get("scene_name") != scene:
                continue
            try:
                W_meta = float(row["settings_output_img_width"])
                H_meta = float(row["settings_output_img_height"])
                m00 = float(row["M_proj_00"])
                m11 = float(row["M_proj_11"])
                m02 = float(row["M_proj_02"])
                m12 = float(row["M_proj_12"])
            except Exception:
                return None
            if int(W_meta) != int(W) or int(H_meta) != int(H):
                _write(
                    f"[warn] metadata resolution {int(W_meta)}x{int(H_meta)} != actual {W}x{H}; using actual."
                )
            fx = m00 * (W / 2.0)
            fy = m11 * (H / 2.0)
            cx = (m02 + 1.0) * (W / 2.0)
            cy = (m12 + 1.0) * (H / 2.0)
            return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)
    return None


def _load_keyframe_poses(scene_detail_dir: Path, cam: str, meters_per_asset_unit: float) -> Dict[int, np.ndarray]:
    cam_dir = scene_detail_dir / cam
    idx_path = cam_dir / "camera_keyframe_frame_indices.hdf5"
    pos_path = cam_dir / "camera_keyframe_positions.hdf5"
    ori_path = cam_dir / "camera_keyframe_orientations.hdf5"

    frame_indices = _read_hdf5_dataset(idx_path).astype(np.int64).reshape(-1)
    positions = _read_hdf5_dataset(pos_path).astype(np.float64)
    orientations = _read_hdf5_dataset(ori_path).astype(np.float64)

    if positions.shape[0] != frame_indices.shape[0] or orientations.shape[0] != frame_indices.shape[0]:
        raise ValueError("Keyframe arrays have mismatched lengths.")

    poses_by_frame: Dict[int, np.ndarray] = {}
    for i, frame in enumerate(frame_indices.tolist()):
        R_cw = orientations[i].astype(np.float32)
        t_w = (positions[i].astype(np.float32) * float(meters_per_asset_unit)).reshape(3)
        T = np.eye(4, dtype=np.float32)
        T[:3, :3] = R_cw
        T[:3, 3] = t_w
        poses_by_frame[int(frame)] = T
    return poses_by_frame


def _resolve_metadata_csv(args: argparse.Namespace, hypersim_root: Path) -> Optional[Path]:
    if args.metadata_csv is not None:
        return args.metadata_csv
    # common places:
    root_csv = hypersim_root / "metadata_camera_parameters.csv"
    if root_csv.exists():
        return root_csv
    bundled = Path(__file__).resolve().parent / "metadata_camera_parameters.csv"
    if bundled.exists():
        return bundled
    return None


def _prepare_one(
    *,
    hypersim_root: Path,
    scene: str,
    cam: str,
    out_dir: Path,
    stride: int,
    max_frames: Optional[int],
    write_poses: bool,
    baseline_virtual: float,
    fx: Optional[float],
    fy: Optional[float],
    fov_x_deg: float,
    skip_existing: bool,
    metadata_csv: Optional[Path],
    use_metadata_intrinsics: bool,
    progress_position: Optional[int] = None,
) -> None:
    if h5py is None:
        raise SystemExit(
            f"h5py is required for this script (import error: {_H5PY_IMPORT_ERROR!r}). "
            "Install it into your venv, e.g. `.venv/bin/pip install h5py`."
        )
    if stride <= 0:
        raise SystemExit("--stride must be > 0")
    if fy is not None and fx is None:
        raise SystemExit("--fy requires --fx")

    if skip_existing and (out_dir / "image").exists() and (out_dir / "depth").exists() and (out_dir / "K.npy").exists():
        return

    scene_dir = hypersim_root / scene
    if not scene_dir.exists():
        raise SystemExit(f"Scene not found: {scene_dir}")

    images_dir = scene_dir / "images"
    detail_dir = scene_dir / "_detail"
    if not images_dir.exists():
        raise SystemExit(f"Missing images dir: {images_dir}")
    if not detail_dir.exists():
        raise SystemExit(f"Missing _detail dir: {detail_dir}")

    color_dir = images_dir / f"scene_{cam}_final_hdf5"
    depth_dir = images_dir / f"scene_{cam}_geometry_hdf5"
    if not color_dir.exists():
        raise SystemExit(f"Missing color dir: {color_dir}")
    if not depth_dir.exists():
        raise SystemExit(f"Missing depth dir: {depth_dir}")

    colors = _list_frame_numbers(color_dir, _COLOR_RE)
    depths = _list_frame_numbers(depth_dir, _DEPTH_RE)
    common_frames = sorted(set(colors.keys()) & set(depths.keys()))
    if not common_frames:
        raise SystemExit(f"No matching color+depth frames in {color_dir} and {depth_dir}")

    frames = common_frames[::stride]
    if max_frames is not None:
        frames = frames[: int(max_frames)]
    if len(frames) < 3:
        _write(f"[warn] only {len(frames)} frames selected; temporal training requires >= 3.")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_rgb = out_dir / "image"
    out_depth = out_dir / "depth"
    out_rgb.mkdir(parents=True, exist_ok=True)
    out_depth.mkdir(parents=True, exist_ok=True)

    sample_rgb = _read_hdf5_dataset(colors[frames[0]])
    if sample_rgb.ndim != 3 or sample_rgb.shape[2] != 3:
        raise SystemExit(f"Unexpected RGB shape {sample_rgb.shape} in {colors[frames[0]]}")
    H, W = int(sample_rgb.shape[0]), int(sample_rgb.shape[1])

    K: Optional[np.ndarray] = None
    if fx is not None:
        fx_val = float(fx)
        fy_val = float(fy) if fy is not None else fx_val
        cx = (W - 1) * 0.5
        cy = (H - 1) * 0.5
        K = np.array([[fx_val, 0.0, cx], [0.0, fy_val, cy], [0.0, 0.0, 1.0]], dtype=np.float32)
    elif use_metadata_intrinsics and metadata_csv is not None:
        K = _load_K_from_metadata(metadata_csv, scene, H=H, W=W)

    if K is None:
        K = _compute_default_K_from_fov(H, W, float(fov_x_deg))

    np.save(out_dir / "K.npy", K.astype(np.float32))
    (out_dir / "baseline.txt").write_text(f"{float(baseline_virtual):.8f}\n")
    ray_norm = _ray_norm_map(K, H, W)

    meters_per_asset_unit = _load_meters_per_asset_unit(detail_dir)
    poses_by_frame: Optional[Dict[int, np.ndarray]] = None
    if write_poses:
        poses_by_frame = _load_keyframe_poses(detail_dir, cam, meters_per_asset_unit)

    progress: Optional[tqdm] = None
    poses_out: List[np.ndarray] = []
    try:
        if progress_position is not None:
            progress = tqdm(
                total=len(frames),
                desc=f"{scene}/{cam}",
                unit="frame",
                position=progress_position,
                leave=progress_position == 0,
                dynamic_ncols=True,
            )

        for out_idx, frame in enumerate(frames):
            rgb = _read_hdf5_dataset(colors[frame]).astype(np.float32)
            rgb_u8 = np.clip(rgb, 0.0, 1.0)
            rgb_u8 = (rgb_u8 * 255.0 + 0.5).astype(np.uint8)

            depth = _read_hdf5_dataset(depths[frame]).astype(np.float32)
            depth = np.where(np.isfinite(depth) & (depth > 0), depth, 0.0).astype(np.float32)
            if depth.shape != ray_norm.shape:
                ray_norm = _ray_norm_map(K, depth.shape[0], depth.shape[1])
            depth = _distance_to_planar(depth, ray_norm)

            Image.fromarray(rgb_u8).save(out_rgb / f"{out_idx:06d}.png")
            np.save(out_depth / f"{out_idx:06d}.npy", depth)

            if poses_by_frame is not None:
                if frame not in poses_by_frame:
                    raise SystemExit(f"Missing pose for frame {frame} (cam {cam})")
                poses_out.append(poses_by_frame[frame])

            if progress is not None:
                progress.update(1)

        if poses_by_frame is not None:
            poses_arr = np.stack(poses_out, axis=0).astype(np.float32)
            np.save(out_dir / "poses.npy", poses_arr)
    finally:
        if progress is not None:
            progress.close()



def _iter_scenes(hypersim_root: Path) -> List[str]:
    return sorted([p.name for p in hypersim_root.iterdir() if p.is_dir() and p.name.startswith("ai_")])


def main() -> None:
    args = parse_args()
    metadata_csv = _resolve_metadata_csv(args, args.hypersim_root)
    use_metadata_intrinsics = (not bool(args.no_metadata_intrinsics)) and metadata_csv is not None

    if args.all_scenes:
        if args.out_root is None:
            raise SystemExit("--out-root is required with --all-scenes")
        cams = [c.strip() for c in str(args.cams).split(",") if c.strip()]
        if not cams:
            raise SystemExit("--cams must contain at least one camera name")
        scenes = _iter_scenes(args.hypersim_root)
        if not scenes:
            raise SystemExit(f"No scenes found under {args.hypersim_root}")

        tasks: List[Tuple[str, str, Path]] = [(s, c, args.out_root / f"{s}_{c}") for s in scenes for c in cams]
        failures: List[Tuple[str, str, str]] = []
        total = len(tasks)
        max_workers = max(1, int(args.workers))
        tqdm.set_lock(threading.RLock())
        desc = "Scenes" if len(cams) == 1 else "Scene/Cam"
        unit = "scene" if len(cams) == 1 else "seq"
        scene_progress = tqdm(
            total=total,
            desc=desc,
            unit=unit,
            position=0,
            leave=True,
            dynamic_ncols=True,
        )
        position_queue: queue.Queue[int] = queue.Queue()
        for pos in range(1, max_workers + 1):
            position_queue.put(pos)

        def _run(scene: str, cam: str, out_dir: Path) -> None:
            position = position_queue.get()
            try:
                _prepare_one(
                    hypersim_root=args.hypersim_root,
                    scene=scene,
                    cam=cam,
                    out_dir=out_dir,
                    stride=args.stride,
                    max_frames=args.max_frames,
                    write_poses=bool(args.write_poses),
                    baseline_virtual=float(args.baseline_virtual),
                    fx=args.fx,
                    fy=args.fy,
                    fov_x_deg=float(args.fov_x_deg),
                    skip_existing=bool(args.skip_existing),
                    metadata_csv=metadata_csv,
                    use_metadata_intrinsics=use_metadata_intrinsics,
                    progress_position=position,
                )
            finally:
                position_queue.put(position)

        try:
            with futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
                fut_to_task = {ex.submit(_run, s, c, o): (s, c, o) for s, c, o in tasks}
                for fut in futures.as_completed(fut_to_task):
                    scene, cam, _ = fut_to_task[fut]
                    try:
                        fut.result()
                    except Exception as exc:  # noqa: BLE001
                        failures.append((scene, cam, repr(exc)))
                        _write(f"[error] {scene}/{cam}: {exc}")
                        if args.fail_fast:
                            for pending in fut_to_task:
                                if not pending.done():
                                    pending.cancel()
                            break
                    finally:
                        scene_progress.update(1)
        finally:
            scene_progress.close()

        if failures:
            _write(f"Finished with {len(failures)} failures (showing up to 20):")
            for scene, cam, err in failures[:20]:
                _write(f"  - {scene}/{cam}: {err}")
            raise SystemExit(1)
        _write(f"Finished preparing Hypersim: {total} sequences written under {args.out_root}")
        return

    if args.scene is None:
        raise SystemExit("--scene is required when not using --all-scenes")
    if args.out_dir is None:
        raise SystemExit("--out-dir is required in single-scene mode")

    _prepare_one(
        hypersim_root=args.hypersim_root,
        scene=args.scene,
        cam=str(args.cam),
        out_dir=args.out_dir,
        stride=args.stride,
        max_frames=args.max_frames,
        write_poses=bool(args.write_poses),
        baseline_virtual=float(args.baseline_virtual),
        fx=args.fx,
        fy=args.fy,
        fov_x_deg=float(args.fov_x_deg),
        skip_existing=bool(args.skip_existing),
        metadata_csv=metadata_csv,
        use_metadata_intrinsics=use_metadata_intrinsics,
        progress_position=0,
    )


if __name__ == "__main__":
    main()
