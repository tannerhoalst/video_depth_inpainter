"""Precompute motion-compensated depth residual features for ConfidenceNet."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import List

import numpy as np
import torch
from refiner_ssm.geometry import forward_warp
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Precompute confidence/mc artifacts.")
    p.add_argument(
        "--root",
        "--roots",
        dest="roots",
        type=Path,
        nargs="+",
        required=True,
        help="Prepared dataset root(s) containing per-sequence folders.",
    )
    p.add_argument("--prefix", default="mono")
    p.add_argument(
        "--invalid-fill",
        type=float,
        default=1.0,
        help="Sentinel value for invalid residuals.",
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--occlusion-tol", type=float, default=0.01)
    p.add_argument("--min-depth", type=float, default=1e-4)
    p.add_argument(
        "--pose-source",
        choices=["geometry", "gt", "gt_perturbed", "mixed"],
        default="geometry",
        help=(
            "Pose source for MC residual generation. "
            "'mixed' samples from explicit geometry, GT, and perturbed GT using "
            "--pose-mix-probs."
        ),
    )
    p.add_argument(
        "--pose-mix-probs",
        default="0.4,0.3,0.3",
        help="Comma-separated probabilities for mixed mode: geometry,gt,gt_perturbed.",
    )
    p.add_argument(
        "--pose-noise-rot-deg",
        type=float,
        default=0.5,
        help="Stddev (degrees) for random rotation in gt_perturbed mode.",
    )
    p.add_argument(
        "--pose-noise-trans",
        type=float,
        default=0.01,
        help="Stddev (meters) for random translation in gt_perturbed mode.",
    )
    p.add_argument("--pose-seed", type=int, default=0, help="RNG seed for pose source sampling.")
    p.add_argument("--geometry-artifact-id", default="geometry-v2")
    p.add_argument(
        "--precision",
        choices=["float32", "bfloat16", "float16"],
        default="float32",
    )
    return p.parse_args()


def _resolve_cuda_device(device_arg: str) -> torch.device:
    device = torch.device(device_arg)
    if device.type != "cuda":
        raise SystemExit(
            "MC precompute requires CUDA for production performance. "
            f"Got --device={device_arg!r}."
        )
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required but not available in this environment.")
    return device


def list_rgb(rgb_dir: Path) -> List[Path]:
    exts = {".png", ".jpg", ".jpeg"}
    files = sorted([p for p in rgb_dir.iterdir() if p.suffix.lower() in exts])
    if not files:
        raise ValueError(f"No RGB frames found in {rgb_dir}")
    return files


def _load_intrinsics(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Missing intrinsics file: {path}")
    K = np.load(path)
    if isinstance(K, np.lib.npyio.NpzFile):
        K = K[list(K.files)[0]]
    if K.shape != (3, 3) and (K.ndim != 3 or K.shape[1:] != (3, 3)):
        raise ValueError(f"Expected [3,3] or [T,3,3] intrinsics in {path}, got {K.shape}.")
    return K.astype(np.float32)


def _load_poses(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Missing poses file: {path}")
    poses = np.load(path)
    if isinstance(poses, np.lib.npyio.NpzFile):
        poses = poses[list(poses.files)[0]]
    poses = poses.astype(np.float32)
    if poses.ndim == 2 and poses.shape == (4, 4):
        poses = poses[None]
    if poses.ndim == 3 and poses.shape[1:] == (3, 4):
        pad = np.array([0, 0, 0, 1], dtype=np.float32).reshape(1, 1, 4)
        poses = np.concatenate([poses, np.repeat(pad, poses.shape[0], axis=0)], axis=1)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4):
        raise ValueError(f"Expected poses (N,4,4), got {poses.shape} in {path}.")
    return poses


def _load_invdepth(depthpro_dir: Path, prefix: str, idx: int) -> np.ndarray:
    path = depthpro_dir / "invdepth" / f"{prefix}_invdepth_{idx:06d}.npy"
    if not path.exists():
        raise FileNotFoundError(f"Missing DepthPro invdepth: {path}")
    inv = np.load(path).astype(np.float32)
    if inv.ndim != 2:
        raise ValueError(f"DepthPro invdepth must be HxW, got {inv.shape} at {path}")
    return inv


def _compute_rel(prev_twc: np.ndarray, curr_twc: np.ndarray) -> np.ndarray:
    """Return T_prev_to_curr = inv(T_wc_curr) @ T_wc_prev."""
    return (np.linalg.inv(curr_twc) @ prev_twc).astype(np.float32)


def _parse_pose_mix_probs(raw: str) -> tuple[float, float, float]:
    parts = [p.strip() for p in str(raw).split(",") if p.strip()]
    if len(parts) != 3:
        raise ValueError(
            "pose-mix-probs must contain exactly 3 comma-separated values: "
            "geometry,gt,gt_perturbed."
        )
    vals = np.asarray([float(p) for p in parts], dtype=np.float64)
    if not np.isfinite(vals).all() or np.any(vals < 0.0):
        raise ValueError(f"pose-mix-probs must be finite and non-negative, got {raw!r}.")
    s = float(vals.sum())
    if s <= 0.0:
        raise ValueError(f"pose-mix-probs must sum to > 0, got {raw!r}.")
    vals = vals / s
    return float(vals[0]), float(vals[1]), float(vals[2])


def _axis_angle_to_matrix(axis_angle: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(axis_angle))
    if theta < 1e-12:
        return np.eye(3, dtype=np.float32)
    axis = axis_angle / theta
    x, y, z = float(axis[0]), float(axis[1]), float(axis[2])
    c = math.cos(theta)
    s = math.sin(theta)
    one_c = 1.0 - c
    return np.array(
        [
            [c + x * x * one_c, x * y * one_c - z * s, x * z * one_c + y * s],
            [y * x * one_c + z * s, c + y * y * one_c, y * z * one_c - x * s],
            [z * x * one_c - y * s, z * y * one_c + x * s, c + z * z * one_c],
        ],
        dtype=np.float32,
    )


def _perturb_transform(
    T_gt: np.ndarray,
    *,
    rng: np.random.Generator,
    rot_deg_std: float,
    trans_std: float,
) -> np.ndarray:
    rot_rad_std = math.radians(max(float(rot_deg_std), 0.0))
    aa = rng.normal(loc=0.0, scale=rot_rad_std, size=(3,)).astype(np.float32)
    R_noise = _axis_angle_to_matrix(aa)
    t_noise = rng.normal(loc=0.0, scale=max(float(trans_std), 0.0), size=(3,)).astype(np.float32)
    noise = np.eye(4, dtype=np.float32)
    noise[:3, :3] = R_noise
    noise[:3, 3] = t_noise
    return (noise @ T_gt).astype(np.float32)


def _load_geometry_transform(
    seq_dir: Path,
    src_idx: int,
    dst_idx: int,
    artifact_id: str,
) -> np.ndarray | None:
    low, high = sorted((src_idx, dst_idx))
    path = (
        seq_dir
        / "geometry"
        / "pairs"
        / f"{low:06d}_{high:06d}_{artifact_id}.npz"
    )
    if not path.exists():
        return None
    metadata_path = path.with_suffix(".json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not bool(metadata.get("transform_valid", False)):
        return None
    with np.load(path, allow_pickle=False) as archive:
        transform = archive["transform_target_from_source"].astype(np.float32)
    return transform if src_idx == low else np.linalg.inv(transform).astype(np.float32)


def _compute_directional_residual(
    rho_src: torch.Tensor,
    rho_t: torch.Tensor,
    T_src_to_t: torch.Tensor,
    K: torch.Tensor,
    *,
    invalid_fill: float,
    occlusion_tol: float,
    min_depth: float,
) -> tuple[np.ndarray, np.ndarray]:
    eps = 1e-8
    depth_src = torch.where(
        rho_src > 0.0,
        1.0 / torch.clamp(rho_src, min=eps),
        torch.zeros_like(rho_src),
    )
    rho_src_warp, valid = forward_warp(
        rho_src,
        depth_src,
        T_src_to_t,
        K,
        occlusion_tol=float(occlusion_tol),
        min_depth=float(min_depth),
        transform_inverse_depth=True,
    )
    valid_b = (valid[:, 0] > 0.5) & torch.isfinite(rho_t[:, 0])
    resid = torch.full_like(rho_t[:, 0], float(invalid_fill))
    resid[valid_b] = (rho_t[:, 0][valid_b] - rho_src_warp[:, 0][valid_b]).abs()
    resid = resid.clamp_min(0.0)
    return (
        resid[0].detach().float().cpu().numpy().astype(np.float32),
        valid_b[0].to(dtype=torch.float32).detach().cpu().numpy().astype(np.float32),
    )


def precompute_mc_features_for_sequence(
    *,
    seq_dir: Path,
    prefix: str,
    invalid_fill: float,
    device: torch.device,
    dtype: torch.dtype,
    occlusion_tol: float,
    min_depth: float,
    pose_source: str = "geometry",
    pose_mix_probs: tuple[float, float, float] = (0.4, 0.3, 0.3),
    pose_noise_rot_deg: float = 0.5,
    pose_noise_trans: float = 0.01,
    pose_seed: int = 0,
    geometry_artifact_id: str = "geometry-v2",
) -> None:
    rgb_paths = list_rgb(seq_dir / "image")
    depthpro_dir = seq_dir / "depthpro"
    mc_dir = seq_dir / "confidence" / "mc"
    mc_dir.mkdir(parents=True, exist_ok=True)

    K_np = _load_intrinsics(seq_dir / "K.npy")
    pose_source_mode = str(pose_source).lower()
    if pose_source_mode not in {"geometry", "gt", "gt_perturbed", "mixed"}:
        raise ValueError(f"Unsupported pose_source={pose_source!r}.")
    poses_np = None
    if pose_source_mode != "geometry":
        poses_np = _load_poses(seq_dir / "poses.npy")
        if poses_np.shape[0] < len(rgb_paths):
            raise ValueError(f"Poses count {poses_np.shape[0]} < frame count {len(rgb_paths)}.")
    probs_geometry, probs_gt, probs_pert = pose_mix_probs
    source_names = np.array(["geometry", "gt", "gt_perturbed"], dtype=object)
    source_codes = {"geometry": 0, "gt": 1, "gt_perturbed": 2}
    probs = np.asarray([probs_geometry, probs_gt, probs_pert], dtype=np.float64)
    seq_seed = (int(pose_seed) + sum(seq_dir.as_posix().encode("utf-8"))) % (2**32)
    rng = np.random.default_rng(seq_seed)

    def _sample_source() -> str:
        if pose_source_mode != "mixed":
            return pose_source_mode
        choice = rng.choice(source_names, p=probs)
        return str(choice)

    def _direction_transform(
        src_idx: int, dst_idx: int
    ) -> tuple[np.ndarray | None, int]:
        src = _sample_source()
        if src == "geometry":
            return (
                _load_geometry_transform(
                    seq_dir, src_idx, dst_idx, geometry_artifact_id
                ),
                source_codes[src],
            )
        if poses_np is None:
            raise RuntimeError("GT pose source selected without poses.")
        T_gt = _compute_rel(poses_np[src_idx], poses_np[dst_idx])
        if src == "gt":
            return T_gt, source_codes[src]
        if src == "gt_perturbed":
            return (
                _perturb_transform(
                    T_gt,
                    rng=rng,
                    rot_deg_std=float(pose_noise_rot_deg),
                    trans_std=float(pose_noise_trans),
                ),
                source_codes[src],
            )
        raise RuntimeError(f"Unexpected pose source {src!r}.")

    mc_source_prev = np.full(len(rgb_paths), -1, dtype=np.int8)
    mc_source_next = np.full(len(rgb_paths), -1, dtype=np.int8)
    frame_iter = tqdm(
        range(len(rgb_paths)),
        desc=f"{seq_dir.name}: mc",
        unit="frame",
        leave=False,
        dynamic_ncols=True,
    )
    for idx in frame_iter:
        K_frame = K_np[idx] if K_np.ndim == 3 else K_np
        K = torch.from_numpy(K_frame).to(device=device, dtype=dtype).unsqueeze(0)
        rho_t_np = _load_invdepth(depthpro_dir, prefix, idx)
        rho_t = torch.from_numpy(rho_t_np).to(device=device, dtype=dtype).unsqueeze(0).unsqueeze(0)

        rho_resid_prev = np.full_like(rho_t_np, fill_value=float(invalid_fill), dtype=np.float32)
        rho_resid_next = np.full_like(rho_t_np, fill_value=float(invalid_fill), dtype=np.float32)
        mc_valid_prev = np.zeros_like(rho_t_np, dtype=np.float32)
        mc_valid_next = np.zeros_like(rho_t_np, dtype=np.float32)

        if idx > 0:
            rho_prev_np = _load_invdepth(depthpro_dir, prefix, idx - 1)
            rho_prev = torch.from_numpy(rho_prev_np).to(device=device, dtype=dtype)
            rho_prev = rho_prev.unsqueeze(0).unsqueeze(0)
            transform_prev, mc_source_prev[idx] = _direction_transform(idx - 1, idx)
            if transform_prev is not None:
                T_prev_to_t = torch.from_numpy(transform_prev).to(
                    device=device,
                    dtype=dtype,
                ).unsqueeze(0)
                rho_resid_prev, mc_valid_prev = _compute_directional_residual(
                    rho_prev,
                    rho_t,
                    T_prev_to_t,
                    K,
                    invalid_fill=float(invalid_fill),
                    occlusion_tol=float(occlusion_tol),
                    min_depth=float(min_depth),
                )

        if idx + 1 < len(rgb_paths):
            rho_next_np = _load_invdepth(depthpro_dir, prefix, idx + 1)
            rho_next = torch.from_numpy(rho_next_np).to(device=device, dtype=dtype)
            rho_next = rho_next.unsqueeze(0).unsqueeze(0)
            transform_next, mc_source_next[idx] = _direction_transform(idx + 1, idx)
            if transform_next is not None:
                T_next_to_t = torch.from_numpy(transform_next).to(
                    device=device,
                    dtype=dtype,
                ).unsqueeze(0)
                rho_resid_next, mc_valid_next = _compute_directional_residual(
                    rho_next,
                    rho_t,
                    T_next_to_t,
                    K,
                    invalid_fill=float(invalid_fill),
                    occlusion_tol=float(occlusion_tol),
                    min_depth=float(min_depth),
                )

        np.save(mc_dir / f"{prefix}_rho_resid_prev_filled_{idx:06d}.npy", rho_resid_prev)
        np.save(mc_dir / f"{prefix}_rho_resid_next_filled_{idx:06d}.npy", rho_resid_next)
        np.save(mc_dir / f"{prefix}_mc_valid_prev_{idx:06d}.npy", mc_valid_prev)
        np.save(mc_dir / f"{prefix}_mc_valid_next_{idx:06d}.npy", mc_valid_next)
    np.save(mc_dir / f"{prefix}_mc_source_prev.npy", mc_source_prev)
    np.save(mc_dir / f"{prefix}_mc_source_next.npy", mc_source_next)
    (mc_dir / f"{prefix}_mc_source_schema.json").write_text(
        json.dumps(
            {
                "schema": "confidence-mc-source/v1",
                "codes": {"invalid": -1, **source_codes},
                "pose_source_mode": pose_source_mode,
                "geometry_artifact_id": geometry_artifact_id,
                "pose_seed": int(pose_seed),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def _iter_sequences(root: Path) -> List[Path]:
    if (root / "image").is_dir():
        return [root]
    return [p for p in sorted(root.iterdir()) if p.is_dir() and (p / "image").is_dir()]


def main() -> None:
    args = parse_args()
    device = _resolve_cuda_device(args.device)
    dtype_map = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }
    dtype = dtype_map[str(args.precision)]

    failures: List[tuple[str, str]] = []
    total_sequences = 0

    for root in [Path(r) for r in args.roots]:
        if not root.exists():
            failures.append((str(root), f"Root not found: {root}"))
            print(f"[error] Root not found: {root}")
            continue
        seq_dirs = _iter_sequences(root)
        if not seq_dirs:
            failures.append((str(root), f"No sequence dirs with image/ under {root}"))
            print(f"[error] No sequence dirs with image/ under {root}")
            continue

        for seq_dir in tqdm(seq_dirs, desc=str(root), unit="seq", dynamic_ncols=True):
            try:
                required = [
                    seq_dir / "image",
                    seq_dir / "depthpro" / "invdepth",
                    seq_dir / "K.npy",
                ]
                if str(args.pose_source) != "geometry":
                    required.append(seq_dir / "poses.npy")
                missing = [str(p) for p in required if not p.exists()]
                if missing:
                    raise FileNotFoundError(f"Missing required artifacts: {', '.join(missing)}")
                precompute_mc_features_for_sequence(
                    seq_dir=seq_dir,
                    prefix=args.prefix,
                    invalid_fill=float(args.invalid_fill),
                    device=device,
                    dtype=dtype,
                    occlusion_tol=float(args.occlusion_tol),
                    min_depth=float(args.min_depth),
                    pose_source=str(args.pose_source),
                    pose_mix_probs=_parse_pose_mix_probs(str(args.pose_mix_probs)),
                    pose_noise_rot_deg=float(args.pose_noise_rot_deg),
                    pose_noise_trans=float(args.pose_noise_trans),
                    pose_seed=int(args.pose_seed),
                    geometry_artifact_id=str(args.geometry_artifact_id),
                )
                total_sequences += 1
            except Exception as exc:  # noqa: BLE001
                failures.append((str(seq_dir), repr(exc)))
                print(f"[error] {seq_dir}: {exc}")

    if failures:
        print(f"Finished with {len(failures)} failures (showing up to 20):")
        for name, err in failures[:20]:
            print(f"  - {name}: {err}")
        raise SystemExit(1)
    print(f"Finished preprocessing {total_sequences} sequences.")


if __name__ == "__main__":
    main()
