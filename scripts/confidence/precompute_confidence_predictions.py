"""Precompute ConfidenceNet predictions for prepared sequences."""

from __future__ import annotations

import argparse
import contextlib
import json
import pathlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from confidence.manifest_schema import load_manifest_sequences
from confidence.network.confidence_net import ConfidenceNet, ConfidenceNetConfig
from confidence.utils.conf_calibration import apply_calibration
from confidence.utils.conf_features import build_confidence_feature_stack
from confidence.utils.runtime_gating import compute_c_covis_sharp_bidirectional
from PIL import Image
from pose_ssm.checkpoint_io import load_pose_checkpoint, resolve_pose_model_config
from pose_ssm.geometry import pose_vec_to_matrix_np
from pose_ssm.model import MambaRGBDPose
from refiner_ssm.precompute_inputs import forward_warp_rho
from tqdm import tqdm


@dataclass(frozen=True)
class SequenceSpec:
    name: str
    rgb_dir: Path
    depthpro_dir: Path
    confidence_dir: Path
    prefix: str
    K: np.ndarray


@dataclass
class FrameData:
    rgb: torch.Tensor
    invdepth: torch.Tensor
    g_invdepth: torch.Tensor


def _list_rgb(rgb_dir: Path) -> List[Path]:
    exts = {".png", ".jpg", ".jpeg"}
    files = sorted([p for p in rgb_dir.iterdir() if p.suffix.lower() in exts])
    if not files:
        raise ValueError(f"No RGB frames found in {rgb_dir}")
    return files


def _load_rgb(path: Path) -> torch.Tensor:
    arr = np.array(Image.open(path).convert("RGB"), copy=True)
    return torch.from_numpy(arr).permute(2, 0, 1).float().div_(255.0)


def _load_depth(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        return np.load(path).astype(np.float32)
    if path.suffix.lower() == ".npz":
        with np.load(path) as data:
            return data[list(data.files)[0]].astype(np.float32)
    arr = np.array(Image.open(path), dtype=np.float32)
    return arr


def _load_invdepth(depthpro_dir: Path, prefix: str, idx: int) -> torch.Tensor:
    inv_path = depthpro_dir / "invdepth" / f"{prefix}_invdepth_{idx:06d}.npy"
    if inv_path.exists():
        inv = np.load(inv_path).astype(np.float32)
        return torch.from_numpy(inv)
    raise FileNotFoundError(f"Missing DepthPro invdepth: {inv_path}")


def _load_g_invdepth(depthpro_dir: Path, prefix: str, idx: int) -> torch.Tensor:
    path = depthpro_dir / f"{prefix}_g_invdepth_{idx:06d}.npy"
    if not path.exists():
        raise FileNotFoundError(f"Missing g_invdepth: {path}")
    return torch.from_numpy(np.load(path).astype(np.float32))


def _parse_manifest(path: Path) -> List[SequenceSpec]:
    entries = load_manifest_sequences(path)
    specs: List[SequenceSpec] = []
    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(f"Manifest sequence entry at index {idx} must be a mapping.")
        for required_key in ("rgb_dir", "depthpro_dir", "prefix"):
            value = entry.get(required_key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"Manifest sequence entry at index {idx} is missing required "
                    f"field '{required_key}'."
                )

        def _required_path(key: str) -> Path:
            raw = entry.get(key)
            if not isinstance(raw, str) or not raw.strip():
                raise ValueError(
                    f"Manifest sequence entry at index {idx} is missing required field '{key}'."
                )
            return Path(raw.strip())

        def _optional_path(key: str) -> Optional[Path]:
            raw = entry.get(key)
            if not isinstance(raw, str) or not raw.strip():
                return None
            return Path(raw.strip())

        rgb_dir = _required_path("rgb_dir")
        depthpro_dir = _required_path("depthpro_dir")
        confidence_dir = _optional_path("confidence_dir")
        if confidence_dir is None:
            labels_dir = _optional_path("labels_dir")
            if labels_dir is not None:
                confidence_dir = labels_dir.parent
            else:
                confidence_dir = rgb_dir.parent / "confidence"
        prefix = str(entry["prefix"]).strip()
        intrinsics = _optional_path("intrinsics_npy")
        if intrinsics is not None:
            if not intrinsics.exists():
                raise FileNotFoundError(f"intrinsics_npy does not exist: {intrinsics}")
            K = np.load(intrinsics).astype(np.float32)
        elif isinstance(entry.get("intrinsics"), (list, tuple)) and len(entry["intrinsics"]) == 4:
            fx, fy, cx, cy = [float(v) for v in entry["intrinsics"]]
            K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)
        else:
            inferred = rgb_dir.parent / "K.npy"
            if not inferred.exists():
                raise FileNotFoundError(
                    "Missing intrinsics for sequence. Provide 'intrinsics_npy' or "
                    f"'intrinsics' in manifest, or place K.npy at {inferred}."
                )
            K = np.load(inferred).astype(np.float32)
        if K.shape != (3, 3):
            raise ValueError(f"Expected intrinsics shape (3,3), got {K.shape}.")
        specs.append(
            SequenceSpec(
                name=entry.get("name", rgb_dir.parent.name),
                rgb_dir=rgb_dir,
                depthpro_dir=depthpro_dir,
                confidence_dir=confidence_dir,
                prefix=prefix,
                K=K,
            )
        )
    return specs


def _load_calibration(path: Optional[Path], eu_log_eps: float) -> Dict[str, object]:
    if path is None:
        return {"eu_log_eps": eu_log_eps}
    if not path.exists():
        raise FileNotFoundError(f"Calibration file not found: {path}")
    calib = json.loads(path.read_text())
    if "eu_log_eps" not in calib:
        calib["eu_log_eps"] = eu_log_eps
    return calib


def _save_outputs(
    out_dir: Path,
    prefix: str,
    frame_idx: int,
    outputs: Dict[str, torch.Tensor],
    *,
    include_pose_artifacts: bool,
) -> None:
    paths = {
        "c_depth": out_dir / f"{prefix}_c_depth_{frame_idx:06d}.npy",
        "c_covis_prev": out_dir / f"{prefix}_c_covis_prev_{frame_idx:06d}.npy",
        "c_covis_next": out_dir / f"{prefix}_c_covis_next_{frame_idx:06d}.npy",
        "c_covis_bi": out_dir / f"{prefix}_c_covis_bi_{frame_idx:06d}.npy",
        # Legacy compatibility aliases.
        "c_covis": out_dir / f"{prefix}_c_covis_{frame_idx:06d}.npy",
        "b_covis": out_dir / f"{prefix}_b_covis_{frame_idx:06d}.npy",
        "c_covis_sharp_prev": out_dir / f"{prefix}_c_covis_sharp_prev_{frame_idx:06d}.npy",
        "c_covis_sharp_next": out_dir / f"{prefix}_c_covis_sharp_next_{frame_idx:06d}.npy",
        "c_covis_sharp_bi": out_dir / f"{prefix}_c_covis_sharp_bi_{frame_idx:06d}.npy",
        # Legacy compatibility alias.
        "c_covis_sharp": out_dir / f"{prefix}_c_covis_sharp_{frame_idx:06d}.npy",
        "e_u": out_dir / f"{prefix}_e_u_{frame_idx:06d}.npy",
    }
    if include_pose_artifacts:
        paths["pose_rel"] = out_dir / f"{prefix}_pose_rel_{frame_idx:06d}.npy"
        paths["r_warp_hat"] = out_dir / f"{prefix}_r_warp_hat_{frame_idx:06d}.npy"
        paths["q_pose"] = out_dir / f"{prefix}_q_pose_{frame_idx:06d}.npy"
    for key, path in paths.items():
        value = outputs[key].float().detach().cpu().numpy().astype(np.float32)
        np.save(path, value)


def _iter_sequences(args: argparse.Namespace) -> List[SequenceSpec]:
    if args.manifest:
        return _parse_manifest(args.manifest)
    if args.seq_dir is None:
        raise SystemExit("Provide --seq-dir or --manifest.")
    seq_dir = args.seq_dir
    return [
        SequenceSpec(
            name=seq_dir.name,
            rgb_dir=seq_dir / "image",
            depthpro_dir=seq_dir / "depthpro",
            confidence_dir=seq_dir / "confidence",
            prefix=args.prefix,
            K=np.load(seq_dir / "K.npy").astype(np.float32),
        )
    ]


def _load_frame(
    rgb_paths: Sequence[Path], idx: int, depthpro_dir: Path, prefix: str, device: torch.device
) -> FrameData:
    rgb = _load_rgb(rgb_paths[idx]).to(device)
    invdepth = _load_invdepth(depthpro_dir, prefix, idx).to(device)
    g_invdepth = _load_g_invdepth(depthpro_dir, prefix, idx).to(device)
    return FrameData(rgb=rgb, invdepth=invdepth, g_invdepth=g_invdepth)


def _prepare_features(
    prev: FrameData,
    curr: FrameData,
    nxt: FrameData,
    *,
    rho_scale: float,
    local_norm_ksize: int,
) -> torch.Tensor:
    feats = build_confidence_feature_stack(
        inv_prev=prev.invdepth,
        inv_t=curr.invdepth,
        inv_next=nxt.invdepth,
        g_inv_prev=prev.g_invdepth,
        g_inv_t=curr.g_invdepth,
        g_inv_next=nxt.g_invdepth,
        rgb_prev=prev.rgb,
        rgb_t=curr.rgb,
        rgb_next=nxt.rgb,
        rho_scale=rho_scale,
        local_norm_ksize=local_norm_ksize,
    )
    return feats.unsqueeze(0)


def _process_sequence(
    spec: SequenceSpec,
    *,
    model: ConfidenceNet,
    pose_model: Optional[MambaRGBDPose],
    calib: Dict[str, object],
    device: torch.device,
    autocast_dtype: Optional[torch.dtype],
    args: argparse.Namespace,
) -> None:
    if not spec.rgb_dir.exists():
        raise SystemExit(f"Missing {spec.rgb_dir}")
    if not spec.depthpro_dir.exists():
        raise SystemExit(f"Missing {spec.depthpro_dir}")
    out_dir = args.out_dir or (spec.confidence_dir / args.out_subdir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rgb_paths = _list_rgb(spec.rgb_dir)
    n_frames = len(rgb_paths)
    if args.max_frames > 0:
        n_frames = min(n_frames, args.max_frames)
    if n_frames == 0:
        return

    prev_frame = _load_frame(rgb_paths, 0, spec.depthpro_dir, spec.prefix, device)
    curr_frame = prev_frame
    if n_frames > 1:
        next_frame = _load_frame(rgb_paths, 1, spec.depthpro_dir, spec.prefix, device)
    else:
        next_frame = curr_frame

    pending_feats: List[torch.Tensor] = []
    pending_ids: List[int] = []
    pending_prev_rgb: List[torch.Tensor] = []
    pending_prev_inv: List[torch.Tensor] = []
    pending_curr_rgb: List[torch.Tensor] = []
    pending_curr_inv: List[torch.Tensor] = []
    batch_size = max(1, int(args.batch_size))

    if autocast_dtype is not None:
        autocast_ctx = torch.autocast(device_type=device.type, dtype=autocast_dtype)
    else:
        autocast_ctx = contextlib.nullcontext()

    def _flush() -> None:
        if not pending_feats:
            return
        feats = torch.cat(pending_feats, dim=0)
        rgb_prev = torch.cat(pending_prev_rgb, dim=0)
        inv_prev = torch.cat(pending_prev_inv, dim=0)
        rgb_curr = torch.cat(pending_curr_rgb, dim=0)
        inv_curr = torch.cat(pending_curr_inv, dim=0)
        with torch.inference_mode():
            with autocast_ctx:
                out = model(feats)
                pose_rel = None
                q_pose = None
                if pose_model is not None:
                    pose_out = pose_model(rgb_prev, inv_prev, rgb_curr, inv_curr)
                    if isinstance(pose_out, tuple):
                        pose_rel, q_pose = pose_out
                    else:
                        pose_rel = pose_out
                        q_pose = torch.ones(
                            (pose_rel.shape[0],),
                            dtype=pose_rel.dtype,
                            device=pose_rel.device,
                        )
        out = apply_calibration(out, calib)
        for b, frame_idx in enumerate(pending_ids):
            c_covis_prev = out["c_covis_prev"][b, 0]
            c_covis_next = out["c_covis_next"][b, 0]
            c_covis_bi = out.get("c_covis_bi", None)
            if c_covis_bi is None:
                c_covis_bi = torch.maximum(c_covis_prev, c_covis_next)
            else:
                c_covis_bi = c_covis_bi[b, 0]
            b_covis = out["b_covis"][b, 0]
            c_covis_sharp_prev, c_covis_sharp_next, c_covis_sharp_bi = (
                compute_c_covis_sharp_bidirectional(
                    c_covis_prev,
                    c_covis_next,
                    b_covis,
                    beta=args.covis_sharp_beta,
                )
            )
            outputs = {
                "c_depth": out["c_depth"][b, 0],
                "c_covis_prev": c_covis_prev,
                "c_covis_next": c_covis_next,
                "c_covis_bi": c_covis_bi,
                "c_covis": c_covis_bi,
                "b_covis": b_covis,
                "c_covis_sharp_prev": c_covis_sharp_prev,
                "c_covis_sharp_next": c_covis_sharp_next,
                "c_covis_sharp_bi": c_covis_sharp_bi,
                "c_covis_sharp": c_covis_sharp_bi,
                "e_u": out["e_u"][b, 0],
            }
            if args.emit_pose_artifacts:
                if pose_rel is None:
                    raise RuntimeError("emit_pose_artifacts=True requires a loaded pose model.")
                if q_pose is None:
                    raise RuntimeError("emit_pose_artifacts=True requires q_pose from pose model.")
                pose_vec = pose_rel[b].detach().float().cpu().numpy().astype(np.float32)
                if frame_idx == 0:
                    r_warp_hat = np.zeros_like(
                        inv_curr[b, 0].detach().cpu().numpy().astype(np.float32)
                    )
                else:
                    rho_prev = inv_prev[b, 0].detach().cpu().numpy().astype(np.float32)
                    rho_curr = inv_curr[b, 0].detach().cpu().numpy().astype(np.float32)
                    depth_prev = np.zeros_like(rho_prev, dtype=np.float32)
                    valid = rho_prev > 1e-8
                    depth_prev[valid] = 1.0 / (rho_prev[valid] + 1e-8)
                    T_prev_to_curr = pose_vec_to_matrix_np(pose_vec)
                    rho_prev_warp, warp_mask = forward_warp_rho(
                        rho_prev=rho_prev,
                        depth_prev=depth_prev,
                        T_prev_to_curr=T_prev_to_curr,
                        K=spec.K,
                        occlusion_tol=float(args.occlusion_tol),
                        min_depth=float(args.min_depth),
                    )
                    r_warp_hat = np.abs(rho_curr - rho_prev_warp).astype(np.float32)
                    r_warp_hat = np.where(warp_mask > 0, r_warp_hat, 0.0).astype(np.float32)
                outputs["pose_rel"] = torch.from_numpy(pose_vec)
                outputs["r_warp_hat"] = torch.from_numpy(r_warp_hat)
                q_val = q_pose[b]
                outputs["q_pose"] = torch.full_like(out["c_depth"][b, 0], float(q_val.item()))
            _save_outputs(
                out_dir,
                spec.prefix,
                frame_idx,
                outputs,
                include_pose_artifacts=bool(args.emit_pose_artifacts),
            )
        pending_feats.clear()
        pending_ids.clear()
        pending_prev_rgb.clear()
        pending_prev_inv.clear()
        pending_curr_rgb.clear()
        pending_curr_inv.clear()

    for idx in tqdm(range(n_frames), desc=f"Predict {spec.name}", leave=False):
        prev = prev_frame
        curr = curr_frame
        nxt = next_frame

        feats = _prepare_features(
            prev,
            curr,
            nxt,
            rho_scale=args.rho_scale,
            local_norm_ksize=args.local_norm_ksize,
        )
        pending_feats.append(feats)
        pending_ids.append(idx)
        pending_prev_rgb.append(prev.rgb.unsqueeze(0))
        pending_prev_inv.append(prev.invdepth.unsqueeze(0).unsqueeze(0))
        pending_curr_rgb.append(curr.rgb.unsqueeze(0))
        pending_curr_inv.append(curr.invdepth.unsqueeze(0).unsqueeze(0))
        if len(pending_feats) >= batch_size:
            _flush()

        prev_frame = curr_frame
        curr_frame = next_frame
        next_idx = idx + 2
        if next_idx < n_frames:
            next_frame = _load_frame(rgb_paths, next_idx, spec.depthpro_dir, spec.prefix, device)
        else:
            next_frame = curr_frame

    _flush()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Precompute ConfidenceNet predicted outputs.")
    p.add_argument("--seq-dir", type=Path, help="Prepared sequence root directory.")
    p.add_argument("--manifest", type=Path, help="Manifest JSON listing sequences.")
    p.add_argument("--prefix", default="mono")
    p.add_argument("--out-dir", type=Path, help="Override output directory (single sequence only).")
    p.add_argument("--out-subdir", default="pred", help="Subdir under confidence/ for outputs.")
    p.add_argument(
        "--ckpt",
        type=Path,
        default=Path("checkpoints/confidence/confnet_epoch019.pt"),
        help="ConfidenceNet checkpoint.",
    )
    p.add_argument(
        "--calibration",
        type=str,
        default="calibrations/confidence.json",
        help="Calibration JSON (set to empty to disable).",
    )
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument(
        "--precision",
        default="auto",
        choices=["auto", "float32", "bfloat16", "float16"],
        help="Autocast precision for ConfidenceNet inference.",
    )
    p.add_argument("--rho-scale", type=float, default=2.0)
    p.add_argument("--local-norm-ksize", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument(
        "--emit-pose-artifacts",
        action="store_true",
        help="Also emit pose_rel and r_warp_hat using a PoseSSM checkpoint.",
    )
    p.add_argument(
        "--pose-ckpt",
        type=Path,
        default=Path("checkpoints/pose_ssm/pose_ssm_epoch019.pt"),
        help="PoseSSM checkpoint used when --emit-pose-artifacts is enabled.",
    )
    p.add_argument("--eu-log-eps", type=float, default=1e-3)
    p.add_argument("--covis-sharp-beta", type=float, default=0.5)
    p.add_argument("--occlusion-tol", type=float, default=0.01)
    p.add_argument("--min-depth", type=float, default=1e-4)
    return p.parse_args()


def _resolve_cuda_device(device_arg: str) -> torch.device:
    device = torch.device(device_arg)
    if device.type != "cuda":
        raise SystemExit(
            "Confidence precompute requires CUDA for production performance. "
            f"Got --device={device_arg!r}."
        )
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required but not available in this environment.")
    return device


def main() -> None:
    args = parse_args()
    if args.manifest is not None and args.out_dir is not None:
        raise SystemExit("--out-dir cannot be used with --manifest.")
    device = _resolve_cuda_device(args.device)
    prec_map = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }
    if args.precision == "auto":
        autocast_dtype = torch.bfloat16 if device.type == "cuda" else None
    elif args.precision == "float32":
        autocast_dtype = None
    else:
        autocast_dtype = prec_map[args.precision]
    if device.type != "cuda" and autocast_dtype == torch.float16:
        raise SystemExit("float16 autocast is only supported on CUDA devices.")
    if args.emit_pose_artifacts and not args.pose_ckpt.exists():
        raise SystemExit(f"--pose-ckpt does not exist: {args.pose_ckpt}")

    if hasattr(torch.serialization, "safe_globals"):
        safe_types = [ConfidenceNetConfig, pathlib.PosixPath, pathlib.WindowsPath]
        with torch.serialization.safe_globals(safe_types):
            ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    else:
        ckpt = torch.load(args.ckpt, map_location="cpu")
    conf_cfg_obj = ckpt.get("config")
    if isinstance(conf_cfg_obj, ConfidenceNetConfig):
        conf_cfg = conf_cfg_obj
    elif isinstance(conf_cfg_obj, dict):
        conf_cfg = ConfidenceNetConfig(
            **{
                k: v
                for k, v in conf_cfg_obj.items()
                if k in ConfidenceNetConfig.__dataclass_fields__
            }
        )
    else:
        conf_cfg = ConfidenceNetConfig()
    model = ConfidenceNet(conf_cfg).to(device)
    state = dict(ckpt["model"])
    # Backward-compatible conversion from legacy single covis head.
    if "head_covis.weight" in state and "head_covis_prev.weight" not in state:
        state["head_covis_prev.weight"] = state["head_covis.weight"]
        state["head_covis_next.weight"] = state["head_covis.weight"]
    if "head_covis.bias" in state and "head_covis_prev.bias" not in state:
        state["head_covis_prev.bias"] = state["head_covis.bias"]
        state["head_covis_next.bias"] = state["head_covis.bias"]
    load_result = model.load_state_dict(state, strict=False)
    if load_result.unexpected_keys:
        raise RuntimeError(
            "Confidence checkpoint/model mismatch: "
            f"unexpected={load_result.unexpected_keys[:8]}"
        )
    model.eval()

    pose_model: Optional[MambaRGBDPose] = None
    if args.emit_pose_artifacts:
        pose_ckpt = load_pose_checkpoint(args.pose_ckpt, require_optimizer=False)
        pose_cfg = resolve_pose_model_config(pose_ckpt)
        pose_model = MambaRGBDPose(pose_cfg).to(device)
        load_result = pose_model.load_state_dict(pose_ckpt["model"], strict=False)
        missing = [k for k in load_result.missing_keys if not k.startswith("q_head.")]
        if missing or load_result.unexpected_keys:
            raise RuntimeError(
                "Pose checkpoint/model mismatch: "
                f"missing={missing[:8]}, "
                f"unexpected={load_result.unexpected_keys[:8]}"
            )
        pose_model.eval()

    calib_raw = str(args.calibration).strip() if args.calibration is not None else ""
    calib_path = Path(calib_raw) if calib_raw else None
    calib = _load_calibration(calib_path, args.eu_log_eps)

    sequences = _iter_sequences(args)
    for spec in tqdm(sequences, desc="Sequences"):
        _process_sequence(
            spec,
            model=model,
            pose_model=pose_model,
            calib=calib,
            device=device,
            autocast_dtype=autocast_dtype,
            args=args,
        )


if __name__ == "__main__":
    main()
