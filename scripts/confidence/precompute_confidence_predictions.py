"""Precompute upgraded ConfidenceNet prediction artifacts."""

from __future__ import annotations

import argparse
import contextlib
import json
import pathlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from confidence.manifest_schema import load_manifest_sequences
from confidence.network.confidence_net import ConfidenceNet, ConfidenceNetConfig
from confidence.utils.conf_calibration import apply_calibration
from confidence.utils.conf_features import build_confidence_feature_stack, local_contrast_normalize
from confidence.utils.runtime_gating import (
    clamp_logvar_to_sigma,
    compute_bidirectional_support,
    compute_directional_support,
    compute_p_safe,
    compute_risk_median,
    compute_risk_quantile,
)
from PIL import Image
from scipy.stats import t as scipy_student_t
from tqdm import tqdm

from geometry_engine import GeometryFrameAccessor


@dataclass(frozen=True)
class SequenceSpec:
    name: str
    rgb_dir: Path
    depthpro_dir: Path
    confidence_dir: Path
    mprev_dir: Path
    mnext_dir: Path
    mc_dir: Path
    prefix: str
    m_scale: float
    u_scale: float
    geometry_pairs_dir: Path | None = None
    geometry_artifact_id: str = "geometry-v2"


@dataclass
class FrameData:
    rgb: torch.Tensor
    invdepth: torch.Tensor
    g_invdepth: torch.Tensor


def _list_rgb(rgb_dir: Path) -> List[Path]:
    files = sorted([p for p in rgb_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}])
    if not files:
        raise ValueError(f"No RGB frames found in {rgb_dir}")
    return files


def _load_rgb(path: Path) -> torch.Tensor:
    arr = np.array(Image.open(path).convert("RGB"), copy=True)
    return torch.from_numpy(arr).permute(2, 0, 1).float().div_(255.0)


def _load_invdepth(depthpro_dir: Path, prefix: str, idx: int) -> torch.Tensor:
    path = depthpro_dir / "invdepth" / f"{prefix}_invdepth_{idx:06d}.npy"
    if not path.exists():
        raise FileNotFoundError(f"Missing DepthPro invdepth: {path}")
    return torch.from_numpy(np.load(path).astype(np.float32))


def _load_g_invdepth(depthpro_dir: Path, prefix: str, idx: int) -> torch.Tensor:
    path = depthpro_dir / f"{prefix}_g_invdepth_{idx:06d}.npy"
    if not path.exists():
        raise FileNotFoundError(f"Missing g_invdepth: {path}")
    return torch.from_numpy(np.load(path).astype(np.float32))


def _load_map(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(path)
    return np.load(path).astype(np.float32)


def _parse_manifest(path: Path) -> List[SequenceSpec]:
    entries = load_manifest_sequences(path)
    specs: List[SequenceSpec] = []
    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(f"Manifest entry {idx} must be a mapping.")
        required = (
            "rgb_dir",
            "depthpro_dir",
            "confidence_dir",
            "mc_dir",
            "mprev_dir",
            "mnext_dir",
            "prefix",
        )
        for key in required:
            value = entry.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Manifest entry {idx} missing required field '{key}'.")
        rgb_dir = Path(str(entry["rgb_dir"]).strip())
        depthpro_dir = Path(str(entry["depthpro_dir"]).strip())
        confidence_dir = Path(str(entry["confidence_dir"]).strip())
        mc_dir = Path(str(entry["mc_dir"]).strip())
        mprev_dir = Path(str(entry["mprev_dir"]).strip())
        mnext_dir = Path(str(entry["mnext_dir"]).strip())
        prefix = str(entry["prefix"]).strip()
        meta_dir = confidence_dir / "meta"
        m_scale_path = meta_dir / f"{prefix}_m_scale.npy"
        u_scale_path = meta_dir / f"{prefix}_u_scale.npy"
        if not m_scale_path.exists():
            raise FileNotFoundError(f"Missing required scale artifact: {m_scale_path}")
        if not u_scale_path.exists():
            raise FileNotFoundError(f"Missing required scale artifact: {u_scale_path}")
        m_scale = float(np.load(m_scale_path).reshape(-1)[0])
        u_scale = float(np.load(u_scale_path).reshape(-1)[0])
        specs.append(
            SequenceSpec(
                name=str(entry.get("name", rgb_dir.parent.name)),
                rgb_dir=rgb_dir,
                depthpro_dir=depthpro_dir,
                confidence_dir=confidence_dir,
                mprev_dir=mprev_dir,
                mnext_dir=mnext_dir,
                mc_dir=mc_dir,
                prefix=prefix,
                m_scale=m_scale,
                u_scale=u_scale,
                geometry_pairs_dir=(
                    Path(str(entry["geometry_pairs_dir"]).strip())
                    if str(entry.get("geometry_pairs_dir", "")).strip()
                    else None
                ),
                geometry_artifact_id=str(
                    entry.get("geometry_artifact_id", "geometry-v2")
                ).strip(),
            )
        )
    return specs


def _load_calibration(path: Optional[Path]) -> Dict[str, object]:
    if path is None:
        return {}
    if not path.exists():
        raise FileNotFoundError(f"Calibration file not found: {path}")
    return json.loads(path.read_text())


def _load_frame(
    rgb_paths: Sequence[Path],
    idx: int,
    depthpro_dir: Path,
    prefix: str,
    device: torch.device,
) -> FrameData:
    return FrameData(
        rgb=_load_rgb(rgb_paths[idx]).to(device),
        invdepth=_load_invdepth(depthpro_dir, prefix, idx).to(device),
        g_invdepth=_load_g_invdepth(depthpro_dir, prefix, idx).to(device),
    )


def _sample_map_bilinear(
    src: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    valid: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    h, w = src.shape
    if w > 1:
        grid_x = 2.0 * (u / float(w - 1)) - 1.0
    else:
        grid_x = torch.zeros_like(u)
    if h > 1:
        grid_y = 2.0 * (v / float(h - 1)) - 1.0
    else:
        grid_y = torch.zeros_like(v)
    grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)
    sampled = torch.nn.functional.grid_sample(
        src.unsqueeze(0).unsqueeze(0),
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )[0, 0]
    in_bounds = (u >= 0.0) & (u <= float(w - 1)) & (v >= 0.0) & (v <= float(h - 1))
    valid_out = (valid > 0.5) & in_bounds & torch.isfinite(u) & torch.isfinite(v)
    return sampled, valid_out


def _load_motion_map(maps_dir: Path, prefix: str, idx: int, name: str) -> torch.Tensor:
    path = maps_dir / f"{prefix}_{name}_{idx:06d}.npy"
    arr = _load_map(path)
    if arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError(f"Motion map {path} must be HxWx3.")
    return torch.from_numpy(arr)


def _luma(rgb: torch.Tensor) -> torch.Tensor:
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]


def _online_y_resid(
    *,
    rgb_src: torch.Tensor,
    rgb_t: torch.Tensor,
    motion_map: torch.Tensor,
    mc_valid: torch.Tensor,
    local_norm_ksize: int,
) -> torch.Tensor:
    y_src = local_contrast_normalize(_luma(rgb_src), ksize=local_norm_ksize)
    y_t = local_contrast_normalize(_luma(rgb_t), ksize=local_norm_ksize)
    src_warp, valid_img = _sample_map_bilinear(
        y_src,
        motion_map[..., 0],
        motion_map[..., 1],
        motion_map[..., 2],
    )
    valid = valid_img & (mc_valid > 0.5)
    resid = torch.ones_like(y_t)
    resid[valid] = (y_t[valid] - src_warp[valid]).abs()
    return torch.clamp(resid, 0.0, 1.0)


def _load_mc(spec: SequenceSpec, frame_idx: int, key: str) -> torch.Tensor:
    path = spec.mc_dir / f"{spec.prefix}_{key}_{frame_idx:06d}.npy"
    if not path.exists():
        raise FileNotFoundError(path)
    return torch.from_numpy(np.load(path).astype(np.float32))


def _save(path: Path, tensor: torch.Tensor) -> None:
    np.save(path, tensor.float().detach().cpu().numpy().astype(np.float32))


def _save_outputs(
    out_dir: Path,
    prefix: str,
    frame_idx: int,
    outputs: Dict[str, torch.Tensor],
) -> None:
    for key, value in outputs.items():
        _save(out_dir / f"{prefix}_{key}_{frame_idx:06d}.npy", value)


def _process_sequence(
    spec: SequenceSpec,
    *,
    model: ConfidenceNet,
    calib: Dict[str, object],
    device: torch.device,
    autocast_dtype: Optional[torch.dtype],
    args: argparse.Namespace,
) -> None:
    out_dir = args.out_dir or (spec.confidence_dir / args.out_subdir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rgb_paths = _list_rgb(spec.rgb_dir)
    n_frames = len(rgb_paths)
    if args.max_frames > 0:
        n_frames = min(n_frames, args.max_frames)
    if n_frames == 0:
        return
    t_quantile_u = float(scipy_student_t.ppf(float(args.q_u), df=float(args.student_nu)))
    t_quantile_m = float(scipy_student_t.ppf(float(args.q_m), df=float(args.student_nu)))
    if not np.isfinite(t_quantile_u) or not np.isfinite(t_quantile_m):
        raise ValueError(
            "Failed to compute finite Student-t quantiles from "
            f"q_u={args.q_u}, q_m={args.q_m}, nu={args.student_nu}."
        )

    prev_frame = _load_frame(rgb_paths, 0, spec.depthpro_dir, spec.prefix, device)
    curr_frame = prev_frame
    next_frame = (
        _load_frame(rgb_paths, 1, spec.depthpro_dir, spec.prefix, device)
        if n_frames > 1
        else curr_frame
    )
    geometry = (
        GeometryFrameAccessor(
            spec.geometry_pairs_dir,
            spec.geometry_artifact_id,
            tuple(curr_frame.invdepth.shape),
        )
        if spec.geometry_pairs_dir is not None
        else None
    )

    autocast_ctx = (
        torch.autocast(device_type=device.type, dtype=autocast_dtype)
        if autocast_dtype is not None
        else contextlib.nullcontext()
    )
    for idx in tqdm(range(n_frames), desc=f"Predict {spec.name}", leave=False):
        if geometry is None:
            previous_evidence = next_evidence = None
            m_prev = _load_motion_map(spec.mprev_dir, spec.prefix, idx, "M_prev").to(device)
            m_next = _load_motion_map(spec.mnext_dir, spec.prefix, idx, "M_next").to(device)
        else:
            previous_evidence = geometry.previous(idx)
            next_evidence = geometry.next(idx)
            m_prev = torch.from_numpy(previous_evidence.motion_map).to(device)
            m_next = torch.from_numpy(next_evidence.motion_map).to(device)

        rho_resid_prev = _load_mc(spec, idx, "rho_resid_prev_filled").to(device)
        rho_resid_next = _load_mc(spec, idx, "rho_resid_next_filled").to(device)
        valid_prev = _load_mc(spec, idx, "mc_valid_prev").to(device)
        valid_next = _load_mc(spec, idx, "mc_valid_next").to(device)

        y_resid_prev = _online_y_resid(
            rgb_src=prev_frame.rgb,
            rgb_t=curr_frame.rgb,
            motion_map=m_prev,
            mc_valid=valid_prev,
            local_norm_ksize=int(args.local_norm_ksize),
        )
        y_resid_next = _online_y_resid(
            rgb_src=next_frame.rgb,
            rgb_t=curr_frame.rgb,
            motion_map=m_next,
            mc_valid=valid_next,
            local_norm_ksize=int(args.local_norm_ksize),
        )

        feats = build_confidence_feature_stack(
            inv_t=curr_frame.invdepth,
            g_inv_t=curr_frame.g_invdepth,
            rgb_t=curr_frame.rgb,
            rho_resid_prev_filled=rho_resid_prev,
            rho_resid_next_filled=rho_resid_next,
            y_resid_prev_filled=y_resid_prev,
            y_resid_next_filled=y_resid_next,
            valid_prev_mc=valid_prev,
            valid_next_mc=valid_next,
            rho_scale=float(args.rho_scale),
            rho_resid_scale=float(args.rho_resid_scale),
        ).unsqueeze(0)

        if previous_evidence is None or next_evidence is None:
            geometry_reliability_prev = _load_mc(
                spec, idx, "geometry_reliability_prev"
            ).to(device)
            geometry_reliability_next = _load_mc(
                spec, idx, "geometry_reliability_next"
            ).to(device)
            static_probability_prev = _load_mc(
                spec, idx, "static_probability_prev"
            ).to(device)
            static_probability_next = _load_mc(
                spec, idx, "static_probability_next"
            ).to(device)
            flow_confidence = _load_mc(spec, idx, "flow_confidence").to(device)
            dynamic_probability = _load_mc(spec, idx, "dynamic_probability").to(device)
        else:
            geometry_reliability_prev = torch.from_numpy(
                previous_evidence.geometry_reliability
            ).to(device)
            geometry_reliability_next = torch.from_numpy(
                next_evidence.geometry_reliability
            ).to(device)
            static_probability_prev = torch.from_numpy(
                previous_evidence.static_probability
            ).to(device)
            static_probability_next = torch.from_numpy(
                next_evidence.static_probability
            ).to(device)
            flow_confidence = torch.minimum(
                torch.from_numpy(previous_evidence.flow_confidence),
                torch.from_numpy(next_evidence.flow_confidence),
            ).to(device)
            dynamic_probability = torch.maximum(
                torch.from_numpy(previous_evidence.dynamic_probability),
                torch.from_numpy(next_evidence.dynamic_probability),
            ).to(device)

        with torch.inference_mode(), autocast_ctx:
            out = model(feats)
        out = apply_calibration(out, calib)

        eu_mu_prev = out["eu_mu_prev"][0, 0]
        eu_logvar_prev = out["eu_logvar_prev"][0, 0]
        eu_mu_next = out["eu_mu_next"][0, 0]
        eu_logvar_next = out["eu_logvar_next"][0, 0]
        m_mu = out["m_mu"][0, 0]
        m_logvar = out["m_logvar"][0, 0]
        c_covis_prev = out["c_covis_sharp_prev"][0, 0]
        c_covis_next = out["c_covis_sharp_next"][0, 0]
        c_covis_bi = out["c_covis_sharp_bi"][0, 0]
        b_covis = out["b_covis"][0, 0]

        sigma_u_prev = clamp_logvar_to_sigma(
            eu_logvar_prev,
            v_min=float(args.v_u_min),
            v_max=float(args.v_u_max),
        )
        sigma_u_next = clamp_logvar_to_sigma(
            eu_logvar_next,
            v_min=float(args.v_u_min),
            v_max=float(args.v_u_max),
        )
        sigma_m = clamp_logvar_to_sigma(
            m_logvar,
            v_min=float(args.v_m_min),
            v_max=float(args.v_m_max),
        )
        e_u_med_prev = compute_risk_median(eu_mu_prev, eps=float(args.eps_u))
        e_u_med_next = compute_risk_median(eu_mu_next, eps=float(args.eps_u))
        e_u_risk_prev = compute_risk_quantile(
            eu_mu_prev,
            sigma_u_prev,
            t_quantile=t_quantile_u,
            eps=float(args.eps_u),
        )
        e_u_risk_next = compute_risk_quantile(
            eu_mu_next,
            sigma_u_next,
            t_quantile=t_quantile_u,
            eps=float(args.eps_u),
        )
        e_m_med = compute_risk_median(m_mu, eps=float(args.eps_m))
        e_m_risk = compute_risk_quantile(
            m_mu,
            sigma_m,
            t_quantile=t_quantile_m,
            eps=float(args.eps_m),
        )
        p_safe_prev = compute_p_safe(
            eu_mu_prev,
            sigma_u_prev,
            delta_u_tol=float(args.delta_u_tol),
            eps_u=float(args.eps_u),
            nu=float(args.student_nu),
        )
        p_safe_next = compute_p_safe(
            eu_mu_next,
            sigma_u_next,
            delta_u_tol=float(args.delta_u_tol),
            eps_u=float(args.eps_u),
            nu=float(args.student_nu),
        )
        p_metric_safe = compute_p_safe(
            m_mu,
            sigma_m,
            delta_u_tol=float(args.delta_rel_tol),
            eps_u=float(args.eps_m),
            nu=float(args.student_nu),
        )

        support_prev = compute_directional_support(
            valid_prev,
            c_covis_prev,
            p_safe_prev,
            geometry_reliability_prev,
            static_probability_prev,
        )
        support_next = compute_directional_support(
            valid_next,
            c_covis_next,
            p_safe_next,
            geometry_reliability_next,
            static_probability_next,
        )
        support = compute_bidirectional_support(support_prev, support_next)

        z_u_risk_prev = (
            torch.log(e_u_risk_prev + float(args.eps_u))
            - float(args.mu_u_logrisk_train)
        ) / max(float(args.sigma_u_logrisk_train), 1e-6)
        z_u_risk_next = (
            torch.log(e_u_risk_next + float(args.eps_u))
            - float(args.mu_u_logrisk_train)
        ) / max(float(args.sigma_u_logrisk_train), 1e-6)
        z_u_risk_prev = torch.clamp(
            z_u_risk_prev,
            min=-float(args.z_u_risk_max),
            max=float(args.z_u_risk_max),
        )
        z_u_risk_next = torch.clamp(
            z_u_risk_next,
            min=-float(args.z_u_risk_max),
            max=float(args.z_u_risk_max),
        )
        z_u_risk_prev = torch.where(
            valid_prev > 0.5,
            z_u_risk_prev,
            torch.full_like(z_u_risk_prev, float(args.z_u_risk_max)),
        )
        z_u_risk_next = torch.where(
            valid_next > 0.5,
            z_u_risk_next,
            torch.full_like(z_u_risk_next, float(args.z_u_risk_max)),
        )
        e_m_risk_norm = torch.clamp(e_m_risk / max(spec.m_scale, 1e-6), 0.0, 1.0)

        outputs: Dict[str, torch.Tensor] = {
            "eu_mu_prev": eu_mu_prev,
            "eu_logvar_prev": eu_logvar_prev,
            "eu_mu_next": eu_mu_next,
            "eu_logvar_next": eu_logvar_next,
            "e_u_med_prev": e_u_med_prev,
            "e_u_med_next": e_u_med_next,
            f"e_u_risk_prev_q{int(round(float(args.q_u) * 100)):02d}": e_u_risk_prev,
            f"e_u_risk_next_q{int(round(float(args.q_u) * 100)):02d}": e_u_risk_next,
            "z_u_risk_prev": z_u_risk_prev,
            "z_u_risk_next": z_u_risk_next,
            "p_safe_prev": p_safe_prev,
            "p_safe_next": p_safe_next,
            "support_prev": support_prev,
            "support_next": support_next,
            "support": support,
            "m_mu": m_mu,
            "m_logvar": m_logvar,
            "e_m_med": e_m_med,
            f"e_m_risk_q{int(round(float(args.q_m) * 100)):02d}": e_m_risk,
            "e_m_risk_norm": e_m_risk_norm,
            "p_metric_safe": p_metric_safe,
            "b_covis": b_covis,
            "c_covis_sharp_prev": c_covis_prev,
            "c_covis_sharp_next": c_covis_next,
            "c_covis_sharp_bi": c_covis_bi,
            "rigid_residual_prev": rho_resid_prev,
            "rigid_residual_next": rho_resid_next,
            "rigid_valid_prev": valid_prev,
            "rigid_valid_next": valid_next,
            "geometry_reliability_prev": geometry_reliability_prev,
            "geometry_reliability_next": geometry_reliability_next,
            "static_probability_prev": static_probability_prev,
            "static_probability_next": static_probability_next,
            "flow_confidence": flow_confidence,
            "dynamic_probability": dynamic_probability,
        }
        _save_outputs(out_dir, spec.prefix, idx, outputs)

        prev_frame = curr_frame
        curr_frame = next_frame
        next_idx = idx + 2
        next_frame = (
            _load_frame(rgb_paths, next_idx, spec.depthpro_dir, spec.prefix, device)
            if next_idx < n_frames
            else curr_frame
        )


def _iter_sequences(args: argparse.Namespace) -> List[SequenceSpec]:
    if args.manifest is not None:
        return _parse_manifest(args.manifest)
    if args.seq_dir is None:
        raise SystemExit("Provide --seq-dir or --manifest.")
    seq_dir = args.seq_dir
    prefix = args.prefix
    meta_dir = seq_dir / "confidence" / "meta"
    m_scale = float(np.load(meta_dir / f"{prefix}_m_scale.npy").reshape(-1)[0])
    u_scale = float(np.load(meta_dir / f"{prefix}_u_scale.npy").reshape(-1)[0])
    return [
        SequenceSpec(
            name=seq_dir.name,
            rgb_dir=seq_dir / "image",
            depthpro_dir=seq_dir / "depthpro",
            confidence_dir=seq_dir / "confidence",
            mprev_dir=seq_dir / "geometry" / "maps",
            mnext_dir=seq_dir / "geometry" / "maps",
            mc_dir=seq_dir / "confidence" / "mc",
            prefix=prefix,
            m_scale=m_scale,
            u_scale=u_scale,
            geometry_pairs_dir=seq_dir / "geometry" / "pairs",
            geometry_artifact_id=args.geometry_artifact_id,
        )
    ]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Precompute upgraded ConfidenceNet predicted outputs.")
    p.add_argument("--seq-dir", type=Path)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--prefix", default="mono")
    p.add_argument("--geometry-artifact-id", default="geometry-v2")
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--out-subdir", default="pred")
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--calibration", type=str, default="")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument(
        "--precision",
        choices=["auto", "float32", "bfloat16", "float16"],
        default="auto",
    )
    p.add_argument("--rho-scale", type=float, default=2.0)
    p.add_argument("--rho-resid-scale", type=float, default=1.0)
    p.add_argument("--local-norm-ksize", type=int, default=5)
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--delta-u-tol", type=float, default=1.5)
    p.add_argument("--delta-rel-tol", type=float, default=0.1)
    p.add_argument("--eps-u", type=float, default=1e-2)
    p.add_argument("--eps-m", type=float, default=1e-3)
    p.add_argument("--v-u-min", type=float, default=2.0 * np.log(0.05))
    p.add_argument("--v-u-max", type=float, default=2.0 * np.log(2.0))
    p.add_argument("--v-m-min", type=float, default=2.0 * np.log(0.05))
    p.add_argument("--v-m-max", type=float, default=2.0 * np.log(2.0))
    p.add_argument("--student-nu", type=float, default=3.0)
    p.add_argument("--q-u", type=float, default=0.90)
    p.add_argument("--q-m", type=float, default=0.90)
    p.add_argument("--mu-u-logrisk-train", type=float, default=0.0)
    p.add_argument("--sigma-u-logrisk-train", type=float, default=1.0)
    p.add_argument("--z-u-risk-max", type=float, default=5.0)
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

    if hasattr(torch.serialization, "safe_globals"):
        with torch.serialization.safe_globals(
            [ConfidenceNetConfig, pathlib.PosixPath, pathlib.WindowsPath]
        ):
            ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    else:
        ckpt = torch.load(args.ckpt, map_location="cpu")

    cfg_obj = ckpt.get("config")
    if isinstance(cfg_obj, ConfidenceNetConfig):
        conf_cfg = cfg_obj
    elif isinstance(cfg_obj, dict):
        conf_cfg = ConfidenceNetConfig(
            **{k: v for k, v in cfg_obj.items() if k in ConfidenceNetConfig.__dataclass_fields__}
        )
    else:
        conf_cfg = ConfidenceNetConfig()
    model = ConfidenceNet(conf_cfg).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    calib = _load_calibration(Path(args.calibration) if str(args.calibration).strip() else None)
    sequences = _iter_sequences(args)

    if args.precision == "auto":
        autocast_dtype = torch.bfloat16
    elif args.precision == "float32":
        autocast_dtype = None
    elif args.precision == "bfloat16":
        autocast_dtype = torch.bfloat16
    else:
        autocast_dtype = torch.float16

    for spec in tqdm(sequences, desc="Sequences"):
        _process_sequence(
            spec,
            model=model,
            calib=calib,
            device=device,
            autocast_dtype=autocast_dtype,
            args=args,
        )


if __name__ == "__main__":
    main()
