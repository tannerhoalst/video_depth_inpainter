"""Run DepthPro + ConfidenceNet + SSM refiner on a video and write a depth MP4."""

from __future__ import annotations

import argparse
import inspect
import json
import math
import pathlib
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any, Optional, Protocol, Sequence, cast

import depth_pro
import matplotlib.cm as cm
import numpy as np
import pycuda.driver as cuda
import PyNvVideoCodec as nvc
import torch
from confidence.config_io import load_config
from confidence.network.confidence_net import ConfidenceNet, ConfidenceNetConfig
from confidence.utils.conf_calibration import apply_calibration
from confidence.utils.conf_features import (
    build_confidence_feature_stack,
    grad_mag,
    local_contrast_normalize,
)
from confidence.utils.runtime_gating import (
    clamp_logvar_to_sigma,
    compute_c_covis_sharp_bidirectional,
    compute_p_safe,
    compute_risk_quantile,
    compute_support,
    compute_temporal_disagreement,
)
from confidence.utils.u_scale import resolve_u_scale_value
from pose_ssm.checkpoint_io import load_pose_checkpoint, resolve_pose_model_config
from pose_ssm.geometry import pose_vec_to_matrix_torch
from pose_ssm.model import MambaRGBDPose, pose_weight_from_output
from refiner_ssm.geometry import forward_warp
from refiner_ssm.streaming_common import (
    resolve_interval_frames,
    resolve_per_frame_scale,
)
from scipy.stats import t as scipy_student_t
from torch.utils import dlpack as torch_dlpack

from refiner_ssm import SSMInputs, SSMRefiner, SSMRefinerConfig


class _StreamMetadata(Protocol):
    width: int
    height: int
    average_fps: float
    num_frames: int


class _DecoderProtocol(Protocol):
    def get_batch_frames(self, batch_size: int) -> Sequence[object]: ...

    def get_stream_metadata(self) -> _StreamMetadata: ...


class _EncoderProtocol(Protocol):
    def Encode(self, frame_chw_uint8: torch.Tensor, pic_flags: int = 0) -> bytes: ...

    def EndEncode(self) -> bytes: ...


@dataclass
class FrameData:
    rgb_uint8: torch.Tensor  # 3xHxW uint8 on GPU
    rgb_float: torch.Tensor  # 3xHxW float in [0,1]
    depth: torch.Tensor  # HxW float
    invdepth: torch.Tensor  # HxW float
    g_invdepth: torch.Tensor  # HxW float


def _default_intrinsics(height: int, width: int, focal_px: Optional[float] = None) -> np.ndarray:
    focal = float(focal_px) if focal_px is not None and focal_px > 0 else float(max(height, width))
    cx = 0.5 * float(width - 1)
    cy = 0.5 * float(height - 1)
    return np.array([[focal, 0.0, cx], [0.0, focal, cy], [0.0, 0.0, 1.0]], dtype=np.float32)


def parse_args() -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, help="Optional YAML/JSON config.")
    pre_args, _ = pre.parse_known_args()
    defaults = load_config(pre_args.config)

    parser = argparse.ArgumentParser(
        description="Run DepthPro + ConfidenceNet + SSM refiner on a video."
    )
    parser.add_argument("--config", type=Path, help="Optional YAML/JSON config.")
    parser.add_argument("--video", type=Path, required=True, help="Input video path.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory for outputs.")
    parser.add_argument(
        "--format",
        choices=["npy", "mp4"],
        default="mp4",
        help="Output format: per-frame .npy depth maps or a colorized .mp4.",
    )
    parser.add_argument("--gpu-id", type=int, default=0, help="CUDA GPU id to use.")
    parser.add_argument("--bitrate", default="10M", help="Target bitrate for encoded mp4.")
    parser.add_argument("--gop", default="30", help="GOP size (frames).")
    parser.add_argument("--preset", default="p4", help="NVENC preset (p1..p7).")
    parser.add_argument(
        "--surface-count",
        type=int,
        default=0,
        help="NVENC surface pool size (0 = driver default).",
    )
    parser.add_argument(
        "--precision",
        default="auto",
        choices=["auto", "float32", "bfloat16", "float16"],
        help="Autocast precision for DepthPro inference.",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Enable torch.compile for the DepthPro model (CUDA only).",
    )
    parser.add_argument(
        "--resize-scale",
        type=float,
        default=1.0,
        help="Optional uniform resize factor for frames (e.g., 0.5 halves resolution).",
    )
    parser.add_argument(
        "--max-side",
        type=int,
        default=0,
        help="Optional max side length for frames; keeps aspect ratio (no upscaling).",
    )
    parser.add_argument(
        "--conf-ckpt",
        type=Path,
        default=Path("checkpoints/confidence/confnet_epoch019.pt"),
        help="ConfidenceNet checkpoint.",
    )
    parser.add_argument(
        "--conf-calibration",
        type=Path,
        default=Path("calibrations/confidence.json"),
        help="ConfidenceNet calibration JSON (set to empty to disable).",
    )
    parser.add_argument(
        "--ssm-ckpt",
        type=Path,
        default=Path("checkpoints/refiner_ssm/ssm_refiner_epoch_005.pt"),
        help="SSM refiner checkpoint.",
    )
    parser.add_argument(
        "--pose-ckpt",
        type=Path,
        default=Path("checkpoints/pose_ssm/pose_ssm_epoch019.pt"),
        help="PoseSSM checkpoint used for pose_rel/r_warp_hat generation.",
    )
    parser.add_argument(
        "--rho-scale",
        type=float,
        default=2.0,
        help="Normalization clamp for inverse depth in ConfidenceNet features.",
    )
    parser.add_argument(
        "--local-norm-ksize",
        type=int,
        default=5,
        help="Local normalization kernel size for ConfidenceNet features.",
    )
    parser.add_argument(
        "--rho-diff-scale",
        type=float,
        default=0.1,
        help="Scale for f_flicker normalization.",
    )
    parser.add_argument(
        "--rho-diff-scale-per-second",
        type=float,
        default=1.0,
        help="Optional per-second scale for f_flicker normalization.",
    )
    parser.add_argument("--state-decay", type=float, default=0.05)
    parser.add_argument("--state-decay-interval", type=int, default=256)
    parser.add_argument("--state-reset-interval", type=int, default=0)
    parser.add_argument(
        "--state-decay-interval-seconds",
        type=float,
        default=25.6,
        help="Time-normalized cadence for soft state decay.",
    )
    parser.add_argument(
        "--state-reset-interval-seconds",
        type=float,
        default=None,
        help="Optional time-normalized cadence for hard state resets.",
    )
    parser.add_argument(
        "--reference-fps",
        type=float,
        default=None,
        help="Override FPS used for time-normalized controls.",
    )
    parser.add_argument(
        "--u-scale",
        type=float,
        default=None,
        help="Optional u_scale for normalizing E_u in SSM.",
    )
    parser.add_argument(
        "--u-scale-path",
        type=Path,
        default=None,
        help="Path to u_scale JSON/NPY (overrides --u-scale).",
    )
    parser.add_argument(
        "--eu-log-eps",
        type=float,
        default=1e-3,
        help="Epsilon for log(E_u + eps) when converting ConfidenceNet outputs.",
    )
    parser.add_argument("--occlusion-tol", type=float, default=0.01)
    parser.add_argument("--min-depth", type=float, default=1e-4)
    parser.add_argument("--delta-u-tol", type=float, default=1.5)
    parser.add_argument("--eps-u", type=float, default=1e-2)
    parser.add_argument("--v-u-min", type=float, default=2.0 * math.log(0.05))
    parser.add_argument("--v-u-max", type=float, default=2.0 * math.log(2.0))
    parser.add_argument("--student-nu", type=float, default=3.0)
    parser.add_argument("--q-u", type=float, default=0.90)
    parser.add_argument("--mu-u-logrisk-train", type=float, default=0.0)
    parser.add_argument("--sigma-u-logrisk-train", type=float, default=1.0)
    parser.add_argument("--z-u-risk-max", type=float, default=5.0)
    parser.add_argument("--r-max", type=float, default=1.0)
    parser.add_argument("--m-dyn-tau", type=float, default=1.0)
    parser.add_argument("--m-dyn-k", type=float, default=8.0)
    parser.add_argument("--m-dyn-quantile", type=float, default=0.95)
    parser.add_argument(
        "--pose-focal-px",
        type=float,
        default=0.0,
        help="Optional focal length (pixels) for pose-based reprojection; default uses max(H,W).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Optional max frames to process (0 = full video).",
    )
    if defaults:
        parser.set_defaults(**defaults)
    return parser.parse_args()


def create_lut(device: torch.device) -> torch.Tensor:
    cmap = cm.get_cmap("inferno")
    lut_np = (cmap(np.linspace(0, 1, 256))[:, :3] * 255).astype("uint8")
    return torch.as_tensor(lut_np, device=device, dtype=torch.uint8)


def depth_to_colormap_cuda(depth: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
    if depth.dim() == 2:
        depth = depth.unsqueeze(0)
    finite = torch.isfinite(depth)
    if not finite.any():
        height, width = depth.shape[-2], depth.shape[-1]
        return torch.zeros((3, height, width), device=depth.device, dtype=torch.uint8)

    vals = depth[finite]
    vmin = torch.quantile(vals, 0.02)
    vmax = torch.quantile(vals, 0.98)
    if vmax <= vmin:
        vmin = torch.min(vals)
        vmax = torch.max(vals)

    scale_raw = (depth - vmin) / (vmax - vmin + 1e-8)
    scale = torch.clamp(scale_raw, 0, 1)
    scale[~finite] = 0.0
    idx = (scale * 255).to(torch.long).squeeze(0)
    rgb = lut[idx]
    return rgb.permute(2, 0, 1).contiguous()


def preprocess_frame(frame_chw_uint8: torch.Tensor, precision: torch.dtype) -> torch.Tensor:
    frame = frame_chw_uint8.float().div_(255.0)
    frame = (frame - 0.5) / 0.5
    return frame.to(dtype=precision).unsqueeze(0)


def preprocess_frame_float(frame_chw_float: torch.Tensor, precision: torch.dtype) -> torch.Tensor:
    """Normalize float CHW in [0,1] to model input range [-1,1]."""
    frame = (frame_chw_float - 0.5) / 0.5
    return frame.to(dtype=precision).unsqueeze(0)


def tensor_from_decoded_frame(frame) -> torch.Tensor:
    t = torch_dlpack.from_dlpack(frame)
    if t.dim() != 3:
        raise ValueError(f"Unexpected decoded frame dims: {t.shape}")
    if t.shape[0] in (3, 4):
        return t[:3].contiguous()
    if t.shape[-1] in (3, 4):
        return t[..., :3].permute(2, 0, 1).contiguous()
    raise ValueError(f"Cannot interpret decoded frame shape: {t.shape}")


def encode_frame(
    encoder: _EncoderProtocol, frame_chw_uint8: torch.Tensor, pic_flags: int = 0
) -> bytes:
    return encoder.Encode(frame_chw_uint8, pic_flags)


def flush_encoder(encoder: _EncoderProtocol) -> bytes:
    return encoder.EndEncode()


def remux_raw_to_mp4(raw_path: Path, mp4_path: Path, codec: str) -> bool:
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        print("ffmpeg not found; cannot remux raw stream to mp4.")
        return False
    input_fmt = "hevc" if codec.lower() == "hevc" else "h264"
    cmd = [
        ffmpeg_bin,
        "-y",
        "-f",
        input_fmt,
        "-i",
        str(raw_path),
        "-c",
        "copy",
        str(mp4_path),
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if res.returncode != 0:
        print("ffmpeg remux failed:")
        print(res.stderr.decode(errors="ignore"))
        return False
    return True


def _apply_state_decay(value: object, factor: float) -> None:
    if torch.is_tensor(value):
        value.mul_(factor)
    elif isinstance(value, dict):
        for item in value.values():
            _apply_state_decay(item, factor)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _apply_state_decay(item, factor)


def _compute_invdepth(depth: torch.Tensor) -> torch.Tensor:
    inv = torch.zeros_like(depth)
    valid = depth > 0
    inv[valid] = 1.0 / (depth[valid] + 1e-8)
    return inv


def _safe_load_checkpoint(path: Path, safe_types: list[type[object]]) -> dict:
    def _load() -> dict:
        if "weights_only" in inspect.signature(torch.load).parameters:
            return torch.load(path, map_location="cpu", weights_only=False)
        return torch.load(path, map_location="cpu")

    if hasattr(torch.serialization, "safe_globals"):
        with torch.serialization.safe_globals(cast(Any, safe_types)):
            return _load()
    return _load()


def _load_confidence_model(
    device: torch.device, ckpt_path: Path
) -> tuple[ConfidenceNet, ConfidenceNetConfig]:
    ckpt = _safe_load_checkpoint(
        ckpt_path,
        [ConfidenceNetConfig, pathlib.PosixPath, pathlib.WindowsPath],
    )
    cfg_obj = ckpt.get("config")
    if isinstance(cfg_obj, ConfidenceNetConfig):
        cfg = cfg_obj
    elif isinstance(cfg_obj, dict):
        cfg = ConfidenceNetConfig(
            **{k: v for k, v in cfg_obj.items() if k in ConfidenceNetConfig.__dataclass_fields__}
        )
    else:
        cfg = ConfidenceNetConfig()
    model = ConfidenceNet(cfg).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    return model, cfg


def _load_pose_model(device: torch.device, ckpt_path: Path) -> MambaRGBDPose:
    ckpt = load_pose_checkpoint(ckpt_path, require_optimizer=False)
    cfg = resolve_pose_model_config(ckpt)
    model = MambaRGBDPose(cfg).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    return model


def _load_ssm_model(device: torch.device, ckpt_path: Path) -> tuple[SSMRefiner, SSMRefinerConfig]:
    ckpt = _safe_load_checkpoint(
        ckpt_path,
        [SSMRefinerConfig, pathlib.PosixPath, pathlib.WindowsPath],
    )
    cfg_obj = ckpt.get("config")
    if isinstance(cfg_obj, SSMRefinerConfig):
        cfg = cfg_obj
    elif isinstance(cfg_obj, dict):
        cfg = SSMRefinerConfig(**cfg_obj)
    else:
        cfg = SSMRefinerConfig()
    model = SSMRefiner(cfg).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    return model, cfg


def _load_calibration(path: Optional[Path], eu_log_eps: float) -> dict:
    if path is None:
        return {"eu_log_eps": eu_log_eps}
    if not path.exists():
        raise FileNotFoundError(f"Calibration file not found: {path}")
    calib = json.loads(path.read_text())
    if "eu_log_eps" not in calib:
        calib["eu_log_eps"] = eu_log_eps
    return calib


def _infer_depth(model, frame_uint8: torch.Tensor) -> torch.Tensor:
    if frame_uint8.dtype.is_floating_point:
        inp = preprocess_frame_float(frame_uint8, precision=torch.float32)
    else:
        inp = preprocess_frame(frame_uint8, precision=torch.float32)
    with torch.no_grad():
        pred = model.infer(inp, f_px=None)
    depth = pred["depth"]
    if depth.dim() == 4:
        depth = depth[0, 0]
    elif depth.dim() == 3:
        depth = depth[0]
    return depth


def _make_frame_data(model, frame_rgb: torch.Tensor) -> FrameData:
    if frame_rgb.dtype.is_floating_point:
        rgb_float = frame_rgb
    else:
        rgb_float = frame_rgb.float().div_(255.0)
    depth = _infer_depth(model, rgb_float if rgb_float.dtype.is_floating_point else frame_rgb)
    inv = _compute_invdepth(depth)
    g_inv = grad_mag(inv)
    return FrameData(
        rgb_uint8=frame_rgb
        if not frame_rgb.dtype.is_floating_point
        else (frame_rgb * 255.0).clamp(0, 255).to(torch.uint8),
        rgb_float=rgb_float,
        depth=depth,
        invdepth=inv,
        g_invdepth=g_inv,
    )


def _luma_2d(rgb: torch.Tensor) -> torch.Tensor:
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]


def _rho_to_depth(rho: torch.Tensor) -> torch.Tensor:
    return torch.where(rho > 0.0, 1.0 / torch.clamp(rho, min=1e-8), torch.zeros_like(rho))


def _compute_mc_direction(
    *,
    rho_src: torch.Tensor,
    rho_tgt: torch.Tensor,
    y_src_lcn: torch.Tensor,
    y_tgt_lcn: torch.Tensor,
    T_src_to_tgt: torch.Tensor,
    K: torch.Tensor,
    occlusion_tol: float,
    min_depth: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rho_src_4d = rho_src.unsqueeze(0).unsqueeze(0)
    rho_tgt_2d = rho_tgt
    depth_src_4d = _rho_to_depth(rho_src).unsqueeze(0).unsqueeze(0)

    rho_warp_4d, valid_depth_4d = forward_warp(
        rho_src_4d,
        depth_src_4d,
        T_src_to_tgt,
        K,
        occlusion_tol=float(occlusion_tol),
        min_depth=float(min_depth),
    )
    rho_warp_2d = rho_warp_4d[0, 0]
    valid_depth_2d = valid_depth_4d[0, 0] > 0.5
    rho_resid_raw = torch.where(
        valid_depth_2d,
        (rho_tgt_2d - rho_warp_2d).abs(),
        torch.zeros_like(rho_tgt_2d),
    )
    rho_resid_filled = torch.where(valid_depth_2d, rho_resid_raw, torch.ones_like(rho_resid_raw))

    y_src_4d = y_src_lcn.unsqueeze(0).unsqueeze(0)
    y_warp_4d, valid_img_4d = forward_warp(
        y_src_4d,
        depth_src_4d,
        T_src_to_tgt,
        K,
        occlusion_tol=float(occlusion_tol),
        min_depth=float(min_depth),
    )
    y_warp_2d = y_warp_4d[0, 0]
    valid_img_2d = valid_img_4d[0, 0] > 0.5
    valid_mc = (valid_depth_2d & valid_img_2d).to(dtype=torch.float32)
    y_resid_raw = (y_tgt_lcn - y_warp_2d).abs()
    y_resid_filled = torch.ones_like(y_resid_raw)
    y_resid_filled[valid_mc > 0.5] = y_resid_raw[valid_mc > 0.5]
    y_resid_filled = torch.clamp(y_resid_filled, 0.0, 1.0)

    return rho_resid_filled, y_resid_filled, valid_mc, rho_resid_raw


def _confidence_features(
    prev: FrameData,
    curr: FrameData,
    nxt: FrameData,
    T_prev_to_curr: torch.Tensor,
    T_next_to_curr: torch.Tensor,
    K: torch.Tensor,
    rho_scale: float,
    local_norm_ksize: int,
    occlusion_tol: float,
    min_depth: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    y_prev = local_contrast_normalize(_luma_2d(prev.rgb_float), ksize=int(local_norm_ksize))
    y_curr = local_contrast_normalize(_luma_2d(curr.rgb_float), ksize=int(local_norm_ksize))
    y_next = local_contrast_normalize(_luma_2d(nxt.rgb_float), ksize=int(local_norm_ksize))

    rho_prev_filled, y_prev_filled, valid_prev_mc, rho_prev_raw = _compute_mc_direction(
        rho_src=prev.invdepth,
        rho_tgt=curr.invdepth,
        y_src_lcn=y_prev,
        y_tgt_lcn=y_curr,
        T_src_to_tgt=T_prev_to_curr,
        K=K,
        occlusion_tol=occlusion_tol,
        min_depth=min_depth,
    )
    rho_next_filled, y_next_filled, valid_next_mc, rho_next_raw = _compute_mc_direction(
        rho_src=nxt.invdepth,
        rho_tgt=curr.invdepth,
        y_src_lcn=y_next,
        y_tgt_lcn=y_curr,
        T_src_to_tgt=T_next_to_curr,
        K=K,
        occlusion_tol=occlusion_tol,
        min_depth=min_depth,
    )

    feats = build_confidence_feature_stack(
        inv_t=curr.invdepth,
        g_inv_t=curr.g_invdepth,
        rgb_t=curr.rgb_float,
        rho_resid_prev_filled=rho_prev_filled,
        rho_resid_next_filled=rho_next_filled,
        y_resid_prev_filled=y_prev_filled,
        y_resid_next_filled=y_next_filled,
        valid_prev_mc=valid_prev_mc,
        valid_next_mc=valid_next_mc,
        rho_scale=rho_scale,
    )
    aux = {
        "rho_resid_prev_raw": rho_prev_raw,
        "rho_resid_next_raw": rho_next_raw,
        "valid_prev_mc": valid_prev_mc,
        "valid_next_mc": valid_next_mc,
    }
    return feats.unsqueeze(0), aux


def _compute_m_dyn(
    *,
    r_temporal_max: torch.Tensor,
    support: torch.Tensor,
    tau: float,
    k: float,
    quantile: float,
) -> torch.Tensor:
    q = float(np.clip(quantile, 0.5, 0.999))
    qv = torch.quantile(r_temporal_max.reshape(-1), q).clamp_min(1e-6)
    r_norm = r_temporal_max / qv
    m_dyn = torch.sigmoid(float(k) * (r_norm - float(tau)))
    return torch.clamp(m_dyn * support, 0.0, 1.0)


def _infer_confidence(
    model: ConfidenceNet,
    feats: torch.Tensor,
    calib: dict,
) -> dict:
    with torch.no_grad():
        out = model(feats)
    out = apply_calibration(out, calib)
    return out


def _infer_ssm(
    model: SSMRefiner,
    rho_pro: torch.Tensor,
    conf_depth: torch.Tensor,
    conf_covis_sharp: torch.Tensor,
    b_covis: Optional[torch.Tensor],
    err_u: torch.Tensor,
    z_u_risk: torch.Tensor,
    support: torch.Tensor,
    r_temporal: torch.Tensor,
    r_temporal_max: torch.Tensor,
    valid_prev: torch.Tensor,
    valid_next: torch.Tensor,
    m_dyn: torch.Tensor,
    f_flicker: torch.Tensor,
    r_warp_feat: torch.Tensor,
    r_warp_raw: Optional[torch.Tensor],
    pose_rel: Optional[torch.Tensor],
    w_pose: Optional[torch.Tensor],
    rgb: torch.Tensor,
    state,
    u_scale: Optional[torch.Tensor],
) -> tuple[torch.Tensor, Optional[object]]:
    inputs = SSMInputs(
        rho_pro=rho_pro,
        conf_depth=conf_depth,
        conf_covis_sharp=conf_covis_sharp,
        err_u=err_u,
        z_u_risk=z_u_risk,
        support=support,
        r_temporal=r_temporal,
        r_temporal_max=r_temporal_max,
        valid_prev=valid_prev,
        valid_next=valid_next,
        m_dyn=m_dyn,
        f_flicker=f_flicker,
        b_covis=b_covis,
        r_warp_feat=r_warp_feat,
        r_warp_raw=r_warp_raw,
        pose_rel=pose_rel,
        w_pose=w_pose,
        rgb=rgb,
        u_scale=u_scale,
    )
    out, state = model.forward_streaming(inputs, state)
    return out.rho_final, state


def main() -> None:
    args = parse_args()
    u_scale_value = resolve_u_scale_value(args.u_scale, args.u_scale_path)
    if u_scale_value is None:
        raise SystemExit("u_scale is required; provide --u-scale or --u-scale-path.")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.resize_scale != 1.0 and args.max_side:
        raise SystemExit("Use only one of --resize-scale or --max-side.")
    device = torch.device(f"cuda:{args.gpu_id}")

    cuda.init()  # type: ignore[attr-defined]
    cuda_device = cuda.Device(args.gpu_id)  # type: ignore[attr-defined]
    cuda_ctx = cuda_device.retain_primary_context()
    encoder: Optional[_EncoderProtocol] = None
    decoder: Optional[_DecoderProtocol] = None
    outfile: Optional[IO[bytes]] = None
    npy_dir: Optional[Path] = None
    raw_path: Optional[Path] = None
    codec: Optional[str] = None
    no_frames = False

    cuda_ctx.push()
    cuda_stream = cuda.Stream()  # type: ignore[attr-defined]

    try:
        decoder = cast(  # type: ignore[attr-defined]
            _DecoderProtocol,
            nvc.SimpleDecoder(
                str(args.video),
                gpu_id=args.gpu_id,
                cuda_context=int(cuda_ctx.handle),
                cuda_stream=int(cuda_stream.handle),
                output_color_type=nvc.OutputColorType.RGB,  # type: ignore[attr-defined]
            ),
        )
        assert decoder is not None
        meta = decoder.get_stream_metadata()
        width, height = meta.width, meta.height
        resize_scale = args.resize_scale
        if args.max_side:
            max_side = max(width, height)
            if max_side > 0:
                resize_scale = min(1.0, float(args.max_side) / float(max_side))
        if resize_scale <= 0:
            raise SystemExit("--resize-scale must be > 0.")
        out_width = max(2, int(round(width * resize_scale)))
        out_height = max(2, int(round(height * resize_scale)))
        out_width -= out_width % 2
        out_height -= out_height % 2
        if out_width < 2 or out_height < 2:
            raise SystemExit("Resize would make frame size too small.")
        fps = meta.average_fps if meta.average_fps > 0 else None
        total_frames = meta.num_frames if meta.num_frames > 0 else None
        if out_width != width or out_height != height:
            print(
                f"Video info: {width}x{height} @ {fps or 'unknown'} fps "
                f"(resized to {out_width}x{out_height})"
            )
        else:
            print(f"Video info: {width}x{height} @ {fps or 'unknown'} fps")
        control_fps = float(args.reference_fps) if args.reference_fps is not None else fps
        if control_fps is None or control_fps <= 0:
            control_fps = 30.0
        state_decay_interval = resolve_interval_frames(
            interval_frames=int(args.state_decay_interval),
            interval_seconds=args.state_decay_interval_seconds,
            fps=control_fps,
            name="state_decay_interval",
        )
        state_reset_interval = resolve_interval_frames(
            interval_frames=int(args.state_reset_interval),
            interval_seconds=args.state_reset_interval_seconds,
            fps=control_fps,
            name="state_reset_interval",
        )
        rho_diff_scale = resolve_per_frame_scale(
            scale_per_frame=float(args.rho_diff_scale),
            scale_per_second=args.rho_diff_scale_per_second,
            fps=control_fps,
            name="rho_diff_scale",
        )

        lut = create_lut(device)

        prec_map = {
            "float32": torch.float32,
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
        }
        if args.precision == "auto":
            autocast_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        else:
            autocast_dtype = prec_map[args.precision]

        depth_model, _ = depth_pro.create_model_and_transforms(
            device=device,
            precision=None,
            autocast_dtype=autocast_dtype,
            compile_model=args.compile and device.type == "cuda",
        )
        depth_model = depth_model.to(device).eval()

        conf_model, _conf_cfg = _load_confidence_model(device, args.conf_ckpt)
        pose_model = _load_pose_model(device, args.pose_ckpt)

        ssm_model, ssm_cfg = _load_ssm_model(device, args.ssm_ckpt)
        low_res_shape = (
            max(1, int(math.ceil(out_height / float(ssm_cfg.low_res_factor)))),
            max(1, int(math.ceil(out_width / float(ssm_cfg.low_res_factor)))),
        )
        pose_K_np = _default_intrinsics(
            out_height,
            out_width,
            focal_px=(float(args.pose_focal_px) if float(args.pose_focal_px) > 0 else None),
        )
        pose_K = torch.from_numpy(pose_K_np).to(device=device, dtype=torch.float32).unsqueeze(0)
        t_quantile_u = float(scipy_student_t.ppf(float(args.q_u), df=float(args.student_nu)))
        if not np.isfinite(t_quantile_u):
            raise ValueError(
                "Failed to compute finite Student-t quantile from "
                f"q_u={args.q_u}, nu={args.student_nu}."
            )

        calib_path = (
            args.conf_calibration if args.conf_calibration and str(args.conf_calibration) else None
        )
        calib = _load_calibration(calib_path, args.eu_log_eps)

        if args.format == "mp4":
            supported_presets = {f"p{i}" for i in range(1, 8)}
            preset = args.preset.strip().lower()
            if preset not in supported_presets:
                print(f"Preset {args.preset} is not one of p1..p7; using p4.")
                preset = "p4"
            preset = preset.upper()
            codec = "hevc"
            enc_params = {
                "codec": codec,
                "bitrate": args.bitrate,
                "fps": str(fps) if fps else None,
                "s": f"{out_width}x{out_height}",
                "rc": "cbr",
                "profile": "main",
                "gop": args.gop,
                "gpu": str(args.gpu_id),
                "preset": preset,
            }
            if args.surface_count > 0:
                enc_params["surfaces"] = str(args.surface_count)
            enc_params = {k: v for k, v in enc_params.items() if v is not None}
            encoder = cast(  # type: ignore[attr-defined]
                _EncoderProtocol,
                nvc.PyNvEncoder(  # type: ignore[attr-defined]
                    out_width,
                    out_height,
                    "ARGB",
                    int(cuda_ctx.handle),
                    int(cuda_stream.handle),
                    False,
                    enc_params,
                ),
            )
            raw_ext = "h265" if codec.lower() == "hevc" else "h264"
            raw_path_local = args.out_dir / f"{args.video.stem}_ssm.{raw_ext}"
            outfile = open(raw_path_local, "wb")
            raw_path = raw_path_local
        else:
            npy_dir_local = args.out_dir / f"{args.video.stem}_ssm_npy"
            npy_dir_local.mkdir(parents=True, exist_ok=True)
            npy_dir = npy_dir_local

        def next_frame() -> Optional[FrameData]:
            if decoder is None:
                raise RuntimeError("Decoder was not initialized.")
            frames = decoder.get_batch_frames(1)
            if not frames:
                return None
            frame_uint8 = tensor_from_decoded_frame(frames[0]).to(device, non_blocking=True)
            if out_width != width or out_height != height:
                frame_float = frame_uint8.float().div(255.0).unsqueeze(0)
                frame_float = torch.nn.functional.interpolate(
                    frame_float,
                    size=(out_height, out_width),
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(0)
                return _make_frame_data(depth_model, frame_float)
            return _make_frame_data(depth_model, frame_uint8)

        frame0: Optional[FrameData] = next_frame()
        frame1: Optional[FrameData] = None
        single_frame = False
        if frame0 is None:
            print("No frames decoded.")
            no_frames = True
        else:
            frame1 = next_frame()
            if frame1 is None:
                frame1 = frame0
                single_frame = True
            else:
                single_frame = False

        state = None
        u_scale = torch.tensor(u_scale_value, device=device) if u_scale_value is not None else None
        processed = 0

        def process_frame(prev: FrameData, curr: FrameData, nxt: FrameData, idx: int) -> None:
            nonlocal state, processed

            with torch.inference_mode():
                pose_prev_out = pose_model(
                    prev.rgb_float.unsqueeze(0),
                    prev.invdepth.unsqueeze(0).unsqueeze(0),
                    curr.rgb_float.unsqueeze(0),
                    curr.invdepth.unsqueeze(0).unsqueeze(0),
                )
                pose_next_out = pose_model(
                    nxt.rgb_float.unsqueeze(0),
                    nxt.invdepth.unsqueeze(0).unsqueeze(0),
                    curr.rgb_float.unsqueeze(0),
                    curr.invdepth.unsqueeze(0).unsqueeze(0),
                )
                T_prev_to_curr = pose_vec_to_matrix_torch(pose_prev_out.pose_rel.float())
                T_next_to_curr = pose_vec_to_matrix_torch(pose_next_out.pose_rel.float())

                feats, aux = _confidence_features(
                    prev,
                    curr,
                    nxt,
                    T_prev_to_curr=T_prev_to_curr,
                    T_next_to_curr=T_next_to_curr,
                    K=pose_K,
                    rho_scale=float(args.rho_scale),
                    local_norm_ksize=int(args.local_norm_ksize),
                    occlusion_tol=float(args.occlusion_tol),
                    min_depth=float(args.min_depth),
                )
                conf = _infer_confidence(
                    conf_model,
                    feats,
                    calib,
                )

                _, _, c_covis_sharp_bi = compute_c_covis_sharp_bidirectional(
                    conf["c_covis_sharp_prev"],
                    conf["c_covis_sharp_next"],
                )
                b_covis = conf["b_covis"]
                eu_mu = conf["eu_mu"][:, 0]
                eu_logvar = conf["eu_logvar"][:, 0]
                sigma_u = clamp_logvar_to_sigma(
                    eu_logvar,
                    v_min=float(args.v_u_min),
                    v_max=float(args.v_u_max),
                )
                p_safe = compute_p_safe(
                    eu_mu,
                    sigma_u,
                    delta_u_tol=float(args.delta_u_tol),
                    eps_u=float(args.eps_u),
                    nu=float(args.student_nu),
                )

                valid_prev = aux["valid_prev_mc"]
                valid_next = aux["valid_next_mc"]
                r_prev_raw = aux["rho_resid_prev_raw"]
                r_next_raw = aux["rho_resid_next_raw"]
                r_temporal, r_temporal_max, valid_temporal = compute_temporal_disagreement(
                    r_prev_raw,
                    r_next_raw,
                    valid_prev,
                    valid_next,
                    r_max=float(args.r_max),
                )
                p_safe = torch.where(valid_temporal > 0.5, p_safe, torch.zeros_like(p_safe))

                w_pose_scalar = float(
                    pose_weight_from_output(pose_prev_out, pose_model.cfg)[0].item()
                )
                w_pose_map = torch.full_like(p_safe, w_pose_scalar)
                c_covis_bi_2d = c_covis_sharp_bi[0, 0]
                support = compute_support(valid_temporal, c_covis_bi_2d, p_safe, w_pose_map)

                e_u_risk = compute_risk_quantile(
                    eu_mu,
                    sigma_u,
                    t_quantile=t_quantile_u,
                    eps=float(args.eps_u),
                )
                z_u_risk = (
                    torch.log(e_u_risk + float(args.eps_u)) - float(args.mu_u_logrisk_train)
                ) / max(float(args.sigma_u_logrisk_train), 1e-6)
                z_u_risk = torch.where(
                    valid_temporal > 0.5,
                    z_u_risk,
                    torch.full_like(z_u_risk, float(args.z_u_risk_max)),
                )

                valid_prev_b = valid_prev > 0.5
                valid_next_b = valid_next > 0.5
                rho_prev_abs = r_prev_raw.abs()
                rho_next_abs = r_next_raw.abs()
                both = valid_prev_b & valid_next_b
                rho_resid_bi = torch.where(
                    both,
                    0.5 * (rho_prev_abs + rho_next_abs),
                    torch.where(
                        valid_prev_b,
                        rho_prev_abs,
                        torch.where(valid_next_b, rho_next_abs, torch.zeros_like(rho_prev_abs)),
                    ),
                )
                flicker = c_covis_bi_2d * torch.clamp(
                    rho_resid_bi / max(float(rho_diff_scale), 1e-6),
                    0.0,
                    1.0,
                )

                m_dyn = _compute_m_dyn(
                    r_temporal_max=r_temporal_max,
                    support=support,
                    tau=float(args.m_dyn_tau),
                    k=float(args.m_dyn_k),
                    quantile=float(args.m_dyn_quantile),
                )

                rho = curr.invdepth
                rho_pro = rho.unsqueeze(0).unsqueeze(0)
                conf_depth = p_safe.unsqueeze(0).unsqueeze(0)
                conf_covis_sharp = c_covis_sharp_bi[:, 0].unsqueeze(1)
                b_covis_frame = b_covis[:, 0].unsqueeze(1)
                err_u = e_u_risk.unsqueeze(0).unsqueeze(0)
                z_u_risk_frame = z_u_risk.unsqueeze(0).unsqueeze(0)
                support_frame = support.unsqueeze(0).unsqueeze(0)
                r_temporal_frame = r_temporal.unsqueeze(0).unsqueeze(0)
                r_temporal_max_frame = r_temporal_max.unsqueeze(0).unsqueeze(0)
                valid_prev_frame = valid_prev.unsqueeze(0).unsqueeze(0)
                valid_next_frame = valid_next.unsqueeze(0).unsqueeze(0)
                m_dyn_frame = m_dyn.unsqueeze(0).unsqueeze(0)
                f_flicker = flicker.unsqueeze(0).unsqueeze(0)
                r_warp_feat_frame = r_temporal.unsqueeze(0).unsqueeze(0)
                r_warp_raw_frame = r_temporal_max.unsqueeze(0).unsqueeze(0)
                pose_rel_frame = pose_prev_out.pose_rel.unsqueeze(1)
                w_pose_frame = w_pose_map.unsqueeze(0).unsqueeze(0)
                rgb = curr.rgb_float.unsqueeze(0).unsqueeze(0)

                rho_refined, state = _infer_ssm(
                    ssm_model,
                    rho_pro=rho_pro,
                    conf_depth=conf_depth,
                    conf_covis_sharp=conf_covis_sharp,
                    b_covis=b_covis_frame,
                    err_u=err_u,
                    z_u_risk=z_u_risk_frame,
                    support=support_frame,
                    r_temporal=r_temporal_frame,
                    r_temporal_max=r_temporal_max_frame,
                    valid_prev=valid_prev_frame,
                    valid_next=valid_next_frame,
                    m_dyn=m_dyn_frame,
                    f_flicker=f_flicker,
                    r_warp_feat=r_warp_feat_frame,
                    r_warp_raw=r_warp_raw_frame,
                    pose_rel=pose_rel_frame,
                    w_pose=w_pose_frame,
                    rgb=rgb,
                    state=state,
                    u_scale=u_scale,
                )

            rho_frame = rho_refined[:, 0]
            depth = torch.zeros_like(rho_frame)
            valid = rho_frame > 0
            depth[valid] = 1.0 / (rho_frame[valid] + 1e-8)
            depth = depth.squeeze(0)

            if args.format == "npy":
                assert npy_dir is not None
                np.save(npy_dir / f"depth_{idx:06d}.npy", depth.detach().cpu().numpy())
            else:
                assert encoder is not None
                assert outfile is not None
                vis_chw = depth_to_colormap_cuda(depth, lut)
                vis_hwc = vis_chw.permute(1, 2, 0).contiguous()
                alpha = torch.full(
                    (vis_hwc.shape[0], vis_hwc.shape[1], 1),
                    255,
                    dtype=torch.uint8,
                    device=vis_hwc.device,
                )
                bgra = torch.cat(
                    [vis_hwc[..., 2:3], vis_hwc[..., 1:2], vis_hwc[..., 0:1], alpha],
                    dim=2,
                )
                packet = encode_frame(encoder, bgra)
                if packet:
                    outfile.write(packet)

            processed += 1
            if state_reset_interval > 0 and processed % state_reset_interval == 0:
                state = ssm_model.init_ssm_state(
                    batch_size=1,
                    low_res_shape=low_res_shape,
                    device=device,
                    dtype=rho.dtype,
                )
            elif state_decay_interval > 0 and processed % state_decay_interval == 0:
                _apply_state_decay(state, 1.0 - args.state_decay)

            if processed % 25 == 0:
                if total_frames:
                    ratio = min(max(processed / total_frames, 0.0), 1.0)
                    bar = "#" * int(ratio * 30) + "-" * (30 - int(ratio * 30))
                    print(
                        f"\r[{bar}] {ratio * 100:5.1f}% ({processed}/{total_frames})",
                        end="",
                        flush=True,
                    )
                else:
                    print(f"\r{processed} frames", end="", flush=True)

        if not no_frames:
            assert frame0 is not None
            assert frame1 is not None
            process_frame(frame0, frame0, frame1, 0)
            if not single_frame:
                idx = 1
                prev = frame0
                curr = frame1
                nxt = next_frame()
                while nxt is not None:
                    if args.max_frames and idx >= args.max_frames:
                        break
                    process_frame(prev, curr, nxt, idx)
                    prev, curr = curr, nxt
                    nxt = next_frame()
                    idx += 1

                if not args.max_frames or idx < args.max_frames:
                    process_frame(prev, curr, curr, idx)
    finally:
        if encoder and outfile:
            packet = flush_encoder(encoder)
            if packet:
                outfile.write(packet)
            outfile.close()
        elif outfile:
            outfile.close()
        cuda_stream.synchronize()
        encoder = None
        decoder = None
        cuda_ctx.pop()
        cuda_ctx.detach()

    if no_frames:
        return

    if args.format == "mp4" and raw_path:
        final_mp4 = args.out_dir / f"{args.video.stem}_ssm.mp4"
        if remux_raw_to_mp4(raw_path, final_mp4, codec or "hevc"):
            print(f"\nWrote refined depth video: {final_mp4}")
        else:
            print(f"\nRemux failed; raw stream left at: {raw_path}")
    elif args.format == "npy" and npy_dir:
        print(f"\nWrote refined depth maps to: {npy_dir}")


if __name__ == "__main__":
    main()
