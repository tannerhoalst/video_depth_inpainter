"""Train ConfidenceNet with heteroscedastic uncertainty objectives."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from confidence.config_io import load_config
from confidence.data.multi_sampler import (
    MultiDatasetSequenceBatchSampler,
    MultiSequenceConfidenceDataset,
    SequenceMeta,
)
from confidence.dataset_confidence import ConfidenceDataset, ConfidenceDatasetConfig
from confidence.manifest_schema import load_manifest_sequences
from confidence.network.confidence_net import ConfidenceNet, ConfidenceNetConfig
from confidence.utils.appearance_augment import AppearanceAugmentConfig, ConfidenceAppearanceAugment
from torch.utils.data import DataLoader
from tqdm import tqdm


def _progress_layout() -> dict[str, object]:
    """Keep tqdm on one physical line when a workflow runner captures stderr."""
    if sys.stderr.isatty():
        return {"dynamic_ncols": True}

    try:
        ncols = int(os.environ.get("TQDM_NCOLS", "100"))
    except ValueError:
        ncols = 100
    return {"dynamic_ncols": False, "ncols": max(1, ncols)}


def _live_metrics(losses: dict[str, torch.Tensor]) -> dict[str, str]:
    """Return a compact status summary; detailed metrics belong in evaluation."""
    return {
        "loss": f"{losses['total'].item():.4f}",
        "m": f"{losses['m_nll'].item():.4f}",
        "c": f"{losses['c'].item():.4f}",
        "b": f"{losses['b'].item():.4f}",
        "eu": f"{losses['eu_invalid'].item():.4f}",
    }


def _apply_config_defaults(parser: argparse.ArgumentParser, defaults: Dict[str, object]) -> None:
    if not defaults:
        return
    valid = {action.dest for action in parser._actions}
    unknown = sorted(set(defaults) - valid)
    if unknown:
        raise SystemExit(f"Unknown config keys: {', '.join(unknown)}")
    parser.set_defaults(**defaults)


def _masked_sum(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return (x * w).sum() / (w.sum() + 1e-6)


def _ensure_4d(x: torch.Tensor) -> torch.Tensor:
    if x.dim() == 3:
        return x.unsqueeze(1)
    if x.dim() == 4:
        return x
    raise ValueError(f"Expected tensor with 3 or 4 dims, got {tuple(x.shape)}.")


def masked_l1(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    pred = _ensure_4d(pred)
    target = _ensure_4d(target)
    mask = _ensure_4d(mask).float()
    return _masked_sum((pred - target).abs(), mask)


def masked_huber(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    delta: float = 1.0,
) -> torch.Tensor:
    pred = _ensure_4d(pred)
    target = _ensure_4d(target)
    mask = _ensure_4d(mask).float()
    diff = (pred - target).abs()
    d = float(delta)
    quad = torch.minimum(diff, torch.tensor(d, dtype=pred.dtype, device=pred.device))
    lin = diff - quad
    loss = 0.5 * quad * quad + d * lin
    return _masked_sum(loss, mask)


def _student_t_nll(
    mu: torch.Tensor,
    target: torch.Tensor,
    logvar: torch.Tensor,
    weight: torch.Tensor,
    nu: float,
) -> torch.Tensor:
    mu = _ensure_4d(mu)
    target = _ensure_4d(target)
    logvar = _ensure_4d(logvar)
    weight = _ensure_4d(weight)
    resid_sq = (target - mu).pow(2)
    inv_scale = resid_sq / (float(nu) * torch.exp(logvar) + 1e-8)
    nll = 0.5 * logvar + 0.5 * (float(nu) + 1.0) * torch.log1p(inv_scale)
    return _masked_sum(nll, weight)


def _weighted_bce_with_logits(
    logits: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    logits = _ensure_4d(logits)
    target = _ensure_4d(target)
    weight = _ensure_4d(weight)
    bce = F.binary_cross_entropy_with_logits(
        logits,
        target,
        reduction="none",
    )
    return _masked_sum(bce, weight)


def _edge_aware_smoothness(pred: torch.Tensor, guide_g: torch.Tensor, alpha: float) -> torch.Tensor:
    pred = _ensure_4d(pred)
    guide_g = _ensure_4d(guide_g)
    gx = pred[..., :, :, 1:] - pred[..., :, :, :-1]
    gy = pred[..., :, 1:, :] - pred[..., :, :-1, :]
    gx = F.pad(gx, (0, 1, 0, 0))
    gy = F.pad(gy, (0, 0, 0, 1))
    w = torch.exp(-float(alpha) * guide_g)
    return (w * gx.abs()).mean() + (w * gy.abs()).mean()


def _spatial_grad_norm(pred: torch.Tensor) -> torch.Tensor:
    pred = _ensure_4d(pred)
    gx = pred[..., :, :, 1:] - pred[..., :, :, :-1]
    gy = pred[..., :, 1:, :] - pred[..., :, :-1, :]
    gx = F.pad(gx, (0, 1, 0, 0))
    gy = F.pad(gy, (0, 0, 0, 1))
    return torch.sqrt(gx * gx + gy * gy + 1e-12).mean()


def _warp_prev_prediction(
    prev_pred: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    valid_hint: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    prev_pred = _ensure_4d(prev_pred)
    u = _ensure_4d(u)
    v = _ensure_4d(v)
    valid_hint = _ensure_4d(valid_hint)
    if prev_pred.shape[0] != u.shape[0] or prev_pred.shape[-2:] != u.shape[-2:]:
        raise ValueError(
            "Temporal warp shape mismatch between prev prediction and warp coordinates: "
            f"{tuple(prev_pred.shape)} vs {tuple(u.shape)}."
        )
    h = int(prev_pred.shape[-2])
    w = int(prev_pred.shape[-1])
    u_s = u[:, 0]
    v_s = v[:, 0]
    if w > 1:
        grid_x = 2.0 * (u_s / float(w - 1)) - 1.0
    else:
        grid_x = torch.zeros_like(u_s)
    if h > 1:
        grid_y = 2.0 * (v_s / float(h - 1)) - 1.0
    else:
        grid_y = torch.zeros_like(v_s)
    grid = torch.stack([grid_x, grid_y], dim=-1)
    sampled = F.grid_sample(
        prev_pred,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )
    finite = torch.isfinite(u_s) & torch.isfinite(v_s)
    in_bounds = (u_s >= 0.0) & (u_s <= float(w - 1)) & (v_s >= 0.0) & (v_s <= float(h - 1))
    valid = (valid_hint[:, 0] > 0.5) & finite & in_bounds
    return sampled, valid.to(dtype=sampled.dtype).unsqueeze(1)


def forward_loss(
    batch: Dict[str, torch.Tensor],
    model: ConfidenceNet,
    args: argparse.Namespace,
) -> Dict[str, torch.Tensor]:
    out = model(batch["features"])

    m_gt = batch["m_gt"].float()
    m_eu_prev = batch["labels_m_eu_prev"].float()
    m_eu_next = batch["labels_m_eu_next"].float()
    m_valid_prev = batch["labels_valid_prev"].float()
    m_valid_next = batch["labels_valid_next"].float()
    m_base = m_gt
    m_metric = m_gt
    m_eu_invalid_prev = m_base * (1.0 - m_eu_prev)
    m_eu_invalid_next = m_base * (1.0 - m_eu_next)

    w_tex = batch.get("labels_w_tex")
    if w_tex is None:
        w_tex = torch.ones_like(m_gt)
    texture_weight = float(args.tex_weight_a) + float(args.tex_weight_b) * w_tex
    w_eu_prev = m_base * m_eu_prev * texture_weight
    w_eu_next = m_base * m_eu_next * texture_weight

    y_m = batch["labels_y_m"]
    y_u_prev = batch["labels_y_u_prev"]
    y_u_next = batch["labels_y_u_next"]

    v_m = torch.clamp(out["m_logvar"], min=float(args.v_m_min), max=float(args.v_m_max))
    v_u_prev = torch.clamp(out["eu_logvar_prev"], min=float(args.v_u_min), max=float(args.v_u_max))
    v_u_next = torch.clamp(out["eu_logvar_next"], min=float(args.v_u_min), max=float(args.v_u_max))

    loss_metric_nll = _student_t_nll(
        mu=out["m_mu"],
        target=y_m,
        logvar=v_m,
        weight=m_metric,
        nu=float(args.student_t_nu),
    )
    loss_eu_nll = 0.5 * (
        _student_t_nll(
            mu=out["eu_mu_prev"],
            target=y_u_prev,
            logvar=v_u_prev,
            weight=w_eu_prev,
            nu=float(args.student_t_nu),
        )
        + _student_t_nll(
            mu=out["eu_mu_next"],
            target=y_u_next,
            logvar=v_u_next,
            weight=w_eu_next,
            nu=float(args.student_t_nu),
        )
    )

    loss_sigma_m = _masked_sum(torch.exp(_ensure_4d(v_m)), _ensure_4d(m_metric))
    loss_sigma_u = 0.5 * (
        _masked_sum(torch.exp(_ensure_4d(v_u_prev)), _ensure_4d(m_base * m_eu_prev))
        + _masked_sum(torch.exp(_ensure_4d(v_u_next)), _ensure_4d(m_base * m_eu_next))
    )

    mu_default = math.log(float(args.e_u_cap) + float(args.eps_u))
    loss_eu_invalid = 0.5 * (
        _masked_sum(
            (_ensure_4d(out["eu_mu_prev"]) - mu_default).abs(),
            _ensure_4d(m_eu_invalid_prev),
        )
        + _masked_sum(
            (_ensure_4d(out["eu_mu_next"]) - mu_default).abs(),
            _ensure_4d(m_eu_invalid_next),
        )
    )

    d_covis = batch["labels_covis_dist"].float()
    sigma_bnd = max(float(args.sigma_bnd), 1e-6)
    w_bnd = 1.0 + float(args.lambda_bnd) * torch.exp(-d_covis / sigma_bnd)
    w_prev = m_gt * (1.0 + (float(args.w_pos) - 1.0) * (1.0 - m_valid_prev)) * w_bnd
    w_next = m_gt * (1.0 + (float(args.w_pos) - 1.0) * (1.0 - m_valid_next)) * w_bnd
    loss_covis_prev = _weighted_bce_with_logits(
        out["c_covis_sharp_prev_logits"],
        batch["labels_c_covis_prev"],
        w_prev,
    )
    loss_covis_next = _weighted_bce_with_logits(
        out["c_covis_sharp_next_logits"],
        batch["labels_c_covis_next"],
        w_next,
    )
    loss_covis = 0.5 * (loss_covis_prev + loss_covis_next)
    loss_boundary = _weighted_bce_with_logits(
        out["b_covis_logits"],
        batch["labels_b_covis"],
        m_gt,
    )

    zero = out["m_mu"].new_zeros(())
    loss_ct_m = zero
    loss_ct_bnd = zero
    loss_ct_eu = zero
    if (
        float(args.lambda_conf_temp_m) > 0.0
        or float(args.lambda_conf_temp_bnd) > 0.0
        or float(args.lambda_conf_temp_eu) > 0.0
    ):
        if "features_prev_center" not in batch:
            raise ValueError(
                "Temporal consistency losses require dataset key 'features_prev_center'."
            )
        if "tc_prev_u" not in batch or "tc_prev_v" not in batch or "tc_prev_valid" not in batch:
            raise ValueError(
                "Temporal consistency losses require tc_prev_u/tc_prev_v/tc_prev_valid in batch."
            )
        out_prev = model(batch["features_prev_center"])
        _, tc_valid = _warp_prev_prediction(
            out_prev["m_mu"],
            batch["tc_prev_u"],
            batch["tc_prev_v"],
            batch["tc_prev_valid"],
        )
        tc_mask = _ensure_4d(m_gt) * tc_valid
        if float(args.lambda_conf_temp_m) > 0.0:
            prev_mu_m_warp, _ = _warp_prev_prediction(
                out_prev["m_mu"],
                batch["tc_prev_u"],
                batch["tc_prev_v"],
                batch["tc_prev_valid"],
            )
            loss_ct_m = masked_l1(out["m_mu"], prev_mu_m_warp, tc_mask)
        if float(args.lambda_conf_temp_bnd) > 0.0:
            prev_bnd_warp, _ = _warp_prev_prediction(
                out_prev["b_covis"],
                batch["tc_prev_u"],
                batch["tc_prev_v"],
                batch["tc_prev_valid"],
            )
            loss_ct_bnd = masked_l1(out["b_covis"], prev_bnd_warp, tc_mask)
        if float(args.lambda_conf_temp_eu) > 0.0:
            prev_mu_u_warp, _ = _warp_prev_prediction(
                out_prev["eu_mu_next"],
                batch["tc_prev_u"],
                batch["tc_prev_v"],
                batch["tc_prev_valid"],
            )
            loss_ct_eu = masked_l1(out["eu_mu_next"], prev_mu_u_warp, tc_mask)

    guide_g = batch["features"][:, 5:6]
    loss_smooth = (
        0.5 * _edge_aware_smoothness(out["eu_mu_prev"], guide_g, alpha=float(args.alpha_smooth))
        + 0.5 * _edge_aware_smoothness(out["eu_mu_next"], guide_g, alpha=float(args.alpha_smooth))
        + 0.5 * _edge_aware_smoothness(out["m_mu"], guide_g, alpha=float(args.alpha_smooth))
        + 0.5
        * _edge_aware_smoothness(out["c_covis_sharp_prev"], guide_g, alpha=float(args.alpha_smooth))
        + 0.5
        * _edge_aware_smoothness(out["c_covis_sharp_next"], guide_g, alpha=float(args.alpha_smooth))
        + 0.05 * _edge_aware_smoothness(v_u_prev, guide_g, alpha=float(args.alpha_smooth))
        + 0.05 * _edge_aware_smoothness(v_u_next, guide_g, alpha=float(args.alpha_smooth))
        + 0.1 * _edge_aware_smoothness(v_m, guide_g, alpha=float(args.alpha_smooth))
    )

    total = (
        float(args.lambda_metric) * loss_metric_nll
        + float(args.lambda_sigma_m) * loss_sigma_m
        + float(args.lambda_covis) * loss_covis
        + float(args.lambda_boundary) * loss_boundary
        + float(args.lambda_eu) * loss_eu_nll
        + float(args.lambda_eu_invalid) * loss_eu_invalid
        + float(args.lambda_sigma) * loss_sigma_u
        + float(args.lambda_conf_temp_m) * loss_ct_m
        + float(args.lambda_conf_temp_bnd) * loss_ct_bnd
        + float(args.lambda_conf_temp_eu) * loss_ct_eu
        + float(args.lambda_smooth) * loss_smooth
    )

    with torch.no_grad():
        gn_mu = 0.5 * (
            _spatial_grad_norm(out["eu_mu_prev"].detach())
            + _spatial_grad_norm(out["eu_mu_next"].detach())
        )
        gn_m = _spatial_grad_norm(out["m_mu"].detach())

    return {
        "total": total,
        "m_nll": loss_metric_nll,
        "c": loss_covis,
        "b": loss_boundary,
        "eu_nll": loss_eu_nll,
        "eu_invalid": loss_eu_invalid,
        "sreg": loss_sigma_u,
        "m_sreg": loss_sigma_m,
        "ct_m": loss_ct_m,
        "ct_bnd": loss_ct_bnd,
        "ct_eu": loss_ct_eu,
        "sm": loss_smooth,
        "gn_mu": gn_mu,
        "gn_m": gn_m,
    }


def parse_args() -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, help="Optional YAML/JSON config.")
    pre_args, _ = pre.parse_known_args()
    defaults = load_config(pre_args.config)

    p = argparse.ArgumentParser(description="Train ConfidenceNet.")
    p.add_argument("--config", type=Path, help="Optional YAML/JSON config.")
    p.add_argument("--manifest", type=Path, help="JSON manifest for multi-sequence training.")
    p.add_argument("--rgb-dir", type=Path)
    p.add_argument("--depthpro-dir", type=Path)
    p.add_argument("--labels-dir", type=Path)
    p.add_argument("--mgt-dir", type=Path)
    p.add_argument("--mc-dir", type=Path)
    p.add_argument("--mprev-dir", type=Path)
    p.add_argument("--mnext-dir", type=Path)
    p.add_argument("--invdepth-dir", type=Path)
    p.add_argument("--ginvdepth-dir", type=Path)
    p.add_argument("--rho-scale", type=float, default=2.0)
    p.add_argument("--rho-resid-scale", type=float, default=1.0)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--batches-per-epoch", type=int)
    p.add_argument("--dataset-weights", type=str)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", default="cuda")
    p.add_argument("--log-interval", type=int, default=50)
    p.add_argument("--save-dir", type=Path, default=Path("checkpoints/confidence"))
    p.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="bf16")
    p.add_argument("--ckpt", type=Path, help="Resume checkpoint.")
    p.add_argument("--augment", action="store_true")
    p.add_argument("--augment-config", type=Path)
    p.add_argument("--in-channels", type=int, default=12)
    p.add_argument("--base-channels", type=int, default=32)
    p.add_argument("--student-t-nu", type=float, default=3.0)
    p.add_argument("--eps-u", type=float, default=1e-2)
    p.add_argument("--eps-m", type=float, default=1e-3)
    p.add_argument("--e-u-cap", type=float, default=35.0)
    p.add_argument("--v-u-min", type=float, default=2.0 * math.log(0.05))
    p.add_argument("--v-u-max", type=float, default=2.0 * math.log(2.0))
    p.add_argument("--v-m-min", type=float, default=2.0 * math.log(0.05))
    p.add_argument("--v-m-max", type=float, default=2.0 * math.log(2.0))
    p.add_argument("--tex-weight-a", type=float, default=0.2)
    p.add_argument("--tex-weight-b", type=float, default=0.8)
    p.add_argument("--w-pos", type=float, default=3.0)
    p.add_argument("--lambda-bnd", type=float, default=2.0)
    p.add_argument("--sigma-bnd", type=float, default=4.0)
    p.add_argument("--alpha-smooth", type=float, default=10.0)
    p.add_argument("--lambda-metric", type=float, default=1.0)
    p.add_argument("--lambda-sigma-m", type=float, default=1e-4)
    p.add_argument("--lambda-covis", type=float, default=1.0)
    p.add_argument("--lambda-boundary", type=float, default=0.25)
    p.add_argument("--lambda-eu", type=float, default=0.75)
    p.add_argument("--lambda-eu-invalid", type=float, default=0.05)
    p.add_argument("--lambda-sigma", type=float, default=1e-4)
    p.add_argument("--lambda-conf-temp-m", type=float, default=0.0)
    p.add_argument("--lambda-conf-temp-bnd", type=float, default=0.0)
    p.add_argument("--lambda-conf-temp-eu", type=float, default=0.0)
    p.add_argument("--lambda-smooth", type=float, default=0.05)
    _apply_config_defaults(p, defaults)
    return p.parse_args()


def _build_appearance_augment(args: argparse.Namespace) -> Optional[ConfidenceAppearanceAugment]:
    if not args.augment and args.augment_config is None:
        return None
    cfg = AppearanceAugmentConfig()
    if args.augment_config is not None:
        cfg = AppearanceAugmentConfig(**json.loads(args.augment_config.read_text()))
    return ConfidenceAppearanceAugment(cfg)


def _temporal_consistency_enabled(args: argparse.Namespace) -> bool:
    return (
        float(getattr(args, "lambda_conf_temp_m", 0.0)) > 0.0
        or float(getattr(args, "lambda_conf_temp_bnd", 0.0)) > 0.0
        or float(getattr(args, "lambda_conf_temp_eu", 0.0)) > 0.0
    )


def _validate_single_dataset_args(args: argparse.Namespace) -> None:
    required = (
        "rgb_dir",
        "depthpro_dir",
        "labels_dir",
        "mgt_dir",
        "mc_dir",
        "mprev_dir",
        "mnext_dir",
    )
    missing = [f"--{name.replace('_', '-')}" for name in required if getattr(args, name) is None]
    if missing:
        raise SystemExit(
            "Missing required args for single-dataset training: "
            + ", ".join(missing)
            + " (or provide --manifest)."
        )


def create_dataset(args: argparse.Namespace) -> ConfidenceDataset:
    _validate_single_dataset_args(args)
    include_prev_center_features = _temporal_consistency_enabled(args)
    cfg = ConfidenceDatasetConfig(
        rgb_dir=args.rgb_dir,
        depthpro_dir=args.depthpro_dir,
        labels_dir=args.labels_dir,
        invdepth_dir=args.invdepth_dir,
        ginvdepth_dir=args.ginvdepth_dir,
        mgt_dir=args.mgt_dir,
        mc_dir=args.mc_dir,
        mprev_dir=args.mprev_dir,
        mnext_dir=args.mnext_dir,
        prefix="mono",
        rho_scale=float(args.rho_scale),
        rho_resid_scale=float(args.rho_resid_scale),
        include_rgb_seq=True,
        include_inv_seq=True,
        include_prev_center_features=include_prev_center_features,
        appearance_augment=_build_appearance_augment(args),
    )
    return ConfidenceDataset(cfg)


def _load_manifest_sequences(path: Path) -> List[dict]:
    return load_manifest_sequences(path)


def _require_manifest_str(
    entry: Dict[str, Any],
    key: str,
    *,
    dataset_key: str,
    sequence_key: str,
) -> str:
    raw = entry.get(key)
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(
            f"Sequence {dataset_key}/{sequence_key} is missing required manifest field '{key}'."
        )
    return raw.strip()


def create_multi_dataset_and_sampler(
    args: argparse.Namespace,
) -> Tuple[MultiSequenceConfidenceDataset, MultiDatasetSequenceBatchSampler]:
    if args.manifest is None:
        raise ValueError("manifest is required")
    sequences = _load_manifest_sequences(args.manifest)
    if not sequences:
        raise ValueError("Manifest contains no sequences.")

    wrapped: List[Tuple[ConfidenceDataset, SequenceMeta]] = []
    appearance_augment = _build_appearance_augment(args)
    include_prev_center_features = _temporal_consistency_enabled(args)
    for s in sequences:
        dataset_key = str(s.get("dataset", "dataset"))
        sequence_key = str(s.get("name") or s.get("env") or s.get("sequence") or "seq")
        prefix = _require_manifest_str(
            s,
            "prefix",
            dataset_key=dataset_key,
            sequence_key=sequence_key,
        )
        required_path_keys = (
            "rgb_dir",
            "depthpro_dir",
            "labels_dir",
            "mgt_dir",
            "mc_dir",
            "mprev_dir",
            "mnext_dir",
        )
        for key in required_path_keys:
            if not isinstance(s.get(key), str) or not str(s[key]).strip():
                raise ValueError(
                    f"Sequence {dataset_key}/{sequence_key} is missing required manifest field "
                    f"'{key}'."
                )

        cfg = ConfidenceDatasetConfig(
            rgb_dir=Path(s["rgb_dir"]),
            depthpro_dir=Path(s["depthpro_dir"]),
            labels_dir=Path(s["labels_dir"]),
            invdepth_dir=Path(s["invdepth_dir"]) if s.get("invdepth_dir") else None,
            ginvdepth_dir=Path(s["ginvdepth_dir"]) if s.get("ginvdepth_dir") else None,
            mgt_dir=Path(s["mgt_dir"]),
            mc_dir=Path(s["mc_dir"]),
            mprev_dir=Path(s["mprev_dir"]),
            mnext_dir=Path(s["mnext_dir"]),
            geometry_pairs_dir=(
                Path(str(s["geometry_pairs_dir"])) if s.get("geometry_pairs_dir") else None
            ),
            geometry_artifact_id=str(s.get("geometry_artifact_id", "geometry-v2")),
            prefix=prefix,
            rho_scale=float(s.get("rho_scale", args.rho_scale)),
            rho_resid_scale=float(s.get("rho_resid_scale", args.rho_resid_scale)),
            include_rgb_seq=True,
            include_inv_seq=True,
            include_prev_center_features=include_prev_center_features,
            appearance_augment=appearance_augment,
        )
        wrapped.append(
            (
                ConfidenceDataset(cfg),
                SequenceMeta(dataset_key=dataset_key, sequence_key=sequence_key),
            )
        )

    multi_ds = MultiSequenceConfidenceDataset(wrapped)
    weights = MultiDatasetSequenceBatchSampler.parse_dataset_weights(args.dataset_weights)
    total_len = len(multi_ds)
    default_batches = max(1, total_len // max(1, int(args.batch_size)))
    num_batches = (
        int(args.batches_per_epoch) if args.batches_per_epoch is not None else default_batches
    )
    sampler = MultiDatasetSequenceBatchSampler(
        dataset=multi_ds,
        batch_size=int(args.batch_size),
        num_batches=num_batches,
        dataset_weights=weights,
        seed=int(args.seed),
    )
    args.dataset_keys = list(multi_ds.dataset_keys)
    return multi_ds, sampler


def _resolve_cuda_device(device_arg: str) -> torch.device:
    device = torch.device(device_arg)
    if device.type != "cuda":
        raise SystemExit(
            "Confidence training requires CUDA for production performance. "
            f"Got --device={device_arg!r}."
        )
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required but not available in this environment.")
    return device


def main() -> None:
    args = parse_args()
    device = _resolve_cuda_device(args.device)

    batch_sampler = None
    if args.manifest:
        dataset, batch_sampler = create_multi_dataset_and_sampler(args)
        loader = DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            num_workers=args.num_workers,
            pin_memory=True,
        )
    else:
        dataset = create_dataset(args)
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=True,
        )

    model_cfg = ConfidenceNetConfig(
        in_channels=int(args.in_channels),
        base_channels=int(args.base_channels),
    )
    model = ConfidenceNet(model_cfg).to(device)

    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    amp_device = "cuda"
    amp_enabled = args.precision != "fp32"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    dtype_map = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
    amp_dtype = dtype_map[args.precision]

    if args.ckpt and args.ckpt.exists():
        with torch.serialization.safe_globals([ConfidenceNetConfig]):
            ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"], strict=True)
        optim.load_state_dict(ckpt["optim"])
        scaler.load_state_dict(ckpt["scaler"])
        print(f"Resumed from {args.ckpt}")

    args.save_dir.mkdir(parents=True, exist_ok=True)
    global_step = 0
    for epoch in range(args.epochs):
        if batch_sampler is not None:
            batch_sampler.set_epoch(epoch)
        model.train()
        progress = tqdm(
            loader,
            desc=f"Epoch {epoch + 1}/{args.epochs}",
            unit="batch",
            **_progress_layout(),
        )
        for batch in progress:
            batch = {
                k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()
            }
            autocast_ctx = (
                torch.autocast(device_type=amp_device, enabled=True, dtype=amp_dtype)
                if amp_enabled
                else nullcontext()
            )
            with autocast_ctx:
                losses = forward_loss(batch, model, args)
                total = losses["total"]

            optim.zero_grad(set_to_none=True)
            scaler.scale(total).backward()
            scaler.step(optim)
            scaler.update()

            if global_step % args.log_interval == 0:
                progress.set_postfix(_live_metrics(losses), refresh=False)
            global_step += 1

        ckpt_path = args.save_dir / f"confnet_epoch{epoch:03d}.pt"
        torch.save(
            {
                "model": model.state_dict(),
                "optim": optim.state_dict(),
                "scaler": scaler.state_dict(),
                "epoch": epoch,
                "global_step": global_step,
                "config": model_cfg,
                "train_args": vars(args),
            },
            ckpt_path,
        )
        print(f"Saved checkpoint to {ckpt_path}")


if __name__ == "__main__":
    main()
