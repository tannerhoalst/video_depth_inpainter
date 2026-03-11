"""Evaluate upgraded ConfidenceNet calibration and ranking metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from confidence.config_io import load_config
from confidence.data.collate import safe_collate
from confidence.data.multi_sampler import MultiSequenceConfidenceDataset, SequenceMeta
from confidence.dataset_confidence import ConfidenceDataset, ConfidenceDatasetConfig
from confidence.manifest_schema import load_manifest_sequences
from confidence.network.confidence_net import ConfidenceNet, ConfidenceNetConfig
from confidence.utils.conf_calibration import apply_calibration
from confidence.utils.conf_metrics import ause, brier_score, ece_soft
from confidence.utils.runtime_gating import (
    clamp_logvar_to_sigma,
    compute_p_safe,
    compute_risk_quantile,
    compute_support,
)
from scipy.stats import t as scipy_student_t
from torch.utils.data import DataLoader
from tqdm import tqdm


def _apply_config_defaults(parser: argparse.ArgumentParser, defaults: Dict[str, object]) -> None:
    if not defaults:
        return
    valid = {action.dest for action in parser._actions}
    unknown = sorted(set(defaults) - valid)
    if unknown:
        raise SystemExit(f"Unknown config keys: {', '.join(unknown)}")
    parser.set_defaults(**defaults)


def parse_args() -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, help="Optional YAML/JSON config.")
    pre_args, _ = pre.parse_known_args()
    defaults = load_config(pre_args.config)

    p = argparse.ArgumentParser(description="Evaluate upgraded ConfidenceNet outputs.")
    p.add_argument("--config", type=Path, help="Optional YAML/JSON config.")
    p.add_argument("--ckpt", type=Path)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--calibration", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--rho-scale", type=float, default=2.0)
    p.add_argument("--rho-resid-scale", type=float, default=1.0)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--device", default="cuda")
    p.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="fp32")
    p.add_argument("--delta-u-tol", type=float, default=1.5)
    p.add_argument("--delta-rel-tol", type=float, default=0.1)
    p.add_argument("--eps-u", type=float, default=1e-2)
    p.add_argument("--eps-m", type=float, default=1e-3)
    p.add_argument("--v-u-min", type=float, default=2.0 * np.log(0.05))
    p.add_argument("--v-u-max", type=float, default=2.0 * np.log(2.0))
    p.add_argument("--v-m-min", type=float, default=2.0 * np.log(0.05))
    p.add_argument("--v-m-max", type=float, default=2.0 * np.log(2.0))
    p.add_argument("--student-t-nu", type=float, default=3.0)
    p.add_argument("--q-u", type=float, default=0.90)
    p.add_argument("--q-m", type=float, default=0.90)
    p.add_argument("--ause-max-pixels", type=int, default=3_000_000)
    p.add_argument("--log-interval", type=int, default=50)
    _apply_config_defaults(p, defaults)
    return p.parse_args()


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


def _create_multi_dataset(args: argparse.Namespace) -> MultiSequenceConfidenceDataset:
    sequences = load_manifest_sequences(args.manifest)
    wrapped: List[Tuple[ConfidenceDataset, SequenceMeta]] = []
    for s in sequences:
        dataset_key = str(s.get("dataset", "dataset"))
        sequence_key = str(s.get("name") or s.get("env") or s.get("sequence") or "seq")
        prefix = _require_manifest_str(
            s,
            "prefix",
            dataset_key=dataset_key,
            sequence_key=sequence_key,
        )
        required_keys = (
            "rgb_dir",
            "depthpro_dir",
            "labels_dir",
            "mgt_dir",
            "mc_dir",
            "mprev_dir",
            "mnext_dir",
        )
        for key in required_keys:
            _ = _require_manifest_str(
                s,
                key,
                dataset_key=dataset_key,
                sequence_key=sequence_key,
            )

        cfg = ConfidenceDatasetConfig(
            rgb_dir=Path(str(s["rgb_dir"])),
            depthpro_dir=Path(str(s["depthpro_dir"])),
            labels_dir=Path(str(s["labels_dir"])),
            invdepth_dir=Path(str(s["invdepth_dir"])) if s.get("invdepth_dir") else None,
            ginvdepth_dir=Path(str(s["ginvdepth_dir"])) if s.get("ginvdepth_dir") else None,
            mgt_dir=Path(str(s["mgt_dir"])),
            mc_dir=Path(str(s["mc_dir"])),
            mprev_dir=Path(str(s["mprev_dir"])),
            mnext_dir=Path(str(s["mnext_dir"])),
            prefix=prefix,
            rho_scale=float(s.get("rho_scale", args.rho_scale)),
            rho_resid_scale=float(s.get("rho_resid_scale", args.rho_resid_scale)),
            include_rgb_seq=True,
            include_inv_seq=True,
        )
        wrapped.append(
            (
                ConfidenceDataset(cfg),
                SequenceMeta(dataset_key=dataset_key, sequence_key=sequence_key),
            )
        )
    return MultiSequenceConfidenceDataset(wrapped)


def _resolve_cuda_device(device_arg: str) -> torch.device:
    device = torch.device(device_arg)
    if device.type != "cuda":
        raise SystemExit(
            "Confidence evaluation requires CUDA for production performance. "
            f"Got --device={device_arg!r}."
        )
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required but not available in this environment.")
    return device


class Reservoir:
    def __init__(self, capacity: int, seed: int = 0) -> None:
        self.capacity = max(0, int(capacity))
        self.rng = np.random.default_rng(seed)
        self.seen = 0
        self.data: Dict[str, np.ndarray] = {}

    def _ensure(self, key: str) -> None:
        if key in self.data:
            return
        if self.capacity > 0:
            self.data[key] = np.empty(self.capacity, dtype=np.float32)
        else:
            self.data[key] = np.empty(0, dtype=np.float32)

    def update(self, values: Dict[str, np.ndarray]) -> None:
        if not values:
            return
        keys = tuple(values.keys())
        n = int(np.asarray(values[keys[0]], dtype=np.float32).size)
        if n == 0:
            return
        for key in keys:
            arr = np.asarray(values[key], dtype=np.float32).reshape(-1)
            if arr.size != n:
                raise ValueError("Reservoir update arrays must have identical lengths.")
            self._ensure(key)

        if self.capacity <= 0:
            self.seen += n
            return

        stored = min(self.seen, self.capacity)
        write = min(n, self.capacity - stored)
        if write > 0:
            start = stored
            end = start + write
            for key in keys:
                self.data[key][start:end] = np.asarray(values[key], dtype=np.float32)[:write]
            self.seen += write
            offset = write
        else:
            offset = 0

        remaining = n - offset
        if remaining <= 0:
            return

        seen_before = self.seen
        total_seen = seen_before + np.arange(1, remaining + 1, dtype=np.int64)
        j = (self.rng.random(remaining) * total_seen).astype(np.int64)
        keep = j < self.capacity
        if np.any(keep):
            idx_keep = np.flatnonzero(keep)
            slots = j[keep]
            order = np.argsort(slots, kind="stable")
            slots = slots[order]
            idx_keep = idx_keep[order]
            unique, counts = np.unique(slots, return_counts=True)
            last = np.cumsum(counts) - 1
            src = offset + idx_keep[last]
            for key in keys:
                arr = np.asarray(values[key], dtype=np.float32)
                self.data[key][unique] = arr[src]
        self.seen += remaining

    def values(self, key: str) -> np.ndarray:
        arr = self.data.get(key)
        if arr is None:
            return np.empty(0, dtype=np.float32)
        if self.capacity <= 0:
            return arr
        return arr[: min(self.seen, self.capacity)]


def _load_calibration(path: Path | None) -> Dict[str, object]:
    if path is None:
        return {}
    if not path.exists():
        raise FileNotFoundError(f"Calibration file not found: {path}")
    return json.loads(path.read_text())


def main() -> None:
    args = parse_args()
    if args.ckpt is None:
        raise SystemExit("Provide --ckpt (or set ckpt in --config).")
    if args.manifest is None:
        raise SystemExit("Provide --manifest (or set manifest in --config).")

    device = _resolve_cuda_device(args.device)
    dtype_map = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
    amp_dtype = dtype_map[args.precision]

    dataset = _create_multi_dataset(args)
    loader = DataLoader(
        dataset,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        collate_fn=safe_collate,
    )

    with torch.serialization.safe_globals([ConfidenceNetConfig]):
        ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)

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

    calib = _load_calibration(args.calibration)
    t_quantile_u = float(scipy_student_t.ppf(float(args.q_u), df=float(args.student_t_nu)))
    t_quantile_m = float(scipy_student_t.ppf(float(args.q_m), df=float(args.student_t_nu)))
    if not np.isfinite(t_quantile_u) or not np.isfinite(t_quantile_m):
        raise SystemExit(
            "Failed to compute finite Student-t quantiles from "
            f"q_u={args.q_u}, q_m={args.q_m}, nu={args.student_t_nu}."
        )

    p_safe_pred: List[np.ndarray] = []
    p_safe_tgt: List[np.ndarray] = []
    covis_prev_pred: List[np.ndarray] = []
    covis_prev_tgt: List[np.ndarray] = []
    covis_next_pred: List[np.ndarray] = []
    covis_next_tgt: List[np.ndarray] = []

    ause_reservoir = Reservoir(capacity=int(args.ause_max_pixels), seed=0)

    eu_nll_sum = 0.0
    eu_nll_count = 0
    m_nll_sum = 0.0
    m_nll_count = 0
    support_sum = 0.0
    support_count = 0

    for step, batch in enumerate(tqdm(loader, desc="Eval", dynamic_ncols=True), start=1):
        batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}

        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=amp_dtype):
            out = model(batch["features"])
        out = apply_calibration(out, calib)

        eu_mu = out["eu_mu"].squeeze(1)
        eu_logvar = out["eu_logvar"].squeeze(1)
        m_mu = out["m_mu"].squeeze(1)
        m_logvar = out["m_logvar"].squeeze(1)
        covis_prev = out["c_covis_sharp_prev"].squeeze(1)
        covis_next = out["c_covis_sharp_next"].squeeze(1)
        covis_bi = torch.maximum(covis_prev, covis_next)

        sigma_u = clamp_logvar_to_sigma(
            eu_logvar,
            v_min=float(args.v_u_min),
            v_max=float(args.v_u_max),
        )
        sigma_m = clamp_logvar_to_sigma(
            m_logvar,
            v_min=float(args.v_m_min),
            v_max=float(args.v_m_max),
        )

        p_safe = compute_p_safe(
            eu_mu,
            sigma_u,
            delta_u_tol=float(args.delta_u_tol),
            eps_u=float(args.eps_u),
            nu=float(args.student_t_nu),
        )
        p_metric_safe = compute_p_safe(
            m_mu,
            sigma_m,
            delta_u_tol=float(args.delta_rel_tol),
            eps_u=float(args.eps_m),
            nu=float(args.student_t_nu),
        )
        _ = p_metric_safe

        valid_temporal = batch["labels_valid_temporal"] > 0.5
        p_safe = torch.where(valid_temporal, p_safe, torch.zeros_like(p_safe))

        support = compute_support(
            valid_temporal.to(dtype=p_safe.dtype),
            covis_bi,
            p_safe,
            torch.ones_like(p_safe),
        )

        e_u_risk = compute_risk_quantile(
            eu_mu,
            sigma_u,
            t_quantile=t_quantile_u,
            eps=float(args.eps_u),
        )
        _e_m_risk = compute_risk_quantile(
            m_mu,
            sigma_m,
            t_quantile=t_quantile_m,
            eps=float(args.eps_m),
        )

        labels_e_u = batch["labels_e_u"]
        labels_y_u = batch["labels_y_u"]
        labels_y_m = batch["labels_y_m"]
        labels_m_eu = batch["labels_m_eu"] > 0.5
        m_gt = batch["m_gt"] > 0.5

        p_safe_target = (labels_e_u < float(args.delta_u_tol)).to(dtype=p_safe.dtype)

        def _select(x: torch.Tensor, mask: torch.Tensor) -> np.ndarray:
            if not torch.any(mask):
                return np.empty(0, dtype=np.float32)
            return x[mask].detach().float().cpu().numpy().astype(np.float32, copy=False)

        p_safe_pred.append(_select(p_safe, labels_m_eu))
        p_safe_tgt.append(_select(p_safe_target, labels_m_eu))
        covis_prev_pred.append(_select(covis_prev, m_gt))
        covis_prev_tgt.append(_select(batch["labels_c_covis_prev"], m_gt))
        covis_next_pred.append(_select(covis_next, m_gt))
        covis_next_tgt.append(_select(batch["labels_c_covis_next"], m_gt))

        ause_reservoir.update(
            {
                "e_u": _select(labels_e_u, labels_m_eu),
                "unc": _select(e_u_risk, labels_m_eu),
                "mask": np.ones_like(_select(labels_e_u, labels_m_eu), dtype=np.float32),
            }
        )

        # Student-t NLL diagnostics.
        nu = float(args.student_t_nu)
        eu_logvar_c = torch.clamp(eu_logvar, min=float(args.v_u_min), max=float(args.v_u_max))
        m_logvar_c = torch.clamp(m_logvar, min=float(args.v_m_min), max=float(args.v_m_max))
        eu_resid_sq = (labels_y_u - eu_mu).square()
        m_resid_sq = (labels_y_m - m_mu).square()
        eu_nll = 0.5 * eu_logvar_c + 0.5 * (nu + 1.0) * torch.log1p(
            eu_resid_sq / (nu * torch.exp(eu_logvar_c) + 1e-8)
        )
        m_nll = 0.5 * m_logvar_c + 0.5 * (nu + 1.0) * torch.log1p(
            m_resid_sq / (nu * torch.exp(m_logvar_c) + 1e-8)
        )

        eu_mask = labels_m_eu
        m_mask = m_gt
        eu_nll_sum += float(eu_nll[eu_mask].sum().item())
        eu_nll_count += int(eu_mask.sum().item())
        m_nll_sum += float(m_nll[m_mask].sum().item())
        m_nll_count += int(m_mask.sum().item())

        support_sum += float(support.sum().item())
        support_count += int(support.numel())

        if step % max(1, int(args.log_interval)) == 0:
            print(f"[eval] step={step}")

    def _cat(parts: List[np.ndarray]) -> np.ndarray:
        valid = [p for p in parts if p.size > 0]
        if not valid:
            return np.empty(0, dtype=np.float32)
        return np.concatenate(valid, axis=0)

    p_safe_pred_v = _cat(p_safe_pred)
    p_safe_tgt_v = _cat(p_safe_tgt)
    covis_prev_pred_v = _cat(covis_prev_pred)
    covis_prev_tgt_v = _cat(covis_prev_tgt)
    covis_next_pred_v = _cat(covis_next_pred)
    covis_next_tgt_v = _cat(covis_next_tgt)

    ones_psafe = np.ones_like(p_safe_pred_v, dtype=bool)
    ones_cprev = np.ones_like(covis_prev_pred_v, dtype=bool)
    ones_cnext = np.ones_like(covis_next_pred_v, dtype=bool)

    ece_p_safe, _ = ece_soft(p_safe_pred_v, p_safe_tgt_v, ones_psafe)
    ece_c_prev, _ = ece_soft(covis_prev_pred_v, covis_prev_tgt_v, ones_cprev)
    ece_c_next, _ = ece_soft(covis_next_pred_v, covis_next_tgt_v, ones_cnext)

    brier_p_safe = brier_score(p_safe_pred_v, p_safe_tgt_v, ones_psafe)
    brier_c_prev = brier_score(covis_prev_pred_v, covis_prev_tgt_v, ones_cprev)
    brier_c_next = brier_score(covis_next_pred_v, covis_next_tgt_v, ones_cnext)

    ause_e_u = ause(
        ause_reservoir.values("e_u"),
        ause_reservoir.values("unc"),
        ause_reservoir.values("mask") > 0.5,
    )

    metrics: Dict[str, object] = {
        "ece": {
            "p_safe": float(ece_p_safe),
            "c_covis_prev": float(ece_c_prev),
            "c_covis_next": float(ece_c_next),
            "c_covis_mean": float(np.nanmean([ece_c_prev, ece_c_next])),
        },
        "brier": {
            "p_safe": float(brier_p_safe),
            "c_covis_prev": float(brier_c_prev),
            "c_covis_next": float(brier_c_next),
            "c_covis_mean": float(np.nanmean([brier_c_prev, brier_c_next])),
        },
        "ause": {"E_u": float(ause_e_u)},
        "nll": {
            "eu": float(eu_nll_sum / max(1, eu_nll_count)),
            "m": float(m_nll_sum / max(1, m_nll_count)),
        },
        "summary": {
            "support_mean": float(support_sum / max(1, support_count)),
            "pixels_p_safe": int(p_safe_pred_v.size),
            "pixels_covis": int(covis_prev_pred_v.size + covis_next_pred_v.size),
            "ause_pixels_seen": int(ause_reservoir.seen),
            "ause_pixels_kept": int(min(ause_reservoir.seen, max(0, int(args.ause_max_pixels))))
            if int(args.ause_max_pixels) > 0
            else int(ause_reservoir.seen),
        },
    }

    text = json.dumps(metrics, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
        print(f"Wrote metrics to {args.out}")
    else:
        print(text)


if __name__ == "__main__":
    main()
