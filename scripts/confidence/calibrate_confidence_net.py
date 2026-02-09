"""Fit post-hoc calibration for ConfidenceNet outputs."""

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
from confidence.utils.conf_calibration import (
    fit_isotonic,
    fit_linear_scale,
    fit_temperature,
    logits_from_probs,
)
from confidence.utils.u_scale import parse_u_scale_spec, resolve_u_scale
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

    p = argparse.ArgumentParser(description="Calibrate ConfidenceNet outputs on a validation set.")
    p.add_argument("--config", type=Path, help="Optional YAML/JSON config.")
    p.add_argument("--ckpt", type=Path)
    p.add_argument("--manifest", type=Path, help="Manifest for multi-sequence calibration.")
    p.add_argument(
        "--u-scale-path", type=Path, help="Optional u_scale path (overrides labels/meta)."
    )
    p.add_argument(
        "--u-scale", type=float, help="Optional fixed u_scale value (overrides labels/meta)."
    )
    p.add_argument("--rho-scale", type=float, default=2.0)
    p.add_argument("--lowres-factor", type=float, default=1.0)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--device", default="cuda")
    p.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="fp32")
    p.add_argument("--eu-log-eps", type=float, default=1e-3, help="Epsilon for log(E_u + eps).")
    p.add_argument(
        "--eu-log-min",
        type=float,
        default=None,
        help="Optional minimum clamp for log(E_u + eps) in the calibration output.",
    )
    p.add_argument(
        "--eu-log-max",
        type=float,
        default=None,
        help="Optional maximum clamp for log(E_u + eps) in the calibration output.",
    )
    p.add_argument(
        "--covis-calibration",
        choices=["temperature", "isotonic"],
        default="temperature",
        help="Calibration strategy for c_covis head.",
    )
    p.add_argument(
        "--depth-calibration",
        choices=["temperature", "isotonic"],
        default="temperature",
        help="Calibration strategy for c_depth head.",
    )
    p.add_argument(
        "--isotonic-max-points", type=int, default=200, help="Max points for isotonic knot list."
    )
    p.add_argument(
        "--max-pixels",
        type=int,
        help=(
            "Optional reservoir size for approximate calibration "
            "(omit or 0 to stream full dataset)."
        ),
    )
    p.add_argument("--log-interval", type=int, default=50, help="Log progress every N batches.")
    p.add_argument("--out", type=Path, help="Output JSON calibration file.")
    p.add_argument("--seed", type=int, help="Random seed for sampling.")
    _apply_config_defaults(p, defaults)
    return p.parse_args()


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


def _create_multi_dataset(args: argparse.Namespace) -> MultiSequenceConfidenceDataset:
    sequences = _load_manifest_sequences(args.manifest)
    wrapped: List[Tuple[ConfidenceDataset, SequenceMeta]] = []
    override_u_scale_value, override_u_scale_path = resolve_u_scale(args.u_scale, args.u_scale_path)
    for s in sequences:
        dataset_key = str(s.get("dataset", "dataset"))
        sequence_key = str(s.get("name") or s.get("env") or s.get("sequence") or "seq")
        prefix = _require_manifest_str(
            s,
            "prefix",
            dataset_key=dataset_key,
            sequence_key=sequence_key,
        )
        if override_u_scale_value is not None or override_u_scale_path is not None:
            u_scale_value, u_scale_path = override_u_scale_value, override_u_scale_path
        else:
            u_scale_value, u_scale_path = parse_u_scale_spec(s.get("u_scale"))
            u_scale_value, u_scale_path = resolve_u_scale(u_scale_value, u_scale_path)
        sigma_rho_raw = s.get("sigma_rho")
        if not isinstance(sigma_rho_raw, str) or not sigma_rho_raw.strip():
            raise ValueError(
                f"Sequence {dataset_key}/{sequence_key} is missing required manifest field "
                "'sigma_rho'. Inferred sigma_rho path fallback is disabled."
            )
        sigma_rho_path = Path(sigma_rho_raw.strip())
        if not sigma_rho_path.exists():
            raise FileNotFoundError(
                f"Sequence {dataset_key}/{sequence_key} has non-existent sigma_rho path: "
                f"{sigma_rho_path}"
            )
        cfg = ConfidenceDatasetConfig(
            rgb_dir=Path(s["rgb_dir"]),
            depthpro_dir=Path(s["depthpro_dir"]),
            labels_dir=Path(s["labels_dir"]),
            baseline=float(s["baseline"]),
            intrinsics_path=Path(s["intrinsics_npy"]) if s.get("intrinsics_npy") else None,
            intrinsics=tuple(s["intrinsics"]) if s.get("intrinsics") else None,
            invdepth_dir=Path(s["invdepth_dir"]) if s.get("invdepth_dir") else None,
            mgt_dir=Path(s["mgt_dir"]) if s.get("mgt_dir") else None,
            mcovis_dir=Path(s["mcovis_dir"]) if s.get("mcovis_dir") else None,
            prefix=prefix,
            rho_scale=float(s.get("rho_scale", args.rho_scale)),
            lowres_factor=float(s.get("lowres_factor", 1.0)),
            sigma_rho_path=sigma_rho_path,
            delta_u_tol=float(s["delta_u_tol"]) if s.get("delta_u_tol") is not None else None,
            u_scale_path=u_scale_path,
            u_scale_value=u_scale_value,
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


class CalibReservoir:
    def __init__(self, capacity: int, rng: np.random.Generator) -> None:
        self.capacity = max(0, int(capacity))
        self.rng = rng
        self.size = 0
        self.seen = 0
        if self.capacity > 0:
            self.c_depth = np.empty(self.capacity, dtype=np.float32)
            self.t_c_depth = np.empty(self.capacity, dtype=np.float32)
            self.c_covis = np.empty(self.capacity, dtype=np.float32)
            self.t_c_covis = np.empty(self.capacity, dtype=np.float32)
            self.e_u = np.empty(self.capacity, dtype=np.float32)
            self.t_e_u = np.empty(self.capacity, dtype=np.float32)

    def update(
        self,
        c_depth: np.ndarray,
        t_c_depth: np.ndarray,
        c_covis: np.ndarray,
        t_c_covis: np.ndarray,
        e_u: np.ndarray,
        t_e_u: np.ndarray,
    ) -> None:
        if self.capacity <= 0:
            self.seen += int(c_depth.size)
            return
        c_depth = np.asarray(c_depth, dtype=np.float32).reshape(-1)
        t_c_depth = np.asarray(t_c_depth, dtype=np.float32).reshape(-1)
        c_covis = np.asarray(c_covis, dtype=np.float32).reshape(-1)
        t_c_covis = np.asarray(t_c_covis, dtype=np.float32).reshape(-1)
        e_u = np.asarray(e_u, dtype=np.float32).reshape(-1)
        t_e_u = np.asarray(t_e_u, dtype=np.float32).reshape(-1)
        n = c_depth.size
        if n == 0:
            return
        if not (
            t_c_depth.size == n
            and c_covis.size == n
            and t_c_covis.size == n
            and e_u.size == n
            and t_e_u.size == n
        ):
            raise ValueError("Reservoir inputs must have matching sizes.")

        start = 0
        if self.size < self.capacity:
            take = min(n, self.capacity - self.size)
            if take > 0:
                end = self.size + take
                self.c_depth[self.size : end] = c_depth[:take]
                self.t_c_depth[self.size : end] = t_c_depth[:take]
                self.c_covis[self.size : end] = c_covis[:take]
                self.t_c_covis[self.size : end] = t_c_covis[:take]
                self.e_u[self.size : end] = e_u[:take]
                self.t_e_u[self.size : end] = t_e_u[:take]
                self.size = end
                self.seen += take
                start = take

        remaining = n - start
        if remaining <= 0:
            return
        seen_before = self.seen
        total_seen = seen_before + np.arange(1, remaining + 1, dtype=np.int64)
        j = (self.rng.random(remaining) * total_seen).astype(np.int64)
        sel = j < self.capacity
        if np.any(sel):
            j_sel = j[sel]
            idx_sel = np.flatnonzero(sel)
            order = np.argsort(j_sel, kind="stable")
            j_sorted = j_sel[order]
            idx_sorted = idx_sel[order]
            unique, counts = np.unique(j_sorted, return_counts=True)
            last_positions = np.cumsum(counts) - 1
            last_idx = idx_sorted[last_positions]
            src = start + last_idx
            self.c_depth[unique] = c_depth[src]
            self.t_c_depth[unique] = t_c_depth[src]
            self.c_covis[unique] = c_covis[src]
            self.t_c_covis[unique] = t_c_covis[src]
            self.e_u[unique] = e_u[src]
            self.t_e_u[unique] = t_e_u[src]
        self.seen += remaining


def _fit_linear_streaming(
    sum_x: float, sum_y: float, sum_xx: float, sum_xy: float, count: int
) -> Tuple[float, float]:
    if count <= 0:
        return 1.0, 0.0
    denom = count * sum_xx - sum_x * sum_x
    if denom == 0.0:
        return 1.0, 0.0
    scale = (count * sum_xy - sum_x * sum_y) / denom
    bias = (sum_y - scale * sum_x) / count
    return float(scale), float(bias)


def _update_temperature(temp: float, grad: float, hess: float, min_temp: float = 1e-3) -> float:
    if not np.isfinite(grad) or not np.isfinite(hess):
        return max(min_temp, temp)
    if hess <= 0.0:
        step = -0.01 * grad
    else:
        step = -grad / hess
    max_step = 0.5 * temp
    step = float(np.clip(step, -max_step, max_step))
    return max(min_temp, temp + step)


def _resolve_cuda_device(device_arg: str) -> torch.device:
    device = torch.device(device_arg)
    if device.type != "cuda":
        raise SystemExit(
            "Confidence calibration requires CUDA for production performance. "
            f"Got --device={device_arg!r}."
        )
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required but not available in this environment.")
    return device


def main() -> None:
    args = parse_args()
    if args.ckpt is None:
        raise SystemExit("Provide --ckpt (or set ckpt in --config).")
    if args.out is None:
        raise SystemExit("Provide --out (or set out in --config).")
    if args.manifest is None:
        raise SystemExit("Provide --manifest (or set manifest in --config).")
    ckpt_path = args.ckpt
    if not ckpt_path.exists():
        raise SystemExit(
            f"Checkpoint not found: {ckpt_path}. "
            "Checkpoints are saved with 0-based epoch indices (epoch000..epochNNN)."
        )

    device = _resolve_cuda_device(args.device)
    dtype_map = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
    amp_dtype = dtype_map[args.precision]

    dataset = _create_multi_dataset(args)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=safe_collate,
    )

    with torch.serialization.safe_globals([ConfidenceNetConfig]):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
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
        conf_cfg = ConfidenceNetConfig(in_channels=10)
    model = ConfidenceNet(conf_cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    rng = np.random.default_rng(args.seed)
    if args.seed is not None:
        torch.manual_seed(args.seed)

    max_pixels = args.max_pixels
    if max_pixels is not None and max_pixels < 0:
        raise SystemExit("--max-pixels must be >= 0.")
    use_reservoir = max_pixels is not None and max_pixels > 0
    if args.covis_calibration == "isotonic" and not use_reservoir:
        raise SystemExit("--covis-calibration isotonic requires --max-pixels > 0.")
    if args.depth_calibration == "isotonic" and not use_reservoir:
        raise SystemExit("--depth-calibration isotonic requires --max-pixels > 0.")
    reservoir = CalibReservoir(max_pixels, rng) if use_reservoir else None

    total_batches = None
    try:
        total_batches = len(loader)
    except TypeError:
        total_batches = None
    if use_reservoir:
        assert reservoir is not None
        with torch.inference_mode():
            progress = tqdm(
                loader, total=total_batches, desc="Calibration", unit="batch", dynamic_ncols=True
            )
            for batch_idx, batch in enumerate(progress, start=1):
                batch = {
                    k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                    for k, v in batch.items()
                }
                feats = batch["features"]
                with torch.autocast(
                    device_type=device.type, dtype=amp_dtype, enabled=args.precision != "fp32"
                ):
                    outputs = model(feats)

                c_depth = outputs["c_depth"].squeeze(1)
                c_covis = outputs["c_covis"].squeeze(1)
                e_u = outputs["e_u"].squeeze(1)

                m_gt = batch["m_gt"].squeeze(1) if batch["m_gt"].dim() == 4 else batch["m_gt"]
                mask = m_gt > 0.5
                if not mask.any().item():
                    continue

                labels_c_depth = (
                    batch["labels_c_depth"].squeeze(1)
                    if batch["labels_c_depth"].dim() == 4
                    else batch["labels_c_depth"]
                )
                labels_c_covis = (
                    batch["labels_c_covis"].squeeze(1)
                    if batch["labels_c_covis"].dim() == 4
                    else batch["labels_c_covis"]
                )
                labels_eu = (
                    batch["labels_e_u"].squeeze(1)
                    if batch["labels_e_u"].dim() == 4
                    else batch["labels_e_u"]
                )

                c_depth_np = c_depth.float()[mask].detach().cpu().numpy()
                c_covis_np = c_covis.float()[mask].detach().cpu().numpy()
                e_u_np = e_u.float()[mask].detach().cpu().numpy()
                t_cd = labels_c_depth.float()[mask].detach().cpu().numpy()
                t_cc = labels_c_covis.float()[mask].detach().cpu().numpy()
                t_eu = labels_eu.float()[mask].detach().cpu().numpy()
                reservoir.update(c_depth_np, t_cd, c_covis_np, t_cc, e_u_np, t_eu)

                if args.log_interval > 0 and (
                    batch_idx % args.log_interval == 0
                    or (total_batches is not None and batch_idx == total_batches)
                ):
                    if reservoir.capacity > 0:
                        progress.set_postfix(sample=f"{reservoir.size}/{reservoir.capacity}")
                    else:
                        progress.set_postfix(seen=reservoir.seen)

        if reservoir.size == 0:
            raise SystemExit("No valid pixels found for calibration.")

        device_cal = torch.device("cpu")
        t_depth = None
        iso_depth = None
        if args.depth_calibration == "temperature":
            t_depth = fit_temperature(
                logits_from_probs(
                    torch.from_numpy(reservoir.c_depth[: reservoir.size]).to(device_cal)
                ),
                torch.from_numpy(reservoir.t_c_depth[: reservoir.size]).to(device_cal),
            )
        else:
            xs, ys = fit_isotonic(
                reservoir.c_depth[: reservoir.size],
                reservoir.t_c_depth[: reservoir.size],
                max_points=args.isotonic_max_points,
            )
            iso_depth = {"x": xs.tolist(), "y": ys.tolist()}
        t_covis = None
        iso_covis = None
        if args.covis_calibration == "temperature":
            t_covis = fit_temperature(
                logits_from_probs(
                    torch.from_numpy(reservoir.c_covis[: reservoir.size]).to(device_cal)
                ),
                torch.from_numpy(reservoir.t_c_covis[: reservoir.size]).to(device_cal),
            )
        else:
            xs, ys = fit_isotonic(
                reservoir.c_covis[: reservoir.size],
                reservoir.t_c_covis[: reservoir.size],
                max_points=args.isotonic_max_points,
            )
            iso_covis = {"x": xs.tolist(), "y": ys.tolist()}

        eu_pred = reservoir.e_u[: reservoir.size]
        eu_tgt = np.log(reservoir.t_e_u[: reservoir.size] + args.eu_log_eps)
        eu_scale, eu_bias = fit_linear_scale(eu_pred, eu_tgt)
    else:
        temp_max_iter = 5
        temp_tol = 1e-4
        min_temp = 1e-3
        t_depth = 1.0
        t_covis = 1.0

        eu_sum_x = 0.0
        eu_sum_y = 0.0
        eu_sum_xx = 0.0
        eu_sum_xy = 0.0
        eu_count = 0

        for iter_idx in range(temp_max_iter):
            grad_depth = 0.0
            hess_depth = 0.0
            grad_covis = 0.0
            hess_covis = 0.0
            valid_pixels = 0

            t_depth = max(min_temp, t_depth)
            t_covis = max(min_temp, t_covis)
            t_depth2 = t_depth * t_depth
            t_depth3 = t_depth2 * t_depth
            t_depth4 = t_depth2 * t_depth2
            t_covis2 = t_covis * t_covis
            t_covis3 = t_covis2 * t_covis
            t_covis4 = t_covis2 * t_covis2

            with torch.inference_mode():
                desc = f"Calibration iter {iter_idx + 1}/{temp_max_iter}"
                progress = tqdm(
                    loader, total=total_batches, desc=desc, unit="batch", dynamic_ncols=True
                )
                for batch_idx, batch in enumerate(progress, start=1):
                    batch = {
                        k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                        for k, v in batch.items()
                    }
                    feats = batch["features"]
                    with torch.autocast(
                        device_type=device.type, dtype=amp_dtype, enabled=args.precision != "fp32"
                    ):
                        outputs = model(feats)

                    c_depth = outputs["c_depth"].squeeze(1)
                    c_covis = outputs["c_covis"].squeeze(1)
                    e_u = outputs["e_u"].squeeze(1)

                    m_gt = batch["m_gt"].squeeze(1) if batch["m_gt"].dim() == 4 else batch["m_gt"]
                    mask = m_gt > 0.5
                    if not mask.any().item():
                        continue
                    labels_c_depth = (
                        batch["labels_c_depth"].squeeze(1)
                        if batch["labels_c_depth"].dim() == 4
                        else batch["labels_c_depth"]
                    )
                    labels_c_covis = (
                        batch["labels_c_covis"].squeeze(1)
                        if batch["labels_c_covis"].dim() == 4
                        else batch["labels_c_covis"]
                    )
                    labels_eu = (
                        batch["labels_e_u"].squeeze(1)
                        if batch["labels_e_u"].dim() == 4
                        else batch["labels_e_u"]
                    )

                    c_depth_f = c_depth.float()
                    c_covis_f = c_covis.float()
                    e_u_f = e_u.float()
                    labels_c_depth_f = labels_c_depth.float()
                    labels_c_covis_f = labels_c_covis.float()
                    labels_eu_f = labels_eu.float()

                    mask_f = mask.to(dtype=c_depth_f.dtype)
                    valid_pixels += int(mask_f.sum().item())

                    logits_depth = logits_from_probs(c_depth_f)
                    z_depth = logits_depth / t_depth
                    p_depth = torch.sigmoid(z_depth)
                    diff_depth = (p_depth - labels_c_depth_f) * mask_f
                    grad_depth += float(torch.sum(-logits_depth * diff_depth).item()) / t_depth2
                    hess_depth += (
                        float(
                            torch.sum(
                                (logits_depth * logits_depth) * p_depth * (1.0 - p_depth) * mask_f
                            ).item()
                        )
                        / t_depth4
                    )
                    hess_depth += (
                        float(torch.sum(2.0 * logits_depth * diff_depth).item()) / t_depth3
                    )

                    logits_covis = logits_from_probs(c_covis_f)
                    z_covis = logits_covis / t_covis
                    p_covis = torch.sigmoid(z_covis)
                    diff_covis = (p_covis - labels_c_covis_f) * mask_f
                    grad_covis += float(torch.sum(-logits_covis * diff_covis).item()) / t_covis2
                    hess_covis += (
                        float(
                            torch.sum(
                                (logits_covis * logits_covis) * p_covis * (1.0 - p_covis) * mask_f
                            ).item()
                        )
                        / t_covis4
                    )
                    hess_covis += (
                        float(torch.sum(2.0 * logits_covis * diff_covis).item()) / t_covis3
                    )

                    if iter_idx == 0:
                        eu_sel = e_u_f[mask].double()
                        tgt_sel = torch.log(labels_eu_f[mask].double() + args.eu_log_eps)
                        eu_sum_x += float(torch.sum(eu_sel).item())
                        eu_sum_y += float(torch.sum(tgt_sel).item())
                        eu_sum_xx += float(torch.sum(eu_sel * eu_sel).item())
                        eu_sum_xy += float(torch.sum(eu_sel * tgt_sel).item())
                        eu_count += int(eu_sel.numel())

                    if args.log_interval > 0 and (
                        batch_idx % args.log_interval == 0
                        or (total_batches is not None and batch_idx == total_batches)
                    ):
                        progress.set_postfix(pixels=valid_pixels)

            if valid_pixels == 0:
                raise SystemExit("No valid pixels found for calibration.")

            new_t_depth = _update_temperature(t_depth, grad_depth, hess_depth, min_temp=min_temp)
            new_t_covis = _update_temperature(t_covis, grad_covis, hess_covis, min_temp=min_temp)
            delta_depth = abs(new_t_depth - t_depth) / max(min_temp, t_depth)
            delta_covis = abs(new_t_covis - t_covis) / max(min_temp, t_covis)
            t_depth = new_t_depth
            t_covis = new_t_covis
            if delta_depth < temp_tol and delta_covis < temp_tol:
                break

        eu_scale, eu_bias = _fit_linear_streaming(
            eu_sum_x, eu_sum_y, eu_sum_xx, eu_sum_xy, eu_count
        )
        iso_covis = None
        iso_depth = None

    calib = {
        "temperature": {},
        "eu_scale": eu_scale,
        "eu_bias": eu_bias,
        "eu_log_eps": args.eu_log_eps,
    }
    if args.eu_log_min is not None:
        calib["eu_log_min"] = float(args.eu_log_min)
    if args.eu_log_max is not None:
        calib["eu_log_max"] = float(args.eu_log_max)
    if args.depth_calibration == "temperature" and t_depth is not None:
        calib["temperature"]["c_depth"] = t_depth
    if args.covis_calibration == "temperature" and t_covis is not None:
        calib["temperature"]["c_covis"] = t_covis
    if not calib["temperature"]:
        calib.pop("temperature")
    if iso_covis is not None or iso_depth is not None:
        calib["isotonic"] = {}
        if iso_covis is not None:
            calib["isotonic"]["c_covis"] = iso_covis
        if iso_depth is not None:
            calib["isotonic"]["c_depth"] = iso_depth

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(calib, indent=2))
    print(json.dumps(calib, indent=2))


if __name__ == "__main__":
    main()
