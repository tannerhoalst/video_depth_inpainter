"""Fit post-hoc calibration for upgraded ConfidenceNet outputs."""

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
    fit_temperature,
    logits_from_probs,
)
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

    p = argparse.ArgumentParser(description="Calibrate upgraded ConfidenceNet outputs.")
    p.add_argument("--config", type=Path, help="Optional YAML/JSON config.")
    p.add_argument("--ckpt", type=Path)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--rho-scale", type=float, default=2.0)
    p.add_argument("--rho-resid-scale", type=float, default=1.0)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--device", default="cuda")
    p.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="fp32")
    p.add_argument("--student-t-nu", type=float, default=3.0)
    p.add_argument("--max-pixels", type=int, default=2_000_000)
    p.add_argument("--log-interval", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--covis-calibration",
        choices=["temperature", "isotonic"],
        default="temperature",
    )
    p.add_argument(
        "--boundary-calibration",
        choices=["none", "temperature", "isotonic"],
        default="none",
    )
    p.add_argument("--isotonic-max-points", type=int, default=200)
    p.add_argument("--lbfgs-max-iter", type=int, default=80)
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
            geometry_pairs_dir=(
                Path(str(s["geometry_pairs_dir"]))
                if s.get("geometry_pairs_dir")
                else None
            ),
            geometry_artifact_id=str(s.get("geometry_artifact_id", "geometry-v2")),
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


class Reservoir:
    def __init__(self, capacity: int, seed: int) -> None:
        self.capacity = max(0, int(capacity))
        self.rng = np.random.default_rng(seed)
        self.seen = 0
        self.data: Dict[str, np.ndarray] = {}

    def _ensure(self, key: str) -> None:
        if key in self.data:
            return
        if self.capacity <= 0:
            self.data[key] = np.empty(0, dtype=np.float32)
        else:
            self.data[key] = np.empty(self.capacity, dtype=np.float32)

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


def _fit_affine_student_t(
    *,
    mu: np.ndarray,
    logvar: np.ndarray,
    target: np.ndarray,
    nu: float,
    max_iter: int,
    device: torch.device,
) -> Tuple[float, float, float]:
    if mu.size == 0 or logvar.size == 0 or target.size == 0:
        return 1.0, 0.0, 1.0

    mu_t = torch.from_numpy(mu.astype(np.float32)).to(device)
    logvar_t = torch.from_numpy(logvar.astype(np.float32)).to(device)
    target_t = torch.from_numpy(target.astype(np.float32)).to(device)

    params = torch.nn.Parameter(torch.tensor([1.0, 0.0, 0.0], device=device, dtype=torch.float32))
    optimizer = torch.optim.LBFGS(
        [params],
        max_iter=max(1, int(max_iter)),
        line_search_fn="strong_wolfe",
    )

    nu_val = float(nu)

    def closure() -> torch.Tensor:
        optimizer.zero_grad(set_to_none=True)
        a, b, log_c = params[0], params[1], params[2]
        c = torch.exp(log_c)
        mu_cal = a * mu_t + b
        logvar_cal = logvar_t + 2.0 * torch.log(torch.clamp(c, min=1e-6))
        resid_sq = (target_t - mu_cal).square()
        denom = nu_val * torch.exp(logvar_cal) + 1e-8
        loss = 0.5 * logvar_cal + 0.5 * (nu_val + 1.0) * torch.log1p(resid_sq / denom)
        out = loss.mean()
        out.backward()
        return out

    optimizer.step(closure)
    a, b, log_c = params.detach().cpu().tolist()
    c = float(np.exp(log_c))
    if not np.isfinite(c) or c <= 0.0:
        c = 1.0
    return float(a), float(b), c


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

    reservoir_prev = Reservoir(capacity=int(args.max_pixels), seed=int(args.seed))
    reservoir_next = Reservoir(capacity=int(args.max_pixels), seed=int(args.seed) + 1)
    reservoir_metric = Reservoir(capacity=int(args.max_pixels), seed=int(args.seed) + 2)
    reservoir_aux = Reservoir(capacity=int(args.max_pixels), seed=int(args.seed) + 3)

    for step, batch in enumerate(tqdm(loader, desc="Calib", dynamic_ncols=True), start=1):
        batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=amp_dtype):
            out = model(batch["features"])

        eu_mu_prev = out["eu_mu_prev"].squeeze(1)
        eu_logvar_prev = out["eu_logvar_prev"].squeeze(1)
        eu_mu_next = out["eu_mu_next"].squeeze(1)
        eu_logvar_next = out["eu_logvar_next"].squeeze(1)
        m_mu = out["m_mu"].squeeze(1)
        m_logvar = out["m_logvar"].squeeze(1)

        y_u_prev = batch["labels_y_u_prev"]
        y_u_next = batch["labels_y_u_next"]
        y_m = batch["labels_y_m"]
        m_eu_prev = batch["labels_m_eu_prev"] > 0.5
        m_eu_next = batch["labels_m_eu_next"] > 0.5
        m_gt = batch["m_gt"] > 0.5

        c_prev = out["c_covis_sharp_prev"].squeeze(1)
        c_next = out["c_covis_sharp_next"].squeeze(1)
        c_prev_t = batch["labels_c_covis_prev"]
        c_next_t = batch["labels_c_covis_next"]

        b_covis = out["b_covis"].squeeze(1)
        b_covis_t = batch["labels_b_covis"]

        def _select(x: torch.Tensor, mask: torch.Tensor) -> np.ndarray:
            if not torch.any(mask):
                return np.empty(0, dtype=np.float32)
            return x[mask].detach().float().cpu().numpy().astype(np.float32, copy=False)

        reservoir_prev.update(
            {
                "eu_mu": _select(eu_mu_prev, m_eu_prev),
                "eu_logvar": _select(eu_logvar_prev, m_eu_prev),
                "y_u": _select(y_u_prev, m_eu_prev),
            }
        )
        reservoir_next.update(
            {
                "eu_mu": _select(eu_mu_next, m_eu_next),
                "eu_logvar": _select(eu_logvar_next, m_eu_next),
                "y_u": _select(y_u_next, m_eu_next),
            }
        )
        reservoir_metric.update(
            {
                "m_mu": _select(m_mu, m_gt),
                "m_logvar": _select(m_logvar, m_gt),
                "y_m": _select(y_m, m_gt),
            }
        )
        reservoir_aux.update(
            {
                "c_prev": _select(c_prev, m_gt),
                "c_prev_t": _select(c_prev_t, m_gt),
                "c_next": _select(c_next, m_gt),
                "c_next_t": _select(c_next_t, m_gt),
                "b_covis": _select(b_covis, m_gt),
                "b_covis_t": _select(b_covis_t, m_gt),
            }
        )

        if step % max(1, int(args.log_interval)) == 0:
            print(
                f"[calib] step={step} "
                f"seen_prev={reservoir_prev.seen} seen_next={reservoir_next.seen}"
            )

    eu_prev = _fit_affine_student_t(
        mu=reservoir_prev.values("eu_mu"),
        logvar=reservoir_prev.values("eu_logvar"),
        target=reservoir_prev.values("y_u"),
        nu=float(args.student_t_nu),
        max_iter=int(args.lbfgs_max_iter),
        device=device,
    )
    eu_next = _fit_affine_student_t(
        mu=reservoir_next.values("eu_mu"),
        logvar=reservoir_next.values("eu_logvar"),
        target=reservoir_next.values("y_u"),
        nu=float(args.student_t_nu),
        max_iter=int(args.lbfgs_max_iter),
        device=device,
    )
    m_a, m_b, m_c = _fit_affine_student_t(
        mu=reservoir_metric.values("m_mu"),
        logvar=reservoir_metric.values("m_logvar"),
        target=reservoir_metric.values("y_m"),
        nu=float(args.student_t_nu),
        max_iter=int(args.lbfgs_max_iter),
        device=device,
    )

    calib: Dict[str, Any] = {
        "eu_affine_prev": {"a": eu_prev[0], "b": eu_prev[1], "c": eu_prev[2]},
        "eu_affine_next": {"a": eu_next[0], "b": eu_next[1], "c": eu_next[2]},
        "m_affine": {"a": m_a, "b": m_b, "c": m_c},
        "temperature": {},
        "isotonic": {},
        "meta": {
            "schema": "confidence_calibration/v3",
            "student_t_nu": float(args.student_t_nu),
            "samples_seen": int(reservoir_prev.seen + reservoir_next.seen),
            "samples_kept": int(
                min(reservoir_prev.seen, max(0, int(args.max_pixels)))
                + min(reservoir_next.seen, max(0, int(args.max_pixels)))
            )
            if int(args.max_pixels) > 0
            else int(reservoir_prev.seen + reservoir_next.seen),
        },
    }

    c_prev = reservoir_aux.values("c_prev")
    c_prev_t = reservoir_aux.values("c_prev_t")
    c_next = reservoir_aux.values("c_next")
    c_next_t = reservoir_aux.values("c_next_t")

    if c_prev.size > 0 and c_next.size > 0:
        if args.covis_calibration == "temperature":
            t_prev = fit_temperature(
                logits_from_probs(torch.from_numpy(c_prev).to(device)),
                torch.from_numpy(c_prev_t).to(device),
            )
            t_next = fit_temperature(
                logits_from_probs(torch.from_numpy(c_next).to(device)),
                torch.from_numpy(c_next_t).to(device),
            )
            calib["temperature"]["c_covis_sharp_prev"] = float(t_prev)
            calib["temperature"]["c_covis_sharp_next"] = float(t_next)
        else:
            x_prev, y_prev = fit_isotonic(
                c_prev,
                c_prev_t,
                max_points=int(args.isotonic_max_points),
            )
            x_next, y_next = fit_isotonic(
                c_next,
                c_next_t,
                max_points=int(args.isotonic_max_points),
            )
            calib["isotonic"]["c_covis_sharp_prev"] = {"x": x_prev.tolist(), "y": y_prev.tolist()}
            calib["isotonic"]["c_covis_sharp_next"] = {"x": x_next.tolist(), "y": y_next.tolist()}

    if args.boundary_calibration != "none":
        b_covis = reservoir_aux.values("b_covis")
        b_covis_t = reservoir_aux.values("b_covis_t")
        if b_covis.size > 0:
            if args.boundary_calibration == "temperature":
                t_b = fit_temperature(
                    logits_from_probs(torch.from_numpy(b_covis).to(device)),
                    torch.from_numpy(b_covis_t).to(device),
                )
                calib["temperature"]["b_covis"] = float(t_b)
            else:
                x_b, y_b = fit_isotonic(
                    b_covis,
                    b_covis_t,
                    max_points=int(args.isotonic_max_points),
                )
                calib["isotonic"]["b_covis"] = {"x": x_b.tolist(), "y": y_b.tolist()}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(calib, indent=2) + "\n")
    print(f"Wrote calibration to {args.out}")


if __name__ == "__main__":
    main()
