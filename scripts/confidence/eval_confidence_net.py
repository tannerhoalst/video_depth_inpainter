"""Evaluate ConfidenceNet metrics (AUSE, calibration, VR proxy)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, TypedDict, cast

import numpy as np
import torch
from confidence.config_io import load_config
from confidence.data.collate import safe_collate
from confidence.data.multi_sampler import MultiSequenceConfidenceDataset, SequenceMeta
from confidence.dataset_confidence import ConfidenceDataset, ConfidenceDatasetConfig
from confidence.manifest_schema import load_manifest_sequences
from confidence.network.confidence_net import ConfidenceNet, ConfidenceNetConfig
from confidence.utils.conf_calibration import apply_calibration
from confidence.utils.conf_metrics import ause, sparsification_curve
from confidence.utils.runtime_gating import compute_c_covis_sharp_bidirectional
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

    p = argparse.ArgumentParser(description="Evaluate ConfidenceNet metrics.")
    p.add_argument("--config", type=Path, help="Optional YAML/JSON config.")
    p.add_argument("--ckpt", type=Path, help="Checkpoint to evaluate.")
    p.add_argument("--manifest", type=Path, help="Manifest for multi-sequence evaluation.")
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
    p.add_argument("--calibration", type=Path, help="Optional calibration JSON to apply.")
    p.add_argument("--covis-sharp-beta", type=float, default=0.5)
    p.add_argument("--c-final-threshold", type=float, default=0.5)
    p.add_argument(
        "--c-final-sweep",
        type=str,
        help="Comma-separated list of c_final thresholds for VR proxy sweep.",
    )
    p.add_argument("--c-final-sweep-min", type=float, default=0.05)
    p.add_argument("--c-final-sweep-max", type=float, default=0.95)
    p.add_argument("--c-final-sweep-steps", type=int, default=0)
    p.add_argument(
        "--c-final-target-warp",
        type=float,
        help="Optional target warp fraction; picks closest threshold from sweep.",
    )
    p.add_argument(
        "--ause-max-pixels",
        type=int,
        default=3_000_000,
        help="Reservoir size for AUSE/sparsification curves (set 0 to disable curves).",
    )
    p.add_argument("--out", type=Path, help="Write metrics JSON to this path.")
    p.add_argument("--curves-out", type=Path, help="Optional NPZ output for curves.")
    p.add_argument(
        "--per-seq-csv",
        type=Path,
        help="Write per-sequence summary CSV (requires --manifest).",
    )
    p.add_argument("--plot-dir", type=Path, help="Write reliability and sparsification plots here.")
    p.add_argument("--plot-bins", type=int, default=15)
    p.add_argument("--hist-bins", type=int, default=50, help="Histogram bins for c_final.")
    p.add_argument(
        "--label-hist-bins",
        type=int,
        default=0,
        help="Histogram bins for c_depth labels (0 disables).",
    )
    p.add_argument(
        "--label-eu-percentiles",
        type=str,
        default="50,95,99",
        help="Comma-separated percentiles for E_u label diagnostics (empty disables).",
    )
    p.add_argument(
        "--label-eu-samples",
        type=int,
        default=0,
        help="Optional reservoir size for E_u label percentiles (0 reuses AUSE reservoir).",
    )
    p.add_argument(
        "--label-eu-hist-bins",
        type=int,
        default=0,
        help="Histogram bins for E_u label plots (0 disables).",
    )
    p.add_argument(
        "--min-warp-fraction",
        type=float,
        default=None,
        help="Optional guardrail: fail if warp fraction falls below this.",
    )
    p.add_argument(
        "--min-cdepth-median",
        type=float,
        default=None,
        help="Optional guardrail: fail if median c_depth label is below this.",
    )
    p.add_argument("--log-interval", type=int, default=50, help="Print progress every N batches.")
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


def _file_sha256(path: Optional[Path]) -> Optional[str]:
    if path is None:
        return None
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _hist_quantile(edges: np.ndarray, counts: np.ndarray, q: float) -> float:
    if counts.sum() <= 0:
        return float("nan")
    q = float(np.clip(q, 0.0, 1.0))
    total = counts.sum()
    target = q * total
    cum = np.cumsum(counts)
    idx = int(np.searchsorted(cum, target, side="left"))
    idx = min(idx, counts.size - 1)
    left = edges[idx]
    right = edges[idx + 1]
    prev = cum[idx - 1] if idx > 0 else 0
    bin_count = counts[idx]
    if bin_count <= 0:
        return float(0.5 * (left + right))
    frac = (target - prev) / bin_count
    return float(left + frac * (right - left))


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


def _require_matplotlib():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        return plt
    except Exception as exc:  # noqa: BLE001
        raise SystemExit("matplotlib is required for --plot-dir") from exc


def _plot_reliability(
    stats: List[Dict[str, float]], out_path: Path, title: str, num_bins: int
) -> None:
    plt = _require_matplotlib()
    bins = np.linspace(0.0, 1.0, num_bins + 1)
    centers = 0.5 * (bins[:-1] + bins[1:])
    pred_means = np.array([s["pred_mean"] for s in stats], dtype=np.float32)
    tgt_means = np.array([s["target_mean"] for s in stats], dtype=np.float32)
    counts = np.array([s["count"] for s in stats], dtype=np.float32)

    fig = plt.figure(figsize=(4.5, 4.0))
    ax = fig.add_subplot(1, 1, 1)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    valid = counts > 0
    ax.scatter(pred_means[valid], tgt_means[valid], s=20, c="tab:blue")
    ax.set_xlabel("Predicted confidence")
    ax.set_ylabel("Empirical accuracy")
    ax.set_title(title)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    for c, x, y in zip(counts, centers, tgt_means):
        if c > 0:
            ax.text(x, y, str(int(c)), fontsize=6, ha="center", va="center")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_sparsification(
    fracs: np.ndarray,
    curve: np.ndarray,
    oracle: np.ndarray,
    out_path: Path,
    title: str,
) -> None:
    plt = _require_matplotlib()
    fig = plt.figure(figsize=(4.5, 4.0))
    ax = fig.add_subplot(1, 1, 1)
    ax.plot(fracs, curve, label="model", linewidth=1.5)
    ax.plot(fracs, oracle, label="oracle", linewidth=1.0, linestyle="--")
    ax.set_xlabel("Fraction removed")
    ax.set_ylabel("Mean error (remaining)")
    ax.set_title(title)
    ax.set_xlim(0.0, 1.0)
    ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_histogram(
    edges: np.ndarray,
    counts: np.ndarray,
    out_path: Path,
    title: str,
    *,
    xlabel: str,
    xlim: Optional[Tuple[float, float]] = None,
) -> None:
    plt = _require_matplotlib()
    fig = plt.figure(figsize=(4.5, 4.0))
    ax = fig.add_subplot(1, 1, 1)
    widths = edges[1:] - edges[:-1]
    centers = edges[:-1] + 0.5 * widths
    total = counts.sum()
    values = counts / total if total > 0 else counts
    ax.bar(centers, values, width=widths, align="center", edgecolor="black", linewidth=0.5)
    if xlim is not None:
        ax.set_xlim(float(xlim[0]), float(xlim[1]))
    else:
        ax.set_xlim(float(edges[0]), float(edges[-1]))
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Fraction of pixels" if total > 0 else "Count")
    ax.set_title(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _build_sweep_thresholds(args: argparse.Namespace) -> np.ndarray:
    if args.c_final_sweep:
        vals = [float(v) for v in args.c_final_sweep.split(",") if v.strip()]
        return np.array(sorted(set(vals)), dtype=np.float32)
    if args.c_final_sweep_steps and args.c_final_sweep_steps > 1:
        return np.linspace(
            float(args.c_final_sweep_min),
            float(args.c_final_sweep_max),
            int(args.c_final_sweep_steps),
            dtype=np.float32,
        )
    return np.array([], dtype=np.float32)


class StreamingECE:
    def __init__(self, num_bins: int) -> None:
        self.num_bins = num_bins
        self.counts = np.zeros(num_bins, dtype=np.int64)
        self.pred_sum = np.zeros(num_bins, dtype=np.float64)
        self.tgt_sum = np.zeros(num_bins, dtype=np.float64)

    def update(self, preds: np.ndarray, targets: np.ndarray, mask: Optional[np.ndarray]) -> None:
        if mask is not None:
            preds = preds[mask]
            targets = targets[mask]
        if preds.size == 0:
            return
        preds = np.clip(preds.reshape(-1), 0.0, 1.0)
        targets = targets.reshape(-1)
        idx = np.minimum((preds * self.num_bins).astype(np.int64), self.num_bins - 1)
        self.counts += np.bincount(idx, minlength=self.num_bins)
        self.pred_sum += np.bincount(idx, weights=preds, minlength=self.num_bins)
        self.tgt_sum += np.bincount(idx, weights=targets, minlength=self.num_bins)

    def compute(self) -> Tuple[float, List[Dict[str, float]]]:
        total = int(self.counts.sum())
        if total == 0:
            return float("nan"), []
        stats: List[Dict[str, float]] = []
        ece = 0.0
        for i in range(self.num_bins):
            cnt = int(self.counts[i])
            if cnt > 0:
                pred_mean = float(self.pred_sum[i] / cnt)
                tgt_mean = float(self.tgt_sum[i] / cnt)
            else:
                pred_mean = 0.0
                tgt_mean = 0.0
            ece += abs(pred_mean - tgt_mean) * (cnt / total)
            stats.append({"bin": i, "count": cnt, "pred_mean": pred_mean, "target_mean": tgt_mean})
        return float(ece), stats


class StreamingBrier:
    def __init__(self) -> None:
        self.sum_sq = 0.0
        self.count = 0

    def update(self, preds: np.ndarray, targets: np.ndarray, mask: Optional[np.ndarray]) -> None:
        if mask is not None:
            preds = preds[mask]
            targets = targets[mask]
        if preds.size == 0:
            return
        diff = preds.reshape(-1) - targets.reshape(-1)
        self.sum_sq += float(np.sum(diff * diff))
        self.count += int(diff.size)

    def compute(self) -> float:
        if self.count == 0:
            return float("nan")
        return float(self.sum_sq / float(self.count))


class BoundaryStats:
    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = float(threshold)
        self.tp = 0
        self.fp = 0
        self.fn = 0

    def update(self, preds: np.ndarray, targets: np.ndarray, mask: Optional[np.ndarray]) -> None:
        if mask is not None:
            preds = preds[mask]
            targets = targets[mask]
        if preds.size == 0:
            return
        pred_bin = preds.reshape(-1) >= self.threshold
        tgt_bin = targets.reshape(-1) >= 0.5
        self.tp += int(np.sum(pred_bin & tgt_bin))
        self.fp += int(np.sum(pred_bin & (~tgt_bin)))
        self.fn += int(np.sum((~pred_bin) & tgt_bin))

    def compute(self) -> Dict[str, float]:
        prec = self.tp / max(1, (self.tp + self.fp))
        rec = self.tp / max(1, (self.tp + self.fn))
        if prec + rec > 0:
            f1 = 2.0 * prec * rec / (prec + rec)
        else:
            f1 = 0.0
        return {
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(f1),
        }


class ReservoirSampler:
    def __init__(self, capacity: int, rng: np.random.Generator) -> None:
        self.capacity = max(0, int(capacity))
        self.rng = rng
        self.size = 0
        self.seen = 0
        if self.capacity > 0:
            self.erho = np.empty(self.capacity, dtype=np.float32)
            self.unc_depth = np.empty(self.capacity, dtype=np.float32)
            self.tgts_eu = np.empty(self.capacity, dtype=np.float32)
            self.preds_eu = np.empty(self.capacity, dtype=np.float32)
        else:
            self.erho = np.empty(0, dtype=np.float32)
            self.unc_depth = np.empty(0, dtype=np.float32)
            self.tgts_eu = np.empty(0, dtype=np.float32)
            self.preds_eu = np.empty(0, dtype=np.float32)

    def update(
        self,
        erho: np.ndarray,
        unc_depth: np.ndarray,
        tgts_eu: np.ndarray,
        preds_eu: np.ndarray,
    ) -> None:
        if self.capacity <= 0:
            self.seen += int(erho.size)
            return
        erho = np.asarray(erho, dtype=np.float32).reshape(-1)
        unc_depth = np.asarray(unc_depth, dtype=np.float32).reshape(-1)
        tgts_eu = np.asarray(tgts_eu, dtype=np.float32).reshape(-1)
        preds_eu = np.asarray(preds_eu, dtype=np.float32).reshape(-1)
        n = erho.size
        if n == 0:
            return
        if not (unc_depth.size == n and tgts_eu.size == n and preds_eu.size == n):
            raise ValueError("Reservoir inputs must have matching sizes.")

        start = 0
        if self.size < self.capacity:
            take = min(n, self.capacity - self.size)
            if take > 0:
                end = self.size + take
                self.erho[self.size : end] = erho[:take]
                self.unc_depth[self.size : end] = unc_depth[:take]
                self.tgts_eu[self.size : end] = tgts_eu[:take]
                self.preds_eu[self.size : end] = preds_eu[:take]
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
            self.erho[unique] = erho[src]
            self.unc_depth[unique] = unc_depth[src]
            self.tgts_eu[unique] = tgts_eu[src]
            self.preds_eu[unique] = preds_eu[src]
        self.seen += remaining


class ScalarReservoir:
    def __init__(self, capacity: int, rng: np.random.Generator) -> None:
        self.capacity = max(0, int(capacity))
        self.rng = rng
        self.size = 0
        self.seen = 0
        if self.capacity > 0:
            self.values = np.empty(self.capacity, dtype=np.float32)
        else:
            self.values = np.empty(0, dtype=np.float32)

    def update(self, values: np.ndarray) -> None:
        if self.capacity <= 0:
            self.seen += int(values.size)
            return
        values = np.asarray(values, dtype=np.float32).reshape(-1)
        n = values.size
        if n == 0:
            return
        start = 0
        if self.size < self.capacity:
            take = min(n, self.capacity - self.size)
            if take > 0:
                end = self.size + take
                self.values[self.size : end] = values[:take]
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
            self.values[unique] = values[src]
        self.seen += remaining


class PerDatasetState(TypedDict):
    ece_depth: StreamingECE
    ece_covis: StreamingECE
    brier_depth: StreamingBrier
    brier_covis: StreamingBrier
    boundary: BoundaryStats
    pixels: int
    total_count: int
    warp_count: int
    eu_warp_sum: float
    eu_nowarp_sum: float
    eu_warp_count: int
    eu_nowarp_count: int
    covis_warp_sum: float
    covis_warp_count: int
    reservoir: ReservoirSampler


class PerSequenceState(TypedDict):
    ece_depth: StreamingECE
    ece_covis: StreamingECE
    brier_depth: StreamingBrier
    brier_covis: StreamingBrier
    boundary: BoundaryStats
    pixels: int


class PerSequenceMetricEntry(TypedDict):
    dataset: str
    sequence: str
    ece: Dict[str, float]
    brier: Dict[str, float]
    boundary: Dict[str, float]
    pixels: int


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


def main() -> None:
    args = parse_args()
    if args.ckpt is None:
        raise SystemExit("Provide --ckpt (or set ckpt in --config).")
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

    try:
        total_batches = len(loader)
    except TypeError:
        total_batches = None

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
    state = dict(ckpt["model"])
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

    calib = None
    if args.calibration:
        calib = json.loads(args.calibration.read_text())
    if calib is None:
        calib = {}
    if "eu_log_eps" not in calib:
        calib["eu_log_eps"] = args.eu_log_eps

    rng = np.random.default_rng(args.seed)
    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)

    max_pixels = int(args.ause_max_pixels)
    if max_pixels < 0:
        raise SystemExit("--ause-max-pixels must be >= 0.")

    ece_depth = StreamingECE(args.plot_bins)
    ece_covis = StreamingECE(args.plot_bins)
    brier_depth = StreamingBrier()
    brier_covis = StreamingBrier()
    boundary_stats = BoundaryStats()
    reservoir = ReservoirSampler(max_pixels, rng)
    per_dataset: Dict[str, PerDatasetState] = {}
    dataset_keys: Optional[List[str]] = None
    if isinstance(dataset, MultiSequenceConfidenceDataset):
        dataset_keys = list(dataset.dataset_keys)
        for idx, key in enumerate(dataset_keys):
            dataset_seed = None if args.seed is None else int(args.seed) + idx + 1
            per_dataset[key] = {
                "ece_depth": StreamingECE(args.plot_bins),
                "ece_covis": StreamingECE(args.plot_bins),
                "brier_depth": StreamingBrier(),
                "brier_covis": StreamingBrier(),
                "boundary": BoundaryStats(),
                "pixels": 0,
                "total_count": 0,
                "warp_count": 0,
                "eu_warp_sum": 0.0,
                "eu_nowarp_sum": 0.0,
                "eu_warp_count": 0,
                "eu_nowarp_count": 0,
                "covis_warp_sum": 0.0,
                "covis_warp_count": 0,
                "reservoir": ReservoirSampler(max_pixels, np.random.default_rng(dataset_seed)),
            }
    per_sequence: Dict[int, PerSequenceState] = {}
    sequence_names: Dict[int, Tuple[str, str]] = {}
    if isinstance(dataset, MultiSequenceConfidenceDataset):
        for seq_id, meta in enumerate(dataset._meta):  # type: ignore[attr-defined]
            sequence_names[seq_id] = (meta.dataset_key, meta.sequence_key)
            per_sequence[seq_id] = {
                "ece_depth": StreamingECE(args.plot_bins),
                "ece_covis": StreamingECE(args.plot_bins),
                "brier_depth": StreamingBrier(),
                "brier_covis": StreamingBrier(),
                "boundary": BoundaryStats(),
                "pixels": 0,
            }

    hist_edges: Optional[np.ndarray] = None
    hist_counts: Optional[np.ndarray] = None
    if args.hist_bins > 0:
        hist_edges = np.linspace(0.0, 1.0, args.hist_bins + 1)
        hist_counts = np.zeros(args.hist_bins, dtype=np.int64)

    label_hist_edges: Optional[np.ndarray] = None
    label_hist_counts: Optional[np.ndarray] = None
    label_bins = int(args.label_hist_bins)
    if label_bins <= 0 and args.min_cdepth_median is not None:
        label_bins = 200
    if label_bins > 0:
        label_hist_edges = np.linspace(0.0, 1.0, label_bins + 1)
        label_hist_counts = np.zeros(label_bins, dtype=np.int64)

    label_eu_percentiles: List[float] = []
    if args.label_eu_percentiles:
        for raw in args.label_eu_percentiles.split(","):
            if not raw.strip():
                continue
            val = float(raw)
            if not 0.0 <= val <= 100.0:
                raise SystemExit(f"Invalid label_eu_percentile {val}; expected [0, 100].")
            label_eu_percentiles.append(val)
    label_eu_reservoir: Optional[ScalarReservoir] = None
    if int(args.label_eu_samples) > 0:
        label_eu_reservoir = ScalarReservoir(int(args.label_eu_samples), rng)
    label_eu_samples_np: Optional[np.ndarray] = None

    sweep_thresholds = _build_sweep_thresholds(args)
    sweep_warp_count = np.zeros(0, dtype=np.int64)
    sweep_eu_warp_sum = np.zeros(0, dtype=np.float64)
    sweep_eu_nowarp_sum = np.zeros(0, dtype=np.float64)
    sweep_eu_warp_count = np.zeros(0, dtype=np.int64)
    sweep_eu_nowarp_count = np.zeros(0, dtype=np.int64)
    sweep_covis_sum = np.zeros(0, dtype=np.float64)
    sweep_covis_count = np.zeros(0, dtype=np.int64)
    if sweep_thresholds.size > 0:
        sweep_warp_count = np.zeros(sweep_thresholds.size, dtype=np.int64)
        sweep_eu_warp_sum = np.zeros(sweep_thresholds.size, dtype=np.float64)
        sweep_eu_nowarp_sum = np.zeros(sweep_thresholds.size, dtype=np.float64)
        sweep_eu_warp_count = np.zeros(sweep_thresholds.size, dtype=np.int64)
        sweep_eu_nowarp_count = np.zeros(sweep_thresholds.size, dtype=np.int64)
        sweep_covis_sum = np.zeros(sweep_thresholds.size, dtype=np.float64)
        sweep_covis_count = np.zeros(sweep_thresholds.size, dtype=np.int64)

    warp_count = 0
    total_count = 0
    eu_warp_sum = 0.0
    eu_nowarp_sum = 0.0
    eu_warp_count = 0
    eu_nowarp_count = 0
    covis_warp_sum = 0.0
    covis_warp_count = 0

    with torch.inference_mode():
        progress = tqdm(
            loader, total=total_batches, desc="Evaluation", unit="batch", dynamic_ncols=True
        )
        for batch_idx, batch in enumerate(progress):
            batch = {
                k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()
            }
            feats = batch["features"]
            with torch.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=args.precision != "fp32"
            ):
                outputs = model(feats)
            outputs = apply_calibration(outputs, calib)

            c_depth = outputs["c_depth"].squeeze(1)
            c_covis_prev = outputs.get("c_covis_prev")
            c_covis_next = outputs.get("c_covis_next")
            c_covis_bi = outputs.get("c_covis_bi")
            if c_covis_prev is None or c_covis_next is None:
                c_covis = outputs["c_covis"].squeeze(1)
                c_covis_prev = c_covis
                c_covis_next = c_covis
                c_covis_bi = c_covis
            else:
                c_covis_prev = c_covis_prev.squeeze(1)
                c_covis_next = c_covis_next.squeeze(1)
                if c_covis_bi is None:
                    c_covis_bi = torch.maximum(c_covis_prev, c_covis_next)
                else:
                    c_covis_bi = c_covis_bi.squeeze(1)
            b_covis = outputs["b_covis"].squeeze(1)
            e_u = outputs["e_u"].squeeze(1)
            _, _, c_covis_sharp_bi = compute_c_covis_sharp_bidirectional(
                c_covis_prev,
                c_covis_next,
                b_covis,
                beta=args.covis_sharp_beta,
            )
            c_final = c_depth * c_covis_sharp_bi

            m_gt = batch["m_gt"].squeeze(1) if batch["m_gt"].dim() == 4 else batch["m_gt"]
            mask = (m_gt > 0.5).detach().cpu().numpy()

            labels_c_depth = (
                batch["labels_c_depth"].squeeze(1)
                if batch["labels_c_depth"].dim() == 4
                else batch["labels_c_depth"]
            )
            labels_c_covis_key = (
                "labels_c_covis_bi" if "labels_c_covis_bi" in batch else "labels_c_covis"
            )
            labels_c_covis = (
                batch[labels_c_covis_key].squeeze(1)
                if batch[labels_c_covis_key].dim() == 4
                else batch[labels_c_covis_key]
            )
            labels_b_covis = (
                batch["labels_b_covis"].squeeze(1)
                if batch["labels_b_covis"].dim() == 4
                else batch["labels_b_covis"]
            )
            labels_eu = (
                batch["labels_e_u"].squeeze(1)
                if batch["labels_e_u"].dim() == 4
                else batch["labels_e_u"]
            )

            c_depth_np = c_depth.detach().cpu().numpy()
            c_covis_np = c_covis_bi.detach().cpu().numpy()
            e_u_np = e_u.detach().cpu().numpy()
            labels_c_depth_np = labels_c_depth.detach().cpu().numpy()
            labels_c_covis_np = labels_c_covis.detach().cpu().numpy()
            labels_b_covis_np = labels_b_covis.detach().cpu().numpy()
            labels_eu_np = labels_eu.detach().cpu().numpy()
            c_final_np = c_final.detach().cpu().numpy()
            covis_np = labels_c_covis_np
            b_covis_np = b_covis.detach().cpu().numpy()

            ece_depth.update(c_depth_np, labels_c_depth_np, mask)
            ece_covis.update(c_covis_np, labels_c_covis_np, mask)
            brier_depth.update(c_depth_np, labels_c_depth_np, mask)
            brier_covis.update(c_covis_np, labels_c_covis_np, mask)
            boundary_stats.update(b_covis_np, labels_b_covis_np, mask)
            if label_hist_counts is not None and label_hist_edges is not None and mask.any():
                label_hist_counts += np.histogram(labels_c_depth_np[mask], bins=label_hist_edges)[0]
            if label_eu_reservoir is not None and mask.any():
                label_eu_reservoir.update(labels_eu_np[mask])
            dataset_ids = batch.get("dataset_id")
            if dataset_ids is not None and per_dataset and dataset_keys is not None:
                ids_np = dataset_ids.detach().cpu().numpy().reshape(-1)
                for did in np.unique(ids_np):
                    key = dataset_keys[int(did)]
                    sel = ids_np == did
                    mask_sel = mask[sel]
                    if not mask_sel.any():
                        continue
                    per = per_dataset[key]
                    per["ece_depth"].update(c_depth_np[sel], labels_c_depth_np[sel], mask_sel)
                    per["ece_covis"].update(c_covis_np[sel], labels_c_covis_np[sel], mask_sel)
                    per["brier_depth"].update(c_depth_np[sel], labels_c_depth_np[sel], mask_sel)
                    per["brier_covis"].update(c_covis_np[sel], labels_c_covis_np[sel], mask_sel)
                    per["pixels"] = int(per["pixels"]) + int(mask_sel.sum())
                    per["total_count"] = int(per["total_count"]) + int(mask_sel.sum())

                    c_final_sel = c_final_np[sel]
                    e_u_sel = e_u_np[sel]
                    covis_sel = covis_np[sel]
                    b_covis_sel = b_covis_np[sel]
                    warp_mask = (c_final_sel >= args.c_final_threshold) & mask_sel
                    per["warp_count"] = int(per["warp_count"]) + int(warp_mask.sum())
                    if warp_mask.any():
                        per["eu_warp_sum"] = float(per["eu_warp_sum"]) + float(
                            e_u_sel[warp_mask].sum()
                        )
                        per["eu_warp_count"] = int(per["eu_warp_count"]) + int(warp_mask.sum())
                        per["covis_warp_sum"] = float(per["covis_warp_sum"]) + float(
                            covis_sel[warp_mask].sum()
                        )
                        per["covis_warp_count"] = int(per["covis_warp_count"]) + int(
                            warp_mask.sum()
                        )
                    nowarp_mask = mask_sel & (~warp_mask)
                    if nowarp_mask.any():
                        per["eu_nowarp_sum"] = float(per["eu_nowarp_sum"]) + float(
                            e_u_sel[nowarp_mask].sum()
                        )
                        per["eu_nowarp_count"] = int(per["eu_nowarp_count"]) + int(
                            nowarp_mask.sum()
                        )
                    per["boundary"].update(b_covis_sel, labels_b_covis_np[sel], mask_sel)

                    if per["reservoir"].capacity > 0:
                        K_np = batch["K"].detach().cpu().numpy()
                        baseline_np = batch["baseline"].detach().cpu().numpy()
                        for b in np.where(sel)[0]:
                            mask_b = mask[b]
                            if not mask_b.any():
                                continue
                            cd_b = c_depth_np[b][mask_b]
                            unc_b = 1.0 - cd_b
                            teu_b = labels_eu_np[b][mask_b]
                            eu_b = e_u_np[b][mask_b]
                            fx = float(K_np[b, 0, 0])
                            B = float(baseline_np[b])
                            erho_b = teu_b / (fx * B + 1e-8)
                            per["reservoir"].update(erho_b, unc_b, teu_b, eu_b)
            sequence_ids = batch.get("sequence_id")
            if sequence_ids is not None and per_sequence:
                seq_np = sequence_ids.detach().cpu().numpy().reshape(-1)
                for sid in np.unique(seq_np):
                    sel = seq_np == sid
                    mask_sel = mask[sel]
                    if not mask_sel.any():
                        continue
                    per = per_sequence[int(sid)]
                    per["ece_depth"].update(c_depth_np[sel], labels_c_depth_np[sel], mask_sel)
                    per["ece_covis"].update(c_covis_np[sel], labels_c_covis_np[sel], mask_sel)
                    per["brier_depth"].update(c_depth_np[sel], labels_c_depth_np[sel], mask_sel)
                    per["brier_covis"].update(c_covis_np[sel], labels_c_covis_np[sel], mask_sel)
                    per["boundary"].update(b_covis_np[sel], labels_b_covis_np[sel], mask_sel)
                    per["pixels"] = int(per["pixels"]) + int(mask_sel.sum())

            # VR proxy gating stats
            if hist_counts is not None and hist_edges is not None:
                if mask.any():
                    hist_counts += np.histogram(c_final_np[mask], bins=hist_edges)[0]
            warp_mask = (c_final_np >= args.c_final_threshold) & mask
            warp_count += int(warp_mask.sum())
            total_count += int(mask.sum())
            if warp_mask.any():
                eu_warp_sum += float(e_u_np[warp_mask].sum())
                eu_warp_count += int(warp_mask.sum())
                covis_warp_sum += float(covis_np[warp_mask].sum())
                covis_warp_count += int(warp_mask.sum())
            nowarp_mask = mask & (~warp_mask)
            if nowarp_mask.any():
                eu_nowarp_sum += float(e_u_np[nowarp_mask].sum())
                eu_nowarp_count += int(nowarp_mask.sum())
            if sweep_thresholds.size > 0:
                for i, thr in enumerate(sweep_thresholds):
                    sweep_mask = (c_final_np >= thr) & mask
                    sweep_warp_count[i] += int(sweep_mask.sum())
                    if sweep_mask.any():
                        sweep_eu_warp_sum[i] += float(e_u_np[sweep_mask].sum())
                        sweep_eu_warp_count[i] += int(sweep_mask.sum())
                        sweep_covis_sum[i] += float(covis_np[sweep_mask].sum())
                        sweep_covis_count[i] += int(sweep_mask.sum())
                    sweep_nowarp = mask & (~sweep_mask)
                    if sweep_nowarp.any():
                        sweep_eu_nowarp_sum[i] += float(e_u_np[sweep_nowarp].sum())
                        sweep_eu_nowarp_count[i] += int(sweep_nowarp.sum())
            if reservoir.capacity > 0 and mask.any():
                K_np = batch["K"].detach().cpu().numpy()
                baseline_np = batch["baseline"].detach().cpu().numpy()
                for b in range(c_depth_np.shape[0]):
                    mask_b = mask[b]
                    if not mask_b.any():
                        continue
                    cd_b = c_depth_np[b][mask_b]
                    unc_b = 1.0 - cd_b
                    teu_b = labels_eu_np[b][mask_b]
                    eu_b = e_u_np[b][mask_b]
                    fx = float(K_np[b, 0, 0])
                    B = float(baseline_np[b])
                    erho_b = teu_b / (fx * B + 1e-8)
                    reservoir.update(erho_b, unc_b, teu_b, eu_b)

            if args.log_interval > 0 and (
                (batch_idx + 1) % args.log_interval == 0
                or (total_batches is not None and batch_idx + 1 == total_batches)
            ):
                if reservoir.capacity > 0:
                    progress.set_postfix(sample=f"{reservoir.size}/{reservoir.capacity}")
                else:
                    progress.set_postfix(pixels=total_count)

    metrics: Dict[str, Any] = {}
    ece_stats: Dict[str, List[Dict[str, float]]] = {}
    per_dataset_stats: Dict[str, Dict[str, List[Dict[str, float]]]] = {}
    erho: Optional[np.ndarray] = None
    unc_depth: Optional[np.ndarray] = None
    tgts_eu: Optional[np.ndarray] = None
    preds_eu: Optional[np.ndarray] = None
    if total_count > 0:
        ece_depth_val, stats_depth = ece_depth.compute()
        ece_covis_val, stats_covis = ece_covis.compute()
        metrics["ece"] = {
            "c_depth": ece_depth_val,
            "c_covis": ece_covis_val,
        }
        ece_stats = {
            "c_depth": stats_depth,
            "c_covis": stats_covis,
        }
        metrics["brier"] = {
            "c_depth": brier_depth.compute(),
            "c_covis": brier_covis.compute(),
        }
        metrics["boundary"] = boundary_stats.compute()
        if reservoir.size > 0:
            erho = reservoir.erho[: reservoir.size]
            unc_depth = reservoir.unc_depth[: reservoir.size]
            tgts_eu = reservoir.tgts_eu[: reservoir.size]
            preds_eu = reservoir.preds_eu[: reservoir.size]
            mask_flat = np.ones_like(erho, dtype=bool)
            metrics["ause"] = {
                "E_rho": ause(erho, unc_depth, mask_flat),
                "E_u": ause(tgts_eu, preds_eu, mask_flat),
            }
        if per_dataset:
            per_dataset_metrics: Dict[str, Dict[str, object]] = {}
            for key, per in per_dataset.items():
                ece_depth_val, stats_depth = per["ece_depth"].compute()
                ece_covis_val, stats_covis = per["ece_covis"].compute()
                dataset_entry: Dict[str, object] = {
                    "ece": {"c_depth": ece_depth_val, "c_covis": ece_covis_val},
                    "brier": {
                        "c_depth": per["brier_depth"].compute(),
                        "c_covis": per["brier_covis"].compute(),
                    },
                    "boundary": per["boundary"].compute(),
                    "pixels": int(per["pixels"]),
                }
                total = int(per["total_count"])
                if total > 0:
                    dataset_entry["vr_proxy"] = {
                        "c_final_threshold": float(args.c_final_threshold),
                        "warp_fraction": float(per["warp_count"]) / float(total),
                        "mean_eu_warp": float(per["eu_warp_sum"])
                        / float(max(1, per["eu_warp_count"])),
                        "mean_eu_nowarp": float(per["eu_nowarp_sum"])
                        / float(max(1, per["eu_nowarp_count"])),
                        "mean_covis_in_warp": float(per["covis_warp_sum"])
                        / float(max(1, per["covis_warp_count"])),
                    }
                reservoir_ds = per["reservoir"]
                if reservoir_ds.size > 0:
                    erho_ds = reservoir_ds.erho[: reservoir_ds.size]
                    unc_depth_ds = reservoir_ds.unc_depth[: reservoir_ds.size]
                    tgts_eu_ds = reservoir_ds.tgts_eu[: reservoir_ds.size]
                    preds_eu_ds = reservoir_ds.preds_eu[: reservoir_ds.size]
                    mask_flat = np.ones_like(erho_ds, dtype=bool)
                    dataset_entry["ause"] = {
                        "E_rho": ause(erho_ds, unc_depth_ds, mask_flat),
                        "E_u": ause(tgts_eu_ds, preds_eu_ds, mask_flat),
                    }
                per_dataset_metrics[key] = dataset_entry
                per_dataset_stats[key] = {"c_depth": stats_depth, "c_covis": stats_covis}
            metrics["per_dataset"] = per_dataset_metrics
        if per_sequence:
            per_sequence_metrics: Dict[str, PerSequenceMetricEntry] = {}
            for seq_id, per in per_sequence.items():
                dataset_key, sequence_key = sequence_names.get(seq_id, ("dataset", f"seq_{seq_id}"))
                name_key = f"{dataset_key}:{sequence_key}"
                ece_depth_val, _ = per["ece_depth"].compute()
                ece_covis_val, _ = per["ece_covis"].compute()
                per_sequence_metrics[name_key] = {
                    "dataset": dataset_key,
                    "ece": {"c_depth": ece_depth_val, "c_covis": ece_covis_val},
                    "brier": {
                        "c_depth": per["brier_depth"].compute(),
                        "c_covis": per["brier_covis"].compute(),
                    },
                    "boundary": per["boundary"].compute(),
                    "pixels": int(per["pixels"]),
                    "sequence": sequence_key,
                }
            metrics["per_sequence"] = per_sequence_metrics

    if total_count > 0:
        metrics["vr_proxy"] = {
            "c_final_threshold": float(args.c_final_threshold),
            "warp_fraction": float(warp_count) / float(total_count),
            "mean_eu_warp": float(eu_warp_sum / max(1, eu_warp_count)),
            "mean_eu_nowarp": float(eu_nowarp_sum / max(1, eu_nowarp_count)),
            "mean_covis_in_warp": float(covis_warp_sum / max(1, covis_warp_count)),
        }
        if sweep_thresholds.size > 0:
            sweep_metrics = []
            for i, thr in enumerate(sweep_thresholds):
                sweep_metrics.append(
                    {
                        "c_final_threshold": float(thr),
                        "warp_fraction": float(sweep_warp_count[i]) / float(total_count),
                        "mean_eu_warp": float(
                            sweep_eu_warp_sum[i] / max(1, sweep_eu_warp_count[i])
                        ),
                        "mean_eu_nowarp": float(
                            sweep_eu_nowarp_sum[i] / max(1, sweep_eu_nowarp_count[i])
                        ),
                        "mean_covis_in_warp": float(
                            sweep_covis_sum[i] / max(1, sweep_covis_count[i])
                        ),
                    }
                )
            metrics["vr_proxy_sweep"] = sweep_metrics
            if args.c_final_target_warp is not None:
                diffs = [
                    abs(m["warp_fraction"] - float(args.c_final_target_warp)) for m in sweep_metrics
                ]
                best_idx = int(np.argmin(np.array(diffs)))
                metrics["vr_proxy_target"] = {
                    "target_warp_fraction": float(args.c_final_target_warp),
                    "c_final_threshold": sweep_metrics[best_idx]["c_final_threshold"],
                    "warp_fraction": sweep_metrics[best_idx]["warp_fraction"],
                }

    if (
        label_hist_counts is not None
        and label_hist_edges is not None
        and label_hist_counts.sum() > 0
    ):
        c_depth_median = _hist_quantile(label_hist_edges, label_hist_counts, 0.5)
        c_depth_p95 = _hist_quantile(label_hist_edges, label_hist_counts, 0.95)
        metrics["label_stats"] = {
            "c_depth": {
                "p50": c_depth_median,
                "p95": c_depth_p95,
                "bins": int(label_hist_counts.size),
            }
        }
    if label_eu_percentiles:
        eu_samples: Optional[np.ndarray] = None
        if label_eu_reservoir is not None and label_eu_reservoir.size > 0:
            eu_samples = label_eu_reservoir.values[: label_eu_reservoir.size]
        elif reservoir.size > 0:
            eu_samples = reservoir.tgts_eu[: reservoir.size]
        if eu_samples is not None:
            label_eu_samples_np = eu_samples
        if eu_samples is not None and eu_samples.size > 0:
            pct_vals = {}
            for pct in label_eu_percentiles:
                pct_vals[f"p{int(pct)}"] = float(np.quantile(eu_samples, pct / 100.0))
            metrics.setdefault("label_stats", {})["e_u"] = {
                "percentiles": pct_vals,
                "samples": int(eu_samples.size),
            }

    if args.min_warp_fraction is not None and metrics.get("vr_proxy"):
        warp_fraction = float(metrics["vr_proxy"]["warp_fraction"])
        if warp_fraction < float(args.min_warp_fraction):
            raise SystemExit(
                "Warp fraction "
                f"{warp_fraction:.6f} < min_warp_fraction={args.min_warp_fraction:.6f}."
            )
    if args.min_cdepth_median is not None:
        label_stats = (
            metrics.get("label_stats", {}).get("c_depth") if metrics.get("label_stats") else None
        )
        if not label_stats or "p50" not in label_stats:
            raise SystemExit("c_depth label median not available; enable --label-hist-bins.")
        c_depth_median = float(label_stats["p50"])
        if c_depth_median < float(args.min_cdepth_median):
            raise SystemExit(
                "c_depth median "
                f"{c_depth_median:.6f} < min_cdepth_median={args.min_cdepth_median:.6f}."
            )

    if (
        erho is not None
        and unc_depth is not None
        and tgts_eu is not None
        and preds_eu is not None
        and (args.curves_out or args.plot_dir)
    ):
        mask_flat = np.ones_like(erho, dtype=bool)
        fracs_erho, curve_erho = sparsification_curve(erho, unc_depth, mask_flat)
        _, oracle_erho = sparsification_curve(erho, erho, mask_flat)
        fracs_eu, curve_eu = sparsification_curve(tgts_eu, preds_eu, mask_flat)
        _, oracle_eu = sparsification_curve(tgts_eu, tgts_eu, mask_flat)

        if args.curves_out:
            args.curves_out.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                args.curves_out,
                fracs_erho=fracs_erho,
                curve_erho=curve_erho,
                fracs_eu=fracs_eu,
                curve_eu=curve_eu,
            )

        if args.plot_dir:
            plot_dir = args.plot_dir
            _plot_sparsification(
                fracs_erho, curve_erho, oracle_erho, plot_dir / "sparsification_erho.png", "E_rho"
            )
            _plot_sparsification(
                fracs_eu, curve_eu, oracle_eu, plot_dir / "sparsification_eu.png", "E_u"
            )

    if args.plot_dir and ece_stats:
        plot_dir = args.plot_dir
        _plot_reliability(
            ece_stats["c_depth"], plot_dir / "reliability_c_depth.png", "c_depth", args.plot_bins
        )
        _plot_reliability(
            ece_stats["c_covis"], plot_dir / "reliability_c_covis.png", "c_covis", args.plot_bins
        )
    if args.plot_dir and per_dataset_stats:
        base = args.plot_dir / "datasets"
        for key, stats in per_dataset_stats.items():
            safe_key = str(key).replace("/", "_").replace(" ", "_")
            ds_dir = base / safe_key
            if stats.get("c_depth"):
                _plot_reliability(
                    stats["c_depth"],
                    ds_dir / "reliability_c_depth.png",
                    f"c_depth ({key})",
                    args.plot_bins,
                )
            if stats.get("c_covis"):
                _plot_reliability(
                    stats["c_covis"],
                    ds_dir / "reliability_c_covis.png",
                    f"c_covis ({key})",
                    args.plot_bins,
                )

    if (
        args.plot_dir
        and hist_edges is not None
        and hist_counts is not None
        and hist_counts.sum() > 0
    ):
        plot_dir = args.plot_dir
        _plot_histogram(
            hist_edges,
            hist_counts,
            plot_dir / "hist_c_final.png",
            "c_final",
            xlabel="c_final",
            xlim=(0.0, 1.0),
        )
    if (
        args.plot_dir
        and label_hist_edges is not None
        and label_hist_counts is not None
        and label_hist_counts.sum() > 0
    ):
        plot_dir = args.plot_dir
        _plot_histogram(
            label_hist_edges,
            label_hist_counts,
            plot_dir / "hist_label_c_depth.png",
            "label c_depth",
            xlabel="label c_depth",
            xlim=(0.0, 1.0),
        )
    if (
        args.plot_dir
        and args.label_eu_hist_bins > 0
        and label_eu_samples_np is not None
        and label_eu_samples_np.size > 0
    ):
        plot_dir = args.plot_dir
        bins = int(args.label_eu_hist_bins)
        lo = float(np.min(label_eu_samples_np))
        hi = float(np.max(label_eu_samples_np))
        edges = np.linspace(lo, hi, bins + 1)
        counts = np.histogram(label_eu_samples_np, bins=edges)[0]
        _plot_histogram(
            edges,
            counts,
            plot_dir / "hist_label_e_u.png",
            "label e_u",
            xlabel="label e_u (px)",
            xlim=None,
        )

    metrics["run_metadata"] = {
        "checkpoint": {"path": str(ckpt_path), "sha256": _file_sha256(ckpt_path)},
        "manifest": {
            "path": str(args.manifest) if args.manifest else None,
            "sha256": _file_sha256(args.manifest) if args.manifest else None,
        },
        "calibration": {
            "path": str(args.calibration) if args.calibration else None,
            "sha256": _file_sha256(args.calibration) if args.calibration else None,
        },
    }

    per_seq_csv = args.per_seq_csv
    if per_seq_csv is None and args.out and metrics.get("per_sequence"):
        per_seq_csv = args.out.with_name(f"{args.out.stem}_per_sequence.csv")
    if per_seq_csv and metrics.get("per_sequence"):
        per_seq_csv.parent.mkdir(parents=True, exist_ok=True)
        rows = []
        per_sequence_metrics_out = cast(
            Dict[str, PerSequenceMetricEntry], metrics.get("per_sequence", {})
        )
        for sequence_key in sorted(per_sequence_metrics_out.keys()):
            seq_entry = per_sequence_metrics_out[sequence_key]
            ece_entry = seq_entry["ece"]
            brier_entry = seq_entry["brier"]
            boundary_entry = seq_entry["boundary"]
            rows.append(
                {
                    "dataset": seq_entry["dataset"],
                    "sequence": seq_entry["sequence"],
                    "sequence_key": sequence_key,
                    "pixels": seq_entry["pixels"],
                    "ece_c_depth": ece_entry["c_depth"],
                    "ece_c_covis": ece_entry["c_covis"],
                    "brier_c_depth": brier_entry["c_depth"],
                    "brier_c_covis": brier_entry["c_covis"],
                    "boundary_precision": boundary_entry["precision"],
                    "boundary_recall": boundary_entry["recall"],
                    "boundary_f1": boundary_entry["f1"],
                }
            )
        if rows:
            fieldnames = list(rows[0].keys())
            with per_seq_csv.open("w", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(metrics, indent=2))

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
