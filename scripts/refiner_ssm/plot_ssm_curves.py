"""Plot and aggregate per-frame SSM curves for regression tracking."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Tuple, cast

import numpy as np


def _save_npz(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    np.savez(path, **cast(dict[str, Any], dict(arrays)))


def _require_matplotlib():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - optional plotting
        raise SystemExit("matplotlib is required for --plot-dir.") from exc
    return plt


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Aggregate per-frame curves from eval_ssm_refiner outputs."
    )
    p.add_argument("--curves", type=Path, nargs="*", help="NPZ files written by eval_ssm_refiner.")
    p.add_argument("--curves-dir", type=Path, help="Directory containing NPZ curves.")
    p.add_argument("--recursive", action="store_true", help="Search curves-dir recursively.")
    p.add_argument("--glob", default="*.npz", help="Glob pattern used under curves-dir.")
    p.add_argument(
        "--plot-dir",
        type=Path,
        help="Optional directory to write per-sequence and summary plots.",
    )
    p.add_argument(
        "--summary-dir",
        type=Path,
        default=Path("reports/refiner_ssm/curves"),
        help="Default output dir for summary JSON/NPZ when not explicitly set.",
    )
    p.add_argument("--summary-npz", type=Path, help="Write aggregated mean/median curves to NPZ.")
    p.add_argument("--summary-json", type=Path, help="Write summary statistics JSON.")
    return p.parse_args()


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")


def _collect_paths(args: argparse.Namespace) -> List[Path]:
    paths: List[Path] = []
    if args.curves:
        paths.extend(args.curves)
    if args.curves_dir:
        if args.recursive:
            paths.extend(args.curves_dir.rglob(args.glob))
        else:
            paths.extend(args.curves_dir.glob(args.glob))
    paths = [p for p in paths if p is not None]
    if not paths:
        raise SystemExit("Provide --curves and/or --curves-dir with NPZ files.")
    unique = sorted({p.resolve() for p in paths})
    return unique


def _load_curves(path: Path) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    data = np.load(path)
    curves = {k: data[k] for k in data.files}
    frame_index = curves.pop("frame_index", None)
    if frame_index is None:
        first_key = next(iter(curves.keys()))
        frame_index = np.arange(curves[first_key].shape[0])
    return frame_index, curves


def _split_curve_key(key: str) -> Tuple[str, str] | None:
    if "_" not in key:
        return None
    prefix, metric = key.split("_", 1)
    return prefix, metric


def _group_curves(curves: Dict[str, np.ndarray]) -> Dict[str, Dict[str, np.ndarray]]:
    grouped: Dict[str, Dict[str, np.ndarray]] = {}
    for key, curve in curves.items():
        parsed = _split_curve_key(key)
        if parsed is None:
            continue
        prefix, metric = parsed
        grouped.setdefault(metric, {})[prefix] = curve
    return grouped


def _plot_sequence(
    name: str,
    frame_index: np.ndarray,
    grouped: Dict[str, Dict[str, np.ndarray]],
    plot_dir: Path,
):
    plt = _require_matplotlib()
    plot_dir.mkdir(parents=True, exist_ok=True)
    for metric, series in grouped.items():
        fig, ax = plt.subplots(figsize=(10, 4))
        for prefix, curve in sorted(series.items()):
            x = frame_index[: curve.shape[0]]
            ax.plot(x, curve, label=prefix, linewidth=1.5)
        ax.set_title(f"{name} · {metric}")
        ax.set_xlabel("frame")
        ax.set_ylabel(metric)
        ax.legend()
        fig.tight_layout()
        out_path = plot_dir / f"{_slug(name)}_{_slug(metric)}.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)


def _stack_curves(curves: Iterable[np.ndarray]) -> np.ndarray:
    curves = list(curves)
    if not curves:
        return np.empty((0, 0))
    max_len = max(c.shape[0] for c in curves)
    stacked = np.full((len(curves), max_len), np.nan, dtype=np.float64)
    for idx, curve in enumerate(curves):
        stacked[idx, : curve.shape[0]] = curve
    return stacked


def _aggregate_curves(
    grouped_curves: Dict[str, Dict[str, List[np.ndarray]]],
) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[str, Dict[str, float]]]]:
    summary_curves: Dict[str, np.ndarray] = {}
    summary_stats: Dict[str, Dict[str, Dict[str, float]]] = {}
    for metric, by_prefix in grouped_curves.items():
        summary_stats[metric] = {}
        for prefix, curves in by_prefix.items():
            stacked = _stack_curves(curves)
            if stacked.size == 0:
                continue
            valid = ~np.isnan(stacked)
            lengths = valid.sum(axis=1).astype(np.float64)
            weights = lengths.copy()
            mean_curve = np.nanmean(stacked, axis=0)
            median_curve = np.nanmedian(stacked, axis=0)
            weighted_den = (weights[:, None] * valid).sum(axis=0)
            weighted_num = np.nansum(stacked * (weights[:, None] * valid), axis=0)
            weighted_curve = np.divide(
                weighted_num,
                weighted_den,
                out=np.full_like(weighted_num, np.nan),
                where=weighted_den > 0,
            )
            summary_curves[f"mean_{prefix}_{metric}"] = mean_curve
            summary_curves[f"median_{prefix}_{metric}"] = median_curve
            summary_curves[f"weighted_mean_{prefix}_{metric}"] = weighted_curve
            per_seq_means = np.nanmean(stacked, axis=1)
            weights_sum = weights.sum()
            weighted_mean = (
                float(np.nansum(per_seq_means * weights) / weights_sum)
                if weights_sum > 0
                else float("nan")
            )
            summary_stats[metric][prefix] = {
                "sequences": int(stacked.shape[0]),
                "mean": float(np.nanmean(per_seq_means)),
                "median": float(np.nanmedian(per_seq_means)),
                "variance": float(np.nanvar(per_seq_means)),
                "std": float(np.nanstd(per_seq_means)),
                "weighted_mean": weighted_mean,
            }
    return summary_curves, summary_stats


def _plot_summary(
    summary_curves: Dict[str, np.ndarray],
    plot_dir: Path,
):
    plt = _require_matplotlib()
    plot_dir.mkdir(parents=True, exist_ok=True)
    grouped: Dict[str, Dict[str, np.ndarray]] = {}
    use_weighted = any(key.startswith("weighted_mean_") for key in summary_curves)
    prefix_len = len("weighted_mean_") if use_weighted else len("mean_")
    for key, curve in summary_curves.items():
        if use_weighted:
            if not key.startswith("weighted_mean_"):
                continue
        else:
            if not key.startswith("mean_"):
                continue
        parsed = _split_curve_key(key[prefix_len:])
        if parsed is None:
            continue
        prefix, metric = parsed
        grouped.setdefault(metric, {})[prefix] = curve
    for metric, series in grouped.items():
        fig, ax = plt.subplots(figsize=(10, 4))
        for prefix, curve in sorted(series.items()):
            ax.plot(np.arange(curve.shape[0]), curve, label=prefix, linewidth=1.5)
        ax.set_title(f"dataset · {metric}")
        ax.set_xlabel("frame")
        ax.set_ylabel(metric)
        ax.legend()
        fig.tight_layout()
        out_path = plot_dir / f"summary_{_slug(metric)}.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)


def main() -> None:
    args = parse_args()
    paths = _collect_paths(args)
    summary_dir = args.summary_dir
    summary_dir.mkdir(parents=True, exist_ok=True)
    summary_npz = args.summary_npz or (summary_dir / "summary_curves.npz")
    summary_json = args.summary_json or (summary_dir / "summary.json")
    summary_npz.parent.mkdir(parents=True, exist_ok=True)
    summary_json.parent.mkdir(parents=True, exist_ok=True)

    aggregated: Dict[str, Dict[str, List[np.ndarray]]] = {}
    for path in paths:
        frame_index, curves = _load_curves(path)
        grouped = _group_curves(curves)
        name = path.stem
        for metric, series in grouped.items():
            for prefix, curve in series.items():
                aggregated.setdefault(metric, {}).setdefault(prefix, []).append(curve)
        if args.plot_dir:
            seq_plot_dir = args.plot_dir / _slug(name)
            _plot_sequence(name, frame_index, grouped, seq_plot_dir)

    summary_curves, summary_stats = _aggregate_curves(aggregated)
    if summary_curves:
        max_len = max(curve.shape[0] for curve in summary_curves.values())
        summary_curves["frame_index"] = np.arange(max_len)
    else:
        summary_curves["frame_index"] = np.array([], dtype=np.int64)
    summary_payload = {
        "sequences": [path.stem for path in paths],
        "metrics": summary_stats,
    }
    summary_json.write_text(json.dumps(summary_payload, indent=2, sort_keys=True))
    _save_npz(summary_npz, summary_curves)

    if args.plot_dir:
        summary_plot_dir = args.plot_dir / "summary"
        _plot_summary(summary_curves, summary_plot_dir)

    print(f"Wrote summary JSON to {summary_json}")
    print(f"Wrote summary curves to {summary_npz}")


if __name__ == "__main__":
    main()
