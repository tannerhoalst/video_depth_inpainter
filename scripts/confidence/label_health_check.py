"""Label diagnostics for upgraded ConfidenceNet supervision."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from confidence.manifest_schema import load_manifest_sequences
from tqdm import tqdm


def _load_manifest_sequences(path: Path) -> List[dict]:
    return load_manifest_sequences(path)


def _infer_prefix(labels_dir: Path) -> str:
    candidates = sorted(labels_dir.glob("*_e_u_*.npy"))
    if candidates:
        return candidates[0].name.split("_e_u_")[0]
    candidates = sorted(labels_dir.glob("*_c_covis_prev_*.npy"))
    if candidates:
        return candidates[0].name.split("_c_covis_prev_")[0]
    raise FileNotFoundError(f"Unable to infer prefix in {labels_dir}")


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


def _plot_histogram(
    edges: np.ndarray,
    counts: np.ndarray,
    out_path: Path,
    title: str,
    *,
    xlabel: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    widths = edges[1:] - edges[:-1]
    centers = edges[:-1] + 0.5 * widths
    fig = plt.figure(figsize=(4.5, 3.2))
    ax = fig.add_subplot(1, 1, 1)
    total = counts.sum()
    values = counts / total if total > 0 else counts
    ax.bar(centers, values, width=widths, color="#37474f")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("fraction")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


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
            src = start + idx_sorted[last_positions]
            self.values[unique] = values[src]
        self.seen += remaining


def _parse_percentiles(spec: str) -> List[float]:
    out: List[float] = []
    if not spec:
        return out
    for raw in spec.split(","):
        if not raw.strip():
            continue
        val = float(raw)
        if not 0.0 <= val <= 100.0:
            raise SystemExit(f"Invalid percentile {val}; expected [0, 100].")
        out.append(val)
    return out


def _sequence_entries(args: argparse.Namespace) -> List[dict]:
    if args.manifest:
        return _load_manifest_sequences(args.manifest)
    if args.seq_dir is None:
        raise SystemExit("Provide --manifest or --seq-dir.")
    seq_dir = args.seq_dir
    return [
        {
            "name": seq_dir.name,
            "labels_dir": str(seq_dir / "confidence" / "labels"),
            "prefix": args.prefix or "mono",
        }
    ]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Confidence label health check.")
    p.add_argument("--manifest", type=Path, help="Manifest JSON for sequences.")
    p.add_argument("--seq-dir", type=Path, help="Single prepared sequence dir.")
    p.add_argument("--prefix", type=str, default=None, help="Optional label prefix override.")
    p.add_argument("--bins", type=int, default=200, help="Histogram bins for covisibility labels.")
    p.add_argument(
        "--eu-percentiles",
        type=str,
        default="50,95,99",
        help="Comma-separated percentiles for E_u labels.",
    )
    p.add_argument(
        "--eu-samples", type=int, default=500_000, help="Reservoir size for E_u percentiles."
    )
    p.add_argument(
        "--eu-bins", type=int, default=100, help="Histogram bins for E_u labels (plots only)."
    )
    p.add_argument("--out", type=Path, help="Write JSON summary to this path.")
    p.add_argument("--per-seq-csv", type=Path, help="Optional per-sequence CSV output.")
    p.add_argument("--plot-dir", type=Path, help="Write histogram plots here.")
    p.add_argument("--seed", type=int, default=0, help="Random seed for reservoir sampling.")
    p.add_argument("--max-frames", type=int, default=0, help="Optional frame limit per sequence.")
    return p.parse_args()


def _load_optional(path: Path) -> Optional[np.ndarray]:
    if not path.exists():
        return None
    return np.load(path).astype(np.float32)


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    entries = _sequence_entries(args)
    percentiles = _parse_percentiles(args.eu_percentiles)

    bins = max(0, int(args.bins))
    covis_edges = np.linspace(0.0, 1.0, bins + 1) if bins > 0 else None
    covis_counts = np.zeros(bins, dtype=np.int64) if bins > 0 else None

    eu_reservoir = ScalarReservoir(int(args.eu_samples), rng) if args.eu_samples > 0 else None

    per_seq_rows = []
    per_seq_stats: Dict[str, dict] = {}

    for entry in tqdm(entries, desc="Sequences", unit="seq", dynamic_ncols=True):
        name = str(entry.get("name") or "seq")
        labels_dir = Path(entry.get("labels_dir") or "")
        if not labels_dir.exists():
            raise SystemExit(f"Missing labels_dir: {labels_dir}")
        prefix = args.prefix or entry.get("prefix") or _infer_prefix(labels_dir)

        files = sorted(labels_dir.glob(f"{prefix}_e_u_*.npy"))
        if not files:
            raise SystemExit(f"No E_u labels for prefix {prefix} in {labels_dir}")
        if args.max_frames > 0:
            files = files[: args.max_frames]

        seq_covis_counts = np.zeros(bins, dtype=np.int64) if bins > 0 else None
        seq_eu_reservoir = (
            ScalarReservoir(int(args.eu_samples), rng) if args.eu_samples > 0 else None
        )
        total_pixels = 0

        for e_u_path in tqdm(files, desc=name, unit="frame", leave=False, dynamic_ncols=True):
            idx = e_u_path.name.split("_")[-1].split(".")[0]
            e_u = np.load(e_u_path).astype(np.float32)

            m_eu_path = labels_dir / f"{prefix}_m_eu_{idx}.npy"
            if m_eu_path.exists():
                m_eu = np.load(m_eu_path).astype(np.float32) > 0.5
            else:
                m_eu = np.isfinite(e_u) & (e_u > 0.0)
            if not np.any(m_eu):
                continue

            covis_prev = _load_optional(labels_dir / f"{prefix}_c_covis_prev_{idx}.npy")
            covis_next = _load_optional(labels_dir / f"{prefix}_c_covis_next_{idx}.npy")
            if covis_prev is None or covis_next is None:
                raise SystemExit(
                    f"Missing covis labels for frame {idx}: "
                    f"{labels_dir / f'{prefix}_c_covis_prev_{idx}.npy'} / "
                    f"{labels_dir / f'{prefix}_c_covis_next_{idx}.npy'}"
                )
            covis_bi = np.maximum(covis_prev, covis_next)

            total_pixels += int(m_eu.sum())
            if covis_counts is not None and covis_edges is not None:
                covis_counts += np.histogram(covis_bi[m_eu], bins=covis_edges)[0]
            if seq_covis_counts is not None and covis_edges is not None:
                seq_covis_counts += np.histogram(covis_bi[m_eu], bins=covis_edges)[0]
            if eu_reservoir is not None:
                eu_reservoir.update(e_u[m_eu])
            if seq_eu_reservoir is not None:
                seq_eu_reservoir.update(e_u[m_eu])

        seq_stats: Dict[str, object] = {"pixels": total_pixels}
        if seq_covis_counts is not None and covis_edges is not None and seq_covis_counts.sum() > 0:
            seq_stats["covis_bi"] = {
                "p50": _hist_quantile(covis_edges, seq_covis_counts, 0.5),
                "p95": _hist_quantile(covis_edges, seq_covis_counts, 0.95),
                "bins": int(seq_covis_counts.size),
            }
        if percentiles and seq_eu_reservoir is not None and seq_eu_reservoir.size > 0:
            vals = seq_eu_reservoir.values[: seq_eu_reservoir.size]
            seq_stats["e_u"] = {
                "percentiles": {
                    f"p{int(p)}": float(np.quantile(vals, p / 100.0)) for p in percentiles
                },
                "samples": int(seq_eu_reservoir.size),
            }

        per_seq_stats[name] = seq_stats
        covis_stats = seq_stats.get("covis_bi")
        if isinstance(covis_stats, dict):
            covis_p50 = covis_stats.get("p50")
            covis_p95 = covis_stats.get("p95")
        else:
            covis_p50 = None
            covis_p95 = None
        per_seq_rows.append(
            {
                "sequence": name,
                "pixels": total_pixels,
                "covis_bi_p50": covis_p50,
                "covis_bi_p95": covis_p95,
            }
        )

    summary: Dict[str, object] = {"per_sequence": per_seq_stats}
    if covis_counts is not None and covis_edges is not None and covis_counts.sum() > 0:
        summary["covis_bi"] = {
            "p50": _hist_quantile(covis_edges, covis_counts, 0.5),
            "p95": _hist_quantile(covis_edges, covis_counts, 0.95),
            "bins": int(covis_counts.size),
        }
    if percentiles and eu_reservoir is not None and eu_reservoir.size > 0:
        vals = eu_reservoir.values[: eu_reservoir.size]
        summary["e_u"] = {
            "percentiles": {f"p{int(p)}": float(np.quantile(vals, p / 100.0)) for p in percentiles},
            "samples": int(eu_reservoir.size),
        }

    if args.per_seq_csv is not None:
        args.per_seq_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.per_seq_csv.open("w", newline="") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=["sequence", "pixels", "covis_bi_p50", "covis_bi_p95"],
            )
            writer.writeheader()
            writer.writerows(per_seq_rows)

    if args.plot_dir is not None:
        args.plot_dir.mkdir(parents=True, exist_ok=True)
        if covis_counts is not None and covis_edges is not None and covis_counts.sum() > 0:
            _plot_histogram(
                covis_edges,
                covis_counts,
                args.plot_dir / "hist_label_covis_bi.png",
                "label covis_bi",
                xlabel="covis_bi",
            )
        if args.eu_bins > 0 and eu_reservoir is not None and eu_reservoir.size > 0:
            eu_vals = eu_reservoir.values[: eu_reservoir.size]
            eu_edges = np.linspace(0.0, float(np.nanmax(eu_vals)), int(args.eu_bins) + 1)
            eu_counts = np.histogram(eu_vals, bins=eu_edges)[0]
            _plot_histogram(
                eu_edges,
                eu_counts,
                args.plot_dir / "hist_label_e_u.png",
                "label E_u",
                xlabel="E_u",
            )

    text = json.dumps(summary, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
