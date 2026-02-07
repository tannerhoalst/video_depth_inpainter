"""Label diagnostics for ConfidenceNet (no checkpoint required)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
from tqdm import tqdm


def _load_manifest_sequences(path: Path) -> List[dict]:
    data = json.loads(path.read_text())
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and "sequences" in data and isinstance(data["sequences"], list):
        return data["sequences"]
    raise ValueError("Manifest must be a list of sequences or a dict with a 'sequences' list.")


def _infer_prefix(labels_dir: Path) -> str:
    for cand in labels_dir.glob("*_c_depth_*.npy"):
        name = cand.name
        return name.split("_c_depth_")[0]
    raise FileNotFoundError(f"No c_depth labels found in {labels_dir}")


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


def _plot_histogram(edges: np.ndarray, counts: np.ndarray, out_path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    centers = 0.5 * (edges[:-1] + edges[1:])
    fig = plt.figure(figsize=(4.5, 3.2))
    plt.bar(centers, counts, width=(edges[1] - edges[0]), color="#37474f")
    plt.title(title)
    plt.xlabel(title)
    plt.ylabel("count")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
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
            last_idx = idx_sorted[last_positions]
            src = start + last_idx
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
            "rgb_dir": str(seq_dir / "image"),
            "depthpro_dir": str(seq_dir / "depthpro"),
            "labels_dir": str(seq_dir / "confidence" / "labels"),
            "mgt_dir": str(seq_dir / "depthpro" / "m_gt"),
            "prefix": args.prefix or "mono",
        }
    ]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Confidence label health check.")
    p.add_argument("--manifest", type=Path, help="Manifest JSON for sequences.")
    p.add_argument("--seq-dir", type=Path, help="Single prepared sequence dir.")
    p.add_argument("--prefix", type=str, default=None, help="Optional label prefix override.")
    p.add_argument("--bins", type=int, default=200, help="Histogram bins for c_depth labels.")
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
    p.add_argument(
        "--max-frames", type=int, default=0, help="Optional limit on frames per sequence."
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    entries = _sequence_entries(args)
    percentiles = _parse_percentiles(args.eu_percentiles)

    bins = max(0, int(args.bins))
    hist_edges = np.linspace(0.0, 1.0, bins + 1) if bins > 0 else None
    hist_counts = np.zeros(bins, dtype=np.int64) if bins > 0 else None
    eu_reservoir = ScalarReservoir(int(args.eu_samples), rng) if args.eu_samples > 0 else None

    per_seq_rows = []
    per_seq_stats: Dict[str, dict] = {}

    seq_iter = tqdm(
        entries,
        desc="Sequences",
        unit="seq",
        position=0,
        leave=True,
        dynamic_ncols=True,
    )
    for entry in seq_iter:
        name = entry.get("name") or Path(entry["rgb_dir"]).parent.name
        labels_dir = Path(
            entry.get("labels_dir") or (Path(entry["rgb_dir"]).parent / "confidence" / "labels")
        )
        if not labels_dir.exists():
            raise SystemExit(f"Missing labels_dir: {labels_dir}")
        prefix = args.prefix or entry.get("prefix") or _infer_prefix(labels_dir)
        mgt_dir = Path(entry["mgt_dir"]) if entry.get("mgt_dir") else None
        if mgt_dir and not mgt_dir.exists():
            mgt_dir = None

        files = sorted(labels_dir.glob(f"{prefix}_c_depth_*.npy"))
        if not files:
            raise SystemExit(f"No label files for prefix {prefix} in {labels_dir}")
        if args.max_frames > 0:
            files = files[: args.max_frames]

        seq_hist = np.zeros(bins, dtype=np.int64) if bins > 0 else None
        seq_reservoir = ScalarReservoir(int(args.eu_samples), rng) if args.eu_samples > 0 else None
        total_pixels = 0
        for path in tqdm(
            files,
            desc=name,
            unit="frame",
            position=1,
            leave=False,
            dynamic_ncols=True,
        ):
            idx = path.name.split("_")[-1].split(".")[0]
            c_depth = np.load(path).astype(np.float32)
            e_u_path = labels_dir / f"{prefix}_e_u_{idx}.npy"
            if not e_u_path.exists():
                raise SystemExit(f"Missing E_u label: {e_u_path}")
            e_u = np.load(e_u_path).astype(np.float32)
            if mgt_dir:
                mgt_path = mgt_dir / f"{prefix}_m_gt_{idx}.npy"
                m_gt = (
                    np.load(mgt_path).astype(np.float32)
                    if mgt_path.exists()
                    else np.ones_like(c_depth, dtype=np.float32)
                )
            else:
                m_gt = np.ones_like(c_depth, dtype=np.float32)
            mask = m_gt > 0.5
            if not np.any(mask):
                continue
            total_pixels += int(mask.sum())
            if hist_counts is not None and hist_edges is not None:
                hist_counts += np.histogram(c_depth[mask], bins=hist_edges)[0]
            if seq_hist is not None and hist_edges is not None:
                seq_hist += np.histogram(c_depth[mask], bins=hist_edges)[0]
            if eu_reservoir is not None:
                eu_reservoir.update(e_u[mask])
            if seq_reservoir is not None:
                seq_reservoir.update(e_u[mask])

        seq_stats = {}
        if seq_hist is not None and hist_edges is not None and seq_hist.sum() > 0:
            seq_stats["c_depth"] = {
                "p50": _hist_quantile(hist_edges, seq_hist, 0.5),
                "p95": _hist_quantile(hist_edges, seq_hist, 0.95),
                "bins": int(seq_hist.size),
            }
        if percentiles and seq_reservoir is not None and seq_reservoir.size > 0:
            vals = seq_reservoir.values[: seq_reservoir.size]
            seq_stats["e_u"] = {
                "percentiles": {
                    f"p{int(p)}": float(np.quantile(vals, p / 100.0)) for p in percentiles
                },
                "samples": int(seq_reservoir.size),
            }
        seq_stats["pixels"] = total_pixels
        per_seq_stats[name] = seq_stats
        per_seq_rows.append(
            {
                "sequence": name,
                "pixels": total_pixels,
                "c_depth_p50": seq_stats.get("c_depth", {}).get("p50"),
                "c_depth_p95": seq_stats.get("c_depth", {}).get("p95"),
            }
        )

    summary: Dict[str, object] = {}
    if hist_counts is not None and hist_edges is not None and hist_counts.sum() > 0:
        summary["c_depth"] = {
            "p50": _hist_quantile(hist_edges, hist_counts, 0.5),
            "p95": _hist_quantile(hist_edges, hist_counts, 0.95),
            "bins": int(hist_counts.size),
        }
    if percentiles and eu_reservoir is not None and eu_reservoir.size > 0:
        vals = eu_reservoir.values[: eu_reservoir.size]
        summary["e_u"] = {
            "percentiles": {f"p{int(p)}": float(np.quantile(vals, p / 100.0)) for p in percentiles},
            "samples": int(eu_reservoir.size),
        }

    out = {"summary": summary, "per_sequence": per_seq_stats}

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=2))
    else:
        print(json.dumps(out, indent=2))

    if args.per_seq_csv:
        args.per_seq_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.per_seq_csv.open("w", newline="") as fh:
            writer = csv.DictWriter(
                fh, fieldnames=["sequence", "pixels", "c_depth_p50", "c_depth_p95"]
            )
            writer.writeheader()
            writer.writerows(per_seq_rows)

    if args.plot_dir:
        args.plot_dir.mkdir(parents=True, exist_ok=True)
        if hist_counts is not None and hist_edges is not None and hist_counts.sum() > 0:
            _plot_histogram(
                hist_edges, hist_counts, args.plot_dir / "hist_label_c_depth.png", "c_depth label"
            )
        if eu_reservoir is not None and eu_reservoir.size > 0 and args.eu_bins > 0:
            vals = eu_reservoir.values[: eu_reservoir.size]
            bins = int(args.eu_bins)
            edges = np.linspace(float(vals.min()), float(vals.max()), bins + 1)
            counts = np.histogram(vals, bins=edges)[0]
            _plot_histogram(edges, counts, args.plot_dir / "hist_label_e_u.png", "e_u label")


if __name__ == "__main__":
    main()
