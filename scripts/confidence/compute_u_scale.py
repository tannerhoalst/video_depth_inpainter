"""Compute a global u_scale for E_u normalization from prepared sequences."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import precompute_dataset_confidence_labels as labels
from confidence.config_io import load_config
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, help="Optional YAML/JSON config.")
    pre_args, _ = pre.parse_known_args()
    defaults = load_config(pre_args.config)

    p = argparse.ArgumentParser(description="Compute a single u_scale from prepared sequences.")
    p.add_argument("--config", type=Path, help="Optional YAML/JSON config.")
    p.add_argument(
        "--roots",
        type=Path,
        nargs="+",
        help="Prepared dataset root(s) containing per-sequence folders.",
    )
    p.add_argument("--prefix", default="mono", help="Filename prefix used in saved files.")
    p.add_argument(
        "--baseline-default",
        type=float,
        default=0.065,
        help="Fallback baseline B in meters when baseline.txt is missing.",
    )
    p.add_argument("--percentile", type=float, default=95.0, help="Percentile for u_scale.")
    p.add_argument(
        "--max-samples",
        type=int,
        default=2_000_000,
        help="Max E_u samples for estimation; <=0 uses all values.",
    )
    p.add_argument("--seed", type=int, default=0, help="Random seed for sampling.")
    p.add_argument("--split-json", type=Path, help="Optional splits JSON to restrict sequences.")
    p.add_argument("--split", type=str, default="train", help="Split name in split-json.")
    p.add_argument("--out", type=Path, help="Optional output JSON path for u_scale.")
    if defaults:
        valid = {action.dest for action in p._actions}
        unknown = sorted(set(defaults) - valid)
        if unknown:
            raise SystemExit(f"Unknown config keys: {', '.join(unknown)}")
        p.set_defaults(**defaults)
    return p.parse_args()


def _load_split_names(path: Path, split: str) -> List[str]:
    payload = json.loads(path.read_text())
    splits = payload.get("splits", payload)
    if split not in splits:
        raise ValueError(f"Split '{split}' not found in {path}")
    names = splits[split]
    if not isinstance(names, list):
        raise ValueError(f"Split '{split}' must be a list in {path}")
    return names


def _iter_sequence_dirs(
    roots: Sequence[Path], split_json: Optional[Path], split: str
) -> List[Path]:
    if split_json is None:
        seqs: List[Path] = []
        for root in roots:
            if not root.exists():
                raise FileNotFoundError(f"Root does not exist: {root}")
            if (root / "image").is_dir():
                seqs.append(root)
                continue
            seqs.extend(
                [
                    p
                    for p in sorted(root.iterdir())
                    if p.is_dir() and p.name != "splits" and (p / "image").is_dir()
                ]
            )
        return seqs
    names = _load_split_names(split_json, split)
    seqs = []
    for root in roots:
        if not root.exists():
            raise FileNotFoundError(f"Root does not exist: {root}")
        if (root / "image").is_dir():
            raise ValueError(
                "split-json mode expects dataset roots, but got a sequence dir: "
                f"{root}. Pass its parent root instead."
            )
        for name in names:
            seq_dir = root / name
            if not seq_dir.exists():
                raise FileNotFoundError(f"Split entry {name} not found under {root}")
            seqs.append(seq_dir)
    return seqs


def _gt_path_for_frame(rgb_path: Path, gt_dir: Path, prefix: str, idx: int) -> Path:
    exts = (".npy", ".npz", ".png")
    stems = [
        rgb_path.stem,
        f"{idx:06d}",
        f"{prefix}_depth_{idx:06d}",
        f"{prefix}_depth_{rgb_path.stem}",
    ]
    dedup_stems: List[str] = []
    for stem in stems:
        if stem not in dedup_stems:
            dedup_stems.append(stem)
    tried: List[Path] = []
    for stem in dedup_stems:
        for ext in exts:
            cand = gt_dir / f"{stem}{ext}"
            tried.append(cand)
            if cand.exists():
                return cand
    tried_txt = ", ".join(str(p.name) for p in tried)
    raise FileNotFoundError(f"Missing GT depth for frame {idx} in {gt_dir}. Tried: {tried_txt}")


def _sample_values(
    values: np.ndarray, sample_count: Optional[int], rng: np.random.Generator
) -> np.ndarray:
    if sample_count is None or values.size <= sample_count:
        return values.reshape(-1)
    flat = values.reshape(-1)
    idx = rng.choice(flat.size, size=sample_count, replace=False)
    return flat[idx]


def _collect_samples(
    seq_dir: Path,
    *,
    prefix: str,
    baseline_default: float,
    samples_per_frame: Optional[int],
    rng: np.random.Generator,
    eps: float = 1e-8,
) -> List[np.ndarray]:
    _ = baseline_default  # legacy arg retained for CLI compatibility
    _ = eps
    labels_dir = seq_dir / "confidence" / "labels"
    if not labels_dir.exists():
        raise FileNotFoundError(f"Missing {labels_dir}")
    rgb_dir = seq_dir / "image"
    rgb_paths = labels.list_rgb(rgb_dir)

    samples: List[np.ndarray] = []
    for idx, rgb_path in enumerate(rgb_paths):
        _ = rgb_path
        e_u_path = labels_dir / f"{prefix}_e_u_{idx:06d}.npy"
        if not e_u_path.exists():
            raise FileNotFoundError(f"Missing E_u label: {e_u_path}")
        e_u = np.load(e_u_path).astype(np.float32)
        m_eu_path = labels_dir / f"{prefix}_m_eu_{idx:06d}.npy"
        if m_eu_path.exists():
            m_eu = np.load(m_eu_path).astype(np.float32) > 0.5
        else:
            m_eu = np.isfinite(e_u) & (e_u > 0.0)
        valid_eu = e_u[m_eu]
        if valid_eu.size == 0:
            continue
        samples.append(_sample_values(valid_eu, samples_per_frame, rng))
    return samples


def main() -> None:
    args = parse_args()
    if not args.roots:
        raise SystemExit("Provide --roots (or set roots in --config).")
    if isinstance(args.roots, (str, Path)):
        args.roots = [args.roots]
    args.roots = [Path(r) for r in args.roots]
    if args.split_json is not None and not isinstance(args.split_json, Path):
        args.split_json = Path(args.split_json)
    if args.out is not None and not isinstance(args.out, Path):
        args.out = Path(args.out)
    seq_dirs = _iter_sequence_dirs(args.roots, args.split_json, args.split)
    if not seq_dirs:
        raise SystemExit("No sequences found to compute u_scale.")

    rng = np.random.default_rng(int(args.seed))
    total_frames = 0
    rgb_counts: List[Tuple[Path, int]] = []
    for seq_dir in seq_dirs:
        rgb_dir = seq_dir / "image"
        rgb_paths = labels.list_rgb(rgb_dir)
        rgb_counts.append((seq_dir, len(rgb_paths)))
        total_frames += len(rgb_paths)

    samples_per_frame: Optional[int] = None
    if args.max_samples > 0 and total_frames > 0:
        samples_per_frame = max(1, int(args.max_samples) // total_frames)

    all_samples: List[np.ndarray] = []
    for seq_dir, _count in tqdm(rgb_counts, desc="u_scale", unit="seq"):
        all_samples.extend(
            _collect_samples(
                seq_dir,
                prefix=args.prefix,
                baseline_default=args.baseline_default,
                samples_per_frame=samples_per_frame,
                rng=rng,
            )
        )

    if not all_samples:
        raise SystemExit("No valid E_u samples found; cannot compute u_scale.")
    values = np.concatenate(all_samples, axis=0)
    u_scale = float(np.percentile(values, float(args.percentile)))

    print(f"u_scale={u_scale:.6f}")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"u_scale": u_scale}, indent=2) + "\n")


if __name__ == "__main__":
    main()
