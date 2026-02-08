"""Run a tiny ConfidenceNet sweep over delta_u_tol and lambda_eu.

This script performs:
1) Precompute geometry + labels for a small subset with a sweep-specific prefix.
2) Train for a few epochs per hyperparam combo.
3) Calibrate + evaluate each run.
4) Parse metrics and pick the best combo via Pareto-front selection with constraints.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from confidence.config_io import load_config
from confidence.manifest_schema import build_manifest_payload, load_manifest_sequences


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ConfidenceNet 2x2 sweep runner.")
    p.add_argument(
        "--precompute-config",
        type=Path,
        default=Path("reports/confidence_sweep/best/precompute_geometry.json"),
        help="Base precompute config.",
    )
    p.add_argument(
        "--train-config",
        type=Path,
        default=Path("reports/confidence_sweep/best/train.json"),
        help="Base train config.",
    )
    p.add_argument(
        "--calibrate-config",
        type=Path,
        default=Path("configs/confidence/calibrate.yaml"),
        help="Base calibration config.",
    )
    p.add_argument(
        "--eval-config",
        type=Path,
        default=Path("configs/confidence/eval.yaml"),
        help="Base eval config.",
    )
    p.add_argument(
        "--out-root",
        type=Path,
        default=Path("reports/confidence_sweep"),
        help="Root folder for sweep outputs.",
    )
    p.add_argument(
        "--delta-u-tol",
        type=float,
        nargs="+",
        default=[1.0, 1.25],
        help="delta_u_tol sweep values.",
    )
    p.add_argument(
        "--lambda-eu",
        type=float,
        nargs="+",
        default=[1.0, 1.5],
        help="lambda_eu sweep values.",
    )
    p.add_argument("--epochs", type=int, default=2, help="Training epochs per run.")
    p.add_argument(
        "--batches-per-epoch",
        type=int,
        default=8,
        help="Small number of batches per epoch for sweep.",
    )
    p.add_argument("--train-seqs", type=int, default=2, help="Num train sequences to sample.")
    p.add_argument("--val-seqs", type=int, default=1, help="Num val sequences to sample.")
    p.add_argument("--test-seqs", type=int, default=1, help="Num test sequences to sample.")
    p.add_argument("--seed", type=int, default=0, help="Seed for subset selection.")
    p.add_argument("--device", type=str, default=None, help="Optional device override.")
    p.add_argument("--skip-precompute", action="store_true", help="Skip precompute step.")
    p.add_argument("--force", action="store_true", help="Rerun even if metrics already exist.")
    p.add_argument(
        "--max-ece", type=float, default=None, help="Max allowed ece_c_depth for deployment."
    )
    p.add_argument(
        "--max-brier", type=float, default=None, help="Max allowed brier_c_depth for deployment."
    )
    p.add_argument(
        "--max-ause", type=float, default=None, help="Max allowed ause_E_u for deployment."
    )
    p.add_argument(
        "--primary-metric",
        type=str,
        default="ece_c_depth",
        choices=["ece_c_depth", "brier_c_depth", "ause_E_u"],
        help="Primary metric to minimize among constrained Pareto configs.",
    )
    return p.parse_args()


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_manifest(path: Path) -> List[Dict[str, Any]]:
    return load_manifest_sequences(path)


def _select_sequences(
    sequences: Sequence[Dict[str, Any]],
    count: int,
    seed: int,
) -> List[Dict[str, Any]]:
    if count <= 0 or count >= len(sequences):
        return [dict(s) for s in sequences]
    rng = random.Random(seed)
    seqs = [dict(s) for s in sequences]
    rng.shuffle(seqs)
    return seqs[:count]


def _sequence_root(seq: Dict[str, Any]) -> Path:
    rgb_dir = Path(seq["rgb_dir"])
    return rgb_dir.parent


def _format_token(value: float) -> str:
    text = f"{value:.4f}".rstrip("0").rstrip(".")
    text = text.replace("-", "m").replace(".", "p")
    return text or "0"


def _override_prefix(seqs: Sequence[Dict[str, Any]], prefix: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for s in seqs:
        entry = dict(s)
        entry["prefix"] = prefix
        out.append(entry)
    return out


def _link_strict(dst: Path, src: Path) -> None:
    if dst.exists():
        return
    try:
        dst.symlink_to(src)
        return
    except OSError:
        raise RuntimeError(f"Failed to symlink {src} -> {dst}")


def _mirror_depthpro_prefix(
    sequences: Sequence[Dict[str, Any]],
    new_prefix: str,
) -> None:
    for seq in sequences:
        old_prefix = str(seq.get("prefix") or "mono")
        if old_prefix == new_prefix:
            continue
        depthpro_dir = Path(seq["depthpro_dir"])
        invdepth_dir = Path(seq.get("invdepth_dir") or (depthpro_dir / "invdepth"))
        mgt_dir = Path(seq.get("mgt_dir") or (depthpro_dir / "m_gt"))

        for pattern, base_dir in (
            (f"{old_prefix}_depth_*.npy", depthpro_dir),
            (f"{old_prefix}_g_invdepth_*.npy", depthpro_dir),
            (f"{old_prefix}_invdepth_*.npy", invdepth_dir),
            (f"{old_prefix}_m_gt_*.npy", mgt_dir),
        ):
            if not base_dir.exists():
                continue
            for src in base_dir.glob(pattern):
                dst = src.with_name(src.name.replace(f"{old_prefix}_", f"{new_prefix}_", 1))
                _link_strict(dst, src)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))


def _write_manifest(path: Path, sequences: Sequence[Dict[str, Any]], *, split: str) -> None:
    payload = build_manifest_payload(
        sequences,
        meta={
            "dataset": "tartanairv2",
            "split": split,
            "generated_by": "scripts/confidence/run_confidence_sweep.py",
        },
    )
    _write_json(path, payload)


def _merge_config(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    for key, val in override.items():
        merged[key] = val
    return merged


def _run(cmd: Sequence[str], cwd: Path) -> None:
    print(">>", " ".join(str(c) for c in cmd))
    subprocess.run(cmd, cwd=cwd, check=True)


def _build_subset_manifests(
    train_manifest: Path,
    val_manifest: Path,
    test_manifest: Path,
    out_dir: Path,
    train_seqs: int,
    val_seqs: int,
    test_seqs: int,
    seed: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Path]]:
    train_all = _load_manifest(train_manifest)
    val_all = _load_manifest(val_manifest)
    test_all = _load_manifest(test_manifest)

    train_sel = _select_sequences(train_all, train_seqs, seed)
    val_sel = _select_sequences(val_all, val_seqs, seed + 1)
    test_sel = _select_sequences(test_all, test_seqs, seed + 2)

    manifests: Dict[str, Path] = {
        "train": out_dir / "train.json",
        "val": out_dir / "val.json",
        "test": out_dir / "test.json",
    }
    _write_manifest(manifests["train"], train_sel, split="train")
    _write_manifest(manifests["val"], val_sel, split="val")
    _write_manifest(manifests["test"], test_sel, split="test")
    return train_sel, val_sel, test_sel, manifests


def _prepare_precompute_config(
    base_cfg: Dict[str, Any],
    roots: Sequence[Path],
    prefix: str,
    delta_u_tol: float,
    eu_clip_manifest: Path | None,
) -> Dict[str, Any]:
    cfg = dict(base_cfg)
    cfg["roots"] = [str(r) for r in roots]
    cfg["prefix"] = prefix
    cfg["delta_u_tol"] = float(delta_u_tol)
    if cfg.get("eu_clip_pct") is not None and eu_clip_manifest is not None:
        cfg["eu_clip_global"] = True
        cfg["eu_clip_manifest"] = str(eu_clip_manifest)
    return cfg


def _prepare_train_config(
    base_cfg: Dict[str, Any],
    manifest: Path,
    save_dir: Path,
    lambda_eu: float,
    epochs: int,
    batches_per_epoch: int,
    seed: int,
    device: str | None,
) -> Dict[str, Any]:
    overrides = {
        "manifest": str(manifest),
        "save_dir": str(save_dir),
        "lambda_eu": float(lambda_eu),
        "epochs": int(epochs),
        "batches_per_epoch": int(batches_per_epoch),
        "seed": int(seed),
    }
    if device:
        overrides["device"] = device
    return _merge_config(base_cfg, overrides)


def _prepare_calibrate_config(
    base_cfg: Dict[str, Any],
    manifest: Path,
    ckpt: Path,
    out_path: Path,
    seed: int,
    device: str | None,
) -> Dict[str, Any]:
    overrides = {
        "manifest": str(manifest),
        "ckpt": str(ckpt),
        "out": str(out_path),
        "seed": int(seed),
    }
    if device:
        overrides["device"] = device
    return _merge_config(base_cfg, overrides)


def _prepare_eval_config(
    base_cfg: Dict[str, Any],
    manifest: Path,
    ckpt: Path,
    calibration: Path,
    out_path: Path,
    per_seq_csv: Path,
    seed: int,
    device: str | None,
) -> Dict[str, Any]:
    overrides = {
        "manifest": str(manifest),
        "ckpt": str(ckpt),
        "calibration": str(calibration),
        "out": str(out_path),
        "per_seq_csv": str(per_seq_csv),
        "seed": int(seed),
    }
    if device:
        overrides["device"] = device
    return _merge_config(base_cfg, overrides)


def _parse_metrics(metrics_path: Path) -> Tuple[float, float, float]:
    metrics = json.loads(metrics_path.read_text())
    try:
        ece = float(metrics["ece"]["c_depth"])
        brier = float(metrics["brier"]["c_depth"])
        ause = float(metrics["ause"]["E_u"])
    except KeyError as exc:
        raise KeyError(f"Missing expected metric in {metrics_path}: {exc}") from exc
    return ece, brier, ause


def _metric_tuple(row: Dict[str, Any]) -> Tuple[float, float, float]:
    return float(row["ece_c_depth"]), float(row["brier_c_depth"]), float(row["ause_E_u"])


def _is_dominated(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    a_vals = _metric_tuple(a)
    b_vals = _metric_tuple(b)
    if all(bv <= av for bv, av in zip(b_vals, a_vals)) and any(
        bv < av for bv, av in zip(b_vals, a_vals)
    ):
        return True
    return False


def _pareto_front(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    front: List[Dict[str, Any]] = []
    for candidate in rows:
        if any(_is_dominated(candidate, other) for other in rows if other is not candidate):
            continue
        front.append(candidate)
    return front


def _apply_constraints(
    rows: Sequence[Dict[str, Any]],
    max_ece: float | None,
    max_brier: float | None,
    max_ause: float | None,
) -> List[Dict[str, Any]]:
    filtered: List[Dict[str, Any]] = []
    for row in rows:
        ece, brier, ause = _metric_tuple(row)
        if max_ece is not None and ece > max_ece:
            continue
        if max_brier is not None and brier > max_brier:
            continue
        if max_ause is not None and ause > max_ause:
            continue
        filtered.append(row)
    return filtered


def _print_table(rows: List[Dict[str, Any]], headers: Sequence[str], title: str) -> None:
    widths = {h: len(h) for h in headers}
    for r in rows:
        for h in headers:
            widths[h] = max(widths[h], len(str(r.get(h, ""))))
    sep = "  "
    header_row = sep.join(h.ljust(widths[h]) for h in headers)
    print(f"\n{title}:")
    print(header_row)
    print(sep.join("-" * widths[h] for h in headers))
    for r in rows:
        line = sep.join(str(r.get(h, "")).ljust(widths[h]) for h in headers)
        print(line)


def main() -> None:
    args = _parse_args()
    repo_root = _repo_root()
    if args.epochs < 1:
        raise SystemExit("--epochs must be >= 1")
    out_root = args.out_root
    out_root.mkdir(parents=True, exist_ok=True)

    train_cfg_base = load_config(args.train_config)
    calibrate_cfg_base = load_config(args.calibrate_config)
    eval_cfg_base = load_config(args.eval_config)
    precompute_cfg_base = load_config(args.precompute_config)

    train_manifest_path = Path(str(train_cfg_base.get("manifest", "")))
    val_manifest_path = Path(str(calibrate_cfg_base.get("manifest", "")))
    test_manifest_path = Path(str(eval_cfg_base.get("manifest", "")))
    if not train_manifest_path or not train_manifest_path.exists():
        raise SystemExit("Train config missing manifest.")
    if not val_manifest_path or not val_manifest_path.exists():
        raise SystemExit("Calibrate config missing manifest.")
    if not test_manifest_path or not test_manifest_path.exists():
        raise SystemExit("Eval config missing manifest.")

    subset_dir = out_root / "manifests" / "subset_base"
    train_sel, val_sel, test_sel, subset_manifests = _build_subset_manifests(
        train_manifest=train_manifest_path,
        val_manifest=val_manifest_path,
        test_manifest=test_manifest_path,
        out_dir=subset_dir,
        train_seqs=args.train_seqs,
        val_seqs=args.val_seqs,
        test_seqs=args.test_seqs,
        seed=args.seed,
    )

    all_selected = list(itertools.chain(train_sel, val_sel, test_sel))
    roots: List[Path] = []
    seen = set()
    for seq in all_selected:
        root = _sequence_root(seq)
        key = str(root)
        if key not in seen:
            seen.add(key)
            roots.append(root)

    results: List[Dict[str, Any]] = []
    summary_headers = ["delta_u_tol", "lambda_eu", "ece_c_depth", "brier_c_depth", "ause_E_u"]

    for delta_u in args.delta_u_tol:
        du_token = _format_token(delta_u)
        prefix = f"sweep_du{du_token}"
        _mirror_depthpro_prefix(all_selected, prefix)
        precompute_cfg = _prepare_precompute_config(
            precompute_cfg_base,
            roots,
            prefix,
            delta_u,
            subset_manifests["train"],
        )
        precompute_cfg_path = out_root / "configs" / f"precompute_du{du_token}.json"
        _write_json(precompute_cfg_path, precompute_cfg)

        if not args.skip_precompute:
            _run(
                [
                    sys.executable,
                    "scripts/confidence/precompute_confidence_geometry_labels_corpus.py",
                    "--config",
                    str(precompute_cfg_path),
                ],
                cwd=repo_root,
            )

        # Prefix-adjusted manifests for this delta.
        delta_manifest_dir = out_root / "manifests" / f"du{du_token}"
        delta_train_manifest = delta_manifest_dir / "train.json"
        delta_val_manifest = delta_manifest_dir / "val.json"
        delta_test_manifest = delta_manifest_dir / "test.json"
        _write_manifest(delta_train_manifest, _override_prefix(train_sel, prefix), split="train")
        _write_manifest(delta_val_manifest, _override_prefix(val_sel, prefix), split="val")
        _write_manifest(delta_test_manifest, _override_prefix(test_sel, prefix), split="test")

        for lambda_eu in args.lambda_eu:
            le_token = _format_token(lambda_eu)
            run_dir = out_root / "runs" / f"du{du_token}_le{le_token}"
            cfg_dir = run_dir / "configs"
            cfg_dir.mkdir(parents=True, exist_ok=True)

            metrics_path = run_dir / "metrics.json"
            if metrics_path.exists() and not args.force:
                ece, brier, ause = _parse_metrics(metrics_path)
                row = {
                    "delta_u_tol": float(delta_u),
                    "lambda_eu": float(lambda_eu),
                    "ece_c_depth": ece,
                    "brier_c_depth": brier,
                    "ause_E_u": ause,
                    "run_dir": str(run_dir),
                }
                results.append(row)
                continue

            train_cfg = _prepare_train_config(
                train_cfg_base,
                manifest=delta_train_manifest,
                save_dir=run_dir / "checkpoints",
                lambda_eu=lambda_eu,
                epochs=args.epochs,
                batches_per_epoch=args.batches_per_epoch,
                seed=args.seed,
                device=args.device,
            )
            train_cfg_path = cfg_dir / "train.json"
            _write_json(train_cfg_path, train_cfg)

            _run(
                [
                    sys.executable,
                    "scripts/confidence/train_confidence_net.py",
                    "--config",
                    str(train_cfg_path),
                ],
                cwd=repo_root,
            )

            ckpt_path = run_dir / "checkpoints" / f"confnet_epoch{args.epochs - 1:03d}.pt"
            if not ckpt_path.exists():
                raise SystemExit(f"Expected checkpoint not found: {ckpt_path}")

            calib_cfg = _prepare_calibrate_config(
                calibrate_cfg_base,
                manifest=delta_val_manifest,
                ckpt=ckpt_path,
                out_path=run_dir / "calibration.json",
                seed=args.seed,
                device=args.device,
            )
            calib_cfg_path = cfg_dir / "calibrate.json"
            _write_json(calib_cfg_path, calib_cfg)
            _run(
                [
                    sys.executable,
                    "scripts/confidence/calibrate_confidence_net.py",
                    "--config",
                    str(calib_cfg_path),
                ],
                cwd=repo_root,
            )

            eval_cfg = _prepare_eval_config(
                eval_cfg_base,
                manifest=delta_test_manifest,
                ckpt=ckpt_path,
                calibration=run_dir / "calibration.json",
                out_path=metrics_path,
                per_seq_csv=run_dir / "metrics_per_sequence.csv",
                seed=args.seed,
                device=args.device,
            )
            eval_cfg_path = cfg_dir / "eval.json"
            _write_json(eval_cfg_path, eval_cfg)
            _run(
                [
                    sys.executable,
                    "scripts/confidence/eval_confidence_net.py",
                    "--config",
                    str(eval_cfg_path),
                ],
                cwd=repo_root,
            )

            ece, brier, ause = _parse_metrics(metrics_path)
            row = {
                "delta_u_tol": float(delta_u),
                "lambda_eu": float(lambda_eu),
                "ece_c_depth": ece,
                "brier_c_depth": brier,
                "ause_E_u": ause,
                "run_dir": str(run_dir),
            }
            results.append(row)

    if results:
        _print_table(results, summary_headers, "Summary")
        summary_path = out_root / "summary.json"
        _write_json(summary_path, results)

        summary_csv = out_root / "summary.csv"
        header = ["delta_u_tol", "lambda_eu", "ece_c_depth", "brier_c_depth", "ause_E_u", "run_dir"]
        rows = [header]
        for r in results:
            rows.append([str(r.get(h, "")) for h in header])
        summary_csv.write_text("\n".join(",".join(row) for row in rows))

    if not results:
        print("No successful runs found.")
        return

    pareto = _pareto_front(results)
    _print_table(pareto, summary_headers, "Pareto Front")

    constrained = _apply_constraints(pareto, args.max_ece, args.max_brier, args.max_ause)
    if not constrained:
        raise SystemExit(
            "No Pareto configs satisfy deployment constraints. "
            "Adjust --max-ece/--max-brier/--max-ause."
        )
    _print_table(constrained, summary_headers, "Pareto Front (Constrained)")

    primary = args.primary_metric
    metric_order = ["ece_c_depth", "brier_c_depth", "ause_E_u"]
    metric_order.remove(primary)

    def _selection_key(row: Dict[str, Any]) -> Tuple[float, float, float]:
        return (
            float(row[primary]),
            float(row[metric_order[0]]),
            float(row[metric_order[1]]),
        )

    best_row = min(constrained, key=_selection_key)
    best_dir = out_root / "best"
    best_dir.mkdir(parents=True, exist_ok=True)
    _write_json(best_dir / "best_hparams.json", best_row)

    best_precompute = _merge_config(precompute_cfg_base, {"delta_u_tol": best_row["delta_u_tol"]})
    best_precompute_path = best_dir / "precompute_geometry.json"
    _write_json(best_precompute_path, best_precompute)

    best_train = _merge_config(train_cfg_base, {"lambda_eu": best_row["lambda_eu"]})
    best_train_path = best_dir / "train.json"
    _write_json(best_train_path, best_train)

    print("\nBest hyperparams:")
    print(f"  delta_u_tol={best_row['delta_u_tol']}, lambda_eu={best_row['lambda_eu']}")
    print(f"  primary_metric={primary} -> {best_row[primary]}")
    print("Best configs:")
    print(f"  precompute: {best_precompute_path}")
    print(f"  train:      {best_train_path}")


if __name__ == "__main__":
    main()
