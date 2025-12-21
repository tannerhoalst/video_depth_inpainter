"""Evaluate ConfidenceNet metrics (AUSE, calibration, VR proxy)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from confidence.dataset_confidence import ConfidenceDataset, ConfidenceDatasetConfig
from confidence.data.multi_sampler import MultiSequenceConfidenceDataset, SequenceMeta
from confidence.network.confidence_net import ConfidenceNet, ConfidenceNetConfig
from confidence.utils.conf_calibration import apply_calibration
from confidence.utils.conf_metrics import ause, brier_score, ece_soft, sparsification_curve
from confidence.utils.runtime_gating import compute_c_final


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate ConfidenceNet metrics.")
    p.add_argument("--ckpt", type=Path, required=True, help="Checkpoint to evaluate.")
    p.add_argument("--manifest", type=Path, help="Manifest for multi-sequence evaluation.")
    p.add_argument("--rgb-dir", type=Path)
    p.add_argument("--depthpro-dir", type=Path)
    p.add_argument("--labels-dir", type=Path)
    p.add_argument("--invdepth-dir", type=Path)
    p.add_argument("--mgt-dir", type=Path)
    p.add_argument("--mcovis-dir", type=Path)
    p.add_argument("--intrinsics-npy", type=Path)
    p.add_argument("--fx", type=float)
    p.add_argument("--fy", type=float)
    p.add_argument("--cx", type=float)
    p.add_argument("--cy", type=float)
    p.add_argument("--baseline", type=float)
    p.add_argument("--rho-scale", type=float, default=2.0)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--device", default="cuda")
    p.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="fp32")
    p.add_argument("--calibration", type=Path, help="Optional calibration JSON to apply.")
    p.add_argument("--c-final-threshold", type=float, default=0.5)
    p.add_argument("--max-pixels", type=int, help="Limit total pixels for curve metrics.")
    p.add_argument("--out", type=Path, help="Write metrics JSON to this path.")
    p.add_argument("--curves-out", type=Path, help="Optional NPZ output for curves.")
    p.add_argument("--plot-dir", type=Path, help="Write reliability and sparsification plots here.")
    p.add_argument("--plot-bins", type=int, default=15)
    p.add_argument("--hist-bins", type=int, default=50, help="Histogram bins for c_final.")
    p.add_argument("--log-interval", type=int, default=50, help="Print progress every N batches.")
    return p.parse_args()


def _load_manifest_sequences(path: Path) -> List[dict]:
    data = json.loads(path.read_text())
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and "sequences" in data and isinstance(data["sequences"], list):
        return data["sequences"]
    raise ValueError("Manifest must be a list of sequences or a dict with a 'sequences' list.")


def _validate_single_dataset_args(args: argparse.Namespace) -> None:
    missing = []
    for name in ("rgb_dir", "depthpro_dir", "labels_dir", "baseline"):
        if getattr(args, name) is None:
            missing.append("--" + name.replace("_", "-"))
    if missing:
        raise SystemExit(
            "Missing required args for single-dataset eval: "
            + ", ".join(missing)
            + " (or provide --manifest)."
        )


def _create_dataset(args: argparse.Namespace) -> ConfidenceDataset:
    _validate_single_dataset_args(args)
    intrinsics = None
    if args.intrinsics_npy is None:
        intrinsics = (args.fx, args.fy, args.cx, args.cy)
    cfg = ConfidenceDatasetConfig(
        rgb_dir=args.rgb_dir,
        depthpro_dir=args.depthpro_dir,
        labels_dir=args.labels_dir,
        baseline=args.baseline,
        intrinsics=intrinsics,
        intrinsics_path=args.intrinsics_npy,
        invdepth_dir=args.invdepth_dir,
        mgt_dir=args.mgt_dir,
        mcovis_dir=args.mcovis_dir,
        rho_scale=args.rho_scale,
        include_rgb_seq=True,
        include_inv_seq=True,
    )
    return ConfidenceDataset(cfg)


def _create_multi_dataset(args: argparse.Namespace) -> MultiSequenceConfidenceDataset:
    sequences = _load_manifest_sequences(args.manifest)
    wrapped: List[Tuple[ConfidenceDataset, SequenceMeta]] = []
    for s in sequences:
        dataset_key = str(s.get("dataset", "dataset"))
        sequence_key = str(s.get("name") or s.get("env") or s.get("sequence") or "seq")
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
            prefix=str(s.get("prefix", "left")),
            rho_scale=float(s.get("rho_scale", args.rho_scale)),
            include_rgb_seq=True,
            include_inv_seq=True,
        )
        wrapped.append((ConfidenceDataset(cfg), SequenceMeta(dataset_key=dataset_key, sequence_key=sequence_key)))
    return MultiSequenceConfidenceDataset(wrapped)


def _maybe_sample_indices(mask_flat: np.ndarray, remaining: Optional[int]) -> np.ndarray:
    idx = np.flatnonzero(mask_flat)
    if idx.size == 0:
        return idx
    if remaining is None or idx.size <= remaining:
        return idx
    choice = np.random.choice(idx, size=remaining, replace=False)
    return choice


def _require_matplotlib():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # noqa: WPS433
        return plt
    except Exception as exc:  # noqa: BLE001
        raise SystemExit("matplotlib is required for --plot-dir") from exc


def _plot_reliability(stats: List[Dict[str, float]], out_path: Path, title: str, num_bins: int) -> None:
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


def _plot_histogram(edges: np.ndarray, counts: np.ndarray, out_path: Path, title: str) -> None:
    plt = _require_matplotlib()
    fig = plt.figure(figsize=(4.5, 4.0))
    ax = fig.add_subplot(1, 1, 1)
    widths = edges[1:] - edges[:-1]
    centers = edges[:-1] + 0.5 * widths
    total = counts.sum()
    values = counts / total if total > 0 else counts
    ax.bar(centers, values, width=widths, align="center", edgecolor="black", linewidth=0.5)
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("c_final")
    ax.set_ylabel("Fraction of pixels" if total > 0 else "Count")
    ax.set_title(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    dtype_map = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
    amp_dtype = dtype_map[args.precision]

    if args.manifest:
        dataset = _create_multi_dataset(args)
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    else:
        dataset = _create_dataset(args)
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    try:
        total_batches = len(loader)
    except TypeError:
        total_batches = None

    with torch.serialization.safe_globals([ConfidenceNetConfig]):
        ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = ConfidenceNet(ConfidenceNetConfig(in_channels=10)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    calib = None
    if args.calibration:
        calib = json.loads(args.calibration.read_text())

    pred_depth_list: List[np.ndarray] = []
    tgt_depth_list: List[np.ndarray] = []
    pred_stereo_list: List[np.ndarray] = []
    tgt_stereo_list: List[np.ndarray] = []
    pred_covis_list: List[np.ndarray] = []
    tgt_covis_list: List[np.ndarray] = []
    pred_eu_list: List[np.ndarray] = []
    tgt_eu_list: List[np.ndarray] = []
    erho_list: List[np.ndarray] = []
    unc_depth_list: List[np.ndarray] = []

    total_pixels = 0
    max_pixels = int(args.max_pixels) if args.max_pixels else None
    hist_edges = None
    hist_counts = None
    if args.hist_bins > 0:
        hist_edges = np.linspace(0.0, 1.0, args.hist_bins + 1)
        hist_counts = np.zeros(args.hist_bins, dtype=np.int64)

    warp_count = 0
    total_count = 0
    eu_warp_sum = 0.0
    eu_nowarp_sum = 0.0
    eu_warp_count = 0
    eu_nowarp_count = 0
    covis_warp_sum = 0.0
    covis_warp_count = 0

    with torch.inference_mode():
        for batch_idx, batch in enumerate(loader):
            batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
            feats = batch["features"]
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=args.precision != "fp32"):
                outputs = model(feats)
            outputs = apply_calibration(outputs, calib)

            c_depth = outputs["c_depth"].squeeze(1)
            c_stereo = outputs["c_stereo"].squeeze(1)
            c_covis = outputs["c_covis"].squeeze(1)
            e_u = outputs["e_u"].squeeze(1)
            c_final = compute_c_final(c_depth, c_stereo, c_covis)

            m_gt = batch["m_gt"].squeeze(1) if batch["m_gt"].dim() == 4 else batch["m_gt"]
            mask = (m_gt > 0.5).detach().cpu().numpy()

            labels_c_depth = batch["labels_c_depth"].squeeze(1) if batch["labels_c_depth"].dim() == 4 else batch["labels_c_depth"]
            labels_c_stereo = batch["labels_c_stereo"].squeeze(1) if batch["labels_c_stereo"].dim() == 4 else batch["labels_c_stereo"]
            labels_c_covis = batch["labels_c_covis"].squeeze(1) if batch["labels_c_covis"].dim() == 4 else batch["labels_c_covis"]
            labels_eu = batch["labels_e_u"].squeeze(1) if batch["labels_e_u"].dim() == 4 else batch["labels_e_u"]

            # VR proxy gating stats
            c_final_np = c_final.detach().cpu().numpy()
            e_u_np = e_u.detach().cpu().numpy()
            covis_np = labels_c_covis.detach().cpu().numpy()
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

            # Curve metrics sampling
            if max_pixels is None or total_pixels < max_pixels:
                remaining = None if max_pixels is None else max(0, max_pixels - total_pixels)
                mask_flat = mask.reshape(-1)
                idx = _maybe_sample_indices(mask_flat, remaining)
                if idx.size > 0:
                    total_pixels += int(idx.size)
                    cd = c_depth.detach().cpu().numpy().reshape(-1)[idx]
                    cs = c_stereo.detach().cpu().numpy().reshape(-1)[idx]
                    cc = c_covis.detach().cpu().numpy().reshape(-1)[idx]
                    eu = e_u_np.reshape(-1)[idx]
                    tcd = labels_c_depth.detach().cpu().numpy().reshape(-1)[idx]
                    tcs = labels_c_stereo.detach().cpu().numpy().reshape(-1)[idx]
                    tcc = labels_c_covis.detach().cpu().numpy().reshape(-1)[idx]
                    teu = labels_eu.detach().cpu().numpy().reshape(-1)[idx]

                    K = batch["K"].detach().cpu().numpy()
                    baseline = batch["baseline"].detach().cpu().numpy()
                    fx = K[:, 0, 0].reshape(-1, 1, 1)
                    fx = np.broadcast_to(fx, c_depth.shape)
                    fx_flat = fx.reshape(-1)[idx]
                    B_flat = np.broadcast_to(baseline.reshape(-1, 1, 1), c_depth.shape).reshape(-1)[idx]
                    erho = teu / (fx_flat * B_flat + 1e-8)

                    pred_depth_list.append(cd)
                    tgt_depth_list.append(tcd)
                    pred_stereo_list.append(cs)
                    tgt_stereo_list.append(tcs)
                    pred_covis_list.append(cc)
                    tgt_covis_list.append(tcc)
                    pred_eu_list.append(eu)
                    tgt_eu_list.append(teu)
                    erho_list.append(erho)
                    unc_depth_list.append(1.0 - cd)

            if args.log_interval > 0 and (batch_idx % args.log_interval == 0):
                batch_cur = batch_idx + 1
                batch_total = f"/{total_batches}" if total_batches is not None else ""
                if max_pixels is not None:
                    pixel_msg = f" pixels {total_pixels}/{max_pixels}"
                else:
                    pixel_msg = f" pixels {total_pixels}"
                print(f"eval batch {batch_cur}{batch_total}{pixel_msg}")

    preds_depth = np.concatenate(pred_depth_list) if pred_depth_list else np.array([])
    tgts_depth = np.concatenate(tgt_depth_list) if tgt_depth_list else np.array([])
    preds_stereo = np.concatenate(pred_stereo_list) if pred_stereo_list else np.array([])
    tgts_stereo = np.concatenate(tgt_stereo_list) if tgt_stereo_list else np.array([])
    preds_covis = np.concatenate(pred_covis_list) if pred_covis_list else np.array([])
    tgts_covis = np.concatenate(tgt_covis_list) if tgt_covis_list else np.array([])
    preds_eu = np.concatenate(pred_eu_list) if pred_eu_list else np.array([])
    tgts_eu = np.concatenate(tgt_eu_list) if tgt_eu_list else np.array([])
    erho = np.concatenate(erho_list) if erho_list else np.array([])
    unc_depth = np.concatenate(unc_depth_list) if unc_depth_list else np.array([])

    mask_flat = np.ones_like(preds_depth, dtype=bool)

    metrics: Dict[str, object] = {}
    ece_stats: Dict[str, List[Dict[str, float]]] = {}
    if preds_depth.size > 0:
        ece_depth, stats_depth = ece_soft(preds_depth, tgts_depth, mask_flat, num_bins=args.plot_bins)
        ece_stereo, stats_stereo = ece_soft(preds_stereo, tgts_stereo, mask_flat, num_bins=args.plot_bins)
        ece_covis, stats_covis = ece_soft(preds_covis, tgts_covis, mask_flat, num_bins=args.plot_bins)
        metrics["ece"] = {
            "c_depth": ece_depth,
            "c_stereo": ece_stereo,
            "c_covis": ece_covis,
        }
        ece_stats = {
            "c_depth": stats_depth,
            "c_stereo": stats_stereo,
            "c_covis": stats_covis,
        }
        metrics["brier"] = {
            "c_depth": brier_score(preds_depth, tgts_depth, mask_flat),
            "c_stereo": brier_score(preds_stereo, tgts_stereo, mask_flat),
            "c_covis": brier_score(preds_covis, tgts_covis, mask_flat),
        }
        metrics["ause"] = {
            "E_rho": ause(erho, unc_depth, mask_flat),
            "E_u": ause(tgts_eu, preds_eu, mask_flat),
        }

    if total_count > 0:
        metrics["vr_proxy"] = {
            "c_final_threshold": float(args.c_final_threshold),
            "warp_fraction": float(warp_count) / float(total_count),
            "mean_eu_warp": float(eu_warp_sum / max(1, eu_warp_count)),
            "mean_eu_nowarp": float(eu_nowarp_sum / max(1, eu_nowarp_count)),
            "mean_covis_in_warp": float(covis_warp_sum / max(1, covis_warp_count)),
        }

    if preds_depth.size > 0 and (args.curves_out or args.plot_dir):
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
            _plot_sparsification(fracs_erho, curve_erho, oracle_erho, plot_dir / "sparsification_erho.png", "E_rho")
            _plot_sparsification(fracs_eu, curve_eu, oracle_eu, plot_dir / "sparsification_eu.png", "E_u")

    if args.plot_dir and ece_stats:
        plot_dir = args.plot_dir
        _plot_reliability(ece_stats["c_depth"], plot_dir / "reliability_c_depth.png", "c_depth", args.plot_bins)
        _plot_reliability(ece_stats["c_stereo"], plot_dir / "reliability_c_stereo.png", "c_stereo", args.plot_bins)
        _plot_reliability(ece_stats["c_covis"], plot_dir / "reliability_c_covis.png", "c_covis", args.plot_bins)

    if args.plot_dir and hist_counts is not None and hist_counts.sum() > 0:
        plot_dir = args.plot_dir
        _plot_histogram(hist_edges, hist_counts, plot_dir / "hist_c_final.png", "c_final")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(metrics, indent=2))

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
