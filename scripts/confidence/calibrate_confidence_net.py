"""Fit post-hoc calibration for ConfidenceNet outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from confidence.dataset_confidence import ConfidenceDataset, ConfidenceDatasetConfig
from confidence.data.multi_sampler import MultiSequenceConfidenceDataset, SequenceMeta
from confidence.network.confidence_net import ConfidenceNet, ConfidenceNetConfig
from confidence.utils.conf_calibration import fit_linear_scale, fit_temperature, logits_from_probs


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Calibrate ConfidenceNet outputs on a validation set.")
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--manifest", type=Path, help="Manifest for multi-sequence calibration.")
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
    p.add_argument("--max-pixels", type=int, help="Limit total pixels used for fitting.")
    p.add_argument("--out", type=Path, required=True, help="Output JSON calibration file.")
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
            "Missing required args for single-dataset calibration: "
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


def _maybe_sample_indices(mask_flat: np.ndarray, remaining: int | None) -> np.ndarray:
    idx = np.flatnonzero(mask_flat)
    if idx.size == 0:
        return idx
    if remaining is None or idx.size <= remaining:
        return idx
    return np.random.choice(idx, size=remaining, replace=False)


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

    with torch.serialization.safe_globals([ConfidenceNetConfig]):
        ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = ConfidenceNet(ConfidenceNetConfig(in_channels=10)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    pred_depth_list: List[np.ndarray] = []
    tgt_depth_list: List[np.ndarray] = []
    pred_stereo_list: List[np.ndarray] = []
    tgt_stereo_list: List[np.ndarray] = []
    pred_covis_list: List[np.ndarray] = []
    tgt_covis_list: List[np.ndarray] = []
    pred_eu_list: List[np.ndarray] = []
    tgt_eu_list: List[np.ndarray] = []

    total_pixels = 0
    max_pixels = int(args.max_pixels) if args.max_pixels else None

    with torch.inference_mode():
        for batch in loader:
            batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
            feats = batch["features"]
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=args.precision != "fp32"):
                outputs = model(feats)

            c_depth = outputs["c_depth"].squeeze(1)
            c_stereo = outputs["c_stereo"].squeeze(1)
            c_covis = outputs["c_covis"].squeeze(1)
            e_u = outputs["e_u"].squeeze(1)

            m_gt = batch["m_gt"].squeeze(1) if batch["m_gt"].dim() == 4 else batch["m_gt"]
            mask = (m_gt > 0.5).detach().cpu().numpy().reshape(-1)

            remaining = None if max_pixels is None else max(0, max_pixels - total_pixels)
            idx = _maybe_sample_indices(mask, remaining)
            if idx.size == 0:
                continue
            total_pixels += int(idx.size)

            pred_depth_list.append(c_depth.detach().cpu().numpy().reshape(-1)[idx])
            tgt_depth_list.append(batch["labels_c_depth"].detach().cpu().numpy().reshape(-1)[idx])
            pred_stereo_list.append(c_stereo.detach().cpu().numpy().reshape(-1)[idx])
            tgt_stereo_list.append(batch["labels_c_stereo"].detach().cpu().numpy().reshape(-1)[idx])
            pred_covis_list.append(c_covis.detach().cpu().numpy().reshape(-1)[idx])
            tgt_covis_list.append(batch["labels_c_covis"].detach().cpu().numpy().reshape(-1)[idx])
            pred_eu_list.append(e_u.detach().cpu().numpy().reshape(-1)[idx])
            tgt_eu_list.append(batch["labels_e_u"].detach().cpu().numpy().reshape(-1)[idx])

            if max_pixels is not None and total_pixels >= max_pixels:
                break

    preds_depth = np.concatenate(pred_depth_list) if pred_depth_list else np.array([])
    tgts_depth = np.concatenate(tgt_depth_list) if tgt_depth_list else np.array([])
    preds_stereo = np.concatenate(pred_stereo_list) if pred_stereo_list else np.array([])
    tgts_stereo = np.concatenate(tgt_stereo_list) if tgt_stereo_list else np.array([])
    preds_covis = np.concatenate(pred_covis_list) if pred_covis_list else np.array([])
    tgts_covis = np.concatenate(tgt_covis_list) if tgt_covis_list else np.array([])
    preds_eu = np.concatenate(pred_eu_list) if pred_eu_list else np.array([])
    tgts_eu = np.concatenate(tgt_eu_list) if tgt_eu_list else np.array([])

    if preds_depth.size == 0:
        raise SystemExit("No valid pixels found for calibration.")

    device_cal = torch.device("cpu")
    t_depth = fit_temperature(
        logits_from_probs(torch.from_numpy(preds_depth).to(device_cal)),
        torch.from_numpy(tgts_depth).to(device_cal),
    )
    t_stereo = fit_temperature(
        logits_from_probs(torch.from_numpy(preds_stereo).to(device_cal)),
        torch.from_numpy(tgts_stereo).to(device_cal),
    )
    t_covis = fit_temperature(
        logits_from_probs(torch.from_numpy(preds_covis).to(device_cal)),
        torch.from_numpy(tgts_covis).to(device_cal),
    )

    eu_scale, eu_bias = fit_linear_scale(preds_eu, tgts_eu)

    calib = {
        "temperature": {"c_depth": t_depth, "c_stereo": t_stereo, "c_covis": t_covis},
        "eu_scale": eu_scale,
        "eu_bias": eu_bias,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(calib, indent=2))
    print(json.dumps(calib, indent=2))


if __name__ == "__main__":
    main()
