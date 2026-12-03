"""Fit five-frame smoothers on TartanAir using simulator matches to score predictions."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch
from temporal_depth.checkpoint import load_stabilizer_checkpoint
from temporal_depth.dataset import (
    TemporalWindowDataset,
    TemporalWindowDatasetConfig,
    collate_temporal_windows,
)
from temporal_depth.evaluation import (
    _MetricAccumulator,
    _TemporalRecord,
    _TemporalScores,
    same_pixel_depth_average,
)
from temporal_depth.manifest import (
    TrainingManifest,
    load_prepared_camera,
    load_training_manifest_snapshot,
)
from temporal_depth.model import TemporalDepthStabilizer
from temporal_depth.prior import _depth_boundary_mask
from temporal_depth.rigid_flow import rigid_correspondence
from torch.utils.data import DataLoader
from tqdm import tqdm

DECAYS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
RGB_BANDWIDTHS = (0.03, 0.06, 0.12, 0.24, 0.48)
FIXED = {f"decay_{d:g}": (d, None) for d in DECAYS}
RGB = {f"rgb_{s:g}": (1.0, s) for s in RGB_BANDWIDTHS}
TEMPORAL = "motion_compensated_temporal_gradient_mae"
SPATIAL = ("metric_log_mae", "boundary_gradient_mae")
MAX_REGRESSION = 0.01


@torch.inference_mode()
def score(
    manifest: TrainingManifest,
    split: str,
    config: TemporalWindowDatasetConfig,
    filters: dict[str, tuple[float, float | None]],
    device: str,
    *,
    validation_camera_root: Path | None = None,
    checkpoints: dict[str, TemporalDepthStabilizer] | None = None,
) -> dict:
    dataset = TemporalWindowDataset(manifest, split, config)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_temporal_windows)
    checkpoints = checkpoints or {}
    names = ("raw", *filters, *checkpoints)
    use_rgb = any(bandwidth is not None for _, bandwidth in filters.values())
    spatial = {
        name: _MetricAccumulator(config.minimum_depth_m, config.maximum_depth_m) for name in names
    }
    temporal = _TemporalScores(len(names))
    cameras = {}
    if validation_camera_root is not None:
        if split != "validation" or config.crop_height is not None:
            raise ValueError("The independent camera audit requires full validation frames.")
        cameras = {
            entry.sequence_id: load_prepared_camera(entry, validation_camera_root)
            for entry in manifest.entries(split)
        }
    geometry_scores = _TemporalScores(len(names))
    edge_error = torch.zeros(len(names), dtype=torch.float64, device=device)
    edge_pixels = 0
    target = config.window_size // 2
    for batch in tqdm(loader, desc=split, unit="window"):
        depths = batch.model.raw_depth_m.to(device)
        valid = batch.model.raw_depth_valid.to(device)
        gt = batch.ground_truth_depth_m[:, target].to(device)
        mask = valid[:, target] & batch.ground_truth_valid[:, target].to(device)
        predictions = [depths[:, target]]
        color_distance = None
        if use_rgb:
            rgb = batch.model.rgb.to(device)
            color_distance = (rgb - rgb[:, target : target + 1]).abs().mean(dim=2)
        for decay, bandwidth in filters.values():
            weights = None
            if bandwidth is not None and color_distance is not None:
                weights = torch.exp(-color_distance / bandwidth)
            prediction = same_pixel_depth_average(
                depths, valid, target, decay=decay, neighbor_weights=weights
            )
            predictions.append(prediction.clamp(config.minimum_depth_m, config.maximum_depth_m))
        if checkpoints:
            model_inputs = batch.to(device).model
            for model in checkpoints.values():
                output = model(model_inputs)
                if (mask & ~output.valid).any():
                    raise ValueError("Checkpoint marked a scored input pixel invalid.")
                predictions.append(output.depth_m)
        for name, prediction in zip(names, predictions, strict=True):
            spatial[name].add(prediction, gt, mask)
        # Inverse depth is proportional to horizontal stereo disparity for a fixed camera.
        # Report foreground/background edge quality separately from the train selection metric.
        edges = (
            _depth_boundary_mask(-gt.clamp_min(1e-6).log(), mask, threshold=0.05, dilation_px=1)
            & mask
        )
        edge_pixels += int(edges.sum())
        gt_inverse = gt[edges].reciprocal()
        for i, prediction in enumerate(predictions):
            edge_error[i] += (
                (prediction[edges].reciprocal() - gt_inverse).abs().sum(dtype=torch.float64)
            )
        # The filters receive no matches. The existing checkpoints receive ordinary RAFT inputs.
        seq = batch.sequence_ids[0]
        index = int(batch.target_frame_indices[0])
        record = _TemporalRecord.from_batch([*predictions, gt], mask, batch, 0, target)
        temporal.add(seq, index, record)
        if cameras:
            depth = batch.ground_truth_depth_m[0]
            if tuple(depth.shape[-2:]) != cameras[seq].image_size:
                raise ValueError("Validation frame size differs from its camera calibration.")
            flow, confidence, visible = rigid_correspondence(
                depth[target], depth[target + 1], cameras[seq], index, index + 1
            )
            geometry_scores.add(
                seq,
                index,
                replace(
                    record,
                    flow_to_next=flow,
                    confidence_to_next=confidence,
                    correspondence_to_next=visible,
                ),
            )
    methods = {
        name: {**spatial[name].result(), TEMPORAL: value}
        for name, value in zip(names, temporal.result(), strict=True)
    }
    for name, total in zip(names, edge_error.tolist(), strict=True):
        methods[name]["edge_inverse_depth_mae_per_m"] = total / edge_pixels if edge_pixels else None
    if cameras:
        for name, value in zip(names, geometry_scores.result(), strict=True):
            methods[name]["geometry_temporal_mae"] = value
    return {"windows": len(dataset), "edge_pixels": edge_pixels, "methods": methods}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--raft-trained-checkpoint", type=Path)
    parser.add_argument("--geometry-trained-checkpoint", type=Path)
    parser.add_argument(
        "--prepared-root",
        type=Path,
        required=True,
        help="Prepared TartanAir sequences for independent validation scoring.",
    )
    args = parser.parse_args()
    manifest, digest = load_training_manifest_snapshot(args.manifest)
    if not all(e.training_camera is not None for e in manifest.entries("train")):
        parser.error("All training sequences must have simulator cameras in the manifest.")
    filters = {**FIXED, **RGB}
    fit = score(
        manifest,
        "train",
        TemporalWindowDatasetConfig(crop_height=256, crop_width=384),
        filters,
        args.device,
    )
    methods = fit["methods"]
    eligible = [
        name
        for name, values in methods.items()
        if all(values[m] <= methods["raw"][m] + MAX_REGRESSION for m in SPATIAL)
    ]
    selected = {
        family: min(
            (name for name in candidates if name in eligible),
            key=lambda name: methods[name][TEMPORAL],
        )
        for family, candidates in {
            "temporal_decay": ("raw", *FIXED),
            "rgb_weighting": ("raw", "decay_1", *RGB),
        }.items()
    }
    # Keep the published EMA as a control even if it misses a training guardrail.
    validation_names = {"decay_1", *selected.values()}
    checkpoints = {}
    digests = {}
    for name, path in (
        ("raft_trained", args.raft_trained_checkpoint),
        ("geometry_trained", args.geometry_trained_checkpoint),
    ):
        if path is not None:
            checkpoints[name], metadata = load_stabilizer_checkpoint(path, device=args.device)
            digests[name] = metadata.sha256
    validation = score(
        manifest,
        "validation",
        TemporalWindowDatasetConfig(),
        {name: params for name, params in filters.items() if name in validation_names},
        args.device,
        validation_camera_root=args.prepared_root,
        checkpoints=checkpoints,
    )
    report = {
        "manifest_sha256": digest,
        "window_size": 5,
        "fit_crop_hw": [256, 384],
        "train_correspondence": "simulator geometry",
        "validation_scoring": ["cached RAFT", "simulator geometry"],
        "validation_checkpoint_inputs": "cached RAFT",
        "checkpoint_sha256": digests,
        "max_absolute_regression_vs_raw": MAX_REGRESSION,
        "filters": {k: {"decay": d, "rgb_bandwidth": s} for k, (d, s) in filters.items()},
        "train": fit,
        "eligible_on_train": eligible,
        "selected_on_train": selected,
        "full_frame_validation": validation,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Selected {selected} on train. Full-frame validation results written to {args.output}")


if __name__ == "__main__":
    main()
