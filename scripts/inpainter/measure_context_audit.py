#!/usr/bin/env python3
"""Motion-compensated, stage-local diagnostics using fixed reference flow.

Flow is estimated once on source left and existing production right. Every right
variant uses that same flow and forward/backward validity, without photometric
rejection that could silently exclude flicker. This is a diagnostic, not ground
truth: source motion/lighting and flow errors can still contribute to residuals.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from audit_spatial_context import sha256, write_json
from temporal_depth.correspondence import sample_with_flow
from temporal_depth.flow_provider import FrozenBidirectionalRAFT
from torch.nn import functional as F


def resized_rgb(value: np.ndarray, shape: tuple[int, int]) -> torch.Tensor:
    rgb = torch.from_numpy(value).permute(0, 3, 1, 2).float() / 255
    return F.interpolate(rgb, size=shape, mode="bilinear", align_corners=False, antialias=True)


def masked_stats(value: torch.Tensor, mask: torch.Tensor) -> dict:
    selected = value[mask]
    if selected.numel() == 0:
        return {"mean": None, "p95": None, "count": 0}
    return {
        "mean": float(selected.mean()),
        "p95": float(torch.quantile(selected, 0.95)),
        "count": selected.numel(),
    }


def seam_masks(flow: torch.Tensor, layout: dict, native_shape: tuple[int, int]):
    """Return boundary bands and trajectories crossing true tile edges (not a fixed stride)."""
    height, width = flow.shape[-2:]
    y, x = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    band = torch.zeros((height, width), dtype=torch.bool)
    crossing = torch.zeros_like(band)
    for axis, coordinate, length, native_length, starts in (
        (0, x, width, native_shape[1], layout["x_starts"]),
        (1, y, height, native_shape[0], layout["y_starts"]),
    ):
        for edge in {p for s in starts for p in (s, s + layout["tile"]) if 0 < p < native_length}:
            position = edge * length / native_length
            band |= (coordinate - position).abs() <= 4
            crossing |= (coordinate < position) != (coordinate + flow[axis] < position)
    return band, crossing


def pair_maps(current, previous, flow, valid):
    sampled, inside = sample_with_flow(previous, flow)
    return (current - sampled).abs().mean(0), valid & inside


def compute_flow(args, metadata, left, right, shape):
    flow_path = args.cache.with_suffix(".flow.npz")
    identity = {
        "cache_sha256": metadata["cache_sha256"],
        "shape": list(shape),
        "weights": "C_T_SKHT_V2",
        "validity": "cycle<=1.5px and in-bounds",
    }
    identity_path = flow_path.with_suffix(".json")
    if flow_path.exists() and identity_path.exists():
        if json.loads(identity_path.read_text()) == identity:
            with np.load(flow_path) as data:
                return {k: data[k] for k in data.files}
        raise ValueError("Flow cache identity differs; use a new conditioning cache path.")
    model = FrozenBidirectionalRAFT().cuda()
    output = {}
    for label, frames in (("left", left), ("right", right)):
        flows, masks = [], []
        for index in range(1, len(frames)):
            with torch.inference_mode():
                evidence = model(frames[index : index + 1].cuda(), frames[index - 1 : index].cuda())
            evidence = evidence.target_to_neighbor
            flows.append(evidence.flow_target_to_neighbor[0].cpu().numpy())
            masks.append((evidence.in_bounds & (evidence.cycle_error_px <= 1.5))[0].cpu().numpy())
            if index % 10 == 0:
                print(f"{label} fixed reference flow {index}/{len(frames) - 1}", flush=True)
        output[f"{label}_flow"] = np.stack(flows)
        output[f"{label}_valid"] = np.stack(masks)
    np.savez_compressed(flow_path, **output)
    write_json(identity_path, identity)
    return output


def weighted_summary(rows: list[dict], name: str) -> dict:
    metrics = [row[name] for row in rows if name in row and row[name]["count"]]
    count = sum(m["count"] for m in metrics)
    return {
        "mean": sum(m["mean"] * m["count"] for m in metrics) / count if count else None,
        "count": count,
        "pairs": len(metrics),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    metadata = json.loads(args.cache.with_suffix(".json").read_text())
    if sha256(args.cache) != metadata["cache_sha256"]:
        raise ValueError("Conditioning cache identity mismatch.")
    with np.load(args.cache) as cache:
        data = {k: cache[k] for k in cache.files}
    height, width = data["left"].shape[1:3]
    shape = (
        round(height / max(height, width) * 480 / 8) * 8,
        round(width / max(height, width) * 480 / 8) * 8,
    )
    left, reference = [resized_rgb(data[k], shape) for k in ("left", "reference")]
    flow = compute_flow(args, metadata, left, reference, shape)
    variant = None
    if args.variant:
        variant = json.loads((args.variant / "run.json").read_text())
        if variant["cache_sha256"] != metadata["cache_sha256"] or variant["status"] != "complete":
            raise ValueError("Variant must be completed with the same conditioning.")
        with np.load(args.variant / "prediction.npz") as predictions:
            right = resized_rgb(predictions["right"], shape)
    else:
        right = reference
    warped = F.interpolate(
        torch.from_numpy(data["warped"]).float(),
        size=shape,
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )
    depth = F.interpolate(
        torch.from_numpy(data["depth"])[:, None], size=shape, mode="bilinear", align_corners=False
    )[:, 0].clamp_min(0.001)
    masks = F.adaptive_max_pool2d(torch.from_numpy(data["mask"]).float()[:, None], shape)[:, 0] > 0
    baseline = metadata["baseline_m"]
    fx = torch.from_numpy(data["K"][:, 0, 0]) * shape[1] / width
    disparity = fx[:, None, None] * baseline / depth
    border = torch.zeros(shape, dtype=torch.bool)
    border[:, -max(1, round(shape[1] * 0.05)) :] = True
    rows = []
    error_maps = []
    for offset in range(1, len(right)):
        fl, fr = [torch.from_numpy(flow[f"{eye}_flow"][offset - 1]) for eye in ("left", "right")]
        vl, vr = [torch.from_numpy(flow[f"{eye}_valid"][offset - 1]) for eye in ("left", "right")]
        le, vl = pair_maps(left[offset], left[offset - 1], fl, vl)
        re, vr = pair_maps(right[offset], right[offset - 1], fr, vr)
        we, _ = pair_maps(warped[offset], warped[offset - 1], fr, vr)
        previous_mask, _ = sample_with_flow(masks[offset - 1][None].float(), fr, mode="nearest")
        previous_mask = previous_mask[0] > 0.5
        trusted = vr & ~masks[offset] & ~previous_mask
        holes = vr & masks[offset] & previous_mask
        flip = (masks[offset] != previous_mask).float()
        previous_log, _ = sample_with_flow(depth[offset - 1].log()[None], fl)
        de = (depth[offset].log() - previous_log[0]).abs()
        previous_disp, _ = sample_with_flow(disparity[offset - 1][None], fl)
        dd = (disparity[offset] - previous_disp[0]).abs()
        edit = right[offset] - warped[offset]
        previous_edit, _ = sample_with_flow(right[offset - 1] - warped[offset - 1], fr)
        edit_change = (edit - previous_edit).abs().mean(0)
        band, crossing = seam_masks(fr, metadata["source_tile_layout"], (height, width))
        frame = int(data["indices"][offset])
        near_window = any(
            abs(frame - s) <= 1 or abs(frame - (s + 25)) <= 1
            for s in metadata["source_window_starts"]
        )
        row = {
            "frame": frame,
            "time_seconds": frame / metadata["fps"],
            "interior": 12 <= offset < len(right) - 12,
            "near_window_edge": near_window,
            "left_valid_fraction": float(vl.float().mean()),
            "right_valid_fraction": float(vr.float().mean()),
            "left_rgb": masked_stats(le, vl),
            "depth_log": masked_stats(de, vl),
            "disparity_px": masked_stats(dd, vl),
            "mask_flip": masked_stats(flip, vr),
            "warp_trusted": masked_stats(we, trusted),
            "right_trusted": masked_stats(re, trusted),
            "right_holes": masked_stats(re, holes & ~border),
            "right_border": masked_stats(re, holes & border),
            "model_edit_change": masked_stats(edit_change, trusted),
            "model_edit_seam": masked_stats(edit_change, trusted & band),
            "model_edit_away": masked_stats(edit_change, trusted & ~band),
            "model_edit_crossing": masked_stats(edit_change, trusted & crossing),
            "model_edit_near_noncrossing": masked_stats(edit_change, trusted & band & ~crossing),
            "source_supported_change": masked_stats(edit.abs().mean(0), ~masks[offset]),
        }
        # Fixed inspection boxes, not segmentation labels. They include natural motion.
        for region_name, (x0, y0, x1, y1) in {
            "foreground_roi": (0.14, 0.27, 0.82, 0.58),
            "background_roi": (0.83, 0.58, 0.97, 0.90),
        }.items():
            region = torch.zeros(shape, dtype=torch.bool)
            region[
                round(y0 * shape[0]) : round(y1 * shape[0]),
                round(x0 * shape[1]) : round(x1 * shape[1]),
            ] = True
            row[f"{region_name}_warp"] = masked_stats(we, trusted & region)
            row[f"{region_name}_right"] = masked_stats(re, trusted & region)
            row[f"{region_name}_model_edit"] = masked_stats(edit_change, trusted & region)
        gradient = (right[offset, :, :, 1:] - right[offset, :, :, :-1]).abs().mean(0)
        row["right_gradient"] = masked_stats(gradient, torch.ones_like(gradient, dtype=torch.bool))
        rows.append(row)
        error_maps.append(torch.where(trusted, edit_change, 0).numpy().astype(np.float16))
    interior = [row for row in rows if row["interior"]]
    metric_names = [key for key, value in rows[0].items() if isinstance(value, dict)]
    summary = {name: weighted_summary(interior, name) for name in metric_names}
    for near in (True, False):
        selected = [r for r in interior if r["near_window_edge"] == near]
        summary[f"model_edit_window_{'near' if near else 'away'}"] = weighted_summary(
            selected, "model_edit_change"
        )
    result = {
        "source": metadata,
        "variant": variant,
        "analysis_shape": shape,
        "flow_policy": "fixed production flow; FB cycle <=1.5px; no photometric rejection",
        "units": "RGB [0,1], natural-log depth, disparity in analysis-resolution pixels",
        "limitations": [
            "Flow is estimated, not ground truth; validity can miss disocclusions.",
            "Reduced-resolution comparisons confound detail unless paired at same scale.",
            "Boundary associations are descriptive, not causal.",
            "Seam/crossing regions use the original 320-pixel layout for all variants.",
            "Only interior frames, excluding 12 frames at each clip edge, are aggregated.",
        ],
        "summary": summary,
        "frames": rows,
    }
    write_json(args.output, result)
    np.savez_compressed(args.output.with_suffix(".maps.npz"), model_edit=np.stack(error_maps))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
