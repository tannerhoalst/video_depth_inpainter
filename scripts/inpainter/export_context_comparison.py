#!/usr/bin/env python3
"""Export synchronized comparisons, temporal plots, and a compact experiment table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
from audit_spatial_context import AuditVideoWriter, write_json
from PIL import Image, ImageDraw, ImageFont

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def label(frame: np.ndarray, text: str) -> np.ndarray:
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=16)
    draw.rectangle((0, 0, image.width, 26), fill="black")
    draw.text((5, 4), text, font=font, fill="white")
    return np.asarray(image)


def export_panels(path, videos, fps, width, height, indices, *, playback_fps=None):
    writer = AuditVideoWriter(
        path, width=width * len(videos), height=height, fps=playback_fps or fps
    )
    try:
        for offset, frame in enumerate(indices):
            panels = []
            for name, values in videos:
                image = Image.fromarray(values[offset]).resize(
                    (width, height), Image.Resampling.LANCZOS
                )
                panels.append(label(np.asarray(image), f"{name} | {frame / fps:.2f}s"))
            writer.write(np.concatenate(panels, axis=1))
    finally:
        writer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    metadata = json.loads(args.cache.with_suffix(".json").read_text())
    with np.load(args.cache) as data:
        reference, warped, mask, indices, left = [
            data[k] for k in ("reference", "warped", "mask", "indices", "left")
        ]
    fps = metadata["fps"]
    h, w = reference.shape[1:3]
    runs, videos, metrics = {}, {}, {}
    for path in sorted(args.output.glob("*/run.json")):
        run = json.loads(path.read_text())
        if run["status"] != "complete":
            continue
        if run["cache_sha256"] != metadata["cache_sha256"]:
            raise ValueError("Comparison contains a different conditioning cache.")
        name = path.parent.name
        runs[name] = run
        with np.load(path.parent / "prediction.npz") as data:
            videos[name] = data["right"]
        if (path.parent / "metrics.json").exists():
            metrics[name] = json.loads((path.parent / "metrics.json").read_text())
    native_names = [name for name in ("native320", "native384", "native512") if name in videos]
    if native_names:
        export_panels(
            args.output / "native_comparison.mp4",
            [(name, videos[name]) for name in native_names],
            fps,
            w,
            h,
            indices,
        )
        if int(indices[0]) <= 218 <= int(indices[-1]):
            export_panels(
                args.output / "native_comparison_quarter_speed.mp4",
                [(name, videos[name]) for name in native_names],
                fps,
                w,
                h,
                indices,
                playback_fps=fps / 4,
            )
        for name in native_names:
            writer = AuditVideoWriter(
                args.output / name / "Full_SBS.mp4", width=w * 2, height=h, fps=fps
            )
            try:
                for source, right in zip(left, videos[name], strict=True):
                    writer.write(np.concatenate((source, right), axis=1))
            finally:
                writer.close()
    low_names = [name for name in ("low384_tiled320", "low384_whole384") if name in videos]
    if low_names:
        low_h, low_w = videos[low_names[0]].shape[1:3]
        export_panels(
            args.output / "low_resolution_comparison.mp4",
            [(name, videos[name]) for name in low_names],
            fps,
            low_w,
            low_h,
            indices,
        )
    warp_rgb = (warped.transpose(0, 2, 3, 1).clip(0, 1).astype(np.float32) * 255).astype(np.uint8)
    exact = np.where(mask[..., None], reference, warp_rgb)
    export_panels(
        args.output / "composition_comparison.mp4",
        [("Production full frame", reference), ("Masked-exact diagnostic", exact)],
        fps,
        w,
        h,
        indices,
    )
    if "native320" in videos:
        error = np.abs(videos["native320"][12:-12].astype(float) - reference[12:-12].astype(float))
        reproduction = {"mean_u8_error": float(error.mean()), "max_u8_error": float(error.max())}
    else:
        reproduction = None
    summaries = {}
    for name, run in runs.items():
        summaries[name] = {
            "seconds": run["seconds"],
            "peak_allocated_gib": run["peak_allocated_gib"],
            "peak_reserved_gib": run["peak_reserved_gib"],
            "tiles_per_window": run["layout"]["count"],
            "overlap_disagreement": float(
                np.mean([d["mean_absolute_difference"] for d in run["overlap_disagreement"]])
            ),
            "metrics": metrics.get(name, {}).get("summary"),
        }
    write_json(
        args.output / "comparison.json",
        {"source": metadata, "variants": summaries, "reproduction": reproduction},
    )
    if metrics:
        fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True, constrained_layout=True)
        for name in native_names:
            if name not in metrics:
                continue
            rows = metrics[name]["frames"]
            x = [r["time_seconds"] for r in rows]
            for ax, key in zip(
                axes,
                ("model_edit_change", "foreground_roi_model_edit", "right_holes", "right_border"),
                strict=True,
            ):
                ax.plot(x, [r[key]["mean"] for r in rows], label=name)
                ax.set_ylabel(key.replace("_", " "))
        for ax in axes:
            for frame in metadata["source_window_starts"]:
                if indices[0] <= frame <= indices[-1]:
                    ax.axvline(frame / fps, color="gray", alpha=0.25, linewidth=0.8)
            ax.legend(loc="upper right")
            ax.grid(alpha=0.2)
        axes[-1].set_xlabel("Original source time (s); vertical lines = window starts")
        fig.suptitle(
            "Fixed-flow temporal diagnostics (lower residual is not sufficient for quality)"
        )
        fig.savefig(args.output / "temporal_metrics.png", dpi=150)
        plt.close(fig)
    # Same frame, independently predicted in two adjacent temporal windows.
    for frame in (214, 218):
        offset = frame - int(indices[0])
        if not 0 <= offset < len(indices):
            continue
        for name in native_names:
            paths = sorted((args.output / name).glob(f"window_*_frame_{frame:06d}.png"))
            if len(paths) < 2:
                continue
            panels = [("Warp before model", warp_rgb[offset])]
            panels.extend((p.stem.split("_frame")[0], np.asarray(Image.open(p))) for p in paths)
            panels.append(("Blended right", videos[name][offset]))
            sheet = np.concatenate([label(im, text) for text, im in panels], axis=1)
            Image.fromarray(sheet).save(args.output / f"{name}_window_event_{frame}.jpg")
    print(f"Wrote comparisons to {args.output}")


if __name__ == "__main__":
    main()
