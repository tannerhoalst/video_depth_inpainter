"""Precompute immutable explicit-geometry artifacts for manifest sequences."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from PIL import Image

from geometry_engine import GeometryArtifactStore, GeometryEngineConfig, TemporalGeometryEngine


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--artifact-id", default="geometry-v2")
    return parser.parse_args()


def _load_mapping(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a mapping in {path}.")
    return value


def _rgb_paths(root: Path) -> list[Path]:
    paths = sorted(
        path
        for path in root.iterdir()
        if path.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    if not paths:
        raise FileNotFoundError(f"No RGB frames found in {root}.")
    return paths


def _load_rgb(path: Path) -> torch.Tensor:
    array = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def _load_depth(root: Path, prefix: str, index: int) -> np.ndarray:
    candidates = (
        root / f"{prefix}_depth_{index:06d}.npy",
        root / f"depth_{index:06d}.npy",
        root / f"{index:06d}.npy",
    )
    for path in candidates:
        if path.exists():
            value = np.load(path).astype(np.float32)
            if value.ndim == 3 and value.shape[0] == 1:
                value = value[0]
            if value.ndim != 2:
                raise ValueError(f"Depth must be two-dimensional: {path}")
            return value
    raise FileNotFoundError(f"No depth artifact found for frame {index} under {root}.")


def _intrinsics(entry: dict[str, Any], frame_count: int) -> list[np.ndarray]:
    path = Path(str(entry.get("K_path") or Path(str(entry["rgb_dir"])).parent / "K.npy"))
    value = np.load(path).astype(np.float64)
    if value.shape == (3, 3):
        return [value.copy() for _ in range(frame_count)]
    if value.shape == (frame_count, 3, 3):
        return [item for item in value]
    raise ValueError(f"Intrinsics at {path} must have shape [3,3] or [T,3,3].")


def _save_map(root: Path, prefix: str, name: str, index: int, value: np.ndarray) -> None:
    root.mkdir(parents=True, exist_ok=True)
    np.save(root / f"{prefix}_{name}_{index:06d}.npy", value.astype(np.float32))


def _export_frame_maps(
    root: Path,
    prefix: str,
    frame_count: int,
    height: int,
    width: int,
    pairs: list,
) -> None:
    names = (
        "geometry_reliability_prev",
        "geometry_reliability_next",
        "static_probability_prev",
        "static_probability_next",
        "flow_confidence_prev",
        "flow_confidence_next",
        "dynamic_probability_prev",
        "dynamic_probability_next",
    )
    maps = {name: np.zeros((frame_count, height, width), dtype=np.float32) for name in names}
    for pair in pairs:
        source = pair.source_index
        target = pair.target_index
        forward = pair.source_to_target
        backward = pair.target_to_source
        maps["geometry_reliability_next"][source] = forward.pixel_reliability
        maps["geometry_reliability_prev"][target] = backward.pixel_reliability
        maps["static_probability_next"][source] = forward.static_probability
        maps["static_probability_prev"][target] = backward.static_probability
        maps["flow_confidence_next"][source] = forward.flow_confidence
        maps["flow_confidence_prev"][target] = backward.flow_confidence
        maps["dynamic_probability_next"][source] = forward.dynamic_probability
        maps["dynamic_probability_prev"][target] = backward.dynamic_probability
    for index in range(frame_count):
        for name, values in maps.items():
            _save_map(root, prefix, name, index, values[index])
        _save_map(
            root,
            prefix,
            "flow_confidence",
            index,
            np.maximum(maps["flow_confidence_prev"][index], maps["flow_confidence_next"][index]),
        )
        _save_map(
            root,
            prefix,
            "dynamic_probability",
            index,
            np.maximum(
                maps["dynamic_probability_prev"][index],
                maps["dynamic_probability_next"][index],
            ),
        )


def _process_sequence(
    entry: dict[str, Any],
    config: GeometryEngineConfig,
    *,
    fps: float,
    artifact_id: str,
) -> None:
    rgb_paths = _rgb_paths(Path(str(entry["rgb_dir"])))
    frame_count = len(rgb_paths)
    prefix = str(entry.get("prefix", "mono"))
    depths = [
        _load_depth(Path(str(entry["depthpro_dir"])), prefix, index)
        for index in range(frame_count)
    ]
    intrinsics = _intrinsics(entry, frame_count)
    timestamps = [index / fps for index in range(frame_count)]
    geometry_root = Path(str(entry["geometry_dir"]))
    geometry_root.mkdir(parents=True, exist_ok=True)
    if entry.get("mc_dir"):
        map_root = Path(str(entry["mc_dir"]))
    elif entry.get("confidence_dir"):
        map_root = Path(str(entry["confidence_dir"])) / "mc"
    else:
        map_root = geometry_root / "maps"
    store = GeometryArtifactStore(geometry_root / "pairs")
    boundaries = sorted(
        {0, frame_count, *(int(value) for value in entry.get("shot_boundaries", []))}
    )
    pairs = []
    trajectories: list[np.ndarray] = []
    engine = TemporalGeometryEngine(config)
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        if stop <= start:
            continue
        shot = engine.estimate_shot(
            [_load_rgb(path) for path in rgb_paths[start:stop]],
            depths[start:stop],
            intrinsics[start:stop],
            timestamps[start:stop],
        )
        trajectories.append(shot.camera_from_world)
        for pair in shot.pair_geometry:
            global_pair = replace(
                pair,
                source_index=pair.source_index + start,
                target_index=pair.target_index + start,
                metadata={
                    **pair.metadata,
                    "shot_start": start,
                    "shot_stop": stop,
                    "timestamp_source": timestamps[pair.source_index + start],
                    "timestamp_target": timestamps[pair.target_index + start],
                },
            )
            store.write_pair(global_pair, artifact_id=artifact_id)
            pairs.append(global_pair)
    np.savez_compressed(
        geometry_root / "shot_trajectories.npz",
        **{f"shot_{index:04d}": value for index, value in enumerate(trajectories)},
    )
    height, width = depths[0].shape
    _export_frame_maps(map_root, prefix, frame_count, height, width, pairs)


def main() -> None:
    args = parse_args()
    if args.fps <= 0:
        raise SystemExit("--fps must be positive.")
    config = GeometryEngineConfig.from_mapping(_load_mapping(args.config))
    payload = json.loads(args.manifest.read_text(encoding="utf-8"))
    sequences = payload.get("sequences")
    if not isinstance(sequences, list) or not sequences:
        raise ValueError("Manifest must contain a non-empty 'sequences' list.")
    for entry in sequences:
        if not isinstance(entry, dict):
            raise ValueError("Each manifest sequence must be a mapping.")
        _process_sequence(entry, config, fps=float(args.fps), artifact_id=args.artifact_id)


if __name__ == "__main__":
    main()
