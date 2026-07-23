"""Precompute immutable explicit-geometry artifacts for manifest sequences."""

from __future__ import annotations

import argparse
import fcntl
import json
import sys
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
import yaml
from geometry_engine.chunking import iter_geometry_chunks
from geometry_engine.pose_graph import initialize_trajectory
from PIL import Image
from tqdm import tqdm

from geometry_engine import (
    DirectionalGeometry,
    GeometryArtifactStore,
    GeometryDiagnostics,
    GeometryEngineConfig,
    GeometryStatus,
    PairGeometry,
    TemporalGeometryEngine,
    detect_shot_boundaries,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--artifact-id", default="geometry-v2")
    parser.add_argument("--max-sequences", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument(
        "--chunk-frames",
        type=int,
        default=128,
        help="Maximum frames retained by one bundle-adjusted geometry chunk.",
    )
    parser.add_argument(
        "--chunk-context",
        type=int,
        default=8,
        help="Neighboring frames solved around each retained chunk core.",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--export-dense-maps",
        action="store_true",
        help="Compatibility export; pair artifacts are the scalable canonical representation.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable sequence, shot-scan, and geometry-pair progress bars.",
    )
    return parser.parse_args()


def _geometry_root(entry: dict[str, Any]) -> Path:
    return Path(str(entry.get("geometry_dir") or Path(str(entry["rgb_dir"])).parent / "geometry"))


def _sequence_name(entry: dict[str, Any]) -> str:
    name = entry.get("name")
    if name is not None and str(name):
        return str(name)
    return Path(str(entry["rgb_dir"])).parent.name


def _progress_layout() -> dict[str, Any]:
    """Keep redirected bars narrow enough not to wrap into terminal scrollback."""
    is_terminal = sys.stderr.isatty()
    return {
        "dynamic_ncols": is_terminal,
        "ncols": None if is_terminal else 100,
    }


@contextmanager
def _artifact_lock(entry: dict[str, Any], artifact_id: str) -> Iterator[None]:
    """Prevent concurrent writers from racing immutable pair artifacts."""
    root = _geometry_root(entry)
    root.mkdir(parents=True, exist_ok=True)
    path = root / f".{artifact_id}.lock"
    with path.open("a+", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                f"Geometry artifact {artifact_id!r} is already being written under {root}."
            ) from exc
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _load_mapping(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a mapping in {path}.")
    return value


def _rgb_paths(root: Path) -> list[Path]:
    paths = sorted(
        path for path in root.iterdir() if path.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    if not paths:
        raise FileNotFoundError(f"No RGB frames found in {root}.")
    return paths


def _load_rgb(path: Path) -> torch.Tensor:
    array = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def _load_rgb_thumbnail(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        image = image.convert("RGB")
        image.thumbnail((96, 96), Image.Resampling.BILINEAR)
        return np.asarray(image, dtype=np.uint8)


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
        matrices = [value.copy() for _ in range(frame_count)]
    elif value.shape == (frame_count, 3, 3):
        matrices = [item.copy() for item in value]
    else:
        raise ValueError(f"Intrinsics at {path} must have shape [3,3] or [T,3,3].")
    focal_series_path = entry.get("focal_series_path")
    if focal_series_path is None:
        return matrices
    focals = np.load(Path(str(focal_series_path))).astype(np.float64).reshape(-1)
    if focals.shape != (frame_count,) or np.any(~np.isfinite(focals)) or np.any(focals <= 0):
        raise ValueError("focal_series_path must contain T finite positive focal lengths.")
    for matrix, focal in zip(matrices, focals):
        ratio = float(focal / matrix[0, 0])
        matrix[0, 0] = focal
        matrix[1, 1] *= ratio
    return matrices


def _save_map(root: Path, prefix: str, name: str, index: int, value: np.ndarray) -> None:
    root.mkdir(parents=True, exist_ok=True)
    np.save(root / f"{prefix}_{name}_{index:06d}.npy", value.astype(np.float32))


def _shot_boundary_pair(
    source_index: int,
    target_index: int,
    height: int,
    width: int,
    *,
    elapsed_seconds: float,
) -> PairGeometry:
    zero = np.zeros((height, width), dtype=np.float32)
    invalid = np.zeros((height, width), dtype=bool)
    direction = DirectionalGeometry(
        observed_flow=np.zeros((height, width, 2), dtype=np.float32),
        valid=invalid,
        flow_confidence=zero,
        flow_fb_error=zero,
        static_probability=zero,
        dynamic_probability=zero,
        rigid_inlier=invalid,
        rigid_reprojection_error=np.full((height, width), 1e6, dtype=np.float32),
        pixel_reliability=zero,
    )
    return PairGeometry(
        source_index=source_index,
        target_index=target_index,
        transform_target_from_source=np.eye(4, dtype=np.float64),
        transform_valid=False,
        status=GeometryStatus.SHOT_BOUNDARY,
        pair_reliability=0.0,
        source_to_target=direction,
        target_to_source=direction,
        diagnostics=GeometryDiagnostics(message="Detected shot boundary; temporal edge disabled."),
        metadata={"elapsed_seconds": elapsed_seconds, "shot_boundary": True},
    )


def _export_frame_maps(
    root: Path,
    prefix: str,
    frame_count: int,
    height: int,
    width: int,
    pairs: list,
) -> None:
    by_source = {pair.source_index: pair for pair in pairs}
    by_target = {pair.target_index: pair for pair in pairs}
    zero = np.zeros((height, width), dtype=np.float32)
    y, x = np.mgrid[:height, :width]

    def values(direction: Any | None) -> tuple[np.ndarray, ...]:
        if direction is None:
            motion = np.stack((x, y, zero), axis=-1).astype(np.float32)
            return zero, zero, zero, zero, motion
        valid = np.asarray(direction.valid, dtype=np.float32)
        flow = np.asarray(direction.observed_flow, dtype=np.float32)
        motion = np.stack((x + flow[..., 0], y + flow[..., 1], valid), axis=-1)
        return (
            np.asarray(direction.pixel_reliability, dtype=np.float32),
            np.asarray(direction.static_probability, dtype=np.float32),
            np.asarray(direction.flow_confidence, dtype=np.float32),
            np.asarray(direction.dynamic_probability, dtype=np.float32),
            motion.astype(np.float32),
        )

    for index in range(frame_count):
        previous_pair = by_target.get(index)
        next_pair = by_source.get(index)
        previous = values(previous_pair.target_to_source if previous_pair is not None else None)
        following = values(next_pair.source_to_target if next_pair is not None else None)
        for suffix, content in (("prev", previous), ("next", following)):
            reliability, static, flow_confidence, dynamic, motion = content
            _save_map(root, prefix, f"geometry_reliability_{suffix}", index, reliability)
            _save_map(root, prefix, f"static_probability_{suffix}", index, static)
            _save_map(root, prefix, f"flow_confidence_{suffix}", index, flow_confidence)
            _save_map(root, prefix, f"dynamic_probability_{suffix}", index, dynamic)
            _save_map(root, prefix, f"M_{suffix}", index, motion)
        _save_map(root, prefix, "flow_confidence", index, np.maximum(previous[2], following[2]))
        _save_map(root, prefix, "dynamic_probability", index, np.maximum(previous[3], following[3]))


def _process_sequence(
    entry: dict[str, Any],
    config: GeometryEngineConfig,
    *,
    fps: float,
    artifact_id: str,
    max_frames: int,
    chunk_frames: int,
    chunk_context: int,
    resume: bool,
    export_dense_maps: bool,
    show_progress: bool,
) -> None:
    rgb_paths = _rgb_paths(Path(str(entry["rgb_dir"])))
    if max_frames > 0:
        rgb_paths = rgb_paths[:max_frames]
    frame_count = len(rgb_paths)
    sequence_name = _sequence_name(entry)
    prefix = str(entry.get("prefix", "mono"))
    depth_root = Path(str(entry["depthpro_dir"]))
    first_depth = _load_depth(depth_root, prefix, 0)
    intrinsics = _intrinsics(entry, frame_count)
    timestamps = [index / fps for index in range(frame_count)]
    geometry_root = _geometry_root(entry)
    geometry_root.mkdir(parents=True, exist_ok=True)
    map_root = geometry_root / "maps"
    store = GeometryArtifactStore(geometry_root / "pairs")
    declared_boundaries = entry.get("shot_boundaries")
    if declared_boundaries is None:
        thumbnails = [
            _load_rgb_thumbnail(path)
            for path in tqdm(
                rgb_paths,
                desc=f"{sequence_name}: shot scan",
                unit="frame",
                position=1,
                leave=False,
                mininterval=1.0,
                disable=not show_progress,
                **_progress_layout(),
            )
        ]
        boundaries_tuple, boundary_diagnostics = detect_shot_boundaries(
            thumbnails,
            intrinsics,
            timestamps,
            config.shot_detection,
        )
        boundaries = list(boundaries_tuple)
        boundary_source = "detected"
    else:
        boundaries = sorted({0, frame_count, *(int(value) for value in declared_boundaries)})
        boundary_diagnostics = ()
        boundary_source = "manifest"
    if boundaries[0] != 0 or boundaries[-1] != frame_count:
        raise ValueError("Shot boundaries must lie in the half-open frame interval [0,T].")
    if any(value < 0 or value > frame_count for value in boundaries):
        raise ValueError("Shot boundaries must lie in the half-open frame interval [0,T].")
    boundary_payload = {
        "schema": "geometry-shot-boundaries/v1",
        "source": boundary_source,
        "boundaries": boundaries,
        "events": [
            {
                "frame_index": item.frame_index,
                "reason": item.reason,
                "score": item.score,
            }
            for item in boundary_diagnostics
        ],
    }
    (geometry_root / f"shot_boundaries_{artifact_id}.json").write_text(
        json.dumps(boundary_payload, indent=2) + "\n", encoding="utf-8"
    )
    pairs: list[PairGeometry] = []
    trajectories: list[np.ndarray] = []
    engine: TemporalGeometryEngine | None = None
    shot_chunks = [
        (
            start,
            stop,
            tuple(
                iter_geometry_chunks(
                    start,
                    stop,
                    chunk_frames=chunk_frames,
                    context=chunk_context,
                )
            ),
        )
        for start, stop in zip(boundaries[:-1], boundaries[1:])
        if stop > start
    ]
    chunk_total = sum(len(chunks) for _, _, chunks in shot_chunks)
    chunk_index = 0
    cached_pairs = 0
    computed_pairs = 0
    height, width = first_depth.shape
    with (
        tqdm(
            total=max(0, frame_count - 1),
            desc=f"{sequence_name}: geometry",
            unit="pair",
            position=1,
            leave=False,
            smoothing=0.05,
            mininterval=1.0,
            disable=not show_progress,
            **_progress_layout(),
        ) as progress,
        tqdm(
            total=0,
            desc="Chunk work",
            unit="item",
            position=2,
            leave=False,
            smoothing=0.05,
            mininterval=1.0,
            disable=not show_progress,
            **_progress_layout(),
        ) as detail,
    ):
        detail_phase: str | None = None

        def report_detail(phase: str, completed: int, total: int) -> None:
            nonlocal detail_phase
            phase_name = f"Chunk {chunk_index}/{chunk_total}: {phase}"
            if phase_name != detail_phase:
                detail.reset(total=total)
                detail.set_description(phase_name, refresh=True)
                detail_phase = phase_name
            elif detail.total != total:
                detail.total = total
            if completed < detail.n:
                detail.reset(total=total)
            detail.update(completed - detail.n)

        for start, stop, chunks in shot_chunks:
            relative: dict[tuple[int, int], np.ndarray] = {}
            for chunk in chunks:
                chunk_index += 1
                core_start = chunk.core_start
                core_stop = chunk.core_stop
                context_start = chunk.context_start
                context_stop = chunk.context_stop
                paths = [
                    (
                        store.root / f"{source:06d}_{source + 1:06d}_{artifact_id}.npz",
                        store.root / f"{source:06d}_{source + 1:06d}_{artifact_id}.json",
                    )
                    for source in range(core_start, core_stop)
                ]
                for arrays_path, metadata_path in paths:
                    if arrays_path.exists() != metadata_path.exists():
                        raise RuntimeError(
                            "Incomplete immutable geometry pair; remove or repair the orphaned "
                            f"artifact before resuming: {arrays_path.with_suffix('')}"
                        )
                chunk_is_cached = resume and all(
                    arrays_path.exists() and metadata_path.exists()
                    for arrays_path, metadata_path in paths
                )
                progress.set_postfix(
                    chunk=f"{chunk_index}/{chunk_total}",
                    frames=f"{context_start}:{context_stop}",
                    mode="resume" if chunk_is_cached else "compute",
                    refresh=True,
                )
                if chunk_is_cached:
                    for source, (arrays_path, metadata_path) in zip(
                        range(core_start, core_stop), paths
                    ):
                        if export_dense_maps:
                            stored = store.read_pair(arrays_path, metadata_path)
                            pairs.append(stored)
                            transform_valid = stored.transform_valid
                            transform = stored.transform_target_from_source
                        else:
                            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                            with np.load(arrays_path, allow_pickle=False) as archive:
                                transform = archive["transform_target_from_source"]
                            transform_valid = bool(metadata["transform_valid"])
                        if transform_valid:
                            relative[(source - start, source + 1 - start)] = transform
                    cached_pairs += len(paths)
                    progress.update(len(paths))
                    continue

                if engine is None:
                    report_detail("initialize RAFT", 0, 1)
                    engine = TemporalGeometryEngine(config)
                    report_detail("initialize RAFT", 1, 1)
                context_count = context_stop - context_start
                rgb_frames = []
                report_detail("load RGB", 0, context_count)
                for loaded, path in enumerate(rgb_paths[context_start:context_stop], start=1):
                    rgb_frames.append(_load_rgb(path))
                    report_detail("load RGB", loaded, context_count)
                depths = []
                report_detail("load depth", 0, context_count)
                for loaded, index in enumerate(range(context_start, context_stop), start=1):
                    depths.append(_load_depth(depth_root, prefix, index))
                    report_detail("load depth", loaded, context_count)
                shot = engine.estimate_shot(
                    rgb_frames,
                    depths,
                    intrinsics[context_start:context_stop],
                    timestamps[context_start:context_stop],
                    progress=report_detail,
                )
                report_detail("write artifacts", 0, len(shot.pair_geometry))
                for pair_index, pair in enumerate(shot.pair_geometry, start=1):
                    source = pair.source_index + context_start
                    if not core_start <= source < core_stop:
                        report_detail("write artifacts", pair_index, len(shot.pair_geometry))
                        continue
                    global_pair = replace(
                        pair,
                        source_index=source,
                        target_index=pair.target_index + context_start,
                        metadata={
                            **pair.metadata,
                            "shot_start": start,
                            "shot_stop": stop,
                            "chunk_context_start": context_start,
                            "chunk_context_stop": context_stop,
                            "timestamp_source": timestamps[source],
                            "timestamp_target": timestamps[pair.target_index + context_start],
                        },
                    )
                    stem = (
                        f"{global_pair.source_index:06d}_"
                        f"{global_pair.target_index:06d}_{artifact_id}"
                    )
                    arrays_path = store.root / f"{stem}.npz"
                    metadata_path = store.root / f"{stem}.json"
                    if not (resume and arrays_path.exists() and metadata_path.exists()):
                        store.write_pair(global_pair, artifact_id=artifact_id)
                    if global_pair.transform_valid:
                        relative[(source - start, source + 1 - start)] = (
                            global_pair.transform_target_from_source
                        )
                    if export_dense_maps:
                        pairs.append(global_pair)
                    report_detail("write artifacts", pair_index, len(shot.pair_geometry))
                computed_pairs += len(paths)
                progress.update(len(paths))
            trajectories.append(initialize_trajectory(stop - start, relative))
        for boundary in boundaries[1:-1]:
            pair = _shot_boundary_pair(
                boundary - 1,
                boundary,
                height,
                width,
                elapsed_seconds=timestamps[boundary] - timestamps[boundary - 1],
            )
            stem = f"{pair.source_index:06d}_{pair.target_index:06d}_{artifact_id}"
            arrays_path = store.root / f"{stem}.npz"
            metadata_path = store.root / f"{stem}.json"
            boundary_is_cached = resume and arrays_path.exists() and metadata_path.exists()
            if not boundary_is_cached:
                store.write_pair(pair, artifact_id=artifact_id)
                computed_pairs += 1
            else:
                cached_pairs += 1
            pairs.append(pair)
            progress.update(1)
        progress.set_postfix(
            chunks=chunk_total,
            cached=cached_pairs,
            computed=computed_pairs,
            refresh=True,
        )
    np.savez_compressed(
        geometry_root / "shot_trajectories.npz",
        **{f"shot_{index:04d}": value for index, value in enumerate(trajectories)},
    )
    if export_dense_maps:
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
    if args.max_sequences < 0 or args.max_frames < 0:
        raise SystemExit("--max-sequences and --max-frames must be non-negative.")
    if args.chunk_frames < 2 or args.chunk_context < 0:
        raise SystemExit("--chunk-frames must be at least 2 and --chunk-context non-negative.")
    if args.chunk_frames <= 2 * args.chunk_context + 1:
        raise SystemExit("--chunk-frames must exceed 2 * --chunk-context + 1.")
    selected = sequences[: args.max_sequences] if args.max_sequences > 0 else sequences
    with tqdm(
        selected,
        desc="Geometry sequences",
        unit="seq",
        position=0,
        leave=True,
        mininterval=1.0,
        disable=bool(args.no_progress),
        **_progress_layout(),
    ) as sequence_progress:
        for entry in sequence_progress:
            if not isinstance(entry, dict):
                raise ValueError("Each manifest sequence must be a mapping.")
            sequence_progress.set_postfix_str(_sequence_name(entry), refresh=True)
            with _artifact_lock(entry, args.artifact_id):
                _process_sequence(
                    entry,
                    config,
                    fps=float(args.fps),
                    artifact_id=args.artifact_id,
                    max_frames=int(args.max_frames),
                    chunk_frames=int(args.chunk_frames),
                    chunk_context=int(args.chunk_context),
                    resume=bool(args.resume),
                    export_dense_maps=bool(args.export_dense_maps),
                    show_progress=not bool(args.no_progress),
                )


if __name__ == "__main__":
    main()
