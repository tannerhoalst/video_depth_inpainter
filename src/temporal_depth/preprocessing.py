"""Resumable, identity-checked raw-depth and flow corpus preprocessing."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol
from zipfile import BadZipFile

import torch
from PIL import Image
from torch import Tensor

from .artifacts import (
    ArtifactMetadata,
    load_tensor_artifact,
    validate_raw_depth_grid,
    write_tensor_artifact,
)
from .contracts import ProviderIdentity
from .dataset import load_rgb_frame
from .manifest import SequenceManifestEntry

CORPUS_INDEX_SCHEMA_VERSION = "temporal-depth-corpus-index-v1"
ProgressCallback = Callable[[str], None]


class MetricDepthProvider(Protocol):
    def __call__(
        self,
        rgb: Tensor,
        *,
        focal_length_px: float | None = None,
    ) -> Tensor: ...


def normalize_single_depth_map(
    depth: Tensor,
    expected_shape: tuple[int, int],
) -> Tensor:
    """Normalize a single-image provider output without changing its spatial resolution."""

    if depth.ndim < 2 or tuple(depth.shape[-2:]) != expected_shape:
        raise ValueError(
            "Metric-depth provider output has incompatible spatial dimensions: "
            f"expected {expected_shape}, got {tuple(depth.shape)}."
        )
    leading_elements = depth.numel() // (expected_shape[0] * expected_shape[1])
    if leading_elements != 1:
        raise ValueError(
            "Metric-depth provider must return exactly one map per requested frame: "
            f"got {tuple(depth.shape)}."
        )
    return depth.reshape(expected_shape)


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(payload, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _metadata(
    *,
    kind: str,
    entry: SequenceManifestEntry,
    shot_id: str,
    frame_index: int,
    provider: ProviderIdentity,
    target_rgb_sha256: str,
    neighbor_rgb_sha256: str | None = None,
) -> ArtifactMetadata:
    return ArtifactMetadata(
        kind=kind,
        sequence_id=entry.sequence_id,
        shot_id=shot_id,
        frame_index=frame_index,
        provider_name=provider.name,
        provider_version=provider.version,
        provider_checkpoint_sha256=provider.checkpoint_sha256,
        provider_config_sha256=provider.config_sha256,
        target_rgb_sha256=target_rgb_sha256,
        neighbor_rgb_sha256=neighbor_rgb_sha256,
    )


def _rgb_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:
        return image.height, image.width


def _compatible_depth(
    path: Path, metadata: ArtifactMetadata, source: Path, focal_length_px: float | None
) -> bool:
    if not path.is_file():
        return False
    try:
        artifact = load_tensor_artifact(path, expected_kind="raw-depth")
        validate_raw_depth_grid(artifact.tensors, _rgb_size(source))
    except (OSError, EOFError, BadZipFile, KeyError, TypeError, ValueError):
        return False
    if artifact.metadata != metadata:
        return False
    stored = artifact.tensors.get("focal_length_px")
    if focal_length_px is None:
        return stored is None
    return (
        stored is not None and stored.numel() == 1 and abs(stored.item() - focal_length_px) <= 1e-4
    )


def precompute_depth_sequence(
    entry: SequenceManifestEntry,
    provider: MetricDepthProvider,
    provider_identity: ProviderIdentity,
    *,
    device: torch.device | str,
    focal_length_px: float | None = None,
    resume: bool = True,
    progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    if focal_length_px is not None and focal_length_px <= 0:
        raise ValueError("focal_length_px must be positive when provided.")
    entry.verify_sources(rgb_only=True)
    root = Path(entry.root)
    output_dir = root / entry.depthpro_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    computed = 0
    reused = 0
    for frame_index, relative_path in enumerate(entry.rgb_files):
        shot_id, _, _ = entry.shot_for_frame(frame_index)
        output_path = output_dir / f"{frame_index:06d}.npz"
        metadata = _metadata(
            kind="raw-depth",
            entry=entry,
            shot_id=shot_id,
            frame_index=frame_index,
            provider=provider_identity,
            target_rgb_sha256=entry.rgb_sha256[frame_index],
        )
        if resume and _compatible_depth(
            output_path, metadata, root / relative_path, focal_length_px
        ):
            reused += 1
            if progress is not None:
                progress("reused")
            continue
        rgb = load_rgb_frame(root / relative_path).unsqueeze(0).to(device)
        with torch.inference_mode():
            depth = (
                provider(rgb)
                if focal_length_px is None
                else provider(rgb, focal_length_px=focal_length_px)
            )
        depth = normalize_single_depth_map(depth, tuple(rgb.shape[-2:]))
        depth = depth.detach().float().cpu()
        valid = torch.isfinite(depth) & (depth > 0)
        depth = torch.where(valid, depth, torch.zeros_like(depth))
        tensors = {"depth_m": depth, "valid": valid}
        if focal_length_px is not None:
            tensors["focal_length_px"] = torch.tensor(
                focal_length_px,
                dtype=torch.float32,
            )
        write_tensor_artifact(
            output_path,
            metadata=metadata,
            tensors=tensors,
        )
        computed += 1
        if progress is not None:
            progress("computed")
    report = {
        "schema_version": CORPUS_INDEX_SCHEMA_VERSION,
        "kind": "raw-depth",
        "sequence_id": entry.sequence_id,
        "frame_count": entry.frame_count,
        "focal_length_px": focal_length_px,
        "provider": asdict(provider_identity),
        "computed": computed,
        "reused": reused,
        "complete": computed + reused == entry.frame_count,
    }
    _atomic_json(output_dir / "index.json", report)
    return report
