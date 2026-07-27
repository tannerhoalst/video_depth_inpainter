"""Resumable, identity-checked raw-depth and flow corpus preprocessing."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol

import torch
from torch import Tensor
from torch.nn import functional as F

from .artifacts import (
    CORRESPONDENCE_PAIR_KIND,
    ArtifactMetadata,
    load_tensor_artifact,
    write_tensor_artifact,
)
from .contracts import ProviderIdentity
from .correspondence import resize_flow
from .dataset import load_rgb_frame
from .flow_provider import BidirectionalFlowEvidence, DirectionalFlowEvidence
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


class FlowEvidenceProvider(Protocol):
    def __call__(
        self,
        target: Tensor,
        neighbor: Tensor,
        *,
        same_shot: bool = True,
    ) -> BidirectionalFlowEvidence: ...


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


def _compatible(
    path: Path,
    *,
    kind: str,
    provider: ProviderIdentity,
    entry: SequenceManifestEntry,
    shot_id: str,
    frame_index: int,
    target_rgb_sha256: str,
    neighbor_frame_index: int | None = None,
    neighbor_rgb_sha256: str | None = None,
) -> bool:
    if not path.is_file():
        return False
    try:
        artifact = load_tensor_artifact(path, expected_kind=kind)
    except (OSError, KeyError, TypeError, ValueError):
        return False
    metadata = artifact.metadata
    metadata_matches = (
        metadata.sequence_id == entry.sequence_id
        and metadata.shot_id == shot_id
        and metadata.frame_index == frame_index
        and metadata.provider_name == provider.name
        and metadata.provider_version == provider.version
        and metadata.provider_checkpoint_sha256 == provider.checkpoint_sha256
        and metadata.provider_config_sha256 == provider.config_sha256
        and metadata.target_rgb_sha256 == target_rgb_sha256
        and metadata.neighbor_rgb_sha256 == neighbor_rgb_sha256
    )
    if not metadata_matches:
        return False
    if neighbor_frame_index is None:
        return True
    stored_neighbor = artifact.tensors.get("neighbor_frame_index")
    return (
        stored_neighbor is not None
        and stored_neighbor.numel() == 1
        and int(stored_neighbor) == neighbor_frame_index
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
    root = Path(entry.root)
    output_dir = root / entry.depthpro_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    computed = 0
    reused = 0
    for frame_index, relative_path in enumerate(entry.rgb_files):
        shot_id, _, _ = entry.shot_for_frame(frame_index)
        output_path = output_dir / f"{frame_index:06d}.npz"
        if resume and _compatible(
            output_path,
            kind="raw-depth",
            provider=provider_identity,
            entry=entry,
            shot_id=shot_id,
            frame_index=frame_index,
            target_rgb_sha256=entry.rgb_sha256[frame_index],
        ):
            artifact = load_tensor_artifact(output_path, expected_kind="raw-depth")
            stored_focal = artifact.tensors.get("focal_length_px")
            focal_matches = (
                focal_length_px is None
                and stored_focal is None
                or focal_length_px is not None
                and stored_focal is not None
                and stored_focal.numel() == 1
                and abs(float(stored_focal.item()) - focal_length_px) <= 1e-4
            )
            if focal_matches:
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
            metadata=_metadata(
                kind="raw-depth",
                entry=entry,
                shot_id=shot_id,
                frame_index=frame_index,
                provider=provider_identity,
                target_rgb_sha256=entry.rgb_sha256[frame_index],
            ),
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


def _storage_size(
    full_size: tuple[int, int],
    storage_downsample: int,
) -> tuple[int, int]:
    height, width = full_size
    return (
        max(1, (height + storage_downsample - 1) // storage_downsample),
        max(1, (width + storage_downsample - 1) // storage_downsample),
    )


def _compact_direction(
    evidence: DirectionalFlowEvidence,
    *,
    storage_size: tuple[int, int],
) -> tuple[Tensor, Tensor, Tensor]:
    flow = resize_flow(
        evidence.flow_target_to_neighbor.float(),
        storage_size,
    )[0].to(dtype=torch.float16, device="cpu")
    confidence = F.interpolate(
        evidence.confidence.unsqueeze(1).float(),
        size=storage_size,
        mode="area",
    )[0, 0].clamp_(0, 1).to(dtype=torch.float16, device="cpu")
    invalid = F.adaptive_max_pool2d(
        (~evidence.valid).unsqueeze(1).float(),
        output_size=storage_size,
    )
    valid = (invalid[0, 0] == 0).cpu()
    return flow, confidence, valid


def _write_pair(
    path: Path,
    *,
    entry: SequenceManifestEntry,
    shot_id: str,
    low_index: int,
    high_index: int,
    provider: ProviderIdentity,
    evidence: BidirectionalFlowEvidence,
    full_size: tuple[int, int],
    storage_downsample: int,
) -> None:
    storage_size = _storage_size(full_size, storage_downsample)
    low_to_high = _compact_direction(
        evidence.target_to_neighbor,
        storage_size=storage_size,
    )
    high_to_low = _compact_direction(
        evidence.neighbor_to_target,
        storage_size=storage_size,
    )
    write_tensor_artifact(
        path,
        metadata=_metadata(
            kind=CORRESPONDENCE_PAIR_KIND,
            entry=entry,
            shot_id=shot_id,
            frame_index=low_index,
            provider=provider,
            target_rgb_sha256=entry.rgb_sha256[low_index],
            neighbor_rgb_sha256=entry.rgb_sha256[high_index],
        ),
        tensors={
            "low_frame_index": torch.tensor(low_index, dtype=torch.int64),
            "high_frame_index": torch.tensor(high_index, dtype=torch.int64),
            "full_height": torch.tensor(full_size[0], dtype=torch.int64),
            "full_width": torch.tensor(full_size[1], dtype=torch.int64),
            "storage_downsample": torch.tensor(storage_downsample, dtype=torch.int64),
            "flow_low_to_high": low_to_high[0],
            "confidence_low_to_high": low_to_high[1],
            "valid_low_to_high": low_to_high[2],
            "flow_high_to_low": high_to_low[0],
            "confidence_high_to_low": high_to_low[1],
            "valid_high_to_low": high_to_low[2],
        },
    )


def _compatible_pair(
    path: Path,
    *,
    provider: ProviderIdentity,
    entry: SequenceManifestEntry,
    shot_id: str,
    low_index: int,
    high_index: int,
    storage_downsample: int,
) -> bool:
    if not path.is_file():
        return False
    try:
        artifact = load_tensor_artifact(
            path,
            expected_kind=CORRESPONDENCE_PAIR_KIND,
        )
    except (OSError, KeyError, TypeError, ValueError):
        return False
    metadata = artifact.metadata
    if (
        metadata.sequence_id != entry.sequence_id
        or metadata.shot_id != shot_id
        or metadata.frame_index != low_index
        or metadata.provider_name != provider.name
        or metadata.provider_version != provider.version
        or metadata.provider_checkpoint_sha256 != provider.checkpoint_sha256
        or metadata.provider_config_sha256 != provider.config_sha256
        or metadata.target_rgb_sha256 != entry.rgb_sha256[low_index]
        or metadata.neighbor_rgb_sha256 != entry.rgb_sha256[high_index]
    ):
        return False
    expected_scalars = {
        "low_frame_index": low_index,
        "high_frame_index": high_index,
        "storage_downsample": storage_downsample,
    }
    for name, expected in expected_scalars.items():
        tensor = artifact.tensors.get(name)
        if tensor is None or tensor.numel() != 1 or int(tensor.item()) != expected:
            return False
    full_height = artifact.tensors.get("full_height")
    full_width = artifact.tensors.get("full_width")
    if (
        full_height is None
        or full_width is None
        or full_height.numel() != 1
        or full_width.numel() != 1
    ):
        return False
    full_size = (int(full_height.item()), int(full_width.item()))
    if min(full_size) < 1:
        return False
    storage_size = _storage_size(full_size, storage_downsample)
    expected_tensors = {
        "flow_low_to_high": (torch.float16, (2, *storage_size)),
        "confidence_low_to_high": (torch.float16, storage_size),
        "valid_low_to_high": (torch.bool, storage_size),
        "flow_high_to_low": (torch.float16, (2, *storage_size)),
        "confidence_high_to_low": (torch.float16, storage_size),
        "valid_high_to_low": (torch.bool, storage_size),
    }
    return all(
        (tensor := artifact.tensors.get(name)) is not None
        and tensor.dtype == dtype
        and tuple(tensor.shape) == shape
        for name, (dtype, shape) in expected_tensors.items()
    )


def precompute_flow_sequence(
    entry: SequenceManifestEntry,
    provider: FlowEvidenceProvider,
    provider_identity: ProviderIdentity,
    *,
    device: torch.device | str,
    radius: int = 2,
    storage_downsample: int = 4,
    resume: bool = True,
    progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    if radius < 1:
        raise ValueError("radius must be positive.")
    if storage_downsample < 1:
        raise ValueError("storage_downsample must be positive.")
    root = Path(entry.root)
    output_dir = root / entry.correspondence_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    computed_pairs = 0
    reused_pairs = 0
    required_pairs = 0
    for start, stop in zip(
        entry.shot_boundaries[:-1],
        entry.shot_boundaries[1:],
        strict=True,
    ):
        shot_id, _, _ = entry.shot_for_frame(start)
        for low in range(start, stop):
            for high in range(low + 1, min(stop, low + radius + 1)):
                required_pairs += 1
                pair_path = output_dir / f"{low:06d}_{high:06d}.npz"
                if resume and _compatible_pair(
                    pair_path,
                    provider=provider_identity,
                    entry=entry,
                    shot_id=shot_id,
                    low_index=low,
                    high_index=high,
                    storage_downsample=storage_downsample,
                ):
                    reused_pairs += 1
                    if progress is not None:
                        progress("reused")
                    continue
                low_rgb = load_rgb_frame(root / entry.rgb_files[low]).unsqueeze(0).to(device)
                high_rgb = load_rgb_frame(root / entry.rgb_files[high]).unsqueeze(0).to(device)
                with torch.inference_mode():
                    evidence = provider(low_rgb, high_rgb, same_shot=True)
                if low_rgb.shape[-2:] != high_rgb.shape[-2:]:
                    raise ValueError("Correspondence frame resolutions must match.")
                _write_pair(
                    pair_path,
                    entry=entry,
                    shot_id=shot_id,
                    low_index=low,
                    high_index=high,
                    provider=provider_identity,
                    evidence=evidence,
                    full_size=tuple(low_rgb.shape[-2:]),
                    storage_downsample=storage_downsample,
                )
                computed_pairs += 1
                if progress is not None:
                    progress("computed")
    report = {
        "schema_version": CORPUS_INDEX_SCHEMA_VERSION,
        "kind": CORRESPONDENCE_PAIR_KIND,
        "sequence_id": entry.sequence_id,
        "radius": radius,
        "storage_downsample": storage_downsample,
        "storage_precision": "flow/confidence=float16,masks=bool",
        "provider": asdict(provider_identity),
        "required_pairs": required_pairs,
        "computed_pairs": computed_pairs,
        "reused_pairs": reused_pairs,
        "complete": computed_pairs + reused_pairs == required_pairs,
    }
    _atomic_json(output_dir / "index.json", report)
    return report


__all__ = [
    "CORPUS_INDEX_SCHEMA_VERSION",
    "CORRESPONDENCE_PAIR_KIND",
    "FlowEvidenceProvider",
    "MetricDepthProvider",
    "ProgressCallback",
    "normalize_single_depth_map",
    "precompute_depth_sequence",
    "precompute_flow_sequence",
]
