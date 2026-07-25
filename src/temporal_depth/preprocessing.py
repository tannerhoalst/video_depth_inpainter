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

from .artifacts import ArtifactMetadata, load_tensor_artifact, write_tensor_artifact
from .contracts import ProviderIdentity
from .dataset import load_rgb_frame
from .flow_provider import BidirectionalFlowEvidence
from .manifest import SequenceManifestEntry

CORPUS_INDEX_SCHEMA_VERSION = "temporal-depth-corpus-index-v1"
ProgressCallback = Callable[[str], None]


class MetricDepthProvider(Protocol):
    def __call__(self, rgb: Tensor) -> Tensor: ...


class FlowEvidenceProvider(Protocol):
    def __call__(
        self,
        target: Tensor,
        neighbor: Tensor,
        *,
        same_shot: bool = True,
    ) -> BidirectionalFlowEvidence: ...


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
    resume: bool = True,
    progress: ProgressCallback | None = None,
) -> dict[str, Any]:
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
            reused += 1
            if progress is not None:
                progress("reused")
            continue
        rgb = load_rgb_frame(root / relative_path).unsqueeze(0).to(device)
        with torch.inference_mode():
            depth = provider(rgb)
        if depth.ndim == 3 and depth.shape[0] == 1:
            depth = depth[0]
        if depth.shape != rgb.shape[-2:]:
            raise ValueError("Metric-depth provider output does not match RGB resolution.")
        depth = depth.detach().float().cpu()
        valid = torch.isfinite(depth) & (depth > 0)
        depth = torch.where(valid, depth, torch.zeros_like(depth))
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
            tensors={"depth_m": depth, "valid": valid},
        )
        computed += 1
        if progress is not None:
            progress("computed")
    report = {
        "schema_version": CORPUS_INDEX_SCHEMA_VERSION,
        "kind": "raw-depth",
        "sequence_id": entry.sequence_id,
        "frame_count": entry.frame_count,
        "provider": asdict(provider_identity),
        "computed": computed,
        "reused": reused,
        "complete": computed + reused == entry.frame_count,
    }
    _atomic_json(output_dir / "index.json", report)
    return report


def _write_direction(
    path: Path,
    *,
    entry: SequenceManifestEntry,
    shot_id: str,
    target_index: int,
    neighbor_index: int,
    provider: ProviderIdentity,
    evidence: Any,
) -> None:
    write_tensor_artifact(
        path,
        metadata=_metadata(
            kind="correspondence",
            entry=entry,
            shot_id=shot_id,
            frame_index=target_index,
            provider=provider,
            target_rgb_sha256=entry.rgb_sha256[target_index],
            neighbor_rgb_sha256=entry.rgb_sha256[neighbor_index],
        ),
        tensors={
            "neighbor_frame_index": torch.tensor(neighbor_index, dtype=torch.int64),
            "flow_target_to_neighbor": evidence.flow_target_to_neighbor[0].float().cpu(),
            "flow_neighbor_to_target": evidence.flow_neighbor_to_target[0].float().cpu(),
            "cycle_error_px": evidence.cycle_error_px[0].float().cpu(),
            "confidence": evidence.confidence[0].float().cpu(),
            "occlusion_probability": evidence.occlusion_probability[0].float().cpu(),
            "in_bounds": evidence.in_bounds[0].bool().cpu(),
            "valid": evidence.valid[0].bool().cpu(),
        },
    )


def precompute_flow_sequence(
    entry: SequenceManifestEntry,
    provider: FlowEvidenceProvider,
    provider_identity: ProviderIdentity,
    *,
    device: torch.device | str,
    radius: int = 2,
    resume: bool = True,
    progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    if radius < 1:
        raise ValueError("radius must be positive.")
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
                forward_path = output_dir / f"{low:06d}_{high:06d}.npz"
                backward_path = output_dir / f"{high:06d}_{low:06d}.npz"
                if (
                    resume
                    and _compatible(
                        forward_path,
                        kind="correspondence",
                        provider=provider_identity,
                        entry=entry,
                        shot_id=shot_id,
                        frame_index=low,
                        target_rgb_sha256=entry.rgb_sha256[low],
                        neighbor_frame_index=high,
                        neighbor_rgb_sha256=entry.rgb_sha256[high],
                    )
                    and _compatible(
                        backward_path,
                        kind="correspondence",
                        provider=provider_identity,
                        entry=entry,
                        shot_id=shot_id,
                        frame_index=high,
                        target_rgb_sha256=entry.rgb_sha256[high],
                        neighbor_frame_index=low,
                        neighbor_rgb_sha256=entry.rgb_sha256[low],
                    )
                ):
                    reused_pairs += 1
                    if progress is not None:
                        progress("reused")
                    continue
                low_rgb = load_rgb_frame(root / entry.rgb_files[low]).unsqueeze(0).to(device)
                high_rgb = load_rgb_frame(root / entry.rgb_files[high]).unsqueeze(0).to(device)
                with torch.inference_mode():
                    evidence = provider(low_rgb, high_rgb, same_shot=True)
                _write_direction(
                    forward_path,
                    entry=entry,
                    shot_id=shot_id,
                    target_index=low,
                    neighbor_index=high,
                    provider=provider_identity,
                    evidence=evidence.target_to_neighbor,
                )
                _write_direction(
                    backward_path,
                    entry=entry,
                    shot_id=shot_id,
                    target_index=high,
                    neighbor_index=low,
                    provider=provider_identity,
                    evidence=evidence.neighbor_to_target,
                )
                computed_pairs += 1
                if progress is not None:
                    progress("computed")
    report = {
        "schema_version": CORPUS_INDEX_SCHEMA_VERSION,
        "kind": "correspondence",
        "sequence_id": entry.sequence_id,
        "radius": radius,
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
    "FlowEvidenceProvider",
    "MetricDepthProvider",
    "ProgressCallback",
    "precompute_depth_sequence",
    "precompute_flow_sequence",
]
