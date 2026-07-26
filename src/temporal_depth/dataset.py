"""Five-frame, shot-safe dataset loading for temporal-depth training."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.nn import functional as F
from torch.utils.data import Dataset

from .artifacts import (
    CORRESPONDENCE_PAIR_KIND,
    LoadedArtifact,
    load_tensor_artifact,
)
from .contracts import ProviderIdentity
from .correspondence import resize_flow
from .manifest import SequenceManifestEntry, TrainingManifest
from .model import TemporalDepthBatch


@dataclass(frozen=True, slots=True)
class TemporalWindowDatasetConfig:
    window_size: int = 5
    crop_height: int | None = None
    crop_width: int | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        if self.window_size < 3 or self.window_size % 2 == 0:
            raise ValueError("window_size must be odd and at least three.")
        if (self.crop_height is None) != (self.crop_width is None):
            raise ValueError("crop_height and crop_width must be set together.")
        if self.crop_height is not None and (
            self.crop_height < 32 or self.crop_width is None or self.crop_width < 32
        ):
            raise ValueError("Training crops must be at least 32x32.")


@dataclass(frozen=True, slots=True)
class TemporalTrainingBatch:
    model: TemporalDepthBatch
    ground_truth_depth_m: Tensor
    ground_truth_valid: Tensor
    sequence_ids: tuple[str, ...]
    target_frame_indices: Tensor

    def to(self, device: torch.device | str) -> TemporalTrainingBatch:
        batch = self.model
        return TemporalTrainingBatch(
            model=TemporalDepthBatch(
                rgb=batch.rgb.to(device),
                raw_depth_m=batch.raw_depth_m.to(device),
                raw_depth_valid=batch.raw_depth_valid.to(device),
                flow_target_to_frame=batch.flow_target_to_frame.to(device),
                correspondence_valid=batch.correspondence_valid.to(device),
                correspondence_confidence=batch.correspondence_confidence.to(device),
                context_frame_valid=batch.context_frame_valid.to(device),
            ),
            ground_truth_depth_m=self.ground_truth_depth_m.to(device),
            ground_truth_valid=self.ground_truth_valid.to(device),
            sequence_ids=self.sequence_ids,
            target_frame_indices=self.target_frame_indices.to(device),
        )


def _assert_provider(artifact: LoadedArtifact, expected: ProviderIdentity) -> None:
    metadata = artifact.metadata
    actual = (
        metadata.provider_name,
        metadata.provider_version,
        metadata.provider_checkpoint_sha256,
        metadata.provider_config_sha256,
    )
    wanted = (
        expected.name,
        expected.version,
        expected.checkpoint_sha256,
        expected.config_sha256,
    )
    if actual != wanted:
        raise ValueError(
            f"Artifact provider mismatch for {metadata.sequence_id} frame "
            f"{metadata.frame_index}: expected {wanted}, got {actual}."
        )


def _assert_source_identity(
    artifact: LoadedArtifact,
    entry: SequenceManifestEntry,
    *,
    frame_index: int,
    neighbor_frame_index: int | None = None,
) -> None:
    metadata = artifact.metadata
    if (
        metadata.sequence_id != entry.sequence_id
        or metadata.frame_index != frame_index
        or metadata.target_rgb_sha256 != entry.rgb_sha256[frame_index]
    ):
        raise ValueError("Artifact source-frame identity does not match the manifest.")
    expected_neighbor_sha256 = (
        None
        if neighbor_frame_index is None
        else entry.rgb_sha256[neighbor_frame_index]
    )
    if metadata.neighbor_rgb_sha256 != expected_neighbor_sha256:
        raise ValueError("Artifact neighbor-frame identity does not match the manifest.")
    if neighbor_frame_index is not None:
        stored_neighbor = artifact.tensors.get("neighbor_frame_index")
        if (
            stored_neighbor is None
            or stored_neighbor.numel() != 1
            or int(stored_neighbor) != neighbor_frame_index
        ):
            raise ValueError("Artifact neighbor index does not match the manifest.")


def _assert_pair_source_identity(
    artifact: LoadedArtifact,
    entry: SequenceManifestEntry,
    *,
    low_index: int,
    high_index: int,
) -> None:
    metadata = artifact.metadata
    if (
        metadata.sequence_id != entry.sequence_id
        or metadata.frame_index != low_index
        or metadata.target_rgb_sha256 != entry.rgb_sha256[low_index]
        or metadata.neighbor_rgb_sha256 != entry.rgb_sha256[high_index]
    ):
        raise ValueError("Correspondence-pair source identity does not match the manifest.")
    for name, expected in (
        ("low_frame_index", low_index),
        ("high_frame_index", high_index),
    ):
        value = artifact.tensors.get(name)
        if value is None or value.numel() != 1 or int(value.item()) != expected:
            raise ValueError(f"Correspondence-pair {name} does not match the manifest.")


def _load_pair_direction(
    artifact: LoadedArtifact,
    *,
    target_index: int,
    low_index: int,
    full_size: tuple[int, int],
) -> tuple[Tensor, Tensor, Tensor]:
    stored_full_size = []
    for name in ("full_height", "full_width"):
        value = artifact.tensors.get(name)
        if value is None or value.numel() != 1:
            raise ValueError(f"Correspondence pair is missing scalar {name}.")
        stored_full_size.append(int(value.item()))
    if tuple(stored_full_size) != full_size:
        raise ValueError(
            "Correspondence-pair source resolution does not match the RGB frame."
        )
    direction = "low_to_high" if target_index == low_index else "high_to_low"
    try:
        stored_flow = artifact.tensors[f"flow_{direction}"].float()
        stored_confidence = artifact.tensors[f"confidence_{direction}"].float()
        stored_valid = artifact.tensors[f"valid_{direction}"].bool()
    except KeyError as error:
        raise ValueError(
            f"Correspondence pair is missing directional tensor {error.args[0]!r}."
        ) from error
    flow = resize_flow(stored_flow, full_size)
    confidence = F.interpolate(
        stored_confidence[None, None],
        size=full_size,
        mode="bilinear",
        align_corners=False,
    )[0, 0].clamp_(0, 1)
    valid = F.interpolate(
        stored_valid[None, None].float(),
        size=full_size,
        mode="nearest",
    )[0, 0].bool()
    return flow, confidence, valid


def load_rgb_frame(path: Path) -> Tensor:
    with Image.open(path) as image:
        array = np.array(image.convert("RGB"), dtype=np.uint8, copy=True)
    return torch.from_numpy(array).permute(2, 0, 1).float().div_(255)


def _load_ground_truth(path: Path) -> tuple[Tensor, Tensor]:
    depth = torch.from_numpy(np.array(np.load(path), dtype=np.float32, copy=True))
    valid = torch.isfinite(depth) & (depth > 0)
    return torch.where(valid, depth, torch.zeros_like(depth)), valid


class TemporalWindowDataset(Dataset[dict[str, Any]]):
    def __init__(
        self,
        manifest: TrainingManifest,
        split: str,
        config: TemporalWindowDatasetConfig | None = None,
    ) -> None:
        self.manifest = manifest
        self.split = split
        self.config = config or TemporalWindowDatasetConfig()
        self.epoch = 0
        radius = self.config.window_size // 2
        self.samples: list[tuple[SequenceManifestEntry, int]] = []
        for entry in manifest.entries(split):
            for start, stop in zip(
                entry.shot_boundaries[:-1],
                entry.shot_boundaries[1:],
                strict=True,
            ):
                self.samples.extend(
                    (entry, target)
                    for target in range(start + radius, stop - radius)
                )
        if not self.samples:
            raise ValueError(f"Split {split!r} contains no complete temporal windows.")

    def set_epoch(self, epoch: int) -> None:
        if epoch < 0:
            raise ValueError("epoch must be non-negative.")
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.samples)

    def _crop(self, tensors: Mapping[str, Tensor], sample_index: int) -> dict[str, Tensor]:
        if self.config.crop_height is None or self.config.crop_width is None:
            return dict(tensors)
        height, width = next(iter(tensors.values())).shape[-2:]
        crop_height = self.config.crop_height
        crop_width = self.config.crop_width
        if crop_height > height or crop_width > width:
            raise ValueError(
                f"Crop {(crop_height, crop_width)} exceeds frame {(height, width)}."
            )
        rng = random.Random(
            self.config.seed + 1_000_003 * self.epoch + 97_409 * sample_index
        )
        top = rng.randint(0, height - crop_height)
        left = rng.randint(0, width - crop_width)
        return {
            name: value[..., top : top + crop_height, left : left + crop_width]
            for name, value in tensors.items()
        }

    def __getitem__(self, sample_index: int) -> dict[str, Any]:
        entry, target = self.samples[sample_index]
        radius = self.config.window_size // 2
        indices = list(range(target - radius, target + radius + 1))
        root = Path(entry.root)
        rgb = []
        raw_depth = []
        raw_valid = []
        ground_truth = []
        ground_truth_valid = []
        flow = []
        flow_valid = []
        flow_confidence = []
        shot_id, _, _ = entry.shot_for_frame(target)
        for frame_index in indices:
            rgb.append(load_rgb_frame(root / entry.rgb_files[frame_index]))
            depth_artifact = load_tensor_artifact(
                root / entry.depthpro_dir / f"{frame_index:06d}.npz",
                expected_kind="raw-depth",
            )
            _assert_provider(depth_artifact, self.manifest.depth_provider)
            _assert_source_identity(
                depth_artifact,
                entry,
                frame_index=frame_index,
            )
            if depth_artifact.metadata.shot_id != shot_id:
                raise ValueError("Raw-depth artifact has an incompatible shot identity.")
            raw_depth.append(depth_artifact.tensors["depth_m"].float())
            raw_valid.append(depth_artifact.tensors["valid"].bool())
            gt, gt_valid = _load_ground_truth(root / entry.ground_truth_files[frame_index])
            ground_truth.append(gt)
            ground_truth_valid.append(gt_valid)
            if frame_index == target:
                height, width = gt.shape
                flow.append(torch.zeros((2, height, width)))
                flow_valid.append(torch.zeros((height, width), dtype=torch.bool))
                flow_confidence.append(torch.zeros((height, width)))
                continue
            low_index = min(target, frame_index)
            high_index = max(target, frame_index)
            artifact = load_tensor_artifact(
                root
                / entry.correspondence_dir
                / f"{low_index:06d}_{high_index:06d}.npz",
                expected_kind=CORRESPONDENCE_PAIR_KIND,
            )
            _assert_provider(artifact, self.manifest.flow_provider)
            _assert_pair_source_identity(
                artifact,
                entry,
                low_index=low_index,
                high_index=high_index,
            )
            if artifact.metadata.shot_id != shot_id:
                raise ValueError("Correspondence artifact has an incompatible shot identity.")
            directional_flow, directional_confidence, directional_valid = (
                _load_pair_direction(
                    artifact,
                    target_index=target,
                    low_index=low_index,
                    full_size=tuple(gt.shape),
                )
            )
            flow.append(directional_flow)
            flow_valid.append(directional_valid)
            flow_confidence.append(directional_confidence)

        values = self._crop(
            {
                "rgb": torch.stack(rgb),
                "raw_depth_m": torch.stack(raw_depth),
                "raw_depth_valid": torch.stack(raw_valid),
                "ground_truth_depth_m": torch.stack(ground_truth),
                "ground_truth_valid": torch.stack(ground_truth_valid),
                "flow_target_to_frame": torch.stack(flow),
                "correspondence_valid": torch.stack(flow_valid),
                "correspondence_confidence": torch.stack(flow_confidence),
            },
            sample_index,
        )
        return {
            **values,
            "context_frame_valid": torch.ones(
                self.config.window_size,
                dtype=torch.bool,
            ),
            "sequence_id": entry.sequence_id,
            "target_frame_index": target,
        }


def collate_temporal_windows(
    samples: Sequence[Mapping[str, Any]],
) -> TemporalTrainingBatch:
    if not samples:
        raise ValueError("Cannot collate an empty batch.")

    def stack(name: str) -> Tensor:
        return torch.stack([sample[name] for sample in samples])

    return TemporalTrainingBatch(
        model=TemporalDepthBatch(
            rgb=stack("rgb"),
            raw_depth_m=stack("raw_depth_m"),
            raw_depth_valid=stack("raw_depth_valid"),
            flow_target_to_frame=stack("flow_target_to_frame"),
            correspondence_valid=stack("correspondence_valid"),
            correspondence_confidence=stack("correspondence_confidence"),
            context_frame_valid=stack("context_frame_valid"),
        ),
        ground_truth_depth_m=stack("ground_truth_depth_m"),
        ground_truth_valid=stack("ground_truth_valid"),
        sequence_ids=tuple(str(sample["sequence_id"]) for sample in samples),
        target_frame_indices=torch.tensor(
            [int(sample["target_frame_index"]) for sample in samples],
            dtype=torch.long,
        ),
    )


__all__ = [
    "TemporalTrainingBatch",
    "TemporalWindowDataset",
    "TemporalWindowDatasetConfig",
    "collate_temporal_windows",
    "load_rgb_frame",
]
