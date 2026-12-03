"""Five-frame, shot-safe dataset loading for temporal-depth training."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

from .artifacts import (
    CORRESPONDENCE_PAIR_KIND,
    LoadedArtifact,
    load_tensor_artifact,
    validate_pair_grid,
    validate_raw_depth_grid,
)
from .contracts import ProviderIdentity
from .correspondence import flow_destinations_in_bounds, resize_correspondence
from .manifest import SequenceManifestEntry, TrainingManifest
from .model import TemporalDepthBatch
from .rigid_flow import TrainingCamera, rigid_correspondence


@dataclass(frozen=True, slots=True)
class TemporalWindowDatasetConfig:
    window_size: int = 5
    crop_height: int | None = None
    crop_width: int | None = None
    paired_targets: bool = False
    minimum_depth_m: float = 0.05
    maximum_depth_m: float = 500.0
    crop_mode: str = "center"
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
        if not 0 < self.minimum_depth_m < self.maximum_depth_m:
            raise ValueError("Expected 0 < minimum_depth_m < maximum_depth_m.")
        if self.crop_mode not in {"center", "random"}:
            raise ValueError("crop_mode must be center or random.")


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


@dataclass(frozen=True, slots=True)
class PairedTemporalTrainingBatch:
    """Two adjacent target windows backed by one shared frame sequence."""

    rgb: Tensor
    raw_depth_m: Tensor
    raw_depth_valid: Tensor
    flow_target_to_frame: Tensor
    correspondence_valid: Tensor
    correspondence_confidence: Tensor
    context_frame_valid: Tensor
    ground_truth_depth_m: Tensor
    ground_truth_valid: Tensor
    sequence_ids: tuple[str, ...]
    first_target_frame_indices: Tensor

    def to(self, device: torch.device | str) -> PairedTemporalTrainingBatch:
        return PairedTemporalTrainingBatch(
            rgb=self.rgb.to(device),
            raw_depth_m=self.raw_depth_m.to(device),
            raw_depth_valid=self.raw_depth_valid.to(device),
            flow_target_to_frame=self.flow_target_to_frame.to(device),
            correspondence_valid=self.correspondence_valid.to(device),
            correspondence_confidence=self.correspondence_confidence.to(device),
            context_frame_valid=self.context_frame_valid.to(device),
            ground_truth_depth_m=self.ground_truth_depth_m.to(device),
            ground_truth_valid=self.ground_truth_valid.to(device),
            sequence_ids=self.sequence_ids,
            first_target_frame_indices=self.first_target_frame_indices.to(device),
        )

    def window(self, offset: int) -> TemporalTrainingBatch:
        if offset not in (0, 1):
            raise ValueError("Paired temporal window offset must be zero or one.")
        window_size = self.flow_target_to_frame.shape[2]
        stop = offset + window_size
        return TemporalTrainingBatch(
            model=TemporalDepthBatch(
                rgb=self.rgb[:, offset:stop],
                raw_depth_m=self.raw_depth_m[:, offset:stop],
                raw_depth_valid=self.raw_depth_valid[:, offset:stop],
                flow_target_to_frame=self.flow_target_to_frame[:, offset],
                correspondence_valid=self.correspondence_valid[:, offset],
                correspondence_confidence=self.correspondence_confidence[:, offset],
                context_frame_valid=self.context_frame_valid[:, offset],
            ),
            ground_truth_depth_m=self.ground_truth_depth_m[:, offset:stop],
            ground_truth_valid=self.ground_truth_valid[:, offset:stop],
            sequence_ids=self.sequence_ids,
            target_frame_indices=self.first_target_frame_indices + offset,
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
    validate_pair_grid(artifact.tensors, full_size)
    direction = "low_to_high" if target_index == low_index else "high_to_low"
    stored_flow = artifact.tensors[f"flow_{direction}"].float()
    stored_confidence = artifact.tensors[f"confidence_{direction}"].float()
    stored_valid = artifact.tensors[f"valid_{direction}"]
    flow, confidence, valid = resize_correspondence(
        stored_flow[None], stored_confidence[None], stored_valid[None], full_size,
    )
    return flow[0], confidence[0], valid[0]


def load_rgb_frame(path: Path) -> Tensor:
    with Image.open(path) as image:
        array = np.array(image.convert("RGB"), dtype=np.uint8, copy=True)
    return torch.from_numpy(array).permute(2, 0, 1).float().div_(255)


def _load_ground_truth(
    path: Path,
    *,
    minimum_depth_m: float,
    maximum_depth_m: float,
) -> tuple[Tensor, Tensor]:
    depth = torch.from_numpy(np.array(np.load(path), dtype=np.float32, copy=True))
    valid = (
        torch.isfinite(depth)
        & (depth >= minimum_depth_m)
        & (depth <= maximum_depth_m)
    )
    return torch.where(valid, depth, torch.zeros_like(depth)), valid


class TemporalWindowDataset(Dataset[dict[str, Any]]):
    def __init__(
        self,
        manifest: TrainingManifest,
        split: str,
        config: TemporalWindowDatasetConfig | None = None,
        *,
        file_verified: Callable[[Path], None] | None = None,
        label_cameras: Mapping[str, TrainingCamera] | None = None,
    ) -> None:
        self.manifest = manifest
        self.split = split
        self.config = config or TemporalWindowDatasetConfig()
        self.label_cameras = label_cameras
        if label_cameras is not None:
            if not self.config.paired_targets:
                raise ValueError("Geometry labels require adjacent target windows.")
            if set(label_cameras) != {entry.sequence_id for entry in manifest.entries(split)}:
                raise ValueError("Geometry labels require a camera for every sequence.")
        self.epoch = 0
        radius = self.config.window_size // 2
        self.samples: list[tuple[SequenceManifestEntry, int]] = []
        for entry in manifest.entries(split):
            entry.verify_sources(file_verified=file_verified)
            for start, stop in zip(
                entry.shot_boundaries[:-1],
                entry.shot_boundaries[1:],
                strict=True,
            ):
                target_stop = stop - radius - int(self.config.paired_targets)
                self.samples.extend(
                    (entry, target)
                    for target in range(start + radius, target_stop)
                )
        if not self.samples:
            raise ValueError(f"Split {split!r} contains no complete temporal windows.")

    def set_epoch(self, epoch: int) -> None:
        if epoch < 0:
            raise ValueError("epoch must be non-negative.")
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.samples)

    def _crop_slices(self, height: int, width: int, sample_index: int) -> tuple[slice, slice]:
        if self.config.crop_height is None or self.config.crop_width is None:
            return slice(0, height), slice(0, width)
        crop_height = self.config.crop_height
        crop_width = self.config.crop_width
        if crop_height > height or crop_width > width:
            raise ValueError(
                f"Crop {(crop_height, crop_width)} exceeds frame {(height, width)}."
            )
        if self.config.crop_mode == "center":
            top = (height - crop_height) // 2
            left = (width - crop_width) // 2
        else:
            rng = random.Random(
                self.config.seed + 1_000_003 * self.epoch + 97_409 * sample_index
            )
            top = rng.randint(0, height - crop_height)
            left = rng.randint(0, width - crop_width)
        return slice(top, top + crop_height), slice(left, left + crop_width)

    def __getitem__(self, sample_index: int) -> dict[str, Any]:
        entry, target = self.samples[sample_index]
        radius = self.config.window_size // 2
        source_stop = target + radius + 1 + int(self.config.paired_targets)
        indices = list(range(target - radius, source_stop))
        root = Path(entry.root)
        rgb = []
        raw_depth = []
        raw_valid = []
        ground_truth = []
        ground_truth_valid = []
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
            size = tuple(rgb[-1].shape[-2:])
            validate_raw_depth_grid(depth_artifact.tensors, size)
            depth = depth_artifact.tensors["depth_m"].float()
            depth_valid = (
                depth_artifact.tensors["valid"].bool()
                & torch.isfinite(depth)
                & (depth >= self.config.minimum_depth_m)
                & (depth <= self.config.maximum_depth_m)
            )
            raw_depth.append(torch.where(depth_valid, depth, torch.zeros_like(depth)))
            raw_valid.append(depth_valid)
            gt, gt_valid = _load_ground_truth(
                root / entry.ground_truth_files[frame_index],
                minimum_depth_m=self.config.minimum_depth_m,
                maximum_depth_m=self.config.maximum_depth_m,
            )
            if gt.shape != size:
                raise ValueError(
                    f"Ground truth {entry.ground_truth_files[frame_index]} has shape "
                    f"{tuple(gt.shape)}, expected RGB grid {size}."
                )
            ground_truth.append(gt)
            ground_truth_valid.append(gt_valid)

        height, width = ground_truth[0].shape
        if any(frame.shape != (height, width) for frame in ground_truth[1:]):
            raise ValueError("Temporal windows must share one RGB and depth resolution.")
        rows, cols = self._crop_slices(height, width, sample_index)
        if entry.training_camera is not None and entry.training_camera.image_size != (
            height,
            width,
        ):
            raise ValueError("Training camera calibration does not match the source RGB grid.")
        cropped_shape = ground_truth[0][rows, cols].shape
        values = {
            "rgb": torch.stack([v[:, rows, cols] for v in rgb]),
            "raw_depth_m": torch.stack([v[rows, cols] for v in raw_depth]),
            "raw_depth_valid": torch.stack([v[rows, cols] for v in raw_valid]),
            "ground_truth_depth_m": torch.stack([v[rows, cols] for v in ground_truth]),
            "ground_truth_valid": torch.stack([v[rows, cols] for v in ground_truth_valid]),
        }
        if self.label_cameras is not None:
            camera = self.label_cameras[entry.sequence_id]
            if (
                camera.image_size != (height, width)
                or len(camera.camera_to_world) != entry.frame_count
            ):
                raise ValueError("Label camera must match the source grid and frame count.")
            centers = values["ground_truth_depth_m"][radius : radius + 2]
            flow, _, visible = rigid_correspondence(
                *centers, camera, target, target + 1, top=rows.start or 0, left=cols.start or 0
            )
            _, _, shot_stop = entry.shot_for_frame(target)
            return {
                **values,
                "label_flow": flow,
                "label_visible": visible,
                "last_pair": indices[-1] == shot_stop - 1,
            }

        def load_evidence(evidence_target: int) -> tuple[Tensor, Tensor, Tensor]:
            flow = []
            flow_valid = []
            flow_confidence = []
            window_indices = range(
                evidence_target - radius,
                evidence_target + radius + 1,
            )
            for frame_index in window_indices:
                if frame_index == evidence_target:
                    flow.append(torch.zeros((2, *cropped_shape)))
                    flow_valid.append(torch.zeros(cropped_shape, dtype=torch.bool))
                    flow_confidence.append(torch.zeros(cropped_shape))
                    continue
                if entry.training_camera is not None:
                    delta, confidence, visible = rigid_correspondence(
                        ground_truth[evidence_target - indices[0]][rows, cols],
                        ground_truth[frame_index - indices[0]][rows, cols],
                        entry.training_camera,
                        evidence_target,
                        frame_index,
                        top=rows.start or 0,
                        left=cols.start or 0,
                    )
                    flow.append(delta)
                    flow_confidence.append(confidence)
                    flow_valid.append(visible)
                    continue
                low_index = min(evidence_target, frame_index)
                high_index = max(evidence_target, frame_index)
                artifact = load_tensor_artifact(
                    root / entry.correspondence_dir / f"{low_index:06d}_{high_index:06d}.npz",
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
                    raise ValueError(
                        "Correspondence artifact has an incompatible shot identity."
                    )
                directional_flow, directional_confidence, directional_valid = (
                    _load_pair_direction(
                        artifact,
                        target_index=evidence_target,
                        low_index=low_index,
                        full_size=(height, width),
                    )
                )
                flow.append(directional_flow[:, rows, cols])
                flow_valid.append(directional_valid[rows, cols])
                flow_confidence.append(directional_confidence[rows, cols])
            return (
                torch.stack(flow),
                torch.stack(flow_valid),
                torch.stack(flow_confidence),
            )

        targets = (target, target + 1) if self.config.paired_targets else (target,)
        evidence = [load_evidence(evidence_target) for evidence_target in targets]

        values.update(
            flow_target_to_frame=torch.stack([item[0] for item in evidence]),
            correspondence_valid=torch.stack([item[1] for item in evidence]),
            correspondence_confidence=torch.stack([item[2] for item in evidence]),
        )
        # Cropping preserves displacements, but a destination can leave the smaller viewport.
        valid = values["correspondence_valid"] & flow_destinations_in_bounds(
            values["flow_target_to_frame"]
        )
        values["correspondence_valid"] = valid
        values["correspondence_confidence"] = torch.where(
            valid, values["correspondence_confidence"], 0
        )
        return {
            **values,
            "context_frame_valid": torch.ones(
                (len(targets), self.config.window_size),
                dtype=torch.bool,
            ),
            "sequence_id": entry.sequence_id,
            "target_frame_index": target,
            "paired_targets": self.config.paired_targets,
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
            flow_target_to_frame=stack("flow_target_to_frame")[:, 0],
            correspondence_valid=stack("correspondence_valid")[:, 0],
            correspondence_confidence=stack("correspondence_confidence")[:, 0],
            context_frame_valid=stack("context_frame_valid")[:, 0],
        ),
        ground_truth_depth_m=stack("ground_truth_depth_m"),
        ground_truth_valid=stack("ground_truth_valid"),
        sequence_ids=tuple(str(sample["sequence_id"]) for sample in samples),
        target_frame_indices=torch.tensor(
            [int(sample["target_frame_index"]) for sample in samples],
            dtype=torch.long,
        ),
    )


def collate_paired_temporal_windows(
    samples: Sequence[Mapping[str, Any]],
) -> PairedTemporalTrainingBatch:
    if not samples:
        raise ValueError("Cannot collate an empty batch.")
    if not all(bool(sample.get("paired_targets")) for sample in samples):
        raise ValueError("Paired collation requires paired-target dataset samples.")

    def stack(name: str) -> Tensor:
        return torch.stack([sample[name] for sample in samples])

    return PairedTemporalTrainingBatch(
        rgb=stack("rgb"),
        raw_depth_m=stack("raw_depth_m"),
        raw_depth_valid=stack("raw_depth_valid"),
        flow_target_to_frame=stack("flow_target_to_frame"),
        correspondence_valid=stack("correspondence_valid"),
        correspondence_confidence=stack("correspondence_confidence"),
        context_frame_valid=stack("context_frame_valid"),
        ground_truth_depth_m=stack("ground_truth_depth_m"),
        ground_truth_valid=stack("ground_truth_valid"),
        sequence_ids=tuple(str(sample["sequence_id"]) for sample in samples),
        first_target_frame_indices=torch.tensor(
            [int(sample["target_frame_index"]) for sample in samples],
            dtype=torch.long,
        ),
    )


__all__ = [
    "PairedTemporalTrainingBatch",
    "TemporalTrainingBatch",
    "TemporalWindowDataset",
    "TemporalWindowDatasetConfig",
    "collate_paired_temporal_windows",
    "collate_temporal_windows",
    "load_rgb_frame",
]
