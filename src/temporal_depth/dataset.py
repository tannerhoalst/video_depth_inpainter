"""Five-frame, shot-safe dataset loading for temporal-depth training."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

from .artifacts import (
    LoadedArtifact,
    load_tensor_artifact,
    validate_raw_depth_grid,
)
from .contracts import ProviderIdentity
from .manifest import SequenceManifestEntry, TrainingManifest
from .rigid_flow import TrainingCamera, rigid_correspondence


@dataclass(frozen=True, slots=True)
class TemporalWindowDatasetConfig:
    window_size: int = 5
    crop_height: int | None = None
    crop_width: int | None = None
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
) -> None:
    metadata = artifact.metadata
    if (
        metadata.sequence_id != entry.sequence_id
        or metadata.frame_index != frame_index
        or metadata.neighbor_rgb_sha256 is not None
        or metadata.target_rgb_sha256 != entry.rgb_sha256[frame_index]
    ):
        raise ValueError("Artifact source-frame identity does not match the manifest.")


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
        self.label_cameras = label_cameras if label_cameras is not None else {
            e.sequence_id: e.training_camera for e in manifest.entries(split)
        }
        if any(self.label_cameras.get(e.sequence_id) is None for e in manifest.entries(split)):
            raise ValueError("Geometry supervision requires a camera for every sequence.")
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
                target_stop = stop - radius - 1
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
        source_stop = target + radius + 2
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
        values = {
            "rgb": torch.stack([v[:, rows, cols] for v in rgb]),
            "raw_depth_m": torch.stack([v[rows, cols] for v in raw_depth]),
            "raw_depth_valid": torch.stack([v[rows, cols] for v in raw_valid]),
            "ground_truth_depth_m": torch.stack([v[rows, cols] for v in ground_truth]),
            "ground_truth_valid": torch.stack([v[rows, cols] for v in ground_truth_valid]),
        }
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
