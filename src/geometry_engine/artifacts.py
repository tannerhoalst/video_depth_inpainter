from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

GEOMETRY_SCHEMA_VERSION = 2


class GeometryStatus(StrEnum):
    ACCEPTED = "accepted"
    ROTATION_ONLY = "rotation_only"
    REJECTED_DEGENERATE = "rejected_degenerate"
    REJECTED_MOTION = "rejected_motion"
    REJECTED_CORRESPONDENCE = "rejected_correspondence"
    SHOT_BOUNDARY = "shot_boundary"


def _finite_array(name: str, value: np.ndarray, shape: tuple[int, ...] | None = None) -> None:
    if shape is not None and value.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {value.shape}.")
    if not np.isfinite(value).all():
        raise ValueError(f"{name} contains non-finite values.")


@dataclass(frozen=True)
class FlowResult:
    flow: torch.Tensor
    confidence: torch.Tensor
    valid: torch.Tensor
    model_name: str
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.flow.ndim != 3 or self.flow.shape[-1] != 2:
            raise ValueError(f"flow must have shape [H,W,2], got {tuple(self.flow.shape)}.")
        shape = self.flow.shape[:2]
        if self.confidence.shape != shape or self.valid.shape != shape:
            raise ValueError("Flow confidence and validity must match the flow resolution.")
        if self.valid.dtype is not torch.bool:
            raise TypeError("Flow validity must be boolean.")
        if not torch.isfinite(self.flow).all() or not torch.isfinite(self.confidence).all():
            raise ValueError("Flow results must be finite.")
        if torch.any((self.confidence < 0) | (self.confidence > 1)):
            raise ValueError("Flow confidence must lie in [0, 1].")

    def to(self, device: torch.device | str) -> "FlowResult":
        return FlowResult(
            flow=self.flow.to(device),
            confidence=self.confidence.to(device),
            valid=self.valid.to(device),
            model_name=self.model_name,
            metadata=self.metadata,
        )


@dataclass(frozen=True)
class GeometryDiagnostics:
    candidate_count: int = 0
    inlier_count: int = 0
    inlier_ratio: float = 0.0
    grid_coverage: float = 0.0
    median_residual_px: float = float("inf")
    p90_residual_px: float = float("inf")
    max_residual_px: float = float("inf")
    median_flow_px: float = 0.0
    median_parallax_px: float = 0.0
    positive_depth_fraction: float = 0.0
    condition_number: float = float("inf")
    objective_before: float = float("inf")
    objective_after: float = float("inf")
    initializer_inverse_error: float = float("inf")
    elapsed_seconds: float = 0.0
    message: str = ""


@dataclass(frozen=True)
class DirectionalGeometry:
    """Dense evidence expressed in the coordinate system of one source frame."""

    observed_flow: np.ndarray
    valid: np.ndarray
    flow_confidence: np.ndarray
    flow_fb_error: np.ndarray
    static_probability: np.ndarray
    dynamic_probability: np.ndarray
    rigid_inlier: np.ndarray
    rigid_reprojection_error: np.ndarray
    pixel_reliability: np.ndarray

    def __post_init__(self) -> None:
        height, width, channels = np.asarray(self.observed_flow).shape
        if channels != 2:
            raise ValueError("observed_flow must have shape [H,W,2].")
        for name in (
            "valid",
            "flow_confidence",
            "flow_fb_error",
            "static_probability",
            "dynamic_probability",
            "rigid_inlier",
            "rigid_reprojection_error",
            "pixel_reliability",
        ):
            value = np.asarray(getattr(self, name))
            if value.shape != (height, width):
                raise ValueError(f"{name} must have shape {(height, width)}, got {value.shape}.")
        for name in (
            "flow_confidence",
            "static_probability",
            "dynamic_probability",
            "pixel_reliability",
        ):
            value = np.asarray(getattr(self, name))
            if np.any((value < 0) | (value > 1)):
                raise ValueError(f"{name} must lie in [0, 1].")


@dataclass(frozen=True)
class PairGeometry:
    source_index: int
    target_index: int
    transform_target_from_source: np.ndarray
    transform_valid: bool
    status: GeometryStatus
    pair_reliability: float
    source_to_target: DirectionalGeometry
    target_to_source: DirectionalGeometry
    diagnostics: GeometryDiagnostics
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        transform = np.asarray(self.transform_target_from_source)
        _finite_array("transform_target_from_source", transform, (4, 4))
        if not np.allclose(transform[3], np.array([0.0, 0.0, 0.0, 1.0]), atol=1e-8):
            raise ValueError("Transform must be homogeneous.")
        height, width, channels = self.source_to_target.observed_flow.shape
        if channels != 2 or self.target_to_source.observed_flow.shape != (height, width, 2):
            raise ValueError("Pair flows must have matching [H,W,2] shapes.")
        if not 0 <= self.pair_reliability <= 1:
            raise ValueError("pair_reliability must lie in [0, 1].")
        if not self.transform_valid and self.pair_reliability != 0:
            raise ValueError("Invalid transforms must have zero pair reliability.")
        if not self.transform_valid:
            if np.any(self.source_to_target.pixel_reliability != 0):
                raise ValueError("Invalid transforms must have zero source-to-target reliability.")
            if np.any(self.target_to_source.pixel_reliability != 0):
                raise ValueError("Invalid transforms must have zero target-to-source reliability.")


@dataclass(frozen=True)
class ShotGeometry:
    camera_from_world: np.ndarray
    pair_geometry: tuple[PairGeometry, ...]
    optimized: bool
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        poses = np.asarray(self.camera_from_world)
        if poses.ndim != 3 or poses.shape[1:] != (4, 4):
            raise ValueError("camera_from_world must have shape [T,4,4].")
        _finite_array("camera_from_world", poses)


class GeometryArtifactStore:
    """Atomic NPZ + JSON storage for immutable pair geometry."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def write_pair(self, pair: PairGeometry, *, artifact_id: str) -> tuple[Path, Path]:
        self.root.mkdir(parents=True, exist_ok=True)
        stem = f"{pair.source_index:06d}_{pair.target_index:06d}_{artifact_id}"
        arrays_path = self.root / f"{stem}.npz"
        metadata_path = self.root / f"{stem}.json"
        if arrays_path.exists() or metadata_path.exists():
            raise FileExistsError(f"Refusing to overwrite immutable geometry artifact {stem}.")

        arrays: dict[str, np.ndarray] = {
            "transform_target_from_source": pair.transform_target_from_source,
        }
        for prefix, direction in (
            ("source_to_target", pair.source_to_target),
            ("target_to_source", pair.target_to_source),
        ):
            for key, value in asdict(direction).items():
                arrays[f"{prefix}_{key}"] = value
        metadata = {
            "schema_version": GEOMETRY_SCHEMA_VERSION,
            "source_index": pair.source_index,
            "target_index": pair.target_index,
            "transform_valid": pair.transform_valid,
            "status": pair.status.value,
            "pair_reliability": pair.pair_reliability,
            "diagnostics": _json_safe(asdict(pair.diagnostics)),
            "metadata": _json_safe(dict(pair.metadata)),
            "storage_encoding": "compact-f16-v1",
        }
        arrays = {
            key: self._compact_array(key, value)
            for key, value in arrays.items()
        }
        try:
            self._write_npz_atomic(arrays_path, arrays)
            self._write_json_atomic(metadata_path, metadata)
        except Exception:
            arrays_path.unlink(missing_ok=True)
            metadata_path.unlink(missing_ok=True)
            raise
        return arrays_path, metadata_path

    @staticmethod
    def _compact_array(name: str, value: np.ndarray) -> np.ndarray:
        array = np.asarray(value)
        if name == "transform_target_from_source":
            return array.astype(np.float64, copy=False)
        if name.endswith("_valid") or name.endswith("_rigid_inlier"):
            return array.astype(bool, copy=False)
        if np.issubdtype(array.dtype, np.floating):
            limit = np.finfo(np.float16).max
            return np.clip(array, -limit, limit).astype(np.float16)
        return array

    def read_pair(self, arrays_path: str | Path, metadata_path: str | Path) -> PairGeometry:
        with np.load(arrays_path, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        with Path(metadata_path).open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)
        if metadata.get("schema_version") != GEOMETRY_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported geometry schema version: {metadata.get('schema_version')}"
            )
        diagnostics_value = {
            key: (float("inf") if value is None else value)
            for key, value in metadata["diagnostics"].items()
        }
        def direction(prefix: str) -> DirectionalGeometry:
            return DirectionalGeometry(
                **{
                    field_name: arrays[f"{prefix}_{field_name}"]
                    for field_name in DirectionalGeometry.__dataclass_fields__
                }
            )

        return PairGeometry(
            source_index=int(metadata["source_index"]),
            target_index=int(metadata["target_index"]),
            transform_target_from_source=arrays["transform_target_from_source"],
            transform_valid=bool(metadata["transform_valid"]),
            status=GeometryStatus(metadata["status"]),
            pair_reliability=float(metadata["pair_reliability"]),
            source_to_target=direction("source_to_target"),
            target_to_source=direction("target_to_source"),
            diagnostics=GeometryDiagnostics(**diagnostics_value),
            metadata=metadata.get("metadata", {}),
        )

    @staticmethod
    def _write_npz_atomic(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
        descriptor, temporary = tempfile.mkstemp(dir=path.parent, suffix=".npz")
        os.close(descriptor)
        temporary_path = Path(temporary)
        try:
            np.savez_compressed(temporary_path, **arrays)
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)

    @staticmethod
    def _write_json_atomic(path: Path, value: Mapping[str, Any]) -> None:
        descriptor, temporary = tempfile.mkstemp(dir=path.parent, suffix=".json")
        temporary_path = Path(temporary)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
                handle.write("\n")
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, np.integer):
        return int(value)
    return value
