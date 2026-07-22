from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .artifacts import DirectionalGeometry, GeometryArtifactStore, PairGeometry


@dataclass(frozen=True)
class FrameDirectionEvidence:
    motion_map: np.ndarray
    geometry_reliability: np.ndarray
    static_probability: np.ndarray
    flow_confidence: np.ndarray
    dynamic_probability: np.ndarray
    valid: np.ndarray


class GeometryFrameAccessor:
    """On-demand frame views over immutable pair artifacts without dense-map duplication."""

    def __init__(
        self,
        pair_root: Path,
        artifact_id: str,
        frame_shape: tuple[int, int],
    ) -> None:
        self.pair_root = Path(pair_root)
        self.artifact_id = artifact_id
        self.frame_shape = frame_shape
        self.store = GeometryArtifactStore(self.pair_root)

    @lru_cache(maxsize=8)
    def _load_pair(self, source: int, target: int) -> PairGeometry | None:
        stem = f"{source:06d}_{target:06d}_{self.artifact_id}"
        arrays = self.pair_root / f"{stem}.npz"
        metadata = self.pair_root / f"{stem}.json"
        if not arrays.exists() or not metadata.exists():
            return None
        return self.store.read_pair(arrays, metadata)

    def previous(self, frame_index: int) -> FrameDirectionEvidence:
        pair = self._load_pair(frame_index - 1, frame_index) if frame_index > 0 else None
        return self._evidence(pair.target_to_source if pair is not None else None)

    def next(self, frame_index: int) -> FrameDirectionEvidence:
        pair = self._load_pair(frame_index, frame_index + 1)
        return self._evidence(pair.source_to_target if pair is not None else None)

    def _evidence(self, direction: DirectionalGeometry | None) -> FrameDirectionEvidence:
        height, width = self.frame_shape
        y, x = np.mgrid[:height, :width]
        if direction is None:
            valid = np.zeros((height, width), dtype=bool)
            flow = np.zeros((height, width, 2), dtype=np.float32)
            zero = np.zeros((height, width), dtype=np.float32)
            motion = np.stack((x, y, valid), axis=-1).astype(np.float32)
            return FrameDirectionEvidence(motion, zero, zero, zero, zero, valid)
        flow = np.asarray(direction.observed_flow, dtype=np.float32)
        if flow.shape != (height, width, 2):
            raise ValueError(
                f"Geometry flow has shape {flow.shape}, expected {(height, width, 2)}."
            )
        valid = np.asarray(direction.valid, dtype=bool)
        motion = np.stack((x + flow[..., 0], y + flow[..., 1], valid), axis=-1).astype(
            np.float32
        )
        return FrameDirectionEvidence(
            motion_map=motion,
            geometry_reliability=np.asarray(direction.pixel_reliability, dtype=np.float32),
            static_probability=np.asarray(direction.static_probability, dtype=np.float32),
            flow_confidence=np.asarray(direction.flow_confidence, dtype=np.float32),
            dynamic_probability=np.asarray(direction.dynamic_probability, dtype=np.float32),
            valid=valid,
        )


__all__ = ["FrameDirectionEvidence", "GeometryFrameAccessor"]
