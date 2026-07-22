"""Explicit temporal geometry for metric video-depth stabilization."""

from .artifacts import (
    GEOMETRY_SCHEMA_VERSION,
    DirectionalGeometry,
    FlowResult,
    GeometryArtifactStore,
    GeometryDiagnostics,
    GeometryStatus,
    PairGeometry,
    ShotGeometry,
)
from .config import GeometryEngineConfig, ShotDetectionConfig
from .frame_access import FrameDirectionEvidence, GeometryFrameAccessor
from .pipeline import PairGeometryEstimator, TemporalGeometryEngine
from .shot_detection import ShotBoundary, detect_shot_boundaries

__all__ = [
    "GEOMETRY_SCHEMA_VERSION",
    "DirectionalGeometry",
    "FlowResult",
    "FrameDirectionEvidence",
    "GeometryDiagnostics",
    "GeometryArtifactStore",
    "GeometryFrameAccessor",
    "GeometryEngineConfig",
    "GeometryStatus",
    "PairGeometry",
    "PairGeometryEstimator",
    "ShotGeometry",
    "ShotBoundary",
    "ShotDetectionConfig",
    "TemporalGeometryEngine",
    "detect_shot_boundaries",
]
