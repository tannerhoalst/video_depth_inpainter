"""Stereo warping utilities for VR pipelines."""

from .baseline import (
    AngularParallaxBaselineSelector,
    AngularParallaxConfig,
    BaselineSelection,
)
from .projections import (
    DepthRepresentation,
    FisheyeProjection,
    PinholeProjection,
    ProjectionModel,
    VR180Projection,
)
from .spherical_renderer import (
    RenderProvenance,
    SphericalStereoRenderer,
    SphericalStereoRendererConfig,
    SphericalStereoRenderOutput,
)
from .stereo_renderer import (
    RectilinearStereoRenderer,
    RectilinearStereoRendererConfig,
    RectilinearStereoRenderOutput,
)
from .temporal_fusion import (
    NeighborFrameEvidence,
    TemporalEvidenceFusion,
    TemporalEvidenceFusionConfig,
    TemporalSphericalStereoRenderer,
)

__version__ = "1.0.0"
__author__ = "VR Project Team"

__all__ = [
    "AngularParallaxBaselineSelector",
    "AngularParallaxConfig",
    "BaselineSelection",
    "DepthRepresentation",
    "FisheyeProjection",
    "NeighborFrameEvidence",
    "PinholeProjection",
    "ProjectionModel",
    "RectilinearStereoRenderOutput",
    "RectilinearStereoRenderer",
    "RectilinearStereoRendererConfig",
    "RenderProvenance",
    "SphericalStereoRenderOutput",
    "SphericalStereoRenderer",
    "SphericalStereoRendererConfig",
    "TemporalEvidenceFusion",
    "TemporalEvidenceFusionConfig",
    "TemporalSphericalStereoRenderer",
    "VR180Projection",
]
