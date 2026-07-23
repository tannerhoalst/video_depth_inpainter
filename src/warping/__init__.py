"""Rectilinear left-eye to right-eye stereo rendering."""

from .baseline import (
    AngularParallaxBaselineSelector,
    AngularParallaxConfig,
    BaselineSelection,
)
from .stereo_renderer import (
    RectilinearStereoRenderer,
    RectilinearStereoRendererConfig,
    RectilinearStereoRenderOutput,
)

__version__ = "1.0.0"
__author__ = "VR Project Team"

__all__ = [
    "AngularParallaxBaselineSelector",
    "AngularParallaxConfig",
    "BaselineSelection",
    "RectilinearStereoRenderOutput",
    "RectilinearStereoRenderer",
    "RectilinearStereoRendererConfig",
]
