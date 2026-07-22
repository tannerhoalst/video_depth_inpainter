"""Stereo warping utilities for VR pipelines."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

from .stereo_renderer import StereoRenderer, StereoRendererConfig, StereoRenderOutput

if TYPE_CHECKING:
    from .warp import ForwardWarp, StereoWarp

__version__ = "1.0.0"
__author__ = "VR Project Team"

__all__ = [
    "ForwardWarp",
    "StereoRenderOutput",
    "StereoRenderer",
    "StereoRendererConfig",
    "StereoWarp",
]


def __getattr__(name: str) -> Any:  # pragma: no cover - import side effects
    if name in {"ForwardWarp", "StereoWarp"}:
        module = import_module(".warp", __name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
