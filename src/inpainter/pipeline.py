from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from warping.stereo_renderer import (
    RectilinearStereoRenderer,
    RectilinearStereoRenderOutput,
)

RightCompositionMode = Literal["masked-exact", "generated-full"]


@dataclass(frozen=True)
class InpaintMaskConfig:
    confidence_threshold: float = 0.05
    include_collision: bool = False
    include_edge_uncertainty: bool = True
    edge_uncertainty_radius_px: int = 1
    dilation_px: int = 1

    def __post_init__(self) -> None:
        if not 0 <= self.confidence_threshold <= 1:
            raise ValueError("confidence_threshold must lie in [0,1].")
        if self.edge_uncertainty_radius_px < 0 or self.dilation_px < 0:
            raise ValueError("Mask radii must be non-negative.")


@dataclass(frozen=True)
class InpaintConditioning:
    left_video: Tensor
    warped_right: Tensor
    target_depth: Tensor
    target_depth_valid: Tensor
    renderer_confidence: Tensor
    disocclusion: Tensor
    collision: Tensor
    edge_uncertainty: Tensor
    occluder_depth_lower_bound: Tensor
    occluder_bound_valid: Tensor
    mask: Tensor
    frame_indices: Tensor | None = None

    @property
    def context(self) -> Tensor:
        return torch.cat(
            (
                self.left_video,
                self.warped_right,
                self.target_depth.unsqueeze(2),
                self.target_depth_valid.unsqueeze(2).to(self.left_video.dtype),
                self.renderer_confidence.unsqueeze(2),
                self.disocclusion.unsqueeze(2).to(self.left_video.dtype),
                self.collision.unsqueeze(2).to(self.left_video.dtype),
                self.edge_uncertainty.unsqueeze(2).to(self.left_video.dtype),
                self.occluder_depth_lower_bound.unsqueeze(2),
                self.occluder_bound_valid.unsqueeze(2).to(self.left_video.dtype),
                self.mask.unsqueeze(2).to(self.left_video.dtype),
            ),
            dim=2,
        )


class VideoInpainter(Protocol):
    def __call__(self, conditioning: InpaintConditioning) -> Tensor: ...


@dataclass(frozen=True)
class StereoVideoOutput:
    left: Tensor
    right: Tensor
    warped_right: Tensor
    generated_right: Tensor
    inpaint_mask: Tensor
    render: RectilinearStereoRenderOutput


def _dilate_binary_mask(mask: Tensor, radius_px: int) -> Tensor:
    if radius_px <= 0:
        return mask
    flat = mask.reshape(-1, 1, *mask.shape[-2:])
    kernel = 2 * radius_px + 1
    return (
        F.max_pool2d(
            flat.to(torch.float32),
            kernel,
            stride=1,
            padding=radius_px,
        ).reshape_as(mask)
        > 0
    )


def build_inpaint_mask(
    disocclusion: Tensor,
    renderer_confidence: Tensor,
    collision: Tensor,
    edge_uncertainty: Tensor,
    config: InpaintMaskConfig,
) -> Tensor:
    """Build a narrow renderer-supported edit mask.

    Independent depth edges are not missing content. Only edge uncertainty connected
    to a true disocclusion is admitted, preventing broad foreground regeneration when
    monocular depth contains high-frequency surface variation.
    """
    shapes = {
        disocclusion.shape,
        renderer_confidence.shape,
        collision.shape,
        edge_uncertainty.shape,
    }
    if len(shapes) != 1:
        raise ValueError("Renderer mask inputs must have identical shapes.")
    mask = disocclusion | (renderer_confidence < config.confidence_threshold)
    if config.include_collision:
        mask |= collision
    if config.include_edge_uncertainty:
        disocclusion_neighborhood = _dilate_binary_mask(
            disocclusion,
            config.edge_uncertainty_radius_px,
        )
        mask |= edge_uncertainty & disocclusion_neighborhood
    return _dilate_binary_mask(mask, config.dilation_px)


class StereoVideoPipeline(nn.Module):
    """Render and complete a right eye with explicit final-composition policy."""

    def __init__(
        self,
        renderer: RectilinearStereoRenderer,
        inpainter: VideoInpainter,
        mask_config: InpaintMaskConfig | None = None,
        *,
        composition_mode: RightCompositionMode = "generated-full",
    ) -> None:
        super().__init__()
        if composition_mode not in {"masked-exact", "generated-full"}:
            raise ValueError(f"Unsupported right-eye composition mode: {composition_mode!r}.")
        self.renderer = renderer
        self.inpainter = inpainter
        self.mask_config = mask_config or InpaintMaskConfig()
        self.composition_mode = composition_mode

    def forward(
        self,
        left_video: Tensor,
        depth_left: Tensor,
        intrinsics_left: Tensor,
        intrinsics_right: Tensor,
        transform_right_from_left: Tensor,
        confidence_left: Tensor | None = None,
        frame_indices: Tensor | None = None,
    ) -> StereoVideoOutput:
        if left_video.ndim != 5:
            raise ValueError("left_video must have shape [B,T,C,H,W].")
        batch, time, channels, height, width = left_video.shape
        if depth_left.shape != (batch, time, height, width):
            raise ValueError("depth_left must have shape [B,T,H,W].")
        if frame_indices is not None:
            if frame_indices.shape == (time,):
                frame_indices = frame_indices.unsqueeze(0).expand(batch, -1)
            if frame_indices.shape != (batch, time):
                raise ValueError("frame_indices must broadcast to shape [B,T].")
            if frame_indices.is_floating_point() or frame_indices.is_complex():
                raise ValueError("frame_indices must use an integer dtype.")
        flat = batch * time

        def flatten_matrix(value: Tensor, size: int) -> Tensor:
            if value.ndim == 2:
                value = value[None, None].expand(batch, time, -1, -1)
            elif value.ndim == 3:
                value = value[:, None].expand(-1, time, -1, -1)
            if value.shape != (batch, time, size, size):
                raise ValueError(f"Calibration matrix must broadcast to [B,T,{size},{size}].")
            return value.reshape(flat, size, size)

        confidence_flat = None
        if confidence_left is not None:
            if confidence_left.shape != depth_left.shape:
                raise ValueError("confidence_left must match depth_left.")
            confidence_flat = confidence_left.reshape(flat, height, width)
        render = self.renderer(
            left_video.reshape(flat, channels, height, width),
            depth_left.reshape(flat, height, width),
            flatten_matrix(intrinsics_left, 3),
            flatten_matrix(intrinsics_right, 3),
            flatten_matrix(transform_right_from_left, 4),
            confidence_flat,
        )
        warped = render.right_warped.reshape(batch, time, channels, height, width)
        disocclusion = render.disocclusion.reshape(batch, time, height, width)
        collision = render.collision.reshape(batch, time, height, width)
        edge = render.edge_uncertainty.reshape(batch, time, height, width)
        renderer_confidence = render.confidence.reshape(batch, time, height, width)
        mask = build_inpaint_mask(
            disocclusion,
            renderer_confidence,
            collision,
            edge,
            self.mask_config,
        )
        conditioning = InpaintConditioning(
            left_video=left_video,
            warped_right=warped,
            target_depth=render.target_depth.reshape(batch, time, height, width),
            target_depth_valid=render.target_depth_valid.reshape(batch, time, height, width),
            renderer_confidence=renderer_confidence,
            disocclusion=disocclusion,
            collision=collision,
            edge_uncertainty=edge,
            occluder_depth_lower_bound=render.occluder_depth_lower_bound.reshape(
                batch,
                time,
                height,
                width,
            ),
            occluder_bound_valid=render.occluder_bound_valid.reshape(
                batch,
                time,
                height,
                width,
            ),
            mask=mask,
            frame_indices=frame_indices,
        )
        generated = self.inpainter(conditioning)
        if generated.shape != left_video.shape:
            raise ValueError("Inpainter output must have shape [B,T,C,H,W].")
        if not torch.isfinite(generated).all():
            raise ValueError("Inpainter output contains non-finite values.")
        right = (
            generated
            if self.composition_mode == "generated-full"
            else torch.where(mask.unsqueeze(2), generated, warped)
        )
        return StereoVideoOutput(
            left=left_video,
            right=right,
            warped_right=warped,
            generated_right=generated,
            inpaint_mask=mask,
            render=render,
        )


__all__ = [
    "InpaintConditioning",
    "InpaintMaskConfig",
    "RightCompositionMode",
    "StereoVideoOutput",
    "StereoVideoPipeline",
    "VideoInpainter",
    "build_inpaint_mask",
]
