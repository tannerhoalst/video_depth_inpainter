"""Single-image stereo conversion using the shared geometry and completion contract."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from inpainter.pipeline import (
    InpaintMaskConfig,
    RightCompositionMode,
    StereoVideoPipeline,
    VideoInpainter,
)
from torch import Tensor, nn
from warping.stereo_renderer import RectilinearStereoRenderer, RectilinearStereoRenderOutput


@dataclass(frozen=True)
class StereoImageOutput:
    left: Tensor
    right: Tensor
    warped_right: Tensor
    generated_right: Tensor
    inpaint_mask: Tensor
    render: RectilinearStereoRenderOutput
    text_preserve_mask: Tensor | None = None

    @property
    def side_by_side(self) -> Tensor:
        return torch.cat((self.left, self.right), dim=-1)


class StereoImagePipeline(nn.Module):
    """Render images without video decoding, temporal depth, or optical flow.

    The shared render/composition core uses a singleton time dimension internally.
    Full prediction is the default, matching the video path; exact masked composition
    remains an explicit comparison against StereoGen's released compositing policy.
    """

    def __init__(
        self,
        inpainter: VideoInpainter,
        *,
        renderer: RectilinearStereoRenderer | None = None,
        mask_config: InpaintMaskConfig | None = None,
        composition_mode: RightCompositionMode = "generated-full",
    ) -> None:
        super().__init__()
        self.core = StereoVideoPipeline(
            renderer if renderer is not None else RectilinearStereoRenderer(),
            inpainter,
            mask_config or InpaintMaskConfig(confidence_threshold=0.0, dilation_px=2),
            composition_mode=composition_mode,
        )

    def forward(
        self,
        left: Tensor,
        depth: Tensor,
        intrinsics: Tensor,
        transform_right_from_left: Tensor,
        *,
        text_mask: Tensor | None = None,
    ) -> StereoImageOutput:
        if left.ndim != 4 or left.shape[1] != 3 or min(left.shape[-2:]) < 8:
            raise ValueError("left must have shape [B,3,H,W], with H,W >= 8.")
        if not left.is_floating_point() or not torch.isfinite(left).all():
            raise ValueError("left must contain finite floating-point RGB in [0,1].")
        if torch.any((left < 0) | (left > 1)):
            raise ValueError("left must lie in [0,1].")
        if depth.shape != left.shape[:1] + left.shape[-2:]:
            raise ValueError("depth must have shape [B,H,W].")
        if not torch.isfinite(depth).all() or torch.any(depth <= 0):
            raise ValueError("depth must contain positive finite optical-axis metres.")
        if text_mask is not None and (
            text_mask.shape != depth.shape
            or text_mask.dtype != torch.bool
            or text_mask.device != depth.device
        ):
            raise ValueError("text_mask must be boolean [B,H,W] on the depth device.")
        output = self.core(
            left[:, None], depth[:, None], intrinsics, intrinsics, transform_right_from_left
        )
        right = output.right[:, 0]
        preserve = None
        if text_mask is not None:
            from .text import project_text_mask

            preserve = project_text_mask(
                text_mask, depth, intrinsics, transform_right_from_left, self.core.renderer
            )
            right = torch.where(preserve[:, None], output.warped_right[:, 0], right)
        return StereoImageOutput(
            left=output.left[:, 0],
            right=right,
            warped_right=output.warped_right[:, 0],
            generated_right=output.generated_right[:, 0],
            inpaint_mask=output.inpaint_mask[:, 0],
            render=output.render,
            text_preserve_mask=preserve,
        )
