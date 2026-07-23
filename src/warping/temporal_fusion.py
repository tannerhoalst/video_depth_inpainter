"""Visibility-aware neighboring-frame evidence fusion before hole generation."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Sequence

import torch
from torch import Tensor, nn

from .projections import DepthRepresentation, ProjectionModel
from .spherical_renderer import (
    RenderProvenance,
    SphericalStereoRenderer,
    SphericalStereoRenderOutput,
)


@dataclass(frozen=True)
class TemporalEvidenceFusionConfig:
    range_tolerance_m: float = 0.02
    relative_range_tolerance: float = 0.005
    temporal_decay_frames: float = 2.0
    minimum_confidence: float = 0.05
    fuse_supported_pixels: bool = False

    def __post_init__(self) -> None:
        if self.range_tolerance_m < 0 or self.relative_range_tolerance < 0:
            raise ValueError("Range tolerances must be non-negative.")
        if self.temporal_decay_frames <= 0:
            raise ValueError("temporal_decay_frames must be positive.")
        if not 0 <= self.minimum_confidence <= 1:
            raise ValueError("minimum_confidence must lie in [0,1].")


class TemporalEvidenceFusion:
    """Fuse already reprojected neighboring frames into a target right-eye view."""

    def __init__(self, config: TemporalEvidenceFusionConfig | None = None) -> None:
        self.config = config or TemporalEvidenceFusionConfig()

    def fuse(
        self,
        current: SphericalStereoRenderOutput,
        neighbors: Sequence[SphericalStereoRenderOutput],
        temporal_offsets: Sequence[int] | None = None,
    ) -> SphericalStereoRenderOutput:
        if not neighbors:
            return current
        if temporal_offsets is None:
            temporal_offsets = tuple(range(1, len(neighbors) + 1))
        if len(temporal_offsets) != len(neighbors):
            raise ValueError("temporal_offsets must match neighbors.")
        for neighbor in neighbors:
            if neighbor.right_warped.shape != current.right_warped.shape:
                raise ValueError("All temporal renders must have identical image shapes.")
            if neighbor.target_range.shape != current.target_range.shape:
                raise ValueError("All temporal renders must have identical geometry shapes.")

        color = torch.stack([item.right_warped for item in neighbors], dim=1)
        target_range = torch.stack([item.target_range for item in neighbors], dim=1)
        confidence = torch.stack([item.confidence for item in neighbors], dim=1)
        coverage = torch.stack([item.coverage for item in neighbors], dim=1)
        source_uv = torch.stack([item.source_uv for item in neighbors], dim=1)
        valid = coverage & (confidence >= self.config.minimum_confidence) & (target_range > 0)
        inf = torch.full_like(target_range, float("inf"))
        nearest = torch.where(valid, target_range, inf).amin(dim=1)
        tolerance = (
            self.config.range_tolerance_m + self.config.relative_range_tolerance * nearest
        )
        visible = valid & (target_range <= nearest[:, None] + tolerance[:, None])
        offsets = target_range.new_tensor(temporal_offsets).abs()
        temporal_weight = torch.exp(-offsets / self.config.temporal_decay_frames)
        weights = confidence * temporal_weight[None, :, None, None] * visible
        denominator = weights.sum(dim=1)
        neighbor_coverage = denominator > 0
        fused_color = (color * weights[:, :, None]).sum(dim=1) / denominator[:, None].clamp_min(
            1e-8
        )
        fused_range = (target_range * weights).sum(dim=1) / denominator.clamp_min(1e-8)
        fused_confidence = (confidence * weights).sum(dim=1) / denominator.clamp_min(1e-8)
        fused_uv = (source_uv * weights[..., None]).sum(dim=1) / denominator[..., None].clamp_min(
            1e-8
        )

        use_temporal = neighbor_coverage
        if not self.config.fuse_supported_pixels:
            use_temporal &= ~current.coverage
        else:
            consistent = (
                (current.target_range - fused_range).abs()
                <= self.config.range_tolerance_m
                + self.config.relative_range_tolerance * current.target_range
            )
            use_temporal &= (~current.coverage) | consistent
        return replace(
            current,
            right_warped=torch.where(
                use_temporal[:, None],
                fused_color.to(current.right_warped.dtype),
                current.right_warped,
            ),
            target_range=torch.where(use_temporal, fused_range, current.target_range),
            coverage=current.coverage | use_temporal,
            disocclusion=current.disocclusion & ~use_temporal,
            collision=current.collision
            | torch.stack([item.collision for item in neighbors], dim=1).any(dim=1)
            & use_temporal,
            edge_uncertainty=current.edge_uncertainty
            | torch.stack([item.edge_uncertainty for item in neighbors], dim=1).any(dim=1)
            & use_temporal,
            confidence=torch.where(use_temporal, fused_confidence, current.confidence),
            provenance=torch.where(
                use_temporal,
                torch.full_like(current.provenance, int(RenderProvenance.TEMPORAL_NEIGHBOR)),
                current.provenance,
            ),
            source_uv=torch.where(use_temporal[..., None], fused_uv, current.source_uv),
        )


@dataclass(frozen=True)
class NeighborFrameEvidence:
    """A neighboring left frame transformed into the current target right eye."""

    left: Tensor
    depth_left: Tensor
    source_projection: ProjectionModel
    transform_target_right_from_neighbor_left: Tensor
    temporal_offset: int
    confidence_left: Tensor | None = None
    depth_representation: DepthRepresentation | None = None

    def __post_init__(self) -> None:
        if self.temporal_offset == 0:
            raise ValueError("Neighbor temporal_offset must be nonzero.")


class TemporalSphericalStereoRenderer(nn.Module):
    """Render current and neighboring left evidence into one current right-eye view."""

    def __init__(
        self,
        renderer: SphericalStereoRenderer,
        fusion: TemporalEvidenceFusion | None = None,
    ) -> None:
        super().__init__()
        self.renderer = renderer
        self.fusion = fusion or TemporalEvidenceFusion()

    def forward(
        self,
        left: Tensor,
        depth_left: Tensor,
        source_projection: ProjectionModel,
        transform_right_from_left: Tensor,
        neighbors: Sequence[NeighborFrameEvidence] = (),
        confidence_left: Tensor | None = None,
        *,
        depth_representation: DepthRepresentation | None = None,
    ) -> SphericalStereoRenderOutput:
        current = self.renderer(
            left,
            depth_left,
            source_projection,
            transform_right_from_left,
            confidence_left,
            depth_representation=depth_representation,
        )
        if not neighbors:
            return current
        rendered_neighbors = [
            self.renderer(
                item.left,
                item.depth_left,
                item.source_projection,
                item.transform_target_right_from_neighbor_left,
                item.confidence_left,
                depth_representation=item.depth_representation,
            )
            for item in neighbors
        ]
        return self.fusion.fuse(
            current,
            rendered_neighbors,
            [item.temporal_offset for item in neighbors],
        )


__all__ = [
    "NeighborFrameEvidence",
    "TemporalEvidenceFusion",
    "TemporalEvidenceFusionConfig",
    "TemporalSphericalStereoRenderer",
]
