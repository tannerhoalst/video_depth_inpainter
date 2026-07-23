"""Left-eye to right-eye immersive VR180 renderer."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from importlib import import_module

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .projections import DepthRepresentation, ProjectionModel, VR180Projection
from .tangent_atlas import TangentAtlas

try:  # The deterministic Torch fallback remains available on CPU-only installs.
    _spherical_splat_cuda = import_module("warping.spherical_splat_cuda")
except ImportError:  # pragma: no cover - depends on optional compiled extension
    _spherical_splat_cuda = None


class RenderProvenance(IntEnum):
    MISSING = 0
    LEFT_SOURCE = 1
    LEFT_BLEND = 2
    TEMPORAL_NEIGHBOR = 3
    GENERATED = 4


@dataclass(frozen=True)
class SphericalStereoRendererConfig:
    output_width: int
    output_height: int
    atlas_face_size: int | None = None
    atlas_overlap_px: float = 2.0
    minimum_range_m: float = 0.05
    maximum_range_m: float = 500.0
    range_tolerance_m: float = 0.01
    relative_range_tolerance: float = 0.002
    splat_radius_px: float = 1.5
    splat_sigma_px: float = 0.7
    depth_edge_threshold: float = 0.03
    depth_edge_radius_scale: float = 0.5
    minimum_splat_weight: float = 1e-4
    coverage_threshold: float = 1e-3
    edge_dilation_px: int = 1
    source_chunk_size: int = 32768

    def __post_init__(self) -> None:
        if self.output_width <= 0 or self.output_height <= 0:
            raise ValueError("Output dimensions must be positive.")
        if self.atlas_face_size is not None and self.atlas_face_size <= 0:
            raise ValueError("atlas_face_size must be positive when provided.")
        if not 0 < self.minimum_range_m < self.maximum_range_m:
            raise ValueError("Expected 0 < minimum_range_m < maximum_range_m.")
        if self.range_tolerance_m < 0 or self.relative_range_tolerance < 0:
            raise ValueError("Range-buffer tolerances must be non-negative.")
        if self.splat_radius_px <= 0 or self.splat_sigma_px <= 0:
            raise ValueError("EWA splat radius and sigma must be positive.")
        if not 0 < self.depth_edge_radius_scale <= 1:
            raise ValueError("depth_edge_radius_scale must lie in (0,1].")
        if self.edge_dilation_px < 0 or self.source_chunk_size <= 0:
            raise ValueError("edge_dilation_px must be non-negative and chunk size positive.")

    @property
    def face_size(self) -> int:
        if self.atlas_face_size is not None:
            return self.atlas_face_size
        return max((self.output_width + 1) // 2, (self.output_height + 1) // 2)


@dataclass(frozen=True)
class SphericalStereoRenderOutput:
    right_warped: Tensor
    target_range: Tensor
    coverage: Tensor
    disocclusion: Tensor
    collision: Tensor
    edge_uncertainty: Tensor
    confidence: Tensor
    provenance: Tensor
    source_uv: Tensor
    atlas_face: Tensor
    source_valid: Tensor
    solid_angle: Tensor

    @property
    def inpaint_mask(self) -> Tensor:
        return self.disocclusion | self.collision | self.edge_uncertainty


@dataclass(frozen=True)
class _AtlasRender:
    color: Tensor
    target_range: Tensor
    coverage: Tensor
    collision: Tensor
    edge: Tensor
    confidence: Tensor
    source_uv: Tensor
    contribution_count: Tensor


def _as_transform(
    transform: Tensor,
    batch: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    if transform.ndim == 2:
        transform = transform.unsqueeze(0)
    if transform.shape[0] == 1 and batch > 1:
        transform = transform.expand(batch, -1, -1)
    if transform.shape != (batch, 4, 4):
        raise ValueError("transform_right_from_left must have shape [B,4,4] or [4,4].")
    transform = transform.to(device=device, dtype=dtype)
    if not torch.isfinite(transform).all():
        raise ValueError("transform_right_from_left contains non-finite values.")
    return transform


class SphericalStereoRenderer(nn.Module):
    """Render a physical right-eye VR180 view from a depth-equipped left eye.

    Visibility is resolved by right-eye Euclidean range on overlapping tangent
    faces. Half-equirectangular conversion is only a final sampling operation.
    """

    def __init__(self, config: SphericalStereoRendererConfig) -> None:
        super().__init__()
        self.config = config
        self.output_projection = VR180Projection(config.output_width, config.output_height)
        self.atlas = TangentAtlas(config.face_size, config.atlas_overlap_px)

    def forward(
        self,
        left: Tensor,
        depth_left: Tensor,
        source_projection: ProjectionModel,
        transform_right_from_left: Tensor,
        confidence_left: Tensor | None = None,
        *,
        depth_representation: DepthRepresentation | None = None,
    ) -> SphericalStereoRenderOutput:
        if left.ndim != 4:
            raise ValueError("left must have shape [B,C,H,W].")
        batch, channels, height, width = left.shape
        if (height, width) != (source_projection.height, source_projection.width):
            raise ValueError("left size must match source_projection.")
        if depth_left.ndim == 4 and depth_left.shape[1] == 1:
            depth_left = depth_left[:, 0]
        if depth_left.shape != (batch, height, width):
            raise ValueError("depth_left must have shape [B,H,W].")
        geometry_dtype = (
            torch.float32 if left.dtype in {torch.float16, torch.bfloat16} else left.dtype
        )
        depth = depth_left.to(device=left.device, dtype=geometry_dtype)
        transform = _as_transform(
            transform_right_from_left, batch, device=left.device, dtype=geometry_dtype
        )
        if confidence_left is None:
            confidence = torch.ones_like(depth)
        else:
            confidence_input = confidence_left
            if confidence_input.ndim == 4 and confidence_input.shape[1] == 1:
                confidence_input = confidence_input[:, 0]
            if confidence_input.shape != depth.shape:
                raise ValueError("confidence_left must have shape [B,H,W].")
            confidence = confidence_input.to(device=left.device, dtype=geometry_dtype)
            if not torch.isfinite(confidence).all() or torch.any(
                (confidence < 0) | (confidence > 1)
            ):
                raise ValueError("confidence_left must be finite and lie in [0,1].")

        grid = source_projection.pixel_grid(device=left.device, dtype=geometry_dtype)
        pixels = grid.reshape(1, -1, 2).expand(batch, -1, -1)
        points_left, projection_valid = source_projection.unproject(
            pixels,
            depth.reshape(batch, -1),
            depth_representation,
        )
        points_right = (
            transform[:, None, :3, :3] @ points_left.unsqueeze(-1)
        ).squeeze(-1) + transform[:, None, :3, 3]
        target_range = torch.linalg.vector_norm(points_right, dim=-1)
        directions = points_right / target_range.clamp_min(1e-8).unsqueeze(-1)
        source_valid = (
            projection_valid
            & torch.isfinite(target_range)
            & (target_range >= self.config.minimum_range_m)
            & (target_range <= self.config.maximum_range_m)
            & (directions[..., 2] >= 0)
            & torch.isfinite(left).all(dim=1).reshape(batch, -1)
        )
        atlas_pixels, atlas_valid = self.atlas.project(directions)
        atlas_valid &= source_valid[:, None]
        edge = self._relative_depth_edges(depth).reshape(batch, -1)
        finite_left = torch.where(torch.isfinite(left), left, torch.zeros_like(left))
        source_values = finite_left.to(geometry_dtype).permute(0, 2, 3, 1).reshape(
            batch, -1, channels
        )
        atlas_render = self._splat_atlas(
            source_values,
            confidence.reshape(batch, -1),
            pixels,
            edge,
            atlas_pixels,
            target_range[:, None].expand(-1, 5, -1),
            atlas_valid,
        )
        return self._to_vr180(atlas_render, source_valid.reshape(batch, height, width), left.dtype)

    def _candidate_geometry(
        self,
        pixels: Tensor,
        edge: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        bound = int(torch.ceil(torch.tensor(self.config.splat_radius_px)).item())
        offsets_1d = torch.arange(
            -bound + 1, bound + 1, device=pixels.device, dtype=pixels.dtype
        )
        offset_y, offset_x = torch.meshgrid(offsets_1d, offsets_1d, indexing="ij")
        offsets = torch.stack((offset_x, offset_y), dim=-1).reshape(1, 1, 1, -1, 2)
        base = torch.floor(pixels).unsqueeze(-2)
        neighbors = base + offsets
        delta = pixels.unsqueeze(-2) - neighbors
        edge_scale = torch.where(
            edge[:, None, :, None] >= self.config.depth_edge_threshold,
            edge.new_tensor(self.config.depth_edge_radius_scale),
            edge.new_tensor(1.0),
        )
        radius = self.config.splat_radius_px * edge_scale
        sigma = self.config.splat_sigma_px * edge_scale.clamp_min(0.35)
        distance_squared = delta.square().sum(dim=-1)
        weights = torch.exp(-0.5 * distance_squared / sigma.square())
        footprint_valid = distance_squared <= radius.square()
        return neighbors[..., 0], neighbors[..., 1], weights, footprint_valid

    def _splat_atlas(
        self,
        source_values: Tensor,
        source_confidence: Tensor,
        source_pixels: Tensor,
        source_edge: Tensor,
        atlas_pixels: Tensor,
        target_range: Tensor,
        atlas_valid: Tensor,
    ) -> _AtlasRender:
        batch, faces, source_count = target_range.shape
        channels = source_values.shape[-1]
        size = self.config.face_size
        plane_size = size * size
        output_count = batch * faces * plane_size
        if source_values.is_cuda and _spherical_splat_cuda is not None:
            raw = _spherical_splat_cuda.forward(
                source_values.contiguous(),
                source_confidence.contiguous(),
                source_edge.contiguous(),
                source_pixels.contiguous(),
                atlas_pixels.contiguous(),
                target_range.contiguous(),
                atlas_valid.contiguous(),
                size,
                self.config.splat_radius_px,
                self.config.splat_sigma_px,
                self.config.depth_edge_threshold,
                self.config.depth_edge_radius_scale,
                self.config.minimum_splat_weight,
                self.config.range_tolerance_m,
                self.config.relative_range_tolerance,
            )
            return self._assemble_atlas_render(
                raw[0],
                raw[1],
                raw[2],
                raw[3],
                raw[4],
                raw[5],
                raw[6],
                raw[7],
                batch,
                faces,
                channels,
                size,
            )
        min_range = target_range.new_full((output_count,), float("inf"))
        max_range = target_range.new_full((output_count,), -float("inf"))
        plane_offsets = (
            torch.arange(batch * faces, device=target_range.device).reshape(batch, faces, 1, 1)
            * plane_size
        )

        for start in range(0, source_count, self.config.source_chunk_size):
            stop = min(start + self.config.source_chunk_size, source_count)
            u, v, weights, footprint = self._candidate_geometry(
                atlas_pixels[:, :, start:stop], source_edge[:, start:stop]
            )
            valid = (
                atlas_valid[:, :, start:stop, None]
                & footprint
                & (weights >= self.config.minimum_splat_weight)
                & (u >= 0)
                & (u < size)
                & (v >= 0)
                & (v < size)
            )
            target = (v.long() * size + u.long()).clamp(0, plane_size - 1) + plane_offsets
            candidate_range = target_range[:, :, start:stop, None].expand_as(weights)
            min_range.scatter_reduce_(
                0,
                target.reshape(-1),
                torch.where(valid, candidate_range, float("inf")).reshape(-1),
                reduce="amin",
                include_self=True,
            )
            max_range.scatter_reduce_(
                0,
                target.reshape(-1),
                torch.where(valid, candidate_range, -float("inf")).reshape(-1),
                reduce="amax",
                include_self=True,
            )

        denominator = target_range.new_zeros(output_count)
        numerator = target_range.new_zeros((output_count, channels))
        confidence_sum = target_range.new_zeros(output_count)
        edge_sum = target_range.new_zeros(output_count)
        source_uv_sum = target_range.new_zeros((output_count, 2))
        contribution_count = target_range.new_zeros(output_count)
        for start in range(0, source_count, self.config.source_chunk_size):
            stop = min(start + self.config.source_chunk_size, source_count)
            u, v, weights, footprint = self._candidate_geometry(
                atlas_pixels[:, :, start:stop], source_edge[:, start:stop]
            )
            valid = (
                atlas_valid[:, :, start:stop, None]
                & footprint
                & (weights >= self.config.minimum_splat_weight)
                & (u >= 0)
                & (u < size)
                & (v >= 0)
                & (v < size)
            )
            target = (v.long() * size + u.long()).clamp(0, plane_size - 1) + plane_offsets
            target_flat = target.reshape(-1)
            candidate_range = target_range[:, :, start:stop, None].expand_as(weights)
            nearest = min_range[target_flat].reshape_as(candidate_range)
            tolerance = (
                self.config.range_tolerance_m
                + self.config.relative_range_tolerance * nearest
            )
            visible = valid & (candidate_range <= nearest + tolerance)
            splat_weight = torch.where(visible, weights, torch.zeros_like(weights))
            denominator.scatter_add_(0, target_flat, splat_weight.reshape(-1))

            candidates = source_values[:, None, start:stop, None].expand(
                -1, faces, -1, weights.shape[-1], -1
            )
            numerator.scatter_add_(
                0,
                target_flat[:, None].expand(-1, channels),
                (candidates * splat_weight.unsqueeze(-1)).reshape(-1, channels),
            )
            confidence_values = source_confidence[:, None, start:stop, None].expand_as(weights)
            confidence_sum.scatter_add_(
                0, target_flat, (confidence_values * splat_weight).reshape(-1)
            )
            edge_values = source_edge[:, None, start:stop, None].expand_as(weights)
            edge_sum.scatter_add_(0, target_flat, (edge_values * splat_weight).reshape(-1))
            uv_values = source_pixels[:, None, start:stop, None].expand(
                -1, faces, -1, weights.shape[-1], -1
            )
            source_uv_sum.scatter_add_(
                0,
                target_flat[:, None].expand(-1, 2),
                (uv_values * splat_weight.unsqueeze(-1)).reshape(-1, 2),
            )
            contribution_count.scatter_add_(0, target_flat, visible.reshape(-1).to(weights.dtype))

        return self._assemble_atlas_render(
            min_range,
            max_range,
            denominator,
            numerator,
            confidence_sum,
            edge_sum,
            source_uv_sum,
            contribution_count,
            batch,
            faces,
            channels,
            size,
        )

    def _assemble_atlas_render(
        self,
        min_range: Tensor,
        max_range: Tensor,
        denominator: Tensor,
        numerator: Tensor,
        confidence_sum: Tensor,
        edge_sum: Tensor,
        source_uv_sum: Tensor,
        contribution_count: Tensor,
        batch: int,
        faces: int,
        channels: int,
        size: int,
    ) -> _AtlasRender:
        shape = (batch, faces, size, size)
        safe_denominator = denominator.clamp_min(1e-8)
        coverage = denominator >= self.config.coverage_threshold
        color = (numerator / safe_denominator[:, None]).reshape(*shape, channels).permute(
            0, 1, 4, 2, 3
        )
        source_uv = (source_uv_sum / safe_denominator[:, None]).reshape(*shape, 2).permute(
            0, 1, 4, 2, 3
        )
        return _AtlasRender(
            color=color,
            target_range=torch.where(torch.isfinite(min_range), min_range, 0).reshape(shape),
            coverage=coverage.reshape(shape),
            collision=(
                torch.isfinite(min_range)
                & torch.isfinite(max_range)
                & (max_range - min_range > self.config.range_tolerance_m)
            ).reshape(shape),
            edge=(edge_sum / safe_denominator).reshape(shape),
            confidence=(confidence_sum / safe_denominator).reshape(shape),
            source_uv=source_uv,
            contribution_count=contribution_count.reshape(shape),
        )

    def _to_vr180(
        self,
        atlas: _AtlasRender,
        source_valid: Tensor,
        output_dtype: torch.dtype,
    ) -> SphericalStereoRenderOutput:
        coverage_float = atlas.coverage[:, :, None].to(atlas.color.dtype)
        sampled_weight = self.atlas.sample_vr180(coverage_float, self.output_projection)
        color_sum = self.atlas.sample_vr180(
            atlas.color * coverage_float, self.output_projection
        )
        right = color_sum / sampled_weight.clamp_min(1e-8)
        def nearest_scalar(value: Tensor) -> Tensor:
            return self.atlas.sample_vr180(
                value[:, :, None].to(atlas.color.dtype), self.output_projection, mode="nearest"
            )[:, 0]

        coverage = nearest_scalar(atlas.coverage) > 0.5
        target_range = nearest_scalar(atlas.target_range)
        collision = nearest_scalar(atlas.collision) > 0.5
        edge_value = nearest_scalar(atlas.edge)
        edge_uncertainty = edge_value >= self.config.depth_edge_threshold
        if self.config.edge_dilation_px > 0:
            kernel = 2 * self.config.edge_dilation_px + 1
            edge_uncertainty = F.max_pool2d(
                edge_uncertainty[:, None].to(atlas.color.dtype),
                kernel,
                stride=1,
                padding=self.config.edge_dilation_px,
            )[:, 0] > 0
        confidence = nearest_scalar(atlas.confidence)
        source_uv = self.atlas.sample_vr180(
            atlas.source_uv * coverage_float, self.output_projection
        ) / sampled_weight.clamp_min(1e-8)
        count = nearest_scalar(atlas.contribution_count)
        provenance = torch.where(
            coverage,
            torch.where(
                count > 1.5,
                torch.full_like(count, int(RenderProvenance.LEFT_BLEND), dtype=torch.long),
                torch.full_like(count, int(RenderProvenance.LEFT_SOURCE), dtype=torch.long),
            ),
            torch.full_like(count, int(RenderProvenance.MISSING), dtype=torch.long),
        )
        solid_angle = self.output_projection.solid_angle_weights(
            device=right.device, dtype=atlas.color.dtype
        ).expand(right.shape[0], -1, -1)
        output_pixels = self.output_projection.pixel_grid(
            device=right.device, dtype=atlas.color.dtype
        )
        output_rays, _ = self.output_projection.pixel_to_unit_ray(output_pixels)
        atlas_face, _, _ = self.atlas.primary_face_pixels(output_rays)
        return SphericalStereoRenderOutput(
            right_warped=right.to(output_dtype),
            target_range=torch.where(coverage, target_range, torch.zeros_like(target_range)),
            coverage=coverage,
            disocclusion=~coverage,
            collision=collision & coverage,
            edge_uncertainty=edge_uncertainty & coverage,
            confidence=torch.where(coverage, confidence, torch.zeros_like(confidence)),
            provenance=provenance,
            source_uv=source_uv.permute(0, 2, 3, 1),
            atlas_face=atlas_face.expand(right.shape[0], -1, -1),
            source_valid=source_valid,
            solid_angle=solid_angle,
        )

    @staticmethod
    def _relative_depth_edges(depth: Tensor) -> Tensor:
        horizontal = F.pad(
            (depth[:, :, 1:] - depth[:, :, :-1]).abs()
            / torch.minimum(depth[:, :, 1:].abs(), depth[:, :, :-1].abs()).clamp_min(1e-6),
            (0, 1, 0, 0),
        )
        vertical = F.pad(
            (depth[:, 1:, :] - depth[:, :-1, :]).abs()
            / torch.minimum(depth[:, 1:, :].abs(), depth[:, :-1, :].abs()).clamp_min(1e-6),
            (0, 0, 0, 1),
        )
        edge = torch.maximum(horizontal, vertical)
        return torch.where(torch.isfinite(edge), edge, torch.ones_like(edge))


__all__ = [
    "RenderProvenance",
    "SphericalStereoRenderOutput",
    "SphericalStereoRenderer",
    "SphericalStereoRendererConfig",
]
