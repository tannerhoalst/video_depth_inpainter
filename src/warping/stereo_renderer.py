from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class RectilinearStereoRendererConfig:
    min_depth_m: float = 0.05
    max_depth_m: float = 500.0
    z_tolerance_m: float = 0.01
    relative_z_tolerance: float = 0.002
    minimum_splat_weight: float = 1e-4
    coverage_threshold: float = 1e-3
    edge_threshold: float = 0.03
    edge_dilation_px: int = 1
    bound_depth_discontinuity_m: float = 0.02
    bound_relative_discontinuity: float = 0.01
    bound_separation_m: float = 1e-3
    bound_max_gap_px: int = 64

    def __post_init__(self) -> None:
        if not 0 < self.min_depth_m < self.max_depth_m:
            raise ValueError("Expected 0 < min_depth_m < max_depth_m.")
        if self.z_tolerance_m < 0 or self.relative_z_tolerance < 0:
            raise ValueError("Z-buffer tolerances must be non-negative.")
        if self.bound_depth_discontinuity_m < 0 or self.bound_relative_discontinuity < 0:
            raise ValueError("Depth-bound discontinuity thresholds must be non-negative.")
        if self.bound_separation_m < 0:
            raise ValueError("bound_separation_m must be non-negative.")
        if self.bound_max_gap_px < 1:
            raise ValueError("bound_max_gap_px must be positive.")


@dataclass(frozen=True)
class RectilinearStereoRenderOutput:
    right_warped: Tensor
    target_depth: Tensor
    target_depth_valid: Tensor
    coverage: Tensor
    disocclusion: Tensor
    collision: Tensor
    edge_uncertainty: Tensor
    confidence: Tensor
    source_uv: Tensor
    provenance: Tensor
    source_valid: Tensor
    occluder_depth_lower_bound: Tensor
    occluder_bound_valid: Tensor

    @property
    def inpaint_mask(self) -> Tensor:
        return self.disocclusion | self.collision | self.edge_uncertainty


def _as_batched(matrix: Tensor, batch: int, shape: tuple[int, int], name: str) -> Tensor:
    if matrix.ndim == 2:
        matrix = matrix.unsqueeze(0)
    if matrix.shape == (1, *shape) and batch > 1:
        matrix = matrix.expand(batch, -1, -1)
    if matrix.shape != (batch, *shape):
        raise ValueError(f"{name} must have shape [B,{shape[0]},{shape[1]}].")
    return matrix


class RectilinearStereoRenderer(nn.Module):
    """Calibrated pinhole left-eye to right-eye renderer.

    ``transform_right_from_left`` maps physical left-camera points into the physical
    right camera. Comfort constraints must be applied by selecting that transform at
    shot level; the renderer never modifies projected pixels independently.
    """

    def __init__(self, config: RectilinearStereoRendererConfig | None = None) -> None:
        super().__init__()
        self.config = config or RectilinearStereoRendererConfig()

    def forward(
        self,
        left: Tensor,
        depth_left: Tensor,
        intrinsics_left: Tensor,
        intrinsics_right: Tensor,
        transform_right_from_left: Tensor,
        confidence_left: Tensor | None = None,
    ) -> RectilinearStereoRenderOutput:
        if left.ndim != 4:
            raise ValueError("left must have shape [B,C,H,W].")
        batch, channels, height, width = left.shape
        if depth_left.ndim == 4 and depth_left.shape[1] == 1:
            depth_left = depth_left[:, 0]
        if depth_left.shape != (batch, height, width):
            raise ValueError("depth_left must have shape [B,H,W].")
        geometry_dtype = (
            torch.float32 if left.dtype in {torch.float16, torch.bfloat16} else left.dtype
        )
        intrinsics_left = _as_batched(intrinsics_left, batch, (3, 3), "intrinsics_left").to(
            device=left.device, dtype=geometry_dtype
        )
        intrinsics_right = _as_batched(intrinsics_right, batch, (3, 3), "intrinsics_right").to(
            device=left.device, dtype=geometry_dtype
        )
        transform = _as_batched(
            transform_right_from_left, batch, (4, 4), "transform_right_from_left"
        ).to(device=left.device, dtype=geometry_dtype)
        if not torch.isfinite(intrinsics_left).all() or not torch.isfinite(intrinsics_right).all():
            raise ValueError("Camera intrinsics must be finite.")
        if not torch.isfinite(transform).all():
            raise ValueError("transform_right_from_left must be finite.")
        if torch.any(torch.linalg.det(intrinsics_left).abs() <= 1e-8) or torch.any(
            torch.linalg.det(intrinsics_right).abs() <= 1e-8
        ):
            raise ValueError("Camera intrinsics must be invertible.")
        depth = depth_left.to(device=left.device, dtype=geometry_dtype)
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

        y, x = torch.meshgrid(
            torch.arange(height, device=left.device, dtype=geometry_dtype),
            torch.arange(width, device=left.device, dtype=geometry_dtype),
            indexing="ij",
        )
        pixels = torch.stack((x, y, torch.ones_like(x)), dim=0).reshape(1, 3, -1)
        pixels = pixels.expand(batch, -1, -1)
        points_left = (torch.linalg.inv(intrinsics_left) @ pixels) * depth.reshape(batch, 1, -1)
        points_right = transform[:, :3, :3] @ points_left + transform[:, :3, 3:4]
        z = points_right[:, 2]
        projected = intrinsics_right @ points_right
        u = projected[:, 0] / z.clamp_min(1e-8)
        v = projected[:, 1] / z.clamp_min(1e-8)
        source_valid = (
            torch.isfinite(depth.reshape(batch, -1))
            & (depth.reshape(batch, -1) >= self.config.min_depth_m)
            & (depth.reshape(batch, -1) <= self.config.max_depth_m)
            & torch.isfinite(u)
            & torch.isfinite(v)
            & torch.isfinite(z)
            & (z > self.config.min_depth_m)
            & torch.isfinite(left).all(dim=1).reshape(batch, -1)
        )
        return self._splat(
            left,
            depth,
            confidence,
            u,
            v,
            z,
            source_valid,
            channels,
            height,
            width,
        )

    def _splat(
        self,
        left: Tensor,
        depth: Tensor,
        confidence: Tensor,
        u: Tensor,
        v: Tensor,
        z: Tensor,
        source_valid: Tensor,
        channels: int,
        height: int,
        width: int,
    ) -> RectilinearStereoRenderOutput:
        batch, source_count = u.shape
        u0 = torch.floor(u)
        v0 = torch.floor(v)
        neighbors_u = torch.stack((u0, u0 + 1, u0, u0 + 1), dim=-1)
        neighbors_v = torch.stack((v0, v0, v0 + 1, v0 + 1), dim=-1)
        du = u.unsqueeze(-1) - u0.unsqueeze(-1)
        dv = v.unsqueeze(-1) - v0.unsqueeze(-1)
        weights = torch.stack(
            (
                (1 - du[..., 0]) * (1 - dv[..., 0]),
                du[..., 0] * (1 - dv[..., 0]),
                (1 - du[..., 0]) * dv[..., 0],
                du[..., 0] * dv[..., 0],
            ),
            dim=-1,
        )
        in_bounds = (
            (neighbors_u >= 0) & (neighbors_u < width) & (neighbors_v >= 0) & (neighbors_v < height)
        )
        # A foreground fringe that cannot establish coverage must not win the
        # z-buffer and discard a well-supported background sample. Otherwise its
        # tiny weight fails the later coverage test, creating a false hole that
        # mask dilation expands into a square inpainting patch.
        minimum_weight = max(self.config.minimum_splat_weight, self.config.coverage_threshold)
        valid = source_valid.unsqueeze(-1) & in_bounds & (weights >= minimum_weight)
        target = (neighbors_v.long() * width + neighbors_u.long()).clamp(0, height * width - 1)
        offsets = torch.arange(batch, device=left.device).reshape(batch, 1, 1) * (height * width)
        target_global = (target + offsets).reshape(-1)
        valid_flat = valid.reshape(-1)
        target_global = torch.where(valid_flat, target_global, torch.zeros_like(target_global))
        z_candidates = z.unsqueeze(-1).expand(-1, -1, 4).reshape(-1)
        inf = torch.full_like(z_candidates, float("inf"))
        z_candidates = torch.where(valid_flat, z_candidates, inf)
        output_count = batch * height * width
        min_z = torch.full(
            (output_count,), float("inf"), device=left.device, dtype=z.dtype
        ).scatter_reduce_(0, target_global, z_candidates, reduce="amin", include_self=True)
        max_z = torch.full(
            (output_count,), -float("inf"), device=left.device, dtype=z.dtype
        ).scatter_reduce_(
            0,
            target_global,
            torch.where(valid_flat, z_candidates, -inf),
            reduce="amax",
            include_self=True,
        )
        visible_tolerance = self.config.z_tolerance_m + self.config.relative_z_tolerance * min_z[
            target_global
        ].clamp_min(0)
        visible = valid_flat & (z_candidates <= min_z[target_global] + visible_tolerance)
        splat_weight = torch.where(
            visible, weights.reshape(-1), torch.zeros_like(weights.reshape(-1))
        )

        denominator = torch.zeros(
            output_count, device=left.device, dtype=splat_weight.dtype
        ).scatter_add_(0, target_global, splat_weight)
        finite_left = torch.where(torch.isfinite(left), left, torch.zeros_like(left))
        source_values = (
            finite_left.to(weights.dtype).permute(0, 2, 3, 1).reshape(batch, source_count, channels)
        )
        source_values = source_values.unsqueeze(2).expand(-1, -1, 4, -1).reshape(-1, channels)
        numerator = torch.zeros(
            output_count, channels, device=left.device, dtype=splat_weight.dtype
        )
        numerator.scatter_add_(
            0,
            target_global[:, None].expand(-1, channels),
            source_values * splat_weight[:, None],
        )
        right = (
            (numerator / denominator.clamp_min(1e-8)[:, None])
            .reshape(batch, height, width, channels)
            .permute(0, 3, 1, 2)
        )
        coverage = denominator.reshape(batch, height, width) >= self.config.coverage_threshold

        confidence_values = confidence.reshape(batch, source_count).unsqueeze(-1).expand(-1, -1, 4)
        confidence_sum = torch.zeros_like(denominator).scatter_add_(
            0, target_global, confidence_values.reshape(-1) * splat_weight
        )
        confidence_out = (confidence_sum / denominator.clamp_min(1e-8)).reshape(
            batch, height, width
        )
        target_depth = torch.where(torch.isfinite(min_z), min_z, torch.zeros_like(min_z)).reshape(
            batch, height, width
        )
        collision = (
            torch.isfinite(min_z)
            & torch.isfinite(max_z)
            & (max_z - min_z > self.config.z_tolerance_m)
        ).reshape(batch, height, width)

        edge_source = self._depth_edges(depth)
        edge_values = edge_source.reshape(batch, source_count).unsqueeze(-1).expand(-1, -1, 4)
        edge_sum = torch.zeros_like(denominator).scatter_add_(
            0, target_global, edge_values.reshape(-1) * splat_weight
        )
        edge_target = (edge_sum / denominator.clamp_min(1e-8)).reshape(batch, height, width)
        edge_uncertainty = edge_target >= self.config.edge_threshold
        if self.config.edge_dilation_px > 0:
            kernel = 2 * self.config.edge_dilation_px + 1
            edge_uncertainty = (
                F.max_pool2d(
                    edge_uncertainty[:, None].to(splat_weight.dtype),
                    kernel,
                    stride=1,
                    padding=self.config.edge_dilation_px,
                )[:, 0]
                > 0
            )

        source_index = torch.arange(source_count, device=left.device).reshape(1, -1, 1)
        source_index = source_index.expand(batch, -1, 4).reshape(-1)
        sentinel = torch.full_like(source_index, source_count)
        maximum_weight = torch.zeros(
            output_count, device=left.device, dtype=splat_weight.dtype
        ).scatter_reduce_(
            0,
            target_global,
            splat_weight,
            reduce="amax",
            include_self=True,
        )
        dominant = visible & (splat_weight >= maximum_weight[target_global])
        winner_candidate = torch.where(dominant, source_index, sentinel)
        provenance = torch.full(
            (output_count,), source_count, device=left.device, dtype=torch.long
        ).scatter_reduce_(0, target_global, winner_candidate, reduce="amin", include_self=True)
        provenance = torch.where(provenance < source_count, provenance, -1).reshape(
            batch, height, width
        )
        source_uv = torch.stack(
            (
                torch.remainder(provenance, width),
                torch.div(provenance, width, rounding_mode="floor"),
            ),
            dim=-1,
        ).to(target_depth.dtype)
        source_uv = torch.where(
            (provenance >= 0).unsqueeze(-1),
            source_uv,
            torch.full_like(source_uv, -1),
        )
        occluder_depth_lower_bound, occluder_bound_valid = self._occluder_depth_bounds(
            target_depth,
            coverage,
        )
        return RectilinearStereoRenderOutput(
            right_warped=right,
            target_depth=target_depth,
            target_depth_valid=coverage,
            coverage=coverage,
            disocclusion=~coverage,
            collision=collision,
            edge_uncertainty=edge_uncertainty,
            confidence=torch.where(coverage, confidence_out, torch.zeros_like(confidence_out)),
            source_uv=source_uv,
            provenance=provenance,
            source_valid=source_valid.reshape(batch, height, width),
            occluder_depth_lower_bound=occluder_depth_lower_bound,
            occluder_bound_valid=occluder_bound_valid,
        )

    def _occluder_depth_bounds(
        self,
        target_depth: Tensor,
        coverage: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Attribute interior horizontal disocclusions to a bracketing depth edge.

        Rectified stereo disocclusions appear between projected surfaces along an epipolar
        scanline. A valid attribution requires visible support on both sides of one contiguous
        uncovered run and a material depth discontinuity between those supports. This excludes
        image-border holes and does not morphologically propagate arbitrary nearby depth.
        """

        batch, height, width = target_depth.shape
        del batch, height
        x = torch.arange(width, device=target_depth.device).reshape(1, 1, width)
        left_markers = torch.where(coverage, x, torch.full_like(x, -1))
        left_indices = torch.cummax(left_markers, dim=-1).values
        right_markers = torch.where(coverage, x, torch.full_like(x, width))
        right_indices = torch.flip(
            torch.cummin(torch.flip(right_markers, dims=(-1,)), dim=-1).values,
            dims=(-1,),
        )

        has_left = left_indices >= 0
        has_right = right_indices < width
        left_depth = torch.gather(target_depth, -1, left_indices.clamp(0, width - 1))
        right_depth = torch.gather(target_depth, -1, right_indices.clamp(0, width - 1))
        foreground_depth = torch.minimum(left_depth, right_depth)
        depth_difference = torch.abs(left_depth - right_depth)
        discontinuity_threshold = (
            self.config.bound_depth_discontinuity_m
            + self.config.bound_relative_discontinuity * foreground_depth
        )
        gap_width = right_indices - left_indices - 1
        valid = (
            ~coverage
            & has_left
            & has_right
            & (gap_width > 0)
            & (gap_width <= self.config.bound_max_gap_px)
            & (depth_difference > discontinuity_threshold)
            & torch.isfinite(foreground_depth)
            & (foreground_depth >= self.config.min_depth_m)
        )
        separation = torch.minimum(
            torch.full_like(foreground_depth, self.config.bound_separation_m),
            0.5 * depth_difference,
        )
        lower_bound = foreground_depth + separation
        return (
            torch.where(valid, lower_bound, torch.zeros_like(lower_bound)),
            valid,
        )

    @staticmethod
    def _depth_edges(depth: Tensor) -> Tensor:
        inverse = torch.where(depth > 0, depth.reciprocal(), torch.zeros_like(depth))
        dx = F.pad((inverse[:, :, 1:] - inverse[:, :, :-1]).abs(), (0, 1, 0, 0))
        dy = F.pad((inverse[:, 1:, :] - inverse[:, :-1, :]).abs(), (0, 0, 0, 1))
        edge = torch.maximum(dx, dy)
        return torch.where(torch.isfinite(edge), edge, torch.ones_like(edge))


__all__ = [
    "RectilinearStereoRenderOutput",
    "RectilinearStereoRenderer",
    "RectilinearStereoRendererConfig",
]
