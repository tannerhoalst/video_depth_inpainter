"""Pole-safe overlapping tangent-face atlas for the forward VR180 hemisphere."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import torch
from torch import Tensor
from torch.nn import functional as F

from .projections import VR180Projection


class TangentFace(IntEnum):
    FRONT = 0
    RIGHT = 1
    LEFT = 2
    UP = 3
    DOWN = 4


@dataclass(frozen=True)
class TangentAtlas:
    """Five overlapping 90° tangent faces covering only the front hemisphere."""

    face_size: int
    overlap_px: float = 2.0

    def __post_init__(self) -> None:
        if self.face_size <= 0:
            raise ValueError("face_size must be positive.")
        if self.overlap_px < 0:
            raise ValueError("overlap_px must be non-negative.")

    def project(self, directions: Tensor) -> tuple[Tensor, Tensor]:
        """Project ``[B,N,3]`` unit directions onto every overlapping face."""
        if directions.ndim != 3 or directions.shape[-1] != 3:
            raise ValueError("directions must have shape [B,N,3].")
        x, y, z = directions.unbind(dim=-1)
        epsilon = torch.finfo(directions.dtype).eps
        denominators = torch.stack((z, x, -x, -y, y), dim=1)
        safe = denominators.clamp_min(epsilon)
        horizontal = torch.stack((x / safe[:, 0], -z / safe[:, 1], z / safe[:, 2],
                                  x / safe[:, 3], x / safe[:, 4]), dim=1)
        vertical = torch.stack((y / safe[:, 0], y / safe[:, 1], y / safe[:, 2],
                                z / safe[:, 3], -z / safe[:, 4]), dim=1)
        limit = 1 + 2 * self.overlap_px / self.face_size
        valid = (
            (denominators > epsilon)
            & (horizontal.abs() <= limit)
            & (vertical.abs() <= limit)
            & (z[:, None] >= 0)
            & torch.isfinite(horizontal)
            & torch.isfinite(vertical)
        )
        pixels = torch.stack(
            (
                self.face_size * (horizontal + 1) * 0.5 - 0.5,
                self.face_size * (vertical + 1) * 0.5 - 0.5,
            ),
            dim=-1,
        )
        return pixels, valid

    def primary_face_pixels(self, directions: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return the canonical face and face pixel for front-hemisphere rays."""
        if directions.shape[-1] != 3:
            raise ValueError("directions must end in dimension 3.")
        x, y, z = directions.unbind(dim=-1)
        abs_x, abs_y, abs_z = x.abs(), y.abs(), z.abs()
        z_primary = (abs_z >= abs_x) & (abs_z >= abs_y)
        x_primary = (~z_primary) & (abs_x >= abs_y)
        face = torch.where(
            z_primary,
            torch.full_like(x, int(TangentFace.FRONT), dtype=torch.long),
            torch.where(
                x_primary,
                torch.where(
                    x >= 0,
                    torch.full_like(x, int(TangentFace.RIGHT), dtype=torch.long),
                    torch.full_like(x, int(TangentFace.LEFT), dtype=torch.long),
                ),
                torch.where(
                    y < 0,
                    torch.full_like(x, int(TangentFace.UP), dtype=torch.long),
                    torch.full_like(x, int(TangentFace.DOWN), dtype=torch.long),
                ),
            ),
        )
        epsilon = torch.finfo(directions.dtype).eps
        denominator = torch.stack((z, x, -x, -y, y), dim=-1).gather(
            -1, face.unsqueeze(-1)
        ).squeeze(-1).clamp_min(epsilon)
        horizontal_all = torch.stack((x, -z, z, x, x), dim=-1) / denominator.unsqueeze(-1)
        vertical_all = torch.stack((y, y, y, z, -z), dim=-1) / denominator.unsqueeze(-1)
        horizontal = horizontal_all.gather(-1, face.unsqueeze(-1)).squeeze(-1)
        vertical = vertical_all.gather(-1, face.unsqueeze(-1)).squeeze(-1)
        pixels = torch.stack(
            (
                self.face_size * (horizontal + 1) * 0.5 - 0.5,
                self.face_size * (vertical + 1) * 0.5 - 0.5,
            ),
            dim=-1,
        )
        valid = (z >= 0) & torch.isfinite(pixels).all(dim=-1)
        return face, pixels, valid

    def sample_vr180(
        self,
        atlas: Tensor,
        projection: VR180Projection,
        *,
        mode: str = "bilinear",
    ) -> Tensor:
        """Sample ``[B,5,C,S,S]`` atlas data into half-equirectangular output."""
        if atlas.ndim != 5 or atlas.shape[1] != 5:
            raise ValueError("atlas must have shape [B,5,C,S,S].")
        if atlas.shape[-2:] != (self.face_size, self.face_size):
            raise ValueError("atlas spatial size does not match face_size.")
        batch, _, channels, _, _ = atlas.shape
        pixels = projection.pixel_grid(device=atlas.device, dtype=atlas.dtype)
        rays, _ = projection.pixel_to_unit_ray(pixels)
        face, face_pixels, valid = self.primary_face_pixels(rays)
        grid = face_pixels.clone()
        grid[..., 0] = 2 * (grid[..., 0] + 0.5) / self.face_size - 1
        grid[..., 1] = 2 * (grid[..., 1] + 0.5) / self.face_size - 1
        result = atlas.new_zeros((batch, channels, projection.height, projection.width))
        for face_index in range(5):
            sampled = F.grid_sample(
                atlas[:, face_index],
                grid.unsqueeze(0).expand(batch, -1, -1, -1),
                mode=mode,
                padding_mode="zeros",
                align_corners=False,
            )
            mask = ((face == face_index) & valid).to(atlas.dtype)
            result += sampled * mask.unsqueeze(0).unsqueeze(0)
        return result


__all__ = ["TangentAtlas", "TangentFace"]
