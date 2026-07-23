"""Camera projection models used by rectilinear and immersive renderers.

Coordinates follow the computer-vision convention: +x right, +y down, +z forward.
Pixel coordinates refer to pixel centres and rays are always unit length.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum

import torch
from torch import Tensor


class DepthRepresentation(str, Enum):
    """Meaning of a scalar depth sample."""

    OPTICAL_AXIS = "optical_axis"
    RANGE = "range"


class ProjectionModel(ABC):
    """Bidirectional mapping between image pixels and camera-relative rays."""

    width: int
    height: int
    default_depth_representation: DepthRepresentation

    @abstractmethod
    def pixel_to_unit_ray(self, pixels: Tensor) -> tuple[Tensor, Tensor]:
        """Return unit rays and a validity mask for ``pixels[..., 2]``."""

    @abstractmethod
    def unit_ray_to_pixel(self, rays: Tensor) -> tuple[Tensor, Tensor]:
        """Return pixels and a validity mask for camera-relative ``rays[..., 3]``."""

    def pixel_grid(self, *, device: torch.device, dtype: torch.dtype) -> Tensor:
        y, x = torch.meshgrid(
            torch.arange(self.height, device=device, dtype=dtype),
            torch.arange(self.width, device=device, dtype=dtype),
            indexing="ij",
        )
        return torch.stack((x, y), dim=-1)

    def unproject(
        self,
        pixels: Tensor,
        depth: Tensor,
        representation: DepthRepresentation | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Lift image samples into camera coordinates."""
        rays, valid = self.pixel_to_unit_ray(pixels)
        mode = representation or self.default_depth_representation
        if mode is DepthRepresentation.RANGE:
            scale = depth
        elif mode is DepthRepresentation.OPTICAL_AXIS:
            scale = depth / rays[..., 2].clamp_min(torch.finfo(rays.dtype).eps)
            valid &= rays[..., 2] > 0
        else:  # pragma: no cover - Enum prevents this for typed callers
            raise ValueError(f"Unsupported depth representation: {mode}")
        points = rays * scale.unsqueeze(-1)
        valid &= torch.isfinite(points).all(dim=-1) & torch.isfinite(depth) & (depth > 0)
        return points, valid


def _check_size(width: int, height: int) -> None:
    if width <= 0 or height <= 0:
        raise ValueError("Projection width and height must be positive.")


def _expand_intrinsics(intrinsics: Tensor, leading_shape: tuple[int, ...]) -> Tensor:
    if intrinsics.shape[-2:] != (3, 3):
        raise ValueError("intrinsics must end in [3,3].")
    if intrinsics.ndim == 2:
        return intrinsics.expand(*leading_shape, 3, 3)
    batch_shape = intrinsics.shape[:-2]
    if len(batch_shape) > len(leading_shape):
        raise ValueError("intrinsics has too many batch dimensions for the input.")
    view_shape = (*batch_shape, *((1,) * (len(leading_shape) - len(batch_shape))), 3, 3)
    try:
        return intrinsics.reshape(view_shape).expand(*leading_shape, 3, 3)
    except RuntimeError as error:
        raise ValueError("intrinsics cannot broadcast to the input batch shape.") from error


def _apply_camera_matrix(matrix: Tensor, vectors: Tensor, *, inverse: bool = False) -> Tensor:
    """Apply one camera matrix per batch without expanding it per pixel."""
    operator = torch.linalg.inv(matrix) if inverse else matrix
    if operator.ndim == 2:
        return torch.einsum("ij,...j->...i", operator, vectors)
    if operator.ndim == 3 and vectors.ndim >= 2 and vectors.shape[0] == operator.shape[0]:
        return torch.einsum("bij,b...j->b...i", operator, vectors)
    raise ValueError("Batched intrinsics must match the first input batch dimension.")


@dataclass(frozen=True)
class PinholeProjection(ProjectionModel):
    """Calibrated rectilinear pinhole projection."""

    intrinsics: Tensor
    width: int
    height: int
    default_depth_representation: DepthRepresentation = DepthRepresentation.OPTICAL_AXIS

    def __post_init__(self) -> None:
        _check_size(self.width, self.height)
        if self.intrinsics.ndim not in {2, 3} or self.intrinsics.shape[-2:] != (3, 3):
            raise ValueError("intrinsics must have shape [3,3] or [B,3,3].")
        if not torch.isfinite(self.intrinsics).all():
            raise ValueError("intrinsics must be finite.")
        if torch.any(self.intrinsics[..., 0, 0] <= 0) or torch.any(
            self.intrinsics[..., 1, 1] <= 0
        ):
            raise ValueError("Pinhole focal lengths must be positive.")

    def pixel_to_unit_ray(self, pixels: Tensor) -> tuple[Tensor, Tensor]:
        if pixels.shape[-1] != 2:
            raise ValueError("pixels must end in dimension 2.")
        intrinsics = self.intrinsics.to(device=pixels.device, dtype=pixels.dtype)
        homogeneous = torch.cat((pixels, torch.ones_like(pixels[..., :1])), dim=-1)
        rays = _apply_camera_matrix(intrinsics, homogeneous, inverse=True)
        rays = torch.nn.functional.normalize(rays, dim=-1)
        valid = (
            torch.isfinite(rays).all(dim=-1)
            & (rays[..., 2] > 0)
            & (pixels[..., 0] >= -0.5)
            & (pixels[..., 0] < self.width - 0.5)
            & (pixels[..., 1] >= -0.5)
            & (pixels[..., 1] < self.height - 0.5)
        )
        return rays, valid

    def unit_ray_to_pixel(self, rays: Tensor) -> tuple[Tensor, Tensor]:
        if rays.shape[-1] != 3:
            raise ValueError("rays must end in dimension 3.")
        intrinsics = self.intrinsics.to(device=rays.device, dtype=rays.dtype)
        projected = _apply_camera_matrix(intrinsics, rays)
        z = projected[..., 2]
        pixels = projected[..., :2] / z.clamp_min(torch.finfo(rays.dtype).eps).unsqueeze(-1)
        valid = (
            torch.isfinite(pixels).all(dim=-1)
            & (rays[..., 2] > 0)
            & (pixels[..., 0] >= -0.5)
            & (pixels[..., 0] < self.width - 0.5)
            & (pixels[..., 1] >= -0.5)
            & (pixels[..., 1] < self.height - 0.5)
        )
        return pixels, valid


@dataclass(frozen=True)
class FisheyeProjection(ProjectionModel):
    """Kannala-Brandt fisheye projection with four radial coefficients."""

    intrinsics: Tensor
    width: int
    height: int
    distortion: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    maximum_angle_rad: float = torch.pi / 2
    default_depth_representation: DepthRepresentation = DepthRepresentation.RANGE

    def __post_init__(self) -> None:
        _check_size(self.width, self.height)
        if self.intrinsics.ndim not in {2, 3} or self.intrinsics.shape[-2:] != (3, 3):
            raise ValueError("intrinsics must have shape [3,3] or [B,3,3].")
        if not torch.isfinite(self.intrinsics).all():
            raise ValueError("intrinsics must be finite.")
        if torch.any(self.intrinsics[..., 0, 0] <= 0) or torch.any(
            self.intrinsics[..., 1, 1] <= 0
        ):
            raise ValueError("Fisheye focal lengths must be positive.")
        if not 0 < self.maximum_angle_rad <= torch.pi:
            raise ValueError("maximum_angle_rad must lie in (0, pi].")
        theta = torch.linspace(0, self.maximum_angle_rad, 129, dtype=torch.float64)
        radius = self._theta_to_radius(theta)
        if torch.any(radius[1:] <= radius[:-1]):
            raise ValueError("Fisheye distortion polynomial must be monotonic over its field.")

    def _theta_to_radius(self, theta: Tensor) -> Tensor:
        theta2 = theta.square()
        k1, k2, k3, k4 = self.distortion
        return theta * (
            1 + theta2 * (k1 + theta2 * (k2 + theta2 * (k3 + theta2 * k4)))
        )

    def _radius_to_theta(self, radius: Tensor) -> Tensor:
        theta = radius.clamp(0, self.maximum_angle_rad)
        k1, k2, k3, k4 = self.distortion
        for _ in range(8):
            theta2 = theta.square()
            polynomial = 1 + theta2 * (
                k1 + theta2 * (k2 + theta2 * (k3 + theta2 * k4))
            )
            derivative = 1 + theta2 * (
                3 * k1 + theta2 * (5 * k2 + theta2 * (7 * k3 + theta2 * 9 * k4))
            )
            theta = (theta - (theta * polynomial - radius) / derivative.clamp_min(1e-7)).clamp(
                0, self.maximum_angle_rad
            )
        return theta

    def pixel_to_unit_ray(self, pixels: Tensor) -> tuple[Tensor, Tensor]:
        if pixels.shape[-1] != 2:
            raise ValueError("pixels must end in dimension 2.")
        intrinsics = _expand_intrinsics(
            self.intrinsics.to(device=pixels.device, dtype=pixels.dtype), pixels.shape[:-1]
        )
        x = (pixels[..., 0] - intrinsics[..., 0, 2]) / intrinsics[..., 0, 0]
        y = (pixels[..., 1] - intrinsics[..., 1, 2]) / intrinsics[..., 1, 1]
        radius = torch.sqrt(x.square() + y.square())
        theta = self._radius_to_theta(radius)
        maximum_radius = self._theta_to_radius(radius.new_tensor(self.maximum_angle_rad))
        scale = torch.where(radius > 1e-8, torch.sin(theta) / radius, torch.ones_like(radius))
        rays = torch.stack((x * scale, y * scale, torch.cos(theta)), dim=-1)
        valid = (
            torch.isfinite(rays).all(dim=-1)
            & (theta <= self.maximum_angle_rad)
            & (radius <= maximum_radius)
            & (pixels[..., 0] >= -0.5)
            & (pixels[..., 0] < self.width - 0.5)
            & (pixels[..., 1] >= -0.5)
            & (pixels[..., 1] < self.height - 0.5)
        )
        return rays, valid

    def unit_ray_to_pixel(self, rays: Tensor) -> tuple[Tensor, Tensor]:
        rays = torch.nn.functional.normalize(rays, dim=-1)
        intrinsics = _expand_intrinsics(
            self.intrinsics.to(device=rays.device, dtype=rays.dtype), rays.shape[:-1]
        )
        theta = torch.acos(rays[..., 2].clamp(-1, 1))
        radial = torch.sqrt(rays[..., 0].square() + rays[..., 1].square())
        radius = self._theta_to_radius(theta)
        scale = torch.where(radial > 1e-8, radius / radial, torch.zeros_like(radial))
        pixels = torch.stack(
            (
                intrinsics[..., 0, 0] * rays[..., 0] * scale + intrinsics[..., 0, 2],
                intrinsics[..., 1, 1] * rays[..., 1] * scale + intrinsics[..., 1, 2],
            ),
            dim=-1,
        )
        valid = (
            torch.isfinite(pixels).all(dim=-1)
            & (theta <= self.maximum_angle_rad)
            & (pixels[..., 0] >= -0.5)
            & (pixels[..., 0] < self.width - 0.5)
            & (pixels[..., 1] >= -0.5)
            & (pixels[..., 1] < self.height - 0.5)
        )
        return pixels, valid


@dataclass(frozen=True)
class VR180Projection(ProjectionModel):
    """Half-equirectangular 180° horizontal by 180° vertical projection."""

    width: int
    height: int
    default_depth_representation: DepthRepresentation = DepthRepresentation.RANGE

    def __post_init__(self) -> None:
        _check_size(self.width, self.height)

    def pixel_to_unit_ray(self, pixels: Tensor) -> tuple[Tensor, Tensor]:
        if pixels.shape[-1] != 2:
            raise ValueError("pixels must end in dimension 2.")
        longitude = torch.pi * ((pixels[..., 0] + 0.5) / self.width - 0.5)
        latitude = torch.pi * (0.5 - (pixels[..., 1] + 0.5) / self.height)
        cos_latitude = torch.cos(latitude)
        rays = torch.stack(
            (
                cos_latitude * torch.sin(longitude),
                -torch.sin(latitude),
                cos_latitude * torch.cos(longitude),
            ),
            dim=-1,
        )
        valid = (
            torch.isfinite(pixels).all(dim=-1)
            & (pixels[..., 0] >= -0.5)
            & (pixels[..., 0] < self.width - 0.5)
            & (pixels[..., 1] >= -0.5)
            & (pixels[..., 1] < self.height - 0.5)
        )
        return rays, valid

    def unit_ray_to_pixel(self, rays: Tensor) -> tuple[Tensor, Tensor]:
        if rays.shape[-1] != 3:
            raise ValueError("rays must end in dimension 3.")
        rays = torch.nn.functional.normalize(rays, dim=-1)
        longitude = torch.atan2(rays[..., 0], rays[..., 2])
        latitude = torch.asin((-rays[..., 1]).clamp(-1, 1))
        pixels = torch.stack(
            (
                self.width * (longitude / torch.pi + 0.5) - 0.5,
                self.height * (0.5 - latitude / torch.pi) - 0.5,
            ),
            dim=-1,
        )
        valid = (
            torch.isfinite(pixels).all(dim=-1)
            & (rays[..., 2] >= 0)
            & (longitude >= -torch.pi / 2)
            & (longitude <= torch.pi / 2)
        )
        return pixels, valid

    def solid_angle_weights(self, *, device: torch.device, dtype: torch.dtype) -> Tensor:
        rows = torch.arange(self.height, device=device, dtype=dtype)
        latitude = torch.pi * (0.5 - (rows + 0.5) / self.height)
        return torch.cos(latitude).clamp_min(0)[:, None].expand(self.height, self.width)


__all__ = [
    "DepthRepresentation",
    "FisheyeProjection",
    "PinholeProjection",
    "ProjectionModel",
    "VR180Projection",
]
