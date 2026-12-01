"""Training-only rigid correspondences from a calibrated simulator camera and metric Z."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor


@dataclass(frozen=True, slots=True)
class TrainingCamera:
    """Frame-aligned CV camera-to-world transforms and integer-center pinhole intrinsics."""

    image_size: tuple[int, int]
    intrinsics: tuple[tuple[float, ...], ...]
    camera_to_world: tuple[tuple[tuple[float, ...], ...], ...]

    def __post_init__(self) -> None:
        k = np.asarray(self.intrinsics, dtype=np.float64)
        poses = np.asarray(self.camera_to_world, dtype=np.float64)
        if len(self.image_size) != 2 or min(self.image_size) < 1:
            raise ValueError("Camera image size must contain a positive height and width.")
        if (
            k.shape != (3, 3)
            or not np.isfinite(k).all()
            or min(k[0, 0], k[1, 1]) <= 0
            or k[0, 1] != 0
            or k[1, 0] != 0
            or not np.array_equal(k[2], [0, 0, 1])
        ):
            raise ValueError("Expected finite, zero-skew pinhole intrinsics.")
        if (
            poses.ndim != 3
            or poses.shape[1:] != (4, 4)
            or not len(poses)
            or not np.isfinite(poses).all()
            or not np.allclose(poses[:, 3], [0, 0, 0, 1])
        ):
            raise ValueError("Expected finite homogeneous camera-to-world poses.")
        r = poses[:, :3, :3]
        if not np.allclose(r.transpose(0, 2, 1) @ r, np.eye(3), atol=1e-5) or not np.allclose(
            np.linalg.det(r), 1, atol=1e-5
        ):
            raise ValueError("Camera rotations must be orthonormal and right handed.")
        object.__setattr__(self, "image_size", tuple(self.image_size))
        object.__setattr__(self, "intrinsics", tuple(map(tuple, k.tolist())))
        object.__setattr__(
            self, "camera_to_world", tuple(tuple(map(tuple, p)) for p in poses.tolist())
        )


def rigid_correspondence(
    source_z: Tensor,
    destination_z: Tensor,
    camera: TrainingCamera,
    source: int,
    destination: int,
    *,
    top: int = 0,
    left: int = 0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Project source pixel centers into the other frame; invalid input depths are zero."""
    if source_z.ndim != 2 or source_z.shape != destination_z.shape:
        raise ValueError("Rigid flow requires matching 2D depth grids.")
    h, w = source_z.shape
    if min(top, left) < 0 or top + h > camera.image_size[0] or left + w > camera.image_size[1]:
        raise ValueError("Depth crop exceeds camera calibration grid.")
    k = camera.intrinsics
    fx, fy = k[0][0], k[1][1]
    cx, cy = k[0][2] - left, k[1][2] - top
    u = torch.arange(w, device=source_z.device, dtype=torch.float32)[None, :]
    v = torch.arange(h, device=source_z.device, dtype=torch.float32)[:, None]
    a, b = (np.asarray(camera.camera_to_world[i]) for i in (source, destination))
    rotation = b[:3, :3].T @ a[:3, :3]
    translation = b[:3, :3].T @ (a[:3, 3] - b[:3, 3])
    x = (u - cx) * source_z / fx
    y = (v - cy) * source_z / fy
    xx, yy, zz = (
        row[0] * x + row[1] * y + row[2] * source_z + t
        for row, t in zip(rotation, translation, strict=True)
    )
    dest_u = fx * xx / zz.clamp_min(1e-8) + cx
    dest_v = fy * yy / zz.clamp_min(1e-8) + cy
    valid = (
        torch.isfinite(source_z)
        & (source_z > 0)
        & torch.isfinite(zz)
        & (zz > 0)
        & (dest_u >= 0)
        & (dest_u <= w - 1)
        & (dest_v >= 0)
        & (dest_v <= h - 1)
    )
    # Every contributing destination pixel must observe the projected surface.
    # A bilinear average alone can invent matching depths across occlusion boundaries.
    su = torch.where(valid, dest_u, 0)
    sv = torch.where(valid, dest_v, 0)
    u0, v0 = su.floor().long(), sv.floor().long()
    u1, v1 = su.ceil().long(), sv.ceil().long()
    tolerance = 0.02 + 0.01 * zz.abs()  # metres plus relative depth error
    for row, col in ((v0, u0), (v0, u1), (v1, u0), (v1, u1)):
        observed = destination_z[row, col]
        valid &= (observed > 0) & ((observed - zz).abs() <= tolerance)
    flow = torch.stack((dest_u - u, dest_v - v))
    return torch.where(valid, flow, 0), valid.float(), valid
