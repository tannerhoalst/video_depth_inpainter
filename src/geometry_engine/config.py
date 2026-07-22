from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


def _require_positive(name: str, value: float) -> None:
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}.")


@dataclass(frozen=True)
class FlowConfig:
    backend: str = "torchvision_raft_large"
    weights: str = "DEFAULT"
    device: str = "cuda"
    amp_dtype: str = "bfloat16"
    fb_abs_px: float = 0.75
    fb_rel: float = 0.05
    fb_confidence_scale_px: float = 1.5
    min_confidence: float = 0.1
    batch_size: int = 4

    def __post_init__(self) -> None:
        _require_positive("fb_abs_px", self.fb_abs_px)
        _require_positive("fb_confidence_scale_px", self.fb_confidence_scale_px)
        if self.fb_rel < 0:
            raise ValueError("fb_rel must be non-negative.")
        if not 0 <= self.min_confidence <= 1:
            raise ValueError("min_confidence must lie in [0, 1].")
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive.")


@dataclass(frozen=True)
class SamplingConfig:
    grid_rows: int = 12
    grid_cols: int = 16
    max_points: int = 8192
    min_points: int = 48
    min_depth_m: float = 0.1
    max_depth_m: float = 250.0
    depth_edge_exclusion_px: int = 2
    inverse_depth_quantiles: int = 4
    seed: int = 17

    def __post_init__(self) -> None:
        if min(self.grid_rows, self.grid_cols, self.min_points) < 1:
            raise ValueError("Sampling grid dimensions and min_points must be positive.")
        if self.max_points < self.min_points:
            raise ValueError("max_points must be at least min_points.")
        if not 0 < self.min_depth_m < self.max_depth_m:
            raise ValueError("Expected 0 < min_depth_m < max_depth_m.")
        if self.inverse_depth_quantiles < 1:
            raise ValueError("inverse_depth_quantiles must be positive.")


@dataclass(frozen=True)
class SolverConfig:
    ransac_reprojection_px: float = 2.0
    ransac_confidence: float = 0.999
    ransac_iterations: int = 2000
    min_inliers: int = 32
    min_inlier_ratio: float = 0.2
    min_grid_coverage: float = 0.15
    max_condition_number: float = 1e10
    max_translation_m_per_s: float = 25.0
    max_rotation_deg_per_s: float = 720.0
    robust_scale_px: float = 1.5
    refinement_max_evaluations: int = 100
    objective_tolerance: float = 1e-8

    def __post_init__(self) -> None:
        _require_positive("ransac_reprojection_px", self.ransac_reprojection_px)
        _require_positive("robust_scale_px", self.robust_scale_px)
        if not 0 < self.ransac_confidence < 1:
            raise ValueError("ransac_confidence must lie in (0, 1).")
        if self.ransac_iterations < 1 or self.min_inliers < 4:
            raise ValueError("RANSAC iterations must be positive and min_inliers at least four.")
        if not 0 <= self.min_inlier_ratio <= 1:
            raise ValueError("min_inlier_ratio must lie in [0, 1].")
        if not 0 <= self.min_grid_coverage <= 1:
            raise ValueError("min_grid_coverage must lie in [0, 1].")


@dataclass(frozen=True)
class MotionConfig:
    static_sigma_px: float = 1.5
    static_prior: float = 0.8
    refinement_passes: int = 2
    probability_floor: float = 1e-4

    def __post_init__(self) -> None:
        _require_positive("static_sigma_px", self.static_sigma_px)
        if not 0 < self.static_prior < 1:
            raise ValueError("static_prior must lie in (0, 1).")
        if self.refinement_passes not in {1, 2}:
            raise ValueError("refinement_passes must be one or two.")
        if not 0 < self.probability_floor < 0.5:
            raise ValueError("probability_floor must lie in (0, 0.5).")


@dataclass(frozen=True)
class ReliabilityConfig:
    residual_scale_px: float = 2.0
    condition_log_scale: float = 12.0
    parallax_scale_px: float = 1.0
    minimum_pair_reliability: float = 0.05
    calibration_coefficients: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        _require_positive("residual_scale_px", self.residual_scale_px)
        _require_positive("condition_log_scale", self.condition_log_scale)
        _require_positive("parallax_scale_px", self.parallax_scale_px)
        if not 0 <= self.minimum_pair_reliability <= 1:
            raise ValueError("minimum_pair_reliability must lie in [0, 1].")
        if self.calibration_coefficients is not None:
            object.__setattr__(
                self,
                "calibration_coefficients",
                tuple(float(value) for value in self.calibration_coefficients),
            )
            if len(self.calibration_coefficients) != 7:
                raise ValueError(
                    "calibration_coefficients must contain a bias and six weights."
                )


@dataclass(frozen=True)
class BundleAdjustmentConfig:
    enabled: bool = True
    window_size: int = 12
    overlap: int = 4
    robust_scale_px: float = 2.0
    max_evaluations: int = 80
    min_edge_reliability: float = 0.05

    def __post_init__(self) -> None:
        if self.window_size < 2:
            raise ValueError("window_size must be at least two.")
        if not 0 <= self.overlap < self.window_size:
            raise ValueError("overlap must lie in [0, window_size).")
        _require_positive("robust_scale_px", self.robust_scale_px)


@dataclass(frozen=True)
class ShotDetectionConfig:
    """Conservative discontinuity detection for independent geometry shots."""

    histogram_bins: int = 32
    histogram_distance_threshold: float = 0.55
    focal_relative_jump: float = 0.08
    timestamp_gap_factor: float = 2.5
    min_shot_frames: int = 2

    def __post_init__(self) -> None:
        if self.histogram_bins < 8:
            raise ValueError("histogram_bins must be at least eight.")
        if not 0 < self.histogram_distance_threshold <= 1:
            raise ValueError("histogram_distance_threshold must lie in (0, 1].")
        _require_positive("focal_relative_jump", self.focal_relative_jump)
        if self.timestamp_gap_factor <= 1:
            raise ValueError("timestamp_gap_factor must be greater than one.")
        if self.min_shot_frames < 1:
            raise ValueError("min_shot_frames must be positive.")


@dataclass(frozen=True)
class GeometryEngineConfig:
    flow: FlowConfig = field(default_factory=FlowConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)
    motion: MotionConfig = field(default_factory=MotionConfig)
    reliability: ReliabilityConfig = field(default_factory=ReliabilityConfig)
    bundle_adjustment: BundleAdjustmentConfig = field(default_factory=BundleAdjustmentConfig)
    shot_detection: ShotDetectionConfig = field(default_factory=ShotDetectionConfig)
    deterministic: bool = True

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "GeometryEngineConfig":
        known = {
            "flow",
            "sampling",
            "solver",
            "motion",
            "reliability",
            "bundle_adjustment",
            "shot_detection",
            "deterministic",
        }
        unknown = set(value) - known
        if unknown:
            raise ValueError(f"Unknown geometry-engine configuration keys: {sorted(unknown)}")
        return cls(
            flow=FlowConfig(**dict(value.get("flow", {}))),
            sampling=SamplingConfig(**dict(value.get("sampling", {}))),
            solver=SolverConfig(**dict(value.get("solver", {}))),
            motion=MotionConfig(**dict(value.get("motion", {}))),
            reliability=ReliabilityConfig(**dict(value.get("reliability", {}))),
            bundle_adjustment=BundleAdjustmentConfig(
                **dict(value.get("bundle_adjustment", {}))
            ),
            shot_detection=ShotDetectionConfig(**dict(value.get("shot_detection", {}))),
            deterministic=bool(value.get("deterministic", True)),
        )
