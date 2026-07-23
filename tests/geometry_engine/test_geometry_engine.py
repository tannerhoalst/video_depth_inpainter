from __future__ import annotations

from dataclasses import replace

import numpy as np
import torch
from geometry_engine.artifacts import FlowResult, GeometryArtifactStore, GeometryStatus
from geometry_engine.config import (
    FlowConfig,
    GeometryEngineConfig,
    MotionConfig,
    ReliabilityConfig,
    SamplingConfig,
    SolverConfig,
)
from geometry_engine.correspondence import PrecomputedFlowProvider
from geometry_engine.flow_consistency import validate_forward_backward_flow
from geometry_engine.frame_access import GeometryFrameAccessor
from geometry_engine.motion_segmentation import static_dynamic_probabilities
from geometry_engine.pipeline import PairGeometryEstimator, TemporalGeometryEngine
from geometry_engine.reliability import fit_reliability_calibrator


def _intrinsics(height: int, width: int) -> np.ndarray:
    return np.array(
        [[90.0, 0.0, (width - 1) / 2], [0.0, 92.0, (height - 1) / 2], [0, 0, 1]],
        dtype=np.float64,
    )


def _project(points: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    homogeneous = (intrinsics @ points.T).T
    return homogeneous[:, :2] / homogeneous[:, 2:3]


def _plane_pair(
    transform_target_from_source: np.ndarray,
    *,
    height: int = 72,
    width: int = 96,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    intrinsics = _intrinsics(height, width)
    y, x = np.mgrid[:height, :width]
    pixels = np.stack((x, y, np.ones_like(x)), axis=-1).reshape(-1, 3)
    rays = (np.linalg.inv(intrinsics) @ pixels.T).T
    plane_normal = np.array([-0.12, 0.08, 1.0], dtype=np.float64)
    plane_offset = 4.0

    depth_source = plane_offset / (rays @ plane_normal)
    points_source = rays * depth_source[:, None]
    points_target = (
        transform_target_from_source[:3, :3] @ points_source.T
        + transform_target_from_source[:3, 3:4]
    ).T
    pixels_target = _project(points_target, intrinsics)
    flow_forward = pixels_target - pixels[:, :2]

    rotation = transform_target_from_source[:3, :3]
    translation = transform_target_from_source[:3, 3]
    rotated_rays = (rotation.T @ rays.T).T
    rotated_translation = rotation.T @ translation
    depth_target = (plane_offset + plane_normal @ rotated_translation) / (
        rotated_rays @ plane_normal
    )
    points_target_grid = rays * depth_target[:, None]
    points_source_from_target = (rotation.T @ (points_target_grid - translation).T).T
    pixels_source = _project(points_source_from_target, intrinsics)
    flow_backward = pixels_source - pixels[:, :2]
    return (
        depth_source.reshape(height, width).astype(np.float32),
        depth_target.reshape(height, width).astype(np.float32),
        flow_forward.reshape(height, width, 2).astype(np.float32),
        flow_backward.reshape(height, width, 2).astype(np.float32),
        intrinsics,
    )


def _flow_result(flow: np.ndarray, name: str = "analytic") -> FlowResult:
    tensor = torch.from_numpy(flow)
    height, width = flow.shape[:2]
    return FlowResult(
        flow=tensor,
        confidence=torch.ones((height, width), dtype=torch.float32),
        valid=torch.ones((height, width), dtype=torch.bool),
        model_name=name,
    )


def _test_config() -> GeometryEngineConfig:
    return GeometryEngineConfig(
        flow=FlowConfig(
            backend="test",
            device="cpu",
            fb_abs_px=0.2,
            fb_rel=0.01,
            fb_confidence_scale_px=1.0,
            min_confidence=0.01,
        ),
        sampling=SamplingConfig(
            grid_rows=6,
            grid_cols=8,
            max_points=2048,
            min_points=24,
            depth_edge_exclusion_px=0,
        ),
        solver=SolverConfig(
            ransac_reprojection_px=0.75,
            min_inliers=20,
            min_inlier_ratio=0.4,
            min_grid_coverage=0.1,
            max_condition_number=1e13,
            robust_scale_px=1.0,
        ),
        motion=MotionConfig(refinement_passes=2),
        reliability=ReliabilityConfig(minimum_pair_reliability=0.0),
    )


def test_flow_cycle_consistency_rejects_injected_outlier() -> None:
    forward = np.zeros((12, 16, 2), dtype=np.float32)
    backward = np.zeros_like(forward)
    forward[5, 7] = np.array([4.0, 0.0])
    validated = validate_forward_backward_flow(
        _flow_result(forward),
        _flow_result(backward),
        _test_config().flow,
    )
    assert not validated.valid[5, 7]
    assert validated.confidence[5, 7] == 0
    assert validated.valid[2, 2]


def test_temporal_engine_reports_subchunk_progress() -> None:
    height, width = 32, 40
    flow = np.zeros((height, width, 2), dtype=np.float32)
    provider = PrecomputedFlowProvider(_flow_result(flow))
    engine = TemporalGeometryEngine(_test_config(), provider=provider)
    frame_count = 3
    events: list[tuple[str, int, int]] = []

    shot = engine.estimate_shot(
        [torch.zeros((3, height, width), dtype=torch.float32) for _ in range(frame_count)],
        [np.full((height, width), 4.0, dtype=np.float32) for _ in range(frame_count)],
        [_intrinsics(height, width) for _ in range(frame_count)],
        [index / 30 for index in range(frame_count)],
        progress=lambda phase, completed, total: events.append((phase, completed, total)),
    )

    assert len(shot.pair_geometry) == frame_count - 1
    assert ("RAFT flow", 2 * (frame_count - 1), 2 * (frame_count - 1)) in events
    assert ("pair geometry", frame_count - 1, frame_count - 1) in events
    assert any(
        phase == "bundle adjustment" and completed == total for phase, completed, total in events
    )


def test_metric_joint_pnp_recovers_known_transform() -> None:
    rotation_vector = np.array([0.01, -0.018, 0.006], dtype=np.float64)
    theta = np.linalg.norm(rotation_vector)
    axis = rotation_vector / theta
    skew = np.array(
        [[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]],
        dtype=np.float64,
    )
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = np.eye(3) + np.sin(theta) * skew + (1 - np.cos(theta)) * (skew @ skew)
    transform[:3, 3] = np.array([0.045, -0.012, 0.025])
    depth_source, depth_target, flow_forward, flow_backward, intrinsics = _plane_pair(transform)
    pair = PairGeometryEstimator(_test_config()).estimate_from_flows(
        source_index=0,
        target_index=1,
        source_depth=depth_source,
        target_depth=depth_target,
        intrinsics_source=intrinsics,
        intrinsics_target=intrinsics,
        forward=_flow_result(flow_forward),
        backward=_flow_result(flow_backward),
        elapsed_seconds=1 / 30,
    )
    assert pair.status is GeometryStatus.ACCEPTED
    assert pair.transform_valid
    assert np.allclose(pair.transform_target_from_source[:3, 3], transform[:3, 3], atol=2e-3)
    rotation_delta = pair.transform_target_from_source[:3, :3] @ transform[:3, :3].T
    angle = np.arccos(np.clip((np.trace(rotation_delta) - 1) / 2, -1, 1))
    assert angle < 2e-3
    assert pair.diagnostics.median_residual_px < 0.1
    assert pair.pair_reliability > 0


def test_motion_segmentation_downweights_nonrigid_region() -> None:
    residual = np.full((20, 30), 0.1, dtype=np.float32)
    residual[:, 18:] = 8.0
    confidence = np.ones_like(residual)
    valid = np.ones_like(residual, dtype=bool)
    static, dynamic = static_dynamic_probabilities(
        residual,
        confidence,
        valid,
        MotionConfig(),
    )
    assert float(static[:, :12].mean()) > 0.9
    assert float(dynamic[:, 20:].mean()) > 0.9


def test_rejected_geometry_has_zero_reliability_and_round_trips(tmp_path) -> None:
    height, width = 32, 40
    flow = np.full((height, width, 2), 1e4, dtype=np.float32)
    config = replace(
        _test_config(),
        sampling=replace(_test_config().sampling, min_points=32),
    )
    pair = PairGeometryEstimator(config).estimate_from_flows(
        source_index=3,
        target_index=4,
        source_depth=np.full((height, width), 4.0, dtype=np.float32),
        target_depth=np.full((height, width), 4.0, dtype=np.float32),
        intrinsics_source=_intrinsics(height, width),
        intrinsics_target=_intrinsics(height, width),
        forward=_flow_result(flow),
        backward=_flow_result(-flow),
        elapsed_seconds=1 / 30,
    )
    assert not pair.transform_valid
    assert pair.pair_reliability == 0
    assert not pair.source_to_target.pixel_reliability.any()
    assert not pair.target_to_source.pixel_reliability.any()
    store = GeometryArtifactStore(tmp_path)
    arrays_path, metadata_path = store.write_pair(pair, artifact_id="test")
    loaded = store.read_pair(arrays_path, metadata_path)
    assert loaded.status is pair.status
    assert np.array_equal(loaded.source_to_target.valid, pair.source_to_target.valid)
    assert np.array_equal(loaded.target_to_source.valid, pair.target_to_source.valid)
    assert loaded.pair_reliability == 0


def test_pair_artifact_provides_directional_frame_evidence_on_demand(tmp_path) -> None:
    transform = np.eye(4, dtype=np.float64)
    transform[0, 3] = 0.04
    depth_source, depth_target, flow_forward, flow_backward, intrinsics = _plane_pair(
        transform, height=32, width=40
    )
    pair = PairGeometryEstimator(_test_config()).estimate_from_flows(
        source_index=0,
        target_index=1,
        source_depth=depth_source,
        target_depth=depth_target,
        intrinsics_source=intrinsics,
        intrinsics_target=intrinsics,
        forward=_flow_result(flow_forward),
        backward=_flow_result(flow_backward),
        elapsed_seconds=1 / 30,
    )
    arrays_path, metadata_path = GeometryArtifactStore(tmp_path).write_pair(
        pair, artifact_id="access"
    )
    with np.load(arrays_path, allow_pickle=False) as archive:
        assert archive["source_to_target_observed_flow"].dtype == np.float16
        assert archive["source_to_target_valid"].dtype == np.bool_

    accessor = GeometryFrameAccessor(tmp_path, "access", (32, 40))
    following = accessor.next(0)
    previous = accessor.previous(1)
    y, x = np.mgrid[:32, :40]
    expected_coordinates = np.stack((x, y), axis=-1) + pair.source_to_target.observed_flow
    assert np.allclose(following.motion_map[..., :2], expected_coordinates, atol=2e-3)
    assert np.array_equal(following.valid, pair.source_to_target.valid)
    assert np.array_equal(previous.valid, pair.target_to_source.valid)
    assert metadata_path.exists()

    missing = accessor.previous(0)
    assert not missing.valid.any()
    assert not missing.geometry_reliability.any()


def test_reliability_calibrator_ranks_clean_geometry_above_corruption() -> None:
    clean = np.tile(np.array([[-0.1, 0.95, 0.9, 1.0, 1.0, -2.0]]), (20, 1))
    corrupt = np.tile(np.array([[-8.0, 0.1, 0.1, 0.0, 0.4, -20.0]]), (20, 1))
    features = np.concatenate((clean, corrupt), axis=0)
    labels = np.concatenate((np.ones(20), np.zeros(20)))
    coefficients = np.asarray(fit_reliability_calibrator(features, labels))
    design = np.concatenate((np.ones((len(features), 1)), features), axis=1)
    probabilities = 1.0 / (1.0 + np.exp(-(design @ coefficients)))
    assert probabilities[:20].mean() > 0.9
    assert probabilities[20:].mean() < 0.1
