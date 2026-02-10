from __future__ import annotations

import numpy as np
from refiner_ssm.pose_scale_alignment import (
    PoseScaleAlignmentConfig,
    align_pose_translation_scale_np,
    forward_warp_rho_np,
)


def _make_intrinsics(size: int) -> np.ndarray:
    center = (size - 1) * 0.5
    return np.array(
        [[40.0, 0.0, center], [0.0, 40.0, center], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )


def test_pose_scale_alignment_reduces_static_reprojection_error() -> None:
    size = 32
    center = (size - 1) * 0.5
    K = np.array([[60.0, 0.0, center], [0.0, 60.0, center], [0.0, 0.0, 1.0]], dtype=np.float32)
    x = np.linspace(0.0, 1.0, size, dtype=np.float32)
    y = np.linspace(0.0, 1.0, size, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)
    rho_prev = (0.6 + 0.3 * xx + 0.2 * yy).astype(np.float32)
    depth_prev = 1.0 / np.clip(rho_prev, 1e-6, None)

    T_true = np.eye(4, dtype=np.float32)
    T_true[0, 3] = 0.08
    rho_curr, mask_true, _ = forward_warp_rho_np(
        rho_prev,
        depth_prev,
        T_true,
        K,
        occlusion_tol=0.01,
        min_depth=1e-4,
        return_flow=False,
    )
    rho_curr = np.where(mask_true > 0, rho_curr, 0.0).astype(np.float32)

    T_raw = np.eye(4, dtype=np.float32)
    T_raw[0, 3] = 0.02
    conf_depth = np.ones((size, size), dtype=np.float32)
    c_covis_sharp = np.ones((size, size), dtype=np.float32)
    cfg = PoseScaleAlignmentConfig(
        enabled=True,
        conf_depth_min=0.1,
        covis_min=0.1,
        static_quantile=0.95,
        min_static_pixels=32,
        num_candidates=31,
        scale_min=0.25,
        scale_max=8.0,
        search_radius_log=2.0,
    )
    _, scale, _ = align_pose_translation_scale_np(
        rho_prev=rho_prev,
        rho_curr=rho_curr,
        depth_prev=depth_prev,
        T_raw=T_raw,
        K=K,
        c_depth=conf_depth,
        c_covis_sharp=c_covis_sharp,
        cfg=cfg,
        occlusion_tol=0.01,
        min_depth=1e-4,
    )
    rho_warp_raw, mask_raw, _ = forward_warp_rho_np(
        rho_prev,
        depth_prev,
        T_raw,
        K,
        occlusion_tol=0.01,
        min_depth=1e-4,
        return_flow=False,
    )
    raw_r = np.abs(rho_curr - rho_warp_raw)
    raw_r = np.where(mask_raw > 0, raw_r, 0.0)

    T_aligned = T_raw.copy()
    T_aligned[:3, 3] *= scale
    rho_warp_aligned, mask_aligned, _ = forward_warp_rho_np(
        rho_prev,
        depth_prev,
        T_aligned,
        K,
        occlusion_tol=0.01,
        min_depth=1e-4,
        return_flow=False,
    )
    aligned_r = np.abs(rho_curr - rho_warp_aligned)
    aligned_r = np.where(mask_aligned > 0, aligned_r, 0.0)

    raw_valid = raw_r[raw_r > 0]
    aligned_valid = aligned_r[aligned_r > 0]
    assert raw_valid.size > 0
    assert aligned_valid.size > 0
    raw_med = float(np.median(raw_valid))
    aligned_med = float(np.median(aligned_valid))
    assert scale > 1.05
    assert aligned_med < raw_med


def test_pose_scale_alignment_returns_identity_when_static_support_is_too_sparse() -> None:
    size = 16
    K = _make_intrinsics(size)
    rho_prev = np.ones((size, size), dtype=np.float32)
    rho_curr = rho_prev.copy()
    depth_prev = np.ones((size, size), dtype=np.float32)
    T_raw = np.eye(4, dtype=np.float32)
    T_raw[0, 3] = 0.02
    conf_depth = np.zeros((size, size), dtype=np.float32)
    c_covis_sharp = np.zeros((size, size), dtype=np.float32)
    conf_depth[0, 0] = 1.0
    c_covis_sharp[0, 0] = 1.0
    cfg = PoseScaleAlignmentConfig(enabled=True, min_static_pixels=32)

    T_aligned, scale, _ = align_pose_translation_scale_np(
        rho_prev=rho_prev,
        rho_curr=rho_curr,
        depth_prev=depth_prev,
        T_raw=T_raw,
        K=K,
        c_depth=conf_depth,
        c_covis_sharp=c_covis_sharp,
        cfg=cfg,
        occlusion_tol=0.01,
        min_depth=1e-4,
    )
    np.testing.assert_allclose(T_aligned, T_raw, rtol=0.0, atol=0.0)
    assert scale == 1.0
