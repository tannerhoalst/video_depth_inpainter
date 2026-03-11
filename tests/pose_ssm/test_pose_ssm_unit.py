from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from pose_ssm.checkpoint_io import (
    load_pose_checkpoint,
    resolve_pose_model_config,
    save_pose_checkpoint,
    validate_pose_checkpoint_metadata,
)
from pose_ssm.config import PoseCheckpointMetadata
from pose_ssm.geometry import compute_r_warp_hat, pose_vec_to_matrix_np, relative_pose_vector
from pose_ssm.losses import PoseLossConfig, compute_pose_losses
from pose_ssm.manifest_schema import load_pose_manifest_sequences
from pose_ssm.model import MambaRGBDPose, MambaRGBDPoseConfig, pose_weight_from_output


def test_relative_pose_vector_identity_is_zero() -> None:
    T = np.eye(4, dtype=np.float32)
    rel = relative_pose_vector(T, T)
    assert rel.shape == (6,)
    np.testing.assert_allclose(rel, np.zeros((6,), dtype=np.float32), atol=1e-6)


def test_pose_vec_to_matrix_np_translation_and_identity_rotation() -> None:
    pose = np.array([0.1, -0.2, 0.3, 0.0, 0.0, 0.0], dtype=np.float32)
    T = pose_vec_to_matrix_np(pose)
    assert T.shape == (4, 4)
    np.testing.assert_allclose(T[:3, 3], pose[:3], atol=1e-6)
    np.testing.assert_allclose(T[:3, :3], np.eye(3, dtype=np.float32), atol=1e-6)


def test_compute_r_warp_hat_shape_and_non_negative() -> None:
    rho_prev = torch.ones((2, 1, 8, 8), dtype=torch.float32)
    rho_curr = torch.ones((2, 1, 8, 8), dtype=torch.float32)
    pose_rel = torch.zeros((2, 6), dtype=torch.float32)
    K = torch.tensor(
        [[[4.0, 0.0, 3.5], [0.0, 4.0, 3.5], [0.0, 0.0, 1.0]]],
        dtype=torch.float32,
    ).repeat(2, 1, 1)
    r_warp_hat, _ = compute_r_warp_hat(rho_prev, rho_curr, pose_rel, K)
    assert tuple(r_warp_hat.shape) == (2, 8, 8)
    assert torch.all(r_warp_hat >= 0)


def test_pose_model_fails_fast_without_cuda() -> None:
    model = MambaRGBDPose(MambaRGBDPoseConfig(d_model=32, d_state=8, d_conv=4, expand=2))
    rgb_prev = torch.rand((2, 3, 32, 32), dtype=torch.float32)
    rgb_curr = torch.rand((2, 3, 32, 32), dtype=torch.float32)
    inv_prev = torch.rand((2, 1, 32, 32), dtype=torch.float32)
    inv_curr = torch.rand((2, 1, 32, 32), dtype=torch.float32)
    with pytest.raises(RuntimeError, match="requires CUDA execution"):
        _ = model(rgb_prev, inv_prev, rgb_curr, inv_curr)


def test_pose_model_output_shape_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("Mamba pose unit test requires CUDA causal-conv kernels.")
    model = MambaRGBDPose(MambaRGBDPoseConfig(d_model=32, d_state=8, d_conv=4, expand=2))
    model = model.cuda()
    rgb_prev = torch.rand((2, 3, 32, 32), dtype=torch.float32, device="cuda")
    rgb_curr = torch.rand((2, 3, 32, 32), dtype=torch.float32, device="cuda")
    inv_prev = torch.rand((2, 1, 32, 32), dtype=torch.float32, device="cuda")
    inv_curr = torch.rand((2, 1, 32, 32), dtype=torch.float32, device="cuda")
    out = model(rgb_prev, inv_prev, rgb_curr, inv_curr)
    assert tuple(out.pose_rel.shape) == (2, 6)
    assert torch.isfinite(out.pose_rel).all()
    assert tuple(out.pose_mu.shape) == (2,)
    assert tuple(out.pose_logvar.shape) == (2,)
    assert torch.isfinite(out.pose_mu).all()
    assert torch.isfinite(out.pose_logvar).all()
    w_pose = pose_weight_from_output(out, model.cfg)
    assert tuple(w_pose.shape) == (2,)
    assert torch.isfinite(w_pose).all()


def test_pose_model_requires_coordinate_channels() -> None:
    with pytest.raises(ValueError, match="requires coordinate channels"):
        _ = MambaRGBDPoseConfig(use_coord_channels=False)


def test_pose_model_coordinate_grid_is_normalized_unit_range() -> None:
    grid = MambaRGBDPose._coord_grid(  # noqa: SLF001
        batch=2,
        height=5,
        width=7,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert tuple(grid.shape) == (2, 2, 5, 7)
    x = grid[:, 0]
    y = grid[:, 1]
    assert float(x.min()) == pytest.approx(-1.0, abs=1e-6)
    assert float(x.max()) == pytest.approx(1.0, abs=1e-6)
    assert float(y.min()) == pytest.approx(-1.0, abs=1e-6)
    assert float(y.max()) == pytest.approx(1.0, abs=1e-6)
    assert float(x[0, 0, 0]) == pytest.approx(-1.0, abs=1e-6)
    assert float(x[0, -1, -1]) == pytest.approx(1.0, abs=1e-6)
    assert float(y[0, 0, 0]) == pytest.approx(-1.0, abs=1e-6)
    assert float(y[0, -1, -1]) == pytest.approx(1.0, abs=1e-6)


def test_pose_model_invdepth_normalization_matches_recommended_clamp_divide() -> None:
    inv = torch.tensor([[[[-1.0, 0.0, 5.0, 20.0]]]], dtype=torch.float32)
    norm = MambaRGBDPose._normalize_invdepth(  # noqa: SLF001
        inv,
        invdepth_max=10.0,
        invdepth_scale=10.0,
    )
    expected = torch.tensor([[[[0.0, 0.0, 0.5, 1.0]]]], dtype=torch.float32)
    torch.testing.assert_close(norm, expected)


def test_pose_losses_return_finite_scalars() -> None:
    pred_pose = torch.zeros((2, 6), dtype=torch.float32)
    target_pose = torch.zeros((2, 6), dtype=torch.float32)
    rho_prev = torch.ones((2, 1, 8, 8), dtype=torch.float32)
    rho_curr = torch.ones((2, 1, 8, 8), dtype=torch.float32)
    K = torch.tensor(
        [[[4.0, 0.0, 3.5], [0.0, 4.0, 3.5], [0.0, 0.0, 1.0]]],
        dtype=torch.float32,
    ).repeat(2, 1, 1)
    warp_teacher = torch.zeros((2, 8, 8), dtype=torch.float32)
    losses = compute_pose_losses(
        pred_pose_rel=pred_pose,
        pred_pose_mu=torch.zeros((2,), dtype=torch.float32),
        pred_pose_logvar=torch.zeros((2,), dtype=torch.float32),
        target_pose_rel=target_pose,
        rho_prev=rho_prev,
        rho_curr=rho_curr,
        K=K,
        warp_teacher=warp_teacher,
        cfg=PoseLossConfig(),
    )
    for key in ("total", "trans", "rot", "warp", "photo", "pose_nll"):
        assert key in losses
        assert torch.isfinite(losses[key])


def test_pose_losses_translation_scaling_amplifies_small_translation_error() -> None:
    pred_pose = torch.tensor([[0.05, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    target_pose = torch.zeros((1, 6), dtype=torch.float32)
    rho_prev = torch.ones((1, 1, 8, 8), dtype=torch.float32)
    rho_curr = torch.ones((1, 1, 8, 8), dtype=torch.float32)
    K = torch.tensor([[[4.0, 0.0, 3.5], [0.0, 4.0, 3.5], [0.0, 0.0, 1.0]]], dtype=torch.float32)
    warp_teacher = torch.zeros((1, 8, 8), dtype=torch.float32)
    base = compute_pose_losses(
        pred_pose_rel=pred_pose,
        pred_pose_mu=torch.zeros((1,), dtype=torch.float32),
        pred_pose_logvar=torch.zeros((1,), dtype=torch.float32),
        target_pose_rel=target_pose,
        rho_prev=rho_prev,
        rho_curr=rho_curr,
        K=K,
        warp_teacher=warp_teacher,
        cfg=PoseLossConfig(translation_scale=1.0),
    )
    scaled = compute_pose_losses(
        pred_pose_rel=pred_pose,
        pred_pose_mu=torch.zeros((1,), dtype=torch.float32),
        pred_pose_logvar=torch.zeros((1,), dtype=torch.float32),
        target_pose_rel=target_pose,
        rho_prev=rho_prev,
        rho_curr=rho_curr,
        K=K,
        warp_teacher=warp_teacher,
        cfg=PoseLossConfig(translation_scale=10.0),
    )
    assert float(scaled["trans"]) > float(base["trans"])


def test_pose_losses_photometric_identity_is_small() -> None:
    pred_pose = torch.zeros((1, 6), dtype=torch.float32)
    target_pose = torch.zeros((1, 6), dtype=torch.float32)
    rho_prev = torch.ones((1, 1, 8, 8), dtype=torch.float32)
    rho_curr = torch.ones((1, 1, 8, 8), dtype=torch.float32)
    K = torch.tensor([[[4.0, 0.0, 3.5], [0.0, 4.0, 3.5], [0.0, 0.0, 1.0]]], dtype=torch.float32)
    warp_teacher = torch.zeros((1, 8, 8), dtype=torch.float32)
    rgb = torch.rand((1, 3, 8, 8), dtype=torch.float32)
    losses = compute_pose_losses(
        pred_pose_rel=pred_pose,
        pred_pose_mu=torch.zeros((1,), dtype=torch.float32),
        pred_pose_logvar=torch.zeros((1,), dtype=torch.float32),
        target_pose_rel=target_pose,
        rho_prev=rho_prev,
        rho_curr=rho_curr,
        K=K,
        warp_teacher=warp_teacher,
        cfg=PoseLossConfig(lambda_photo=1.0),
        rgb_prev=rgb,
        rgb_curr=rgb.clone(),
    )
    assert float(losses["photo"]) < 1e-6


def test_pose_checkpoint_resolves_strict_config_contract(tmp_path) -> None:
    model = torch.nn.Linear(4, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ckpt_path = tmp_path / "pose.pt"
    save_pose_checkpoint(
        ckpt_path,
        model=model,
        optimizer=optimizer,
        epoch=0,
        config={"d_model": 32, "d_state": 8, "d_conv": 2, "expand": 1},
        metadata=dict(vars(PoseCheckpointMetadata())),
    )
    ckpt = load_pose_checkpoint(ckpt_path, require_optimizer=True)
    validate_pose_checkpoint_metadata(ckpt)
    assert "model_config" not in ckpt
    cfg = resolve_pose_model_config(ckpt)
    assert cfg.d_model == 32


def test_pose_manifest_loader_rejects_non_pose_schema(tmp_path) -> None:
    manifest_path = tmp_path / "bad_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "meta": {"schema_version": "confidence_manifest/v1"},
                "sequences": [],
            }
        )
    )
    with pytest.raises(ValueError, match="Unsupported pose manifest schema_version"):
        _ = load_pose_manifest_sequences(manifest_path)
