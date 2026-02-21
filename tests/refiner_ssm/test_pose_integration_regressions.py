from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from refiner_ssm import SSMInputs, SSMRefiner, SSMRefinerConfig


def _load_train_module():
    repo_root = Path(__file__).resolve().parents[2]
    script_path = repo_root / "scripts" / "refiner_ssm" / "train_ssm_refiner_streaming.py"
    spec = importlib.util.spec_from_file_location(
        "train_ssm_refiner_streaming_for_pose_tests",
        script_path,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module from {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_inputs(*, include_pose: bool) -> SSMInputs:
    bsz, time, h, w = 1, 2, 8, 8
    pose_rel = torch.zeros((bsz, time, 6), dtype=torch.float32) if include_pose else None
    return SSMInputs(
        rho_pro=torch.ones((bsz, time, h, w), dtype=torch.float32),
        conf_depth=torch.ones((bsz, time, h, w), dtype=torch.float32),
        conf_covis_sharp=torch.ones((bsz, time, h, w), dtype=torch.float32),
        z_u_risk=torch.zeros((bsz, time, h, w), dtype=torch.float32),
        support=torch.ones((bsz, time, h, w), dtype=torch.float32),
        r_temporal=torch.zeros((bsz, time, h, w), dtype=torch.float32),
        r_temporal_max=torch.zeros((bsz, time, h, w), dtype=torch.float32),
        valid_prev=torch.ones((bsz, time, h, w), dtype=torch.float32),
        valid_next=torch.ones((bsz, time, h, w), dtype=torch.float32),
        m_dyn=torch.zeros((bsz, time, h, w), dtype=torch.float32),
        err_u=torch.zeros((bsz, time, h, w), dtype=torch.float32),
        f_flicker=torch.zeros((bsz, time, h, w), dtype=torch.float32),
        luma=torch.zeros((bsz, time, h, w), dtype=torch.float32),
        pose_rel=pose_rel,
        u_scale=torch.tensor([1.0], dtype=torch.float32),
    )


def test_pose_conditioning_requires_pose_rel() -> None:
    model = SSMRefiner(
        SSMRefinerConfig(
            spatial_channels=8,
            temporal_embed_dim=8,
            temporal_depth=1,
            pose_conditioning_enabled=True,
            pose_conditioning_hidden=16,
            low_res_factor=2,
        )
    )
    with pytest.raises(ValueError, match="requires pose_rel"):
        _ = model._pack_inputs(_make_inputs(include_pose=False))  # noqa: SLF001


def test_pose_conditioning_accepts_pose_rel() -> None:
    model = SSMRefiner(
        SSMRefinerConfig(
            spatial_channels=8,
            temporal_embed_dim=8,
            temporal_depth=1,
            pose_conditioning_enabled=True,
            pose_conditioning_hidden=16,
            low_res_factor=2,
        )
    )
    _, pack = model._pack_inputs(_make_inputs(include_pose=True))  # noqa: SLF001
    assert pack["pose_rel"] is not None
    assert tuple(pack["pose_rel"].shape) == (1, 2, 6)


def test_stage2b_fallback_branch_uses_r_warp_hat_and_pose_rel() -> None:
    train_mod = _load_train_module()
    args = SimpleNamespace(
        stage2b_enable=True,
        stage2b_teacher_prob=0.0,
        pose_conditioning_enabled=True,
    )
    r_warp_hat = torch.tensor(
        [[
            [[0.1, 0.1], [0.1, 0.1]],
            [[0.2, 0.2], [0.2, 0.2]],
        ]],
        dtype=torch.float32,
    )
    batch = {
        "rho_pro": torch.ones((1, 2, 2, 2), dtype=torch.float32),
        "conf_covis_sharp": torch.ones((1, 2, 2, 2), dtype=torch.float32),
        "r_warp_hat": r_warp_hat.clone(),
        "pose_rel": torch.zeros((1, 2, 6), dtype=torch.float32),
    }
    out, branch = train_mod._apply_stage2b_batch_mix(  # noqa: SLF001
        batch,
        args=args,
        pose_model=None,
    )
    assert branch == "fallback"
    torch.testing.assert_close(out["r_warp_raw"], r_warp_hat)
    assert torch.allclose(out["r_warp_feat"][0, 0], torch.zeros((2, 2), dtype=torch.float32))
    torch.testing.assert_close(out["r_warp_feat"][0, 1], r_warp_hat[0, 1])


def test_stage2b_teacher_branch_builds_pose_rel_from_poses() -> None:
    train_mod = _load_train_module()
    args = SimpleNamespace(
        stage2b_enable=True,
        stage2b_teacher_prob=1.0,
        pose_conditioning_enabled=True,
    )
    poses = torch.eye(4, dtype=torch.float32).view(1, 1, 4, 4).repeat(1, 2, 1, 1)
    batch = {
        "rho_pro": torch.ones((1, 2, 2, 2), dtype=torch.float32),
        "conf_covis_sharp": torch.ones((1, 2, 2, 2), dtype=torch.float32),
        "poses": poses,
    }
    out, branch = train_mod._apply_stage2b_batch_mix(  # noqa: SLF001
        batch,
        args=args,
        pose_model=None,
    )
    assert branch == "teacher"
    assert "pose_rel" in out
    assert tuple(out["pose_rel"].shape) == (1, 2, 6)


def test_pose_rel_from_poses_accepts_time_major_input() -> None:
    train_mod = _load_train_module()
    poses = torch.eye(4, dtype=torch.float32).view(1, 4, 4).repeat(3, 1, 1)
    pose_rel = train_mod._pose_rel_from_poses(poses)  # noqa: SLF001
    assert tuple(pose_rel.shape) == (1, 3, 6)
    assert torch.allclose(pose_rel, torch.zeros_like(pose_rel))


def test_stage2b_fallback_refreshes_lowres_temporal_maps() -> None:
    train_mod = _load_train_module()
    args = SimpleNamespace(
        stage2b_enable=True,
        stage2b_teacher_prob=0.0,
        pose_conditioning_enabled=False,
    )
    r_warp_hat = torch.tensor(
        [[
            [
                [0.0, 1.0, 2.0, 3.0],
                [1.0, 2.0, 3.0, 4.0],
                [2.0, 3.0, 4.0, 5.0],
                [3.0, 4.0, 5.0, 6.0],
            ],
            [
                [2.0, 2.0, 2.0, 2.0],
                [2.0, 2.0, 2.0, 2.0],
                [2.0, 2.0, 2.0, 2.0],
                [2.0, 2.0, 2.0, 2.0],
            ],
        ]],
        dtype=torch.float32,
    )
    stale_raw_low = torch.full((1, 2, 2, 2), 9.0, dtype=torch.float32)
    stale_feat_low = torch.full((1, 2, 2, 2), 8.0, dtype=torch.float32)
    batch = {
        "rho_pro": torch.ones((1, 2, 4, 4), dtype=torch.float32),
        "conf_covis_sharp": torch.ones((1, 2, 4, 4), dtype=torch.float32),
        "r_warp_hat": r_warp_hat.clone(),
        "r_warp_raw_low": stale_raw_low.clone(),
        "r_warp_feat_low": stale_feat_low.clone(),
    }
    out, branch = train_mod._apply_stage2b_batch_mix(  # noqa: SLF001
        batch,
        args=args,
        pose_model=None,
    )
    assert branch == "fallback"

    expected_raw_low = F.interpolate(
        r_warp_hat.reshape(2, 1, 4, 4),
        size=(2, 2),
        mode="bilinear",
        align_corners=False,
    ).reshape(1, 2, 2, 2)
    torch.testing.assert_close(out["r_warp_raw_low"], expected_raw_low)
    assert not torch.allclose(out["r_warp_raw_low"], stale_raw_low)
    expected_feat_low = expected_raw_low.clone()
    expected_feat_low[:, 0] = 0.0
    torch.testing.assert_close(out["r_warp_feat_low"], expected_feat_low)
