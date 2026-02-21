from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from refiner_ssm import SSMClipDataset, SSMClipDatasetConfig, SSMSequence


def _write_minimal_pred_sequence(root: Path) -> None:
    (root / "image").mkdir(parents=True, exist_ok=True)
    (root / "depthpro" / "invdepth").mkdir(parents=True, exist_ok=True)
    (root / "confidence" / "pred").mkdir(parents=True, exist_ok=True)
    (root / "confidence" / "meta").mkdir(parents=True, exist_ok=True)
    (root / "refiner_ssm").mkdir(parents=True, exist_ok=True)

    for idx in range(2):
        Image.fromarray(np.zeros((6, 6, 3), dtype=np.uint8)).save(
            root / "image" / f"{idx:06d}.png"
        )
        np.save(
            root / "depthpro" / "invdepth" / f"mono_invdepth_{idx:06d}.npy",
            np.ones((6, 6), dtype=np.float32),
        )
        np.save(
            root / "confidence" / "pred" / f"mono_c_depth_{idx:06d}.npy",
            np.ones((6, 6), dtype=np.float32),
        )
        np.save(
            root / "confidence" / "pred" / f"mono_p_safe_{idx:06d}.npy",
            np.ones((6, 6), dtype=np.float32),
        )
        np.save(
            root / "confidence" / "pred" / f"mono_c_covis_{idx:06d}.npy",
            np.ones((6, 6), dtype=np.float32),
        )
        np.save(
            root / "confidence" / "pred" / f"mono_b_covis_{idx:06d}.npy",
            np.zeros((6, 6), dtype=np.float32),
        )
        np.save(
            root / "confidence" / "pred" / f"mono_c_covis_sharp_{idx:06d}.npy",
            np.ones((6, 6), dtype=np.float32),
        )
        np.save(
            root / "confidence" / "pred" / f"mono_c_covis_sharp_bi_{idx:06d}.npy",
            np.ones((6, 6), dtype=np.float32),
        )
        np.save(
            root / "confidence" / "pred" / f"mono_e_u_{idx:06d}.npy",
            np.zeros((6, 6), dtype=np.float32),
        )
        np.save(
            root / "confidence" / "pred" / f"mono_e_u_risk_q90_{idx:06d}.npy",
            np.zeros((6, 6), dtype=np.float32),
        )
        np.save(
            root / "confidence" / "pred" / f"mono_r_warp_hat_{idx:06d}.npy",
            np.ones((6, 6), dtype=np.float32) * 0.1,
        )
        np.save(
            root / "confidence" / "pred" / f"mono_z_u_risk_{idx:06d}.npy",
            np.zeros((6, 6), dtype=np.float32),
        )
        np.save(
            root / "confidence" / "pred" / f"mono_support_{idx:06d}.npy",
            np.ones((6, 6), dtype=np.float32),
        )
        np.save(
            root / "confidence" / "pred" / f"mono_r_temporal_{idx:06d}.npy",
            np.zeros((6, 6), dtype=np.float32),
        )
        np.save(
            root / "confidence" / "pred" / f"mono_r_temporal_max_{idx:06d}.npy",
            np.zeros((6, 6), dtype=np.float32),
        )
        np.save(
            root / "confidence" / "pred" / f"mono_warp_valid_prev_{idx:06d}.npy",
            np.ones((6, 6), dtype=np.float32),
        )
        np.save(
            root / "confidence" / "pred" / f"mono_warp_valid_next_{idx:06d}.npy",
            np.ones((6, 6), dtype=np.float32),
        )
        np.save(
            root / "refiner_ssm" / f"mono_f_flicker_{idx:06d}.npy",
            np.zeros((6, 6), dtype=np.float32),
        )
        np.save(
            root / "refiner_ssm" / f"mono_r_warp_raw_{idx:06d}.npy",
            np.zeros((6, 6), dtype=np.float32),
        )
        np.save(
            root / "refiner_ssm" / f"mono_r_warp_{idx:06d}.npy",
            np.zeros((6, 6), dtype=np.float32),
        )
        np.save(
            root / "refiner_ssm" / f"mono_m_dyn_{idx:06d}.npy",
            np.zeros((6, 6), dtype=np.float32),
        )
        np.save(
            root / "refiner_ssm" / f"mono_rho_pro_median_{idx:06d}.npy",
            np.zeros((6, 6), dtype=np.float32),
        )
    np.save(root / "confidence" / "meta" / "mono_u_scale.npy", np.array([1.0], dtype=np.float32))


def test_dataset_rejects_non_precomputed_mode(tmp_path: Path) -> None:
    _write_minimal_pred_sequence(tmp_path)

    seq = SSMSequence(
        name="seq0",
        rgb_dir=tmp_path / "image",
        depthpro_dir=tmp_path / "depthpro",
        confidence_dir=tmp_path / "confidence",
        ssm_dir=tmp_path / "refiner_ssm",
        prefix="mono",
    )
    cfg = SSMClipDatasetConfig(
        clip_len=2,
        stride=1,
        random_start=False,
        confidence_subdir="pred",
        include_depth_gt=False,
        include_masks=False,
        compute_r_warp=True,
        compute_f_flicker=False,
        use_precomputed_ssm=False,
        allow_r_warp_hat_fallback=True,
        require_pose_rel_on_fallback=True,
    )
    with pytest.raises(ValueError, match="use_precomputed_ssm=True"):
        _ = SSMClipDataset(seq, cfg)


def test_fallback_accepts_pose_rel_when_present(tmp_path: Path) -> None:
    _write_minimal_pred_sequence(tmp_path)
    for idx in range(2):
        np.save(
            tmp_path / "confidence" / "pred" / f"mono_pose_rel_{idx:06d}.npy",
            np.zeros((6,), dtype=np.float32),
        )

    seq = SSMSequence(
        name="seq0",
        rgb_dir=tmp_path / "image",
        depthpro_dir=tmp_path / "depthpro",
        confidence_dir=tmp_path / "confidence",
        ssm_dir=tmp_path / "refiner_ssm",
        prefix="mono",
    )
    cfg = SSMClipDatasetConfig(
        clip_len=2,
        stride=1,
        random_start=False,
        confidence_subdir="pred",
        include_depth_gt=False,
        include_masks=False,
        compute_r_warp=True,
        compute_f_flicker=False,
        use_precomputed_ssm=True,
        allow_r_warp_hat_fallback=False,
        require_pose_rel_on_fallback=True,
        use_pose_rel=True,
    )
    sample = SSMClipDataset(seq, cfg)[0]
    assert tuple(sample["pose_rel"].shape) == (2, 6)
