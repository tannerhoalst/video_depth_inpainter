from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from refiner_ssm import (
    SSMClipDataset,
    SSMClipDatasetConfig,
    SSMSequence,
    SSMStreamingDataset,
    SSMStreamingDatasetConfig,
)


def _write_canonical_sequence(root: Path, *, n_frames: int = 2, subdir: str = "labels") -> None:
    (root / "image").mkdir(parents=True, exist_ok=True)
    (root / "depthpro" / "invdepth").mkdir(parents=True, exist_ok=True)
    (root / "confidence" / subdir).mkdir(parents=True, exist_ok=True)
    (root / "confidence" / "meta").mkdir(parents=True, exist_ok=True)
    (root / "refiner_ssm").mkdir(parents=True, exist_ok=True)

    np.save(root / "confidence" / "meta" / "mono_u_scale.npy", np.array([1.0], dtype=np.float32))

    for idx in range(n_frames):
        Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(root / "image" / f"{idx:06d}.png")
        np.save(
            root / "depthpro" / "invdepth" / f"mono_invdepth_{idx:06d}.npy",
            np.full((8, 8), 1.0 + 0.01 * idx, dtype=np.float32),
        )

        # Confidence pack (canonical strict inputs).
        np.save(
            root / "confidence" / subdir / f"mono_c_depth_{idx:06d}.npy",
            np.full((8, 8), 0.9, dtype=np.float32),
        )
        np.save(
            root / "confidence" / subdir / f"mono_c_covis_{idx:06d}.npy",
            np.full((8, 8), 0.8, dtype=np.float32),
        )
        np.save(
            root / "confidence" / subdir / f"mono_c_covis_sharp_bi_{idx:06d}.npy",
            np.full((8, 8), 0.7, dtype=np.float32),
        )
        np.save(
            root / "confidence" / subdir / f"mono_b_covis_{idx:06d}.npy",
            np.zeros((8, 8), dtype=np.float32),
        )
        np.save(
            root / "confidence" / subdir / f"mono_e_u_{idx:06d}.npy",
            np.full((8, 8), 0.1, dtype=np.float32),
        )
        np.save(
            root / "confidence" / subdir / f"mono_z_u_risk_{idx:06d}.npy",
            np.full((8, 8), 0.2, dtype=np.float32),
        )
        np.save(
            root / "confidence" / subdir / f"mono_support_{idx:06d}.npy",
            np.full((8, 8), 0.6, dtype=np.float32),
        )
        np.save(
            root / "confidence" / subdir / f"mono_r_temporal_{idx:06d}.npy",
            np.full((8, 8), 0.05, dtype=np.float32),
        )
        np.save(
            root / "confidence" / subdir / f"mono_r_temporal_max_{idx:06d}.npy",
            np.full((8, 8), 0.08, dtype=np.float32),
        )
        np.save(
            root / "confidence" / subdir / f"mono_warp_valid_prev_{idx:06d}.npy",
            np.ones((8, 8), dtype=np.float32),
        )
        np.save(
            root / "confidence" / subdir / f"mono_warp_valid_next_{idx:06d}.npy",
            np.ones((8, 8), dtype=np.float32),
        )

        # SSM artifacts required by strict canonical loader.
        np.save(
            root / "refiner_ssm" / f"mono_f_flicker_{idx:06d}.npy",
            np.full((8, 8), 0.1, dtype=np.float32),
        )
        np.save(
            root / "refiner_ssm" / f"mono_m_dyn_{idx:06d}.npy",
            np.full((8, 8), 0.3, dtype=np.float32),
        )
        np.save(
            root / "refiner_ssm" / f"mono_rho_pro_median_{idx:06d}.npy",
            np.full((8, 8), 1.0, dtype=np.float32),
        )


def _seq(root: Path) -> SSMSequence:
    return SSMSequence(
        name="seq0",
        rgb_dir=root / "image",
        depthpro_dir=root / "depthpro",
        confidence_dir=root / "confidence",
        ssm_dir=root / "refiner_ssm",
        prefix="mono",
    )


def test_dataset_requires_precomputed_ssm_flag(tmp_path: Path) -> None:
    _write_canonical_sequence(tmp_path, n_frames=1)
    cfg = SSMClipDatasetConfig(
        use_precomputed_ssm=False, include_depth_gt=False, include_masks=False
    )
    with pytest.raises(ValueError, match="use_precomputed_ssm=True"):
        _ = SSMClipDataset(_seq(tmp_path), cfg)


def test_missing_canonical_confidence_channel_raises(tmp_path: Path) -> None:
    _write_canonical_sequence(tmp_path, n_frames=1)
    (tmp_path / "confidence" / "labels" / "mono_support_000000.npy").unlink()
    cfg = SSMClipDatasetConfig(
        clip_len=1, stride=1, random_start=False, include_depth_gt=False, include_masks=False
    )
    with pytest.raises(FileNotFoundError, match="mono_support_000000.npy"):
        _ = SSMClipDataset(_seq(tmp_path), cfg)[0]


def test_missing_required_precomputed_ssm_artifact_raises(tmp_path: Path) -> None:
    _write_canonical_sequence(tmp_path, n_frames=1)
    (tmp_path / "refiner_ssm" / "mono_f_flicker_000000.npy").unlink()
    cfg = SSMClipDatasetConfig(
        clip_len=1, stride=1, random_start=False, include_depth_gt=False, include_masks=False
    )
    with pytest.raises(FileNotFoundError, match="f_flicker coverage"):
        _ = SSMClipDataset(_seq(tmp_path), cfg)[0]


def test_temporal_disagreement_zeroes_out_invalid_regions(tmp_path: Path) -> None:
    _write_canonical_sequence(tmp_path, n_frames=3)
    zeros = np.zeros((8, 8), dtype=np.float32)
    np.save(tmp_path / "confidence" / "labels" / "mono_warp_valid_prev_000001.npy", zeros)
    np.save(tmp_path / "confidence" / "labels" / "mono_warp_valid_next_000001.npy", zeros)
    cfg = SSMClipDatasetConfig(
        clip_len=3,
        stride=1,
        random_start=False,
        include_depth_gt=False,
        include_masks=False,
    )
    sample = SSMClipDataset(_seq(tmp_path), cfg)[0]
    assert float(sample["r_temporal"][1].abs().max().item()) == 0.0
    assert float(sample["r_temporal_max"][1].abs().max().item()) == 0.0
    assert float(sample["support"][1].abs().max().item()) == 0.0


def test_streaming_dataset_requires_full_canonical_artifacts(tmp_path: Path) -> None:
    _write_canonical_sequence(tmp_path, n_frames=3)
    (tmp_path / "refiner_ssm" / "mono_m_dyn_000001.npy").unlink()
    cfg = SSMStreamingDatasetConfig(
        window_len=2,
        stride=1,
        window_overlap=1,
        include_depth_gt=False,
        include_masks=False,
    )
    with pytest.raises(FileNotFoundError, match="canonical precomputed SSM inputs"):
        _ = SSMStreamingDataset(_seq(tmp_path), cfg)


def test_streaming_dataset_does_not_require_unwarped_temporal_median(
    tmp_path: Path,
) -> None:
    _write_canonical_sequence(tmp_path, n_frames=3)
    for path in (tmp_path / "refiner_ssm").glob("mono_rho_pro_median_*.npy"):
        path.unlink()
    cfg = SSMStreamingDatasetConfig(
        window_len=2,
        stride=1,
        window_overlap=1,
        include_depth_gt=False,
        include_masks=False,
    )

    sample = SSMStreamingDataset(_seq(tmp_path), cfg)[0]

    assert "rho_pro_median" not in sample


def test_u_scale_must_be_positive(tmp_path: Path) -> None:
    _write_canonical_sequence(tmp_path, n_frames=1)
    np.save(
        tmp_path / "confidence" / "meta" / "mono_u_scale.npy", np.array([0.0], dtype=np.float32)
    )
    cfg = SSMClipDatasetConfig(
        clip_len=1, stride=1, random_start=False, include_depth_gt=False, include_masks=False
    )
    with pytest.raises(ValueError, match="u_scale must be finite and > 0"):
        _ = SSMClipDataset(_seq(tmp_path), cfg)


def test_pose_noise_perturbs_returned_pose_sequence(tmp_path: Path) -> None:
    _write_canonical_sequence(tmp_path, n_frames=3)
    np.save(
        tmp_path / "K.npy",
        np.array([[4.0, 0.0, 3.5], [0.0, 4.0, 3.5], [0.0, 0.0, 1.0]], dtype=np.float32),
    )
    poses = np.repeat(np.eye(4, dtype=np.float32)[None, ...], 3, axis=0)
    np.save(tmp_path / "poses.npy", poses)

    seq = SSMSequence(
        name="seq0",
        rgb_dir=tmp_path / "image",
        depthpro_dir=tmp_path / "depthpro",
        confidence_dir=tmp_path / "confidence",
        ssm_dir=tmp_path / "refiner_ssm",
        K_path=tmp_path / "K.npy",
        poses_path=tmp_path / "poses.npy",
        prefix="mono",
    )
    cfg = SSMClipDatasetConfig(
        clip_len=3,
        stride=1,
        random_start=False,
        include_depth_gt=False,
        include_masks=False,
        pose_noise_enable=True,
        pose_noise_rot_deg=1.0,
        pose_noise_trans=0.01,
        pose_noise_seed=7,
    )
    sample = SSMClipDataset(seq, cfg)[0]
    assert "poses" in sample
    assert not torch.allclose(sample["poses"], torch.from_numpy(poses))
