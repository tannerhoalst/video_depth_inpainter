import json
from pathlib import Path

import numpy as np
import pytest
import torch
from confidence.utils.conf_calibration import apply_calibration
from PIL import Image
from ssm.data import _to_tensor
from torch.nn import functional as F

from ssm import (
    SSMClipDataset,
    SSMClipDatasetConfig,
    SSMSequence,
    SSMStreamingDataset,
    SSMStreamingDatasetConfig,
)


def _write_minimal_frame_tree(root: Path) -> None:
    (root / "image").mkdir(parents=True, exist_ok=True)
    (root / "depthpro" / "invdepth").mkdir(parents=True, exist_ok=True)
    (root / "confidence" / "labels").mkdir(parents=True, exist_ok=True)
    (root / "confidence" / "meta").mkdir(parents=True, exist_ok=True)
    (root / "ssm").mkdir(parents=True, exist_ok=True)

    Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8)).save(root / "image" / "000000.png")

    np.save(
        root / "depthpro" / "invdepth" / "mono_invdepth_000000.npy",
        np.ones((4, 4), dtype=np.float32),
    )
    np.save(
        root / "confidence" / "labels" / "mono_c_depth_000000.npy",
        np.ones((4, 4), dtype=np.float32),
    )
    np.save(
        root / "confidence" / "labels" / "mono_c_covis_000000.npy",
        np.ones((4, 4), dtype=np.float32),
    )
    np.save(
        root / "confidence" / "labels" / "mono_b_covis_000000.npy",
        np.zeros((4, 4), dtype=np.float32),
    )
    np.save(
        root / "confidence" / "labels" / "mono_e_u_000000.npy", np.zeros((4, 4), dtype=np.float32)
    )
    np.save(root / "confidence" / "meta" / "mono_u_scale.npy", np.array([1.0], dtype=np.float32))

    # Intentionally incomplete precompute layout: r_warp exists but r_warp_raw is missing.
    np.save(root / "ssm" / "mono_r_warp_000000.npy", np.zeros((4, 4), dtype=np.float32))


def test_missing_r_warp_raw_raises_in_strict_precomputed_mode(tmp_path: Path):
    _write_minimal_frame_tree(tmp_path)

    seq = SSMSequence(
        name="seq0",
        rgb_dir=tmp_path / "image",
        depthpro_dir=tmp_path / "depthpro",
        confidence_dir=tmp_path / "confidence",
        ssm_dir=tmp_path / "ssm",
        prefix="mono",
    )
    cfg = SSMClipDatasetConfig(
        clip_len=1,
        stride=1,
        random_start=False,
        include_depth_gt=False,
        include_masks=False,
        compute_f_flicker=False,
        use_precomputed_ssm=True,
    )

    with pytest.raises(FileNotFoundError, match="complete precomputed r_warp_raw coverage"):
        _ = SSMClipDataset(seq, cfg)[0]


def test_non_precomputed_r_warp_feature_low_matches_raw_gate(tmp_path: Path) -> None:
    (tmp_path / "image").mkdir(parents=True, exist_ok=True)
    (tmp_path / "depthpro" / "invdepth").mkdir(parents=True, exist_ok=True)
    (tmp_path / "confidence" / "labels").mkdir(parents=True, exist_ok=True)
    (tmp_path / "confidence" / "meta").mkdir(parents=True, exist_ok=True)

    for idx in range(3):
        Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(
            tmp_path / "image" / f"{idx:06d}.png"
        )
        np.save(
            tmp_path / "depthpro" / "invdepth" / f"mono_invdepth_{idx:06d}.npy",
            np.full((8, 8), 1.0 + 0.01 * idx, dtype=np.float32),
        )
        np.save(
            tmp_path / "confidence" / "labels" / f"mono_c_depth_{idx:06d}.npy",
            np.ones((8, 8), dtype=np.float32),
        )
        covis = np.linspace(0.0, 1.0, 64, dtype=np.float32).reshape(8, 8)
        np.save(tmp_path / "confidence" / "labels" / f"mono_c_covis_{idx:06d}.npy", covis)
        np.save(
            tmp_path / "confidence" / "labels" / f"mono_b_covis_{idx:06d}.npy",
            np.zeros((8, 8), dtype=np.float32),
        )
        np.save(
            tmp_path / "confidence" / "labels" / f"mono_e_u_{idx:06d}.npy",
            np.zeros((8, 8), dtype=np.float32),
        )

    np.save(
        tmp_path / "confidence" / "meta" / "mono_u_scale.npy", np.array([1.0], dtype=np.float32)
    )
    np.save(
        tmp_path / "K.npy",
        np.array([[4.0, 0.0, 3.5], [0.0, 4.0, 3.5], [0.0, 0.0, 1.0]], dtype=np.float32),
    )
    poses = np.repeat(np.eye(4, dtype=np.float32)[None], 3, axis=0)
    poses[:, 0, 3] = np.array([0.0, 0.01, 0.02], dtype=np.float32)
    np.save(tmp_path / "poses.npy", poses)

    seq = SSMSequence(
        name="seq0",
        rgb_dir=tmp_path / "image",
        depthpro_dir=tmp_path / "depthpro",
        confidence_dir=tmp_path / "confidence",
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
        compute_f_flicker=False,
        use_precomputed_ssm=False,
        r_warp_lowres_factor=2,
        r_warp_downsample="bilinear",
    )
    sample = SSMClipDataset(seq, cfg)[0]

    conf_covis_sharp = sample["conf_covis_sharp"]
    low_size = sample["r_warp_raw_low"].shape[-2:]
    covis_low = -F.adaptive_max_pool2d(
        -conf_covis_sharp.unsqueeze(1),
        output_size=low_size,
    ).squeeze(1)
    covis_prev_low = torch.zeros_like(covis_low)
    covis_prev_low[1:] = covis_low[:-1]
    expected = sample["r_warp_raw_low"] * covis_prev_low
    torch.testing.assert_close(sample["r_warp_feat_low"], expected, rtol=0.0, atol=0.0)


def test_m_gt_shape_mismatch_raises(tmp_path: Path) -> None:
    (tmp_path / "image").mkdir(parents=True, exist_ok=True)
    (tmp_path / "depthpro" / "invdepth").mkdir(parents=True, exist_ok=True)
    (tmp_path / "depthpro" / "m_gt").mkdir(parents=True, exist_ok=True)
    (tmp_path / "confidence" / "labels").mkdir(parents=True, exist_ok=True)
    (tmp_path / "confidence" / "meta").mkdir(parents=True, exist_ok=True)
    (tmp_path / "depth").mkdir(parents=True, exist_ok=True)

    Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8)).save(tmp_path / "image" / "000000.png")
    np.save(
        tmp_path / "depthpro" / "invdepth" / "mono_invdepth_000000.npy",
        np.ones((4, 4), dtype=np.float32),
    )
    np.save(
        tmp_path / "depthpro" / "m_gt" / "mono_m_gt_000000.npy", np.ones((4, 1), dtype=np.float32)
    )
    np.save(tmp_path / "depth" / "000000.npy", np.ones((4, 4), dtype=np.float32))
    np.save(
        tmp_path / "confidence" / "labels" / "mono_c_depth_000000.npy",
        np.ones((4, 4), dtype=np.float32),
    )
    np.save(
        tmp_path / "confidence" / "labels" / "mono_c_covis_000000.npy",
        np.ones((4, 4), dtype=np.float32),
    )
    np.save(
        tmp_path / "confidence" / "labels" / "mono_b_covis_000000.npy",
        np.zeros((4, 4), dtype=np.float32),
    )
    np.save(
        tmp_path / "confidence" / "labels" / "mono_e_u_000000.npy",
        np.zeros((4, 4), dtype=np.float32),
    )
    np.save(
        tmp_path / "confidence" / "meta" / "mono_u_scale.npy", np.array([1.0], dtype=np.float32)
    )

    seq = SSMSequence(
        name="seq0",
        rgb_dir=tmp_path / "image",
        depthpro_dir=tmp_path / "depthpro",
        confidence_dir=tmp_path / "confidence",
        depth_gt_dir=tmp_path / "depth",
        prefix="mono",
    )
    cfg = SSMClipDatasetConfig(
        clip_len=1,
        stride=1,
        random_start=False,
        include_depth_gt=True,
        include_masks=False,
        compute_r_warp=False,
        compute_f_flicker=False,
        use_precomputed_ssm=False,
    )
    with pytest.raises(ValueError, match="m_gt shape"):
        _ = SSMClipDataset(seq, cfg)[0]


def test_m_covis_prev_shape_mismatch_raises(tmp_path: Path) -> None:
    (tmp_path / "image").mkdir(parents=True, exist_ok=True)
    (tmp_path / "depthpro" / "invdepth").mkdir(parents=True, exist_ok=True)
    (tmp_path / "confidence" / "labels").mkdir(parents=True, exist_ok=True)
    (tmp_path / "confidence" / "meta").mkdir(parents=True, exist_ok=True)
    (tmp_path / "geometry" / "masks").mkdir(parents=True, exist_ok=True)

    Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8)).save(tmp_path / "image" / "000000.png")
    np.save(
        tmp_path / "depthpro" / "invdepth" / "mono_invdepth_000000.npy",
        np.ones((4, 4), dtype=np.float32),
    )
    np.save(
        tmp_path / "confidence" / "labels" / "mono_c_depth_000000.npy",
        np.ones((4, 4), dtype=np.float32),
    )
    np.save(
        tmp_path / "confidence" / "labels" / "mono_c_covis_000000.npy",
        np.ones((4, 4), dtype=np.float32),
    )
    np.save(
        tmp_path / "confidence" / "labels" / "mono_b_covis_000000.npy",
        np.zeros((4, 4), dtype=np.float32),
    )
    np.save(
        tmp_path / "confidence" / "labels" / "mono_e_u_000000.npy",
        np.zeros((4, 4), dtype=np.float32),
    )
    np.save(
        tmp_path / "confidence" / "meta" / "mono_u_scale.npy", np.array([1.0], dtype=np.float32)
    )
    np.save(
        tmp_path / "geometry" / "masks" / "mono_m_covis_prev_000000.npy",
        np.ones((4, 1), dtype=np.float32),
    )

    seq = SSMSequence(
        name="seq0",
        rgb_dir=tmp_path / "image",
        depthpro_dir=tmp_path / "depthpro",
        confidence_dir=tmp_path / "confidence",
        geometry_dir=tmp_path / "geometry",
        prefix="mono",
    )
    cfg = SSMClipDatasetConfig(
        clip_len=1,
        stride=1,
        random_start=False,
        include_depth_gt=False,
        include_masks=True,
        compute_r_warp=False,
        compute_f_flicker=False,
        use_precomputed_ssm=False,
    )
    with pytest.raises(ValueError, match="m_covis_prev shape"):
        _ = SSMClipDataset(seq, cfg)[0]


def test_m_prev_requires_exact_three_channels(tmp_path: Path) -> None:
    (tmp_path / "image").mkdir(parents=True, exist_ok=True)
    (tmp_path / "depthpro" / "invdepth").mkdir(parents=True, exist_ok=True)
    (tmp_path / "confidence" / "labels").mkdir(parents=True, exist_ok=True)
    (tmp_path / "confidence" / "meta").mkdir(parents=True, exist_ok=True)
    (tmp_path / "geometry" / "masks").mkdir(parents=True, exist_ok=True)
    (tmp_path / "geometry" / "maps").mkdir(parents=True, exist_ok=True)

    Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8)).save(tmp_path / "image" / "000000.png")
    np.save(
        tmp_path / "depthpro" / "invdepth" / "mono_invdepth_000000.npy",
        np.ones((4, 4), dtype=np.float32),
    )
    np.save(
        tmp_path / "confidence" / "labels" / "mono_c_depth_000000.npy",
        np.ones((4, 4), dtype=np.float32),
    )
    np.save(
        tmp_path / "confidence" / "labels" / "mono_c_covis_000000.npy",
        np.ones((4, 4), dtype=np.float32),
    )
    np.save(
        tmp_path / "confidence" / "labels" / "mono_b_covis_000000.npy",
        np.zeros((4, 4), dtype=np.float32),
    )
    np.save(
        tmp_path / "confidence" / "labels" / "mono_e_u_000000.npy",
        np.zeros((4, 4), dtype=np.float32),
    )
    np.save(
        tmp_path / "confidence" / "meta" / "mono_u_scale.npy", np.array([1.0], dtype=np.float32)
    )
    np.save(
        tmp_path / "geometry" / "masks" / "mono_m_covis_prev_000000.npy",
        np.ones((4, 4), dtype=np.float32),
    )
    np.save(
        tmp_path / "geometry" / "maps" / "mono_M_prev_000000.npy",
        np.zeros((4, 4, 4), dtype=np.float32),
    )

    seq = SSMSequence(
        name="seq0",
        rgb_dir=tmp_path / "image",
        depthpro_dir=tmp_path / "depthpro",
        confidence_dir=tmp_path / "confidence",
        geometry_dir=tmp_path / "geometry",
        prefix="mono",
    )
    cfg = SSMClipDatasetConfig(
        clip_len=1,
        stride=1,
        random_start=False,
        include_depth_gt=False,
        include_masks=True,
        compute_r_warp=False,
        compute_f_flicker=False,
        use_precomputed_ssm=False,
    )
    with pytest.raises(ValueError, match="Expected M_prev shaped \\(H,W,3\\)"):
        _ = SSMClipDataset(seq, cfg)[0]


def test_missing_precomputed_r_warp_is_tolerated_when_raw_exists(tmp_path: Path) -> None:
    (tmp_path / "image").mkdir(parents=True, exist_ok=True)
    (tmp_path / "depthpro" / "invdepth").mkdir(parents=True, exist_ok=True)
    (tmp_path / "confidence" / "labels").mkdir(parents=True, exist_ok=True)
    (tmp_path / "confidence" / "meta").mkdir(parents=True, exist_ok=True)
    (tmp_path / "ssm").mkdir(parents=True, exist_ok=True)

    for idx in range(2):
        Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8)).save(
            tmp_path / "image" / f"{idx:06d}.png"
        )
        np.save(
            tmp_path / "depthpro" / "invdepth" / f"mono_invdepth_{idx:06d}.npy",
            np.ones((4, 4), dtype=np.float32),
        )
        np.save(
            tmp_path / "confidence" / "labels" / f"mono_c_depth_{idx:06d}.npy",
            np.ones((4, 4), dtype=np.float32),
        )
        np.save(
            tmp_path / "confidence" / "labels" / f"mono_c_covis_{idx:06d}.npy",
            np.ones((4, 4), dtype=np.float32),
        )
        np.save(
            tmp_path / "confidence" / "labels" / f"mono_b_covis_{idx:06d}.npy",
            np.zeros((4, 4), dtype=np.float32),
        )
        np.save(
            tmp_path / "confidence" / "labels" / f"mono_e_u_{idx:06d}.npy",
            np.zeros((4, 4), dtype=np.float32),
        )
        np.save(
            tmp_path / "ssm" / f"mono_f_flicker_{idx:06d}.npy", np.zeros((4, 4), dtype=np.float32)
        )
        np.save(
            tmp_path / "ssm" / f"mono_r_warp_raw_{idx:06d}.npy", np.ones((4, 4), dtype=np.float32)
        )
        # Intentionally do not write mono_r_warp_{idx:06d}.npy.

    np.save(
        tmp_path / "confidence" / "meta" / "mono_u_scale.npy", np.array([1.0], dtype=np.float32)
    )

    seq = SSMSequence(
        name="seq0",
        rgb_dir=tmp_path / "image",
        depthpro_dir=tmp_path / "depthpro",
        confidence_dir=tmp_path / "confidence",
        ssm_dir=tmp_path / "ssm",
        prefix="mono",
    )
    cfg = SSMClipDatasetConfig(
        clip_len=2,
        stride=1,
        random_start=False,
        include_depth_gt=False,
        include_masks=False,
        compute_f_flicker=True,
        compute_r_warp=True,
        use_precomputed_ssm=True,
    )
    sample = SSMClipDataset(seq, cfg)[0]
    assert "r_warp_raw" in sample


def test_precomputed_f_flicker_shape_mismatch_raises(tmp_path: Path) -> None:
    _write_minimal_frame_tree(tmp_path)
    np.save(tmp_path / "ssm" / "mono_f_flicker_000000.npy", np.ones((4, 1), dtype=np.float32))

    seq = SSMSequence(
        name="seq0",
        rgb_dir=tmp_path / "image",
        depthpro_dir=tmp_path / "depthpro",
        confidence_dir=tmp_path / "confidence",
        ssm_dir=tmp_path / "ssm",
        prefix="mono",
    )
    cfg = SSMClipDatasetConfig(
        clip_len=1,
        stride=1,
        random_start=False,
        include_depth_gt=False,
        include_masks=False,
        compute_f_flicker=True,
        compute_r_warp=False,
        use_precomputed_ssm=True,
    )
    with pytest.raises(ValueError, match="Shape mismatch for precomputed f_flicker maps"):
        _ = SSMClipDataset(seq, cfg)[0]


def test_precomputed_f_flicker_is_recomputed_from_runtime_covis(tmp_path: Path) -> None:
    (tmp_path / "image").mkdir(parents=True, exist_ok=True)
    (tmp_path / "depthpro" / "invdepth").mkdir(parents=True, exist_ok=True)
    (tmp_path / "confidence" / "labels").mkdir(parents=True, exist_ok=True)
    (tmp_path / "confidence" / "meta").mkdir(parents=True, exist_ok=True)
    (tmp_path / "ssm").mkdir(parents=True, exist_ok=True)

    for idx, rho in enumerate((1.0, 2.0)):
        Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8)).save(
            tmp_path / "image" / f"{idx:06d}.png"
        )
        np.save(
            tmp_path / "depthpro" / "invdepth" / f"mono_invdepth_{idx:06d}.npy",
            np.full((4, 4), rho, dtype=np.float32),
        )
        np.save(
            tmp_path / "confidence" / "labels" / f"mono_c_depth_{idx:06d}.npy",
            np.ones((4, 4), dtype=np.float32),
        )
        np.save(
            tmp_path / "confidence" / "labels" / f"mono_c_covis_{idx:06d}.npy",
            np.full((4, 4), 0.6, dtype=np.float32),
        )
        np.save(
            tmp_path / "confidence" / "labels" / f"mono_b_covis_{idx:06d}.npy",
            np.zeros((4, 4), dtype=np.float32),
        )
        np.save(
            tmp_path / "confidence" / "labels" / f"mono_e_u_{idx:06d}.npy",
            np.zeros((4, 4), dtype=np.float32),
        )
        np.save(
            tmp_path / "ssm" / f"mono_f_flicker_{idx:06d}.npy",
            np.zeros((4, 4), dtype=np.float32),
        )

    np.save(
        tmp_path / "confidence" / "meta" / "mono_u_scale.npy", np.array([1.0], dtype=np.float32)
    )

    seq = SSMSequence(
        name="seq0",
        rgb_dir=tmp_path / "image",
        depthpro_dir=tmp_path / "depthpro",
        confidence_dir=tmp_path / "confidence",
        ssm_dir=tmp_path / "ssm",
        prefix="mono",
    )
    cfg = SSMClipDatasetConfig(
        clip_len=1,
        stride=1,
        random_start=False,
        include_depth_gt=False,
        include_masks=False,
        compute_f_flicker=True,
        compute_r_warp=False,
        use_precomputed_ssm=True,
        rho_diff_scale=1.0,
    )
    dataset = SSMClipDataset(seq, cfg)

    sample = dataset[1]
    expected = torch.full((4, 4), 0.6, dtype=torch.float32)
    torch.testing.assert_close(sample["f_flicker"][0], expected, rtol=0.0, atol=0.0)


def test_streaming_precomputed_mode_does_not_require_f_flicker_files_when_recomputed(
    tmp_path: Path,
) -> None:
    (tmp_path / "image").mkdir(parents=True, exist_ok=True)
    (tmp_path / "depthpro" / "invdepth").mkdir(parents=True, exist_ok=True)
    (tmp_path / "confidence" / "labels").mkdir(parents=True, exist_ok=True)
    (tmp_path / "confidence" / "meta").mkdir(parents=True, exist_ok=True)
    (tmp_path / "ssm").mkdir(parents=True, exist_ok=True)

    for idx in range(2):
        Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8)).save(
            tmp_path / "image" / f"{idx:06d}.png"
        )
        np.save(
            tmp_path / "depthpro" / "invdepth" / f"mono_invdepth_{idx:06d}.npy",
            np.ones((4, 4), dtype=np.float32),
        )
        np.save(
            tmp_path / "confidence" / "labels" / f"mono_c_depth_{idx:06d}.npy",
            np.ones((4, 4), dtype=np.float32),
        )
        np.save(
            tmp_path / "confidence" / "labels" / f"mono_c_covis_{idx:06d}.npy",
            np.ones((4, 4), dtype=np.float32),
        )
        np.save(
            tmp_path / "confidence" / "labels" / f"mono_b_covis_{idx:06d}.npy",
            np.zeros((4, 4), dtype=np.float32),
        )
        np.save(
            tmp_path / "confidence" / "labels" / f"mono_e_u_{idx:06d}.npy",
            np.zeros((4, 4), dtype=np.float32),
        )
        np.save(
            tmp_path / "ssm" / f"mono_r_warp_raw_{idx:06d}.npy",
            np.zeros((4, 4), dtype=np.float32),
        )
        # Intentionally do not write mono_f_flicker_{idx:06d}.npy.

    np.save(
        tmp_path / "confidence" / "meta" / "mono_u_scale.npy", np.array([1.0], dtype=np.float32)
    )

    seq = SSMSequence(
        name="seq0",
        rgb_dir=tmp_path / "image",
        depthpro_dir=tmp_path / "depthpro",
        confidence_dir=tmp_path / "confidence",
        ssm_dir=tmp_path / "ssm",
        prefix="mono",
    )
    cfg = SSMStreamingDatasetConfig(
        window_len=1,
        stride=1,
        include_depth_gt=False,
        include_masks=False,
        compute_f_flicker=True,
        compute_r_warp=True,
        use_precomputed_ssm=True,
    )
    dataset = SSMStreamingDataset(seq, cfg)
    sample = dataset[0]
    assert "f_flicker" in sample


def test_precomputed_r_warp_raw_shape_mismatch_raises(tmp_path: Path) -> None:
    _write_minimal_frame_tree(tmp_path)
    np.save(tmp_path / "ssm" / "mono_r_warp_raw_000000.npy", np.ones((4, 1), dtype=np.float32))

    seq = SSMSequence(
        name="seq0",
        rgb_dir=tmp_path / "image",
        depthpro_dir=tmp_path / "depthpro",
        confidence_dir=tmp_path / "confidence",
        ssm_dir=tmp_path / "ssm",
        prefix="mono",
    )
    cfg = SSMClipDatasetConfig(
        clip_len=1,
        stride=1,
        random_start=False,
        include_depth_gt=False,
        include_masks=False,
        compute_f_flicker=False,
        compute_r_warp=True,
        use_precomputed_ssm=True,
    )
    with pytest.raises(ValueError, match="Shape mismatch for precomputed r_warp_raw maps"):
        _ = SSMClipDataset(seq, cfg)[0]


def test_to_tensor_shares_storage_for_contiguous_arrays() -> None:
    arr = np.arange(16, dtype=np.float32).reshape(4, 4)
    tensor = _to_tensor(arr)

    assert tensor.data_ptr() == arr.ctypes.data
    arr[1, 2] = 123.0
    assert float(tensor[1, 2]) == pytest.approx(123.0)


def test_to_tensor_handles_non_contiguous_color_arrays() -> None:
    rgb = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)
    rgb_strided = rgb[:, ::2, :]
    tensor = _to_tensor(rgb_strided)

    expected = torch.from_numpy(np.ascontiguousarray(rgb_strided)).permute(2, 0, 1)
    assert tensor.shape == (3, 4, 3)
    assert tensor.dtype == torch.uint8
    assert torch.equal(tensor, expected)


def test_pred_runtime_calibration_recalibrates_probs_and_keeps_eu_by_default(
    tmp_path: Path,
) -> None:
    (tmp_path / "image").mkdir(parents=True, exist_ok=True)
    (tmp_path / "depthpro" / "invdepth").mkdir(parents=True, exist_ok=True)
    (tmp_path / "confidence" / "pred").mkdir(parents=True, exist_ok=True)
    (tmp_path / "confidence" / "meta").mkdir(parents=True, exist_ok=True)

    Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8)).save(tmp_path / "image" / "000000.png")
    np.save(
        tmp_path / "depthpro" / "invdepth" / "mono_invdepth_000000.npy",
        np.ones((4, 4), dtype=np.float32),
    )
    c_depth = np.full((4, 4), 0.10, dtype=np.float32)
    c_covis = np.full((4, 4), 0.20, dtype=np.float32)
    e_u = np.full((4, 4), 0.30, dtype=np.float32)
    np.save(tmp_path / "confidence" / "pred" / "mono_c_depth_000000.npy", c_depth)
    np.save(tmp_path / "confidence" / "pred" / "mono_c_covis_000000.npy", c_covis)
    np.save(
        tmp_path / "confidence" / "pred" / "mono_b_covis_000000.npy",
        np.zeros((4, 4), dtype=np.float32),
    )
    np.save(tmp_path / "confidence" / "pred" / "mono_e_u_000000.npy", e_u)
    np.save(
        tmp_path / "confidence" / "meta" / "mono_u_scale.npy",
        np.array([1.0], dtype=np.float32),
    )

    calib_path = tmp_path / "confidence_calib.json"
    calib = {
        "temperature": {
            "c_depth": 2.0,
            "c_covis": 2.0,
        },
        "eu_scale": 3.0,
        "eu_bias": 2.0,
        "eu_log_eps": 1e-3,
        "eu_log_min": -10.0,
        "eu_log_max": 12.0,
    }
    calib_path.write_text(json.dumps(calib))

    seq = SSMSequence(
        name="seq0",
        rgb_dir=tmp_path / "image",
        depthpro_dir=tmp_path / "depthpro",
        confidence_dir=tmp_path / "confidence",
        prefix="mono",
    )
    cfg = SSMClipDatasetConfig(
        clip_len=1,
        stride=1,
        random_start=False,
        confidence_subdir="pred",
        confidence_prefix="mono",
        confidence_calibration=calib_path,
        include_depth_gt=False,
        include_masks=False,
        compute_r_warp=False,
        compute_f_flicker=False,
        use_precomputed_ssm=False,
    )
    sample = SSMClipDataset(seq, cfg)[0]

    expected = apply_calibration(
        {
            "c_depth": torch.from_numpy(c_depth).unsqueeze(0).unsqueeze(0),
            "c_covis": torch.from_numpy(c_covis).unsqueeze(0).unsqueeze(0),
        },
        calib,
    )
    torch.testing.assert_close(
        sample["conf_depth"][0], expected["c_depth"][0, 0], rtol=0.0, atol=1e-6
    )
    torch.testing.assert_close(
        sample["conf_covis_sharp"][0], expected["c_covis"][0, 0], rtol=0.0, atol=1e-6
    )
    torch.testing.assert_close(sample["err_u"][0], torch.from_numpy(e_u), rtol=0.0, atol=0.0)


def test_pred_runtime_calibration_can_recalibrate_eu_when_enabled(tmp_path: Path) -> None:
    (tmp_path / "image").mkdir(parents=True, exist_ok=True)
    (tmp_path / "depthpro" / "invdepth").mkdir(parents=True, exist_ok=True)
    (tmp_path / "confidence" / "pred").mkdir(parents=True, exist_ok=True)
    (tmp_path / "confidence" / "meta").mkdir(parents=True, exist_ok=True)

    Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8)).save(tmp_path / "image" / "000000.png")
    np.save(
        tmp_path / "depthpro" / "invdepth" / "mono_invdepth_000000.npy",
        np.ones((4, 4), dtype=np.float32),
    )
    c_depth = np.full((4, 4), 0.25, dtype=np.float32)
    c_covis = np.full((4, 4), 0.35, dtype=np.float32)
    e_u = np.full((4, 4), 0.30, dtype=np.float32)
    np.save(tmp_path / "confidence" / "pred" / "mono_c_depth_000000.npy", c_depth)
    np.save(tmp_path / "confidence" / "pred" / "mono_c_covis_000000.npy", c_covis)
    np.save(
        tmp_path / "confidence" / "pred" / "mono_b_covis_000000.npy",
        np.zeros((4, 4), dtype=np.float32),
    )
    np.save(tmp_path / "confidence" / "pred" / "mono_e_u_000000.npy", e_u)
    np.save(
        tmp_path / "confidence" / "meta" / "mono_u_scale.npy",
        np.array([1.0], dtype=np.float32),
    )

    calib_path = tmp_path / "confidence_calib.json"
    calib = {
        "temperature": {
            "c_depth": 1.5,
            "c_covis": 1.5,
        },
        "eu_scale": 2.0,
        "eu_bias": 1.0,
        "eu_log_eps": 1e-3,
        "eu_log_min": -10.0,
        "eu_log_max": 12.0,
    }
    calib_path.write_text(json.dumps(calib))

    seq = SSMSequence(
        name="seq0",
        rgb_dir=tmp_path / "image",
        depthpro_dir=tmp_path / "depthpro",
        confidence_dir=tmp_path / "confidence",
        prefix="mono",
    )
    cfg = SSMClipDatasetConfig(
        clip_len=1,
        stride=1,
        random_start=False,
        confidence_subdir="pred",
        confidence_prefix="mono",
        confidence_calibration=calib_path,
        calibrate_pred_eu=True,
        include_depth_gt=False,
        include_masks=False,
        compute_r_warp=False,
        compute_f_flicker=False,
        use_precomputed_ssm=False,
    )
    sample = SSMClipDataset(seq, cfg)[0]

    expected = apply_calibration(
        {
            "c_depth": torch.from_numpy(c_depth).unsqueeze(0).unsqueeze(0),
            "c_covis": torch.from_numpy(c_covis).unsqueeze(0).unsqueeze(0),
            "e_u": torch.from_numpy(e_u).unsqueeze(0).unsqueeze(0),
        },
        calib,
    )
    torch.testing.assert_close(
        sample["conf_depth"][0], expected["c_depth"][0, 0], rtol=0.0, atol=1e-6
    )
    torch.testing.assert_close(
        sample["conf_covis_sharp"][0], expected["c_covis"][0, 0], rtol=0.0, atol=1e-6
    )
    torch.testing.assert_close(sample["err_u"][0], expected["e_u"][0, 0], rtol=0.0, atol=1e-6)


def test_sample_exposes_only_conf_covis_sharp_for_ssm_gating(tmp_path: Path) -> None:
    (tmp_path / "image").mkdir(parents=True, exist_ok=True)
    (tmp_path / "depthpro" / "invdepth").mkdir(parents=True, exist_ok=True)
    (tmp_path / "confidence" / "pred").mkdir(parents=True, exist_ok=True)
    (tmp_path / "confidence" / "meta").mkdir(parents=True, exist_ok=True)

    Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8)).save(tmp_path / "image" / "000000.png")
    np.save(
        tmp_path / "depthpro" / "invdepth" / "mono_invdepth_000000.npy",
        np.ones((4, 4), np.float32),
    )
    np.save(
        tmp_path / "confidence" / "pred" / "mono_c_depth_000000.npy",
        np.full((4, 4), 0.9, np.float32),
    )
    np.save(
        tmp_path / "confidence" / "pred" / "mono_c_covis_000000.npy",
        np.full((4, 4), 0.5, np.float32),
    )
    np.save(
        tmp_path / "confidence" / "pred" / "mono_b_covis_000000.npy",
        np.full((4, 4), 0.2, np.float32),
    )
    np.save(
        tmp_path / "confidence" / "pred" / "mono_e_u_000000.npy",
        np.full((4, 4), 0.1, np.float32),
    )
    np.save(
        tmp_path / "confidence" / "pred" / "mono_c_covis_sharp_000000.npy",
        np.full((4, 4), 0.3, np.float32),
    )
    np.save(
        tmp_path / "confidence" / "meta" / "mono_u_scale.npy",
        np.array([1.0], dtype=np.float32),
    )

    seq = SSMSequence(
        name="seq0",
        rgb_dir=tmp_path / "image",
        depthpro_dir=tmp_path / "depthpro",
        confidence_dir=tmp_path / "confidence",
        prefix="mono",
    )
    cfg = SSMClipDatasetConfig(
        clip_len=1,
        stride=1,
        random_start=False,
        confidence_subdir="pred",
        include_depth_gt=False,
        include_masks=False,
        compute_r_warp=False,
        compute_f_flicker=False,
    )

    sample = SSMClipDataset(seq, cfg)[0]
    conf_keys = {key for key in sample if key.startswith("conf_")}
    assert conf_keys == {"conf_depth", "conf_covis_sharp"}


@pytest.mark.parametrize("missing_name", ["c_depth", "c_covis", "b_covis", "c_covis_sharp", "e_u"])
def test_pred_confidence_schema_requires_core_artifacts(tmp_path: Path, missing_name: str) -> None:
    (tmp_path / "image").mkdir(parents=True, exist_ok=True)
    (tmp_path / "depthpro" / "invdepth").mkdir(parents=True, exist_ok=True)
    (tmp_path / "confidence" / "pred").mkdir(parents=True, exist_ok=True)
    (tmp_path / "confidence" / "meta").mkdir(parents=True, exist_ok=True)

    Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8)).save(tmp_path / "image" / "000000.png")
    np.save(
        tmp_path / "depthpro" / "invdepth" / "mono_invdepth_000000.npy",
        np.ones((4, 4), np.float32),
    )
    for name, value in {
        "c_depth": np.full((4, 4), 0.5, dtype=np.float32),
        "c_covis": np.full((4, 4), 0.6, dtype=np.float32),
        "b_covis": np.full((4, 4), 0.1, dtype=np.float32),
        "c_covis_sharp": np.full((4, 4), 0.5, dtype=np.float32),
        "e_u": np.full((4, 4), 0.2, dtype=np.float32),
    }.items():
        if name == missing_name:
            continue
        np.save(tmp_path / "confidence" / "pred" / f"mono_{name}_000000.npy", value)
    np.save(
        tmp_path / "confidence" / "meta" / "mono_u_scale.npy",
        np.array([1.0], dtype=np.float32),
    )

    seq = SSMSequence(
        name="seq0",
        rgb_dir=tmp_path / "image",
        depthpro_dir=tmp_path / "depthpro",
        confidence_dir=tmp_path / "confidence",
        prefix="mono",
    )
    cfg = SSMClipDatasetConfig(
        clip_len=1,
        stride=1,
        random_start=False,
        confidence_subdir="pred",
        include_depth_gt=False,
        include_masks=False,
        compute_r_warp=False,
        compute_f_flicker=False,
    )
    expected_suffix = f"mono_{missing_name}_000000.npy"
    with pytest.raises(FileNotFoundError, match=expected_suffix):
        _ = SSMClipDataset(seq, cfg)[0]


def test_precomputed_mode_requires_explicit_ssm_dir(tmp_path: Path) -> None:
    _write_minimal_frame_tree(tmp_path)
    seq = SSMSequence(
        name="seq0",
        rgb_dir=tmp_path / "image",
        depthpro_dir=tmp_path / "depthpro",
        confidence_dir=tmp_path / "confidence",
        prefix="mono",
    )
    cfg = SSMClipDatasetConfig(
        clip_len=1,
        stride=1,
        random_start=False,
        include_depth_gt=False,
        include_masks=False,
        compute_f_flicker=False,
        use_precomputed_ssm=True,
    )
    with pytest.raises(FileNotFoundError, match="explicit sequence ssm_dir"):
        _ = SSMClipDataset(seq, cfg)[0]
