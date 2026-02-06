from pathlib import Path

import numpy as np
from PIL import Image

from ssm import SSMClipDataset, SSMClipDatasetConfig, SSMSequence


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
    np.save(root / "confidence" / "labels" / "mono_c_depth_000000.npy", np.ones((4, 4), dtype=np.float32))
    np.save(root / "confidence" / "labels" / "mono_c_covis_000000.npy", np.ones((4, 4), dtype=np.float32))
    np.save(root / "confidence" / "labels" / "mono_b_covis_000000.npy", np.zeros((4, 4), dtype=np.float32))
    np.save(root / "confidence" / "labels" / "mono_e_u_000000.npy", np.zeros((4, 4), dtype=np.float32))
    np.save(root / "confidence" / "meta" / "mono_u_scale.npy", np.array([1.0], dtype=np.float32))

    # Simulate old precompute layout: r_warp exists but r_warp_raw is missing.
    np.save(root / "ssm" / "mono_r_warp_000000.npy", np.zeros((4, 4), dtype=np.float32))


def test_missing_r_warp_raw_falls_back_to_precomputed_gated_without_geometry(tmp_path: Path):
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

    sample = SSMClipDataset(seq, cfg)[0]
    assert "r_warp_raw" in sample
    assert sample["r_warp_raw"].shape[-2:] == (4, 4)
    assert float(sample["r_warp_raw"].abs().max().item()) == 0.0
