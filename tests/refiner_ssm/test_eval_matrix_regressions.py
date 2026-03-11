# pyright: reportAttributeAccessIssue=false
import importlib.util
import json
from pathlib import Path
from types import ModuleType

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

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_script_module(rel_path: str, module_name: str) -> ModuleType:
    path = _REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to import module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_EVAL_SCRIPT = _load_script_module(
    "scripts/refiner_ssm/eval_ssm_refiner.py", "eval_ssm_refiner_script"
)
_BUILD_MANIFESTS = _load_script_module(
    "scripts/refiner_ssm/build_ssm_manifests.py", "build_ssm_manifests_script"
)
_BUILD_JOINT = _load_script_module(
    "scripts/refiner_ssm/build_joint_ssm_manifest.py", "build_joint_ssm_manifest_script"
)
_BENCHMARK_SCRIPT = _load_script_module(
    "scripts/refiner_ssm/benchmark_streaming.py", "benchmark_streaming_script"
)


def _write_minimal_sequence(
    root: Path,
    *,
    n_frames: int = 3,
    with_geometry: bool,
    with_k_poses: bool,
    with_precomputed_ssm: bool,
) -> SSMSequence:
    (root / "image").mkdir(parents=True, exist_ok=True)
    (root / "depthpro" / "invdepth").mkdir(parents=True, exist_ok=True)
    (root / "confidence" / "labels").mkdir(parents=True, exist_ok=True)
    (root / "confidence" / "meta").mkdir(parents=True, exist_ok=True)
    if with_precomputed_ssm:
        (root / "refiner_ssm").mkdir(parents=True, exist_ok=True)
    if with_geometry:
        (root / "geometry" / "masks").mkdir(parents=True, exist_ok=True)
        (root / "geometry" / "maps").mkdir(parents=True, exist_ok=True)

    for idx in range(n_frames):
        Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8)).save(root / "image" / f"{idx:06d}.png")
        invdepth = np.full((4, 4), 1.0 + 0.01 * idx, dtype=np.float32)
        np.save(root / "depthpro" / "invdepth" / f"mono_invdepth_{idx:06d}.npy", invdepth)
        np.save(
            root / "confidence" / "labels" / f"mono_c_depth_{idx:06d}.npy",
            np.ones((4, 4), dtype=np.float32),
        )
        np.save(
            root / "confidence" / "labels" / f"mono_c_covis_{idx:06d}.npy",
            np.ones((4, 4), dtype=np.float32),
        )
        np.save(
            root / "confidence" / "labels" / f"mono_c_covis_sharp_bi_{idx:06d}.npy",
            np.ones((4, 4), dtype=np.float32),
        )
        np.save(
            root / "confidence" / "labels" / f"mono_b_covis_{idx:06d}.npy",
            np.zeros((4, 4), dtype=np.float32),
        )
        np.save(
            root / "confidence" / "labels" / f"mono_e_u_{idx:06d}.npy",
            np.zeros((4, 4), dtype=np.float32),
        )
        np.save(
            root / "confidence" / "labels" / f"mono_z_u_risk_{idx:06d}.npy",
            np.zeros((4, 4), dtype=np.float32),
        )
        np.save(
            root / "confidence" / "labels" / f"mono_support_{idx:06d}.npy",
            np.ones((4, 4), dtype=np.float32),
        )
        np.save(
            root / "confidence" / "labels" / f"mono_r_temporal_{idx:06d}.npy",
            np.zeros((4, 4), dtype=np.float32),
        )
        np.save(
            root / "confidence" / "labels" / f"mono_r_temporal_max_{idx:06d}.npy",
            np.zeros((4, 4), dtype=np.float32),
        )
        np.save(
            root / "confidence" / "labels" / f"mono_warp_valid_prev_{idx:06d}.npy",
            np.ones((4, 4), dtype=np.float32),
        )
        np.save(
            root / "confidence" / "labels" / f"mono_warp_valid_next_{idx:06d}.npy",
            np.ones((4, 4), dtype=np.float32),
        )

        if with_precomputed_ssm:
            np.save(
                root / "refiner_ssm" / f"mono_r_warp_{idx:06d}.npy",
                np.zeros((4, 4), dtype=np.float32),
            )
            np.save(
                root / "refiner_ssm" / f"mono_r_warp_raw_{idx:06d}.npy",
                np.zeros((4, 4), dtype=np.float32),
            )
            np.save(
                root / "refiner_ssm" / f"mono_f_flicker_{idx:06d}.npy",
                np.zeros((4, 4), dtype=np.float32),
            )
            np.save(
                root / "refiner_ssm" / f"mono_m_dyn_{idx:06d}.npy",
                np.zeros((4, 4), dtype=np.float32),
            )
            np.save(
                root / "refiner_ssm" / f"mono_rho_pro_median_{idx:06d}.npy",
                np.zeros((4, 4), dtype=np.float32),
            )
        if with_geometry:
            np.save(
                root / "geometry" / "masks" / f"mono_m_covis_prev_{idx:06d}.npy",
                np.ones((4, 4), dtype=np.float32),
            )
            np.save(
                root / "geometry" / "masks" / f"mono_m_covis_next_{idx:06d}.npy",
                np.ones((4, 4), dtype=np.float32),
            )
            m_prev = np.zeros((4, 4, 3), dtype=np.float32)
            m_prev[..., 2] = 1.0
            np.save(root / "geometry" / "maps" / f"mono_M_prev_{idx:06d}.npy", m_prev)
            m_next = np.zeros((4, 4, 3), dtype=np.float32)
            m_next[..., 2] = 1.0
            np.save(root / "geometry" / "maps" / f"mono_M_next_{idx:06d}.npy", m_next)

    np.save(root / "confidence" / "meta" / "mono_u_scale.npy", np.array([1.0], dtype=np.float32))

    K_path = None
    poses_path = None
    if with_k_poses:
        K = np.array([[4.0, 0.0, 1.5], [0.0, 4.0, 1.5], [0.0, 0.0, 1.0]], dtype=np.float32)
        poses = np.repeat(np.eye(4, dtype=np.float32)[None], n_frames, axis=0)
        poses[:, 0, 3] = np.linspace(0.0, 0.02, n_frames, dtype=np.float32)
        K_path = root / "K.npy"
        poses_path = root / "poses.npy"
        np.save(K_path, K)
        np.save(poses_path, poses)

    return SSMSequence(
        name=root.name,
        rgb_dir=root / "image",
        depthpro_dir=root / "depthpro",
        confidence_dir=root / "confidence",
        dataset="tartanairv2",
        ssm_dir=(root / "refiner_ssm") if with_precomputed_ssm else None,
        geometry_dir=(root / "geometry") if with_geometry else None,
        K_path=K_path,
        poses_path=poses_path,
        prefix="mono",
    )


@pytest.mark.parametrize("streaming_mode", [False, True], ids=["clip", "streaming"])
@pytest.mark.parametrize("with_geometry", [False, True], ids=["no_geom", "geom"])
@pytest.mark.parametrize("with_k_poses", [False, True], ids=["no_kposes", "kposes"])
@pytest.mark.parametrize("use_precomputed_ssm", [True], ids=["precomputed"])
def test_eval_r_warp_policy_matrix_loads_samples(
    tmp_path: Path,
    streaming_mode: bool,
    with_geometry: bool,
    with_k_poses: bool,
    use_precomputed_ssm: bool,
) -> None:
    seq = _write_minimal_sequence(
        tmp_path,
        with_geometry=with_geometry,
        with_k_poses=with_k_poses,
        with_precomputed_ssm=use_precomputed_ssm,
    )
    compute_r_warp = _EVAL_SCRIPT._should_enable_r_warp(  # noqa: SLF001
        seq,
        use_precomputed_ssm=use_precomputed_ssm,
    )

    expected_compute_r_warp = True
    assert compute_r_warp is expected_compute_r_warp

    if streaming_mode:
        cfg = SSMStreamingDatasetConfig(
            window_len=2,
            stride=2,
            include_depth_gt=False,
            include_masks=with_geometry,
            compute_r_warp=compute_r_warp,
            compute_f_flicker=False,
            use_precomputed_ssm=use_precomputed_ssm,
        )
        dataset = SSMStreamingDataset(seq, cfg)
    else:
        cfg = SSMClipDatasetConfig(
            clip_len=3,
            stride=1,
            random_start=False,
            include_depth_gt=False,
            include_masks=with_geometry,
            compute_r_warp=compute_r_warp,
            compute_f_flicker=False,
            use_precomputed_ssm=use_precomputed_ssm,
        )
        dataset = SSMClipDataset(seq, cfg)

    sample = dataset[0]
    assert sample["rho_pro"].shape[0] >= 1
    assert "r_temporal" in sample
    assert "r_temporal_max" in sample


def test_eval_r_warp_policy_is_strict_for_incomplete_precompute_without_kposes(
    tmp_path: Path,
) -> None:
    seq = _write_minimal_sequence(
        tmp_path,
        with_geometry=False,
        with_k_poses=False,
        with_precomputed_ssm=True,
    )
    missing_idx = seq.ssm_dir / "mono_m_dyn_000001.npy"  # type: ignore[operator]
    missing_idx.unlink()

    compute_r_warp = _EVAL_SCRIPT._should_enable_r_warp(  # noqa: SLF001
        seq,
        use_precomputed_ssm=True,
    )
    assert compute_r_warp is True

    cfg = SSMClipDatasetConfig(
        clip_len=3,
        stride=1,
        random_start=False,
        include_depth_gt=False,
        include_masks=False,
        compute_r_warp=compute_r_warp,
        compute_f_flicker=False,
        use_precomputed_ssm=True,
    )
    with pytest.raises(FileNotFoundError, match="m_dyn coverage"):
        _ = SSMClipDataset(seq, cfg)[0]


def test_slice_sample_time_keeps_intrinsics_matrix_shape() -> None:
    sample = {
        "rho_pro": torch.zeros(3, 4, 4),
        "poses": torch.zeros(3, 4, 4),
        "K": torch.eye(3),
    }
    sliced = _EVAL_SCRIPT._slice_sample_time(sample, offset=1, total=3)  # noqa: SLF001
    assert tuple(sliced["rho_pro"].shape) == (2, 4, 4)
    assert tuple(sliced["poses"].shape) == (2, 4, 4)
    assert tuple(sliced["K"].shape) == (3, 3)


def test_eval_c_final_helper_applies_floor_and_squeezes_channel() -> None:
    batch = {
        "conf_depth": torch.full((1, 2, 1, 2, 2), 0.1, dtype=torch.float32),
        "conf_covis_sharp": torch.full((1, 2, 1, 2, 2), 0.2, dtype=torch.float32),
    }
    c_final = _EVAL_SCRIPT._compute_c_final_for_gating(batch, floor=0.3)  # noqa: SLF001
    assert tuple(c_final.shape) == (1, 2, 2, 2)
    torch.testing.assert_close(c_final, torch.full_like(c_final, 0.3), rtol=0.0, atol=0.0)


def test_benchmark_c_final_helper_applies_floor() -> None:
    batch = {
        "conf_depth": torch.full((1, 2, 2, 2), 0.1, dtype=torch.float32),
        "conf_covis_sharp": torch.full((1, 2, 2, 2), 0.2, dtype=torch.float32),
    }
    c_final = _BENCHMARK_SCRIPT._compute_c_final_for_gating(batch, floor=0.25)  # noqa: SLF001
    torch.testing.assert_close(c_final, torch.full_like(c_final, 0.25), rtol=0.0, atol=0.0)


def test_eval_c_final_helper_rejects_out_of_range_confidence() -> None:
    batch = {
        "conf_depth": torch.full((1, 2, 2, 2), 1.2, dtype=torch.float32),
        "conf_covis_sharp": torch.full((1, 2, 2, 2), 0.2, dtype=torch.float32),
    }
    with pytest.raises(ValueError, match="conf_depth must be in \\[0,1\\]"):
        _ = _EVAL_SCRIPT._compute_c_final_for_gating(batch, floor=0.0)  # noqa: SLF001


def test_benchmark_c_final_helper_rejects_out_of_range_confidence() -> None:
    batch = {
        "conf_depth": torch.full((1, 2, 2, 2), 0.2, dtype=torch.float32),
        "conf_covis_sharp": torch.full((1, 2, 2, 2), -0.1, dtype=torch.float32),
    }
    with pytest.raises(ValueError, match="conf_covis_sharp must be in \\[0,1\\]"):
        _ = _BENCHMARK_SCRIPT._compute_c_final_for_gating(batch, floor=0.0)  # noqa: SLF001


def test_legacy_hypersim_manifest_builder_is_disabled(tmp_path: Path) -> None:
    seq_dir = tmp_path / "seq0"
    (seq_dir / "image").mkdir(parents=True, exist_ok=True)
    with pytest.raises(SystemExit, match="deprecated and disabled"):
        _ = _BUILD_MANIFESTS._sequence_entry(seq_dir, include_incomplete=False)  # noqa: SLF001


def test_joint_manifest_builder_requires_depthpro_m_gt(tmp_path: Path) -> None:
    seq_dir = tmp_path / "seq0"
    (seq_dir / "image").mkdir(parents=True, exist_ok=True)
    (seq_dir / "depthpro").mkdir(parents=True, exist_ok=True)
    (seq_dir / "confidence").mkdir(parents=True, exist_ok=True)
    (seq_dir / "depth").mkdir(parents=True, exist_ok=True)
    (seq_dir / "geometry" / "masks").mkdir(parents=True, exist_ok=True)
    (seq_dir / "geometry" / "maps").mkdir(parents=True, exist_ok=True)
    np.save(seq_dir / "K.npy", np.eye(3, dtype=np.float32))
    np.save(seq_dir / "poses.npy", np.eye(4, dtype=np.float32)[None])

    entries, incomplete = _BUILD_JOINT._tartanair_entries(tmp_path)  # noqa: SLF001
    assert entries == []
    assert str(seq_dir) in incomplete
    assert "depthpro/m_gt/" in incomplete[str(seq_dir)]


def test_joint_manifest_builder_requires_complete_indexed_artifacts(tmp_path: Path) -> None:
    seq_dir = tmp_path / "seq0"
    (seq_dir / "image").mkdir(parents=True, exist_ok=True)
    (seq_dir / "depthpro" / "invdepth").mkdir(parents=True, exist_ok=True)
    (seq_dir / "depthpro" / "m_gt").mkdir(parents=True, exist_ok=True)
    (seq_dir / "confidence").mkdir(parents=True, exist_ok=True)
    (seq_dir / "confidence" / "pred").mkdir(parents=True, exist_ok=True)
    (seq_dir / "confidence" / "meta").mkdir(parents=True, exist_ok=True)
    (seq_dir / "depth").mkdir(parents=True, exist_ok=True)
    (seq_dir / "geometry" / "masks").mkdir(parents=True, exist_ok=True)
    (seq_dir / "geometry" / "maps").mkdir(parents=True, exist_ok=True)
    np.save(seq_dir / "K.npy", np.eye(3, dtype=np.float32))
    np.save(seq_dir / "poses.npy", np.repeat(np.eye(4, dtype=np.float32)[None], 2, axis=0))
    np.save(seq_dir / "confidence" / "meta" / "mono_u_scale.npy", np.array([1.0], dtype=np.float32))

    for idx in range(2):
        Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8)).save(
            seq_dir / "image" / f"{idx:06d}.png"
        )
        np.save(seq_dir / "depth" / f"{idx:06d}.npy", np.ones((4, 4), dtype=np.float32))
        np.save(
            seq_dir / "depthpro" / f"mono_g_invdepth_{idx:06d}.npy",
            np.ones((4, 4), dtype=np.float32),
        )
        np.save(
            seq_dir / "depthpro" / "invdepth" / f"mono_invdepth_{idx:06d}.npy",
            np.ones((4, 4), dtype=np.float32),
        )
        np.save(
            seq_dir / "confidence" / "pred" / f"mono_c_depth_{idx:06d}.npy",
            np.ones((4, 4), dtype=np.float32),
        )
        np.save(
            seq_dir / "confidence" / "pred" / f"mono_c_covis_{idx:06d}.npy",
            np.ones((4, 4), dtype=np.float32),
        )
        np.save(
            seq_dir / "confidence" / "pred" / f"mono_b_covis_{idx:06d}.npy",
            np.zeros((4, 4), dtype=np.float32),
        )
        np.save(
            seq_dir / "confidence" / "pred" / f"mono_c_covis_sharp_{idx:06d}.npy",
            np.ones((4, 4), dtype=np.float32),
        )
        np.save(
            seq_dir / "confidence" / "pred" / f"mono_e_u_{idx:06d}.npy",
            np.zeros((4, 4), dtype=np.float32),
        )
        np.save(
            seq_dir / "confidence" / "pred" / f"mono_r_warp_hat_{idx:06d}.npy",
            np.zeros((4, 4), dtype=np.float32),
        )
        np.save(
            seq_dir / "geometry" / "masks" / f"mono_m_covis_prev_{idx:06d}.npy",
            np.ones((4, 4), dtype=np.float32),
        )
        np.save(
            seq_dir / "geometry" / "masks" / f"mono_m_covis_next_{idx:06d}.npy",
            np.ones((4, 4), dtype=np.float32),
        )
        m_prev = np.zeros((4, 4, 3), dtype=np.float32)
        m_prev[..., 2] = 1.0
        np.save(seq_dir / "geometry" / "maps" / f"mono_M_prev_{idx:06d}.npy", m_prev)
        m_next = np.zeros((4, 4, 3), dtype=np.float32)
        m_next[..., 2] = 1.0
        np.save(seq_dir / "geometry" / "maps" / f"mono_M_next_{idx:06d}.npy", m_next)
    np.save(
        seq_dir / "depthpro" / "m_gt" / "mono_m_gt_000000.npy",
        np.ones((4, 4), dtype=np.float32),
    )

    entries, incomplete = _BUILD_JOINT._tartanair_entries(tmp_path)  # noqa: SLF001
    assert entries == []
    missing = incomplete[str(seq_dir)]
    assert any("depthpro/m_gt/ missing" in item for item in missing)


def test_joint_manifest_main_raises_when_split_references_missing_sequence(tmp_path: Path) -> None:
    split_json = tmp_path / "splits.json"
    split_json.write_text(json.dumps({"splits": {"train": ["missing_seq"]}}))

    args = ModuleType("args")
    args.out = tmp_path / "out_{split}.json"
    args.tartanair_root = tmp_path
    args.tartanair_split_json = split_json
    args.splits = "train"
    args.seed = 0
    _BUILD_JOINT.parse_args = lambda: args  # type: ignore[assignment]

    with pytest.raises(SystemExit, match="Split references sequences missing from prepared root"):
        _BUILD_JOINT.main()
