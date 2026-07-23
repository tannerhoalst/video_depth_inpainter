from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from confidence.dataset_confidence import ConfidenceDataset, ConfidenceDatasetConfig
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_script_module(rel_path: str, module_name: str) -> ModuleType:
    path = _REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to import module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


_PRECOMPUTE_PRED = _load_script_module(
    "scripts/confidence/precompute_confidence_predictions.py",
    "precompute_confidence_predictions_script",
)
_CONF_SWEEP = _load_script_module(
    "scripts/confidence/run_confidence_sweep.py",
    "run_confidence_sweep_script",
)


def _write_rgb_triplet(rgb_dir: Path) -> None:
    rgb_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(3):
        Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8)).save(rgb_dir / f"{idx:06d}.png")


def _write_required_label_tree(
    prefix: str,
    labels_dir: Path,
    mc_dir: Path,
    maps_dir: Path,
    mgt_dir: Path,
) -> None:
    labels_dir.mkdir(parents=True, exist_ok=True)
    mc_dir.mkdir(parents=True, exist_ok=True)
    maps_dir.mkdir(parents=True, exist_ok=True)
    mgt_dir.mkdir(parents=True, exist_ok=True)
    zeros = np.zeros((4, 4), dtype=np.float32)
    ones = np.ones((4, 4), dtype=np.float32)
    for idx in range(3):
        np.save(labels_dir / f"{prefix}_c_covis_prev_{idx:06d}.npy", zeros)
        np.save(labels_dir / f"{prefix}_c_covis_next_{idx:06d}.npy", zeros)
        np.save(labels_dir / f"{prefix}_covis_boundary_{idx:06d}.npy", zeros)
        np.save(labels_dir / f"{prefix}_covis_dist_{idx:06d}.npy", zeros)
        np.save(labels_dir / f"{prefix}_e_u_{idx:06d}.npy", zeros)
        np.save(labels_dir / f"{prefix}_y_u_{idx:06d}.npy", zeros)
        np.save(labels_dir / f"{prefix}_e_rel_{idx:06d}.npy", zeros)
        np.save(labels_dir / f"{prefix}_y_m_{idx:06d}.npy", zeros)
        np.save(labels_dir / f"{prefix}_m_eu_{idx:06d}.npy", ones)
        np.save(labels_dir / f"{prefix}_valid_prev_{idx:06d}.npy", ones)
        np.save(labels_dir / f"{prefix}_valid_next_{idx:06d}.npy", ones)
        np.save(labels_dir / f"{prefix}_valid_temporal_{idx:06d}.npy", ones)

        np.save(mc_dir / f"{prefix}_rho_resid_prev_filled_{idx:06d}.npy", zeros)
        np.save(mc_dir / f"{prefix}_rho_resid_next_filled_{idx:06d}.npy", zeros)
        np.save(mc_dir / f"{prefix}_mc_valid_prev_{idx:06d}.npy", ones)
        np.save(mc_dir / f"{prefix}_mc_valid_next_{idx:06d}.npy", ones)

        m_map = np.zeros((4, 4, 3), dtype=np.float32)
        m_map[..., 2] = 1.0
        np.save(maps_dir / f"{prefix}_M_prev_{idx:06d}.npy", m_map)
        np.save(maps_dir / f"{prefix}_M_next_{idx:06d}.npy", m_map)
        np.save(mgt_dir / f"{prefix}_m_gt_{idx:06d}.npy", ones)


def _base_cfg(tmp_path: Path) -> ConfidenceDatasetConfig:
    prefix = "mono"
    rgb_dir = tmp_path / "image"
    depthpro_dir = tmp_path / "depthpro"
    labels_dir = tmp_path / "confidence" / "labels"
    mc_dir = tmp_path / "confidence" / "mc"
    maps_dir = tmp_path / "geometry" / "maps"
    mgt_dir = depthpro_dir / "m_gt"
    _write_rgb_triplet(rgb_dir)
    (depthpro_dir / "invdepth").mkdir(parents=True, exist_ok=True)
    for idx in range(3):
        np.save(
            depthpro_dir / "invdepth" / f"{prefix}_invdepth_{idx:06d}.npy",
            np.ones((4, 4), dtype=np.float32),
        )
        np.save(
            depthpro_dir / f"{prefix}_g_invdepth_{idx:06d}.npy",
            np.ones((4, 4), dtype=np.float32),
        )
    _write_required_label_tree(prefix, labels_dir, mc_dir, maps_dir, mgt_dir)
    return ConfidenceDatasetConfig(
        rgb_dir=rgb_dir,
        depthpro_dir=depthpro_dir,
        labels_dir=labels_dir,
        mgt_dir=mgt_dir,
        mc_dir=mc_dir,
        mprev_dir=maps_dir,
        mnext_dir=maps_dir,
        prefix=prefix,
    )


def test_confidence_dataset_invdepth_dir_is_strict_when_explicit(tmp_path: Path) -> None:
    cfg = _base_cfg(tmp_path)
    explicit = tmp_path / "custom_invdepth"
    explicit.mkdir(parents=True, exist_ok=True)
    cfg.invdepth_dir = explicit
    ds = ConfidenceDataset(cfg)
    with pytest.raises(FileNotFoundError, match=str(explicit)):
        _ = ds._load_invdepth(1)  # noqa: SLF001


def test_confidence_dataset_requires_mgt_dir(tmp_path: Path) -> None:
    cfg = _base_cfg(tmp_path)
    cfg.mgt_dir = None
    with pytest.raises(ValueError, match="mgt_dir is required"):
        _ = ConfidenceDataset(cfg)


def test_confidence_dataset_requires_mc_dir(tmp_path: Path) -> None:
    cfg = _base_cfg(tmp_path)
    cfg.mc_dir = None
    with pytest.raises(ValueError, match="mc_dir is required"):
        _ = ConfidenceDataset(cfg)


def test_confidence_dataset_requires_motion_map_dirs(tmp_path: Path) -> None:
    cfg = _base_cfg(tmp_path)
    cfg.mprev_dir = tmp_path / "missing_maps"
    with pytest.raises(FileNotFoundError, match="mprev_dir not found"):
        _ = ConfidenceDataset(cfg)


def test_confidence_dataset_prefers_canonical_geometry_pairs_over_dense_maps(
    tmp_path: Path,
) -> None:
    cfg = _base_cfg(tmp_path)
    dataset = ConfidenceDataset(cfg)
    expected = np.zeros((4, 4, 3), dtype=np.float32)
    expected[..., 0] = 2.0
    expected[..., 2] = 1.0

    class _Evidence:
        motion_map = expected

    class _Geometry:
        @staticmethod
        def previous(index: int) -> _Evidence:
            assert index == 1
            return _Evidence()

    dataset.geometry_accessor = _Geometry()  # type: ignore[assignment]

    loaded = dataset._load_motion_map(prev=True, idx=1, shape=(4, 4))  # noqa: SLF001

    assert np.array_equal(loaded.numpy(), expected)


def test_precompute_predictions_calibration_path_is_strict(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Calibration file not found"):
        _PRECOMPUTE_PRED._load_calibration(tmp_path / "missing_calibration.json")  # noqa: SLF001


def test_run_confidence_sweep_link_is_symlink_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "src.txt"
    dst = tmp_path / "dst.txt"
    src.write_text("x")

    def _fail_symlink(self: Path, target: Path) -> None:  # noqa: ARG001
        raise OSError("no symlink support")

    monkeypatch.setattr(Path, "symlink_to", _fail_symlink)
    with pytest.raises(RuntimeError, match="Failed to symlink"):
        _CONF_SWEEP._link_strict(dst, src)  # noqa: SLF001
