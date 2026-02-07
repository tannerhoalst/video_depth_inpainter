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


def _base_cfg(tmp_path: Path) -> ConfidenceDatasetConfig:
    rgb_dir = tmp_path / "image"
    depthpro_dir = tmp_path / "depthpro"
    labels_dir = tmp_path / "confidence" / "labels"
    _write_rgb_triplet(rgb_dir)
    (depthpro_dir / "invdepth").mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(3):
        np.save(
            depthpro_dir / "invdepth" / f"mono_invdepth_{idx:06d}.npy",
            np.ones((4, 4), dtype=np.float32),
        )
    return ConfidenceDatasetConfig(
        rgb_dir=rgb_dir,
        depthpro_dir=depthpro_dir,
        labels_dir=labels_dir,
        baseline=0.25,
        intrinsics=(4.0, 4.0, 1.5, 1.5),
        delta_u_tol=1.5,
        u_scale_value=1.0,
        prefix="mono",
    )


def test_confidence_dataset_invdepth_dir_is_strict_when_explicit(tmp_path: Path) -> None:
    cfg = _base_cfg(tmp_path)
    explicit = tmp_path / "custom_invdepth"
    explicit.mkdir(parents=True, exist_ok=True)
    cfg.invdepth_dir = explicit
    ds = ConfidenceDataset(cfg)
    with pytest.raises(FileNotFoundError, match=str(explicit)):
        _ = ds._load_invdepth(1)  # noqa: SLF001


def test_confidence_dataset_sigma_rho_path_missing_raises_even_with_delta_u_tol(
    tmp_path: Path,
) -> None:
    cfg = _base_cfg(tmp_path)
    cfg.sigma_rho_path = tmp_path / "missing_sigma_rho.npy"
    with pytest.raises(FileNotFoundError, match="sigma_rho_path not found"):
        _ = ConfidenceDataset(cfg)


def test_confidence_dataset_sigma_rho_meta_no_longer_used(tmp_path: Path) -> None:
    cfg = _base_cfg(tmp_path)
    cfg.delta_u_tol = None
    meta_dir = cfg.labels_dir.parent / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    np.save(meta_dir / "mono_sigma_rho.npy", np.array([0.1], dtype=np.float32))
    with pytest.raises(FileNotFoundError, match="provide sigma_rho_path or delta_u_tol"):
        _ = ConfidenceDataset(cfg)


def test_confidence_dataset_u_scale_path_missing_raises_even_if_meta_exists(tmp_path: Path) -> None:
    cfg = _base_cfg(tmp_path)
    meta_dir = cfg.labels_dir.parent / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    np.save(meta_dir / "mono_u_scale.npy", np.array([2.0], dtype=np.float32))
    cfg.u_scale_value = None
    cfg.u_scale_path = tmp_path / "missing_u_scale.npy"
    with pytest.raises(FileNotFoundError, match="u_scale_path not found"):
        _ = ConfidenceDataset(cfg)


def test_precompute_predictions_calibration_path_is_strict(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Calibration file not found"):
        _PRECOMPUTE_PRED._load_calibration(tmp_path / "missing_calibration.json", 1e-3)  # noqa: SLF001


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
