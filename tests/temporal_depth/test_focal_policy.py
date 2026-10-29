from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import torch
from PIL import Image


def _load_precompute_module() -> ModuleType:
    path = (
        Path(__file__).resolve().parents[2]
        / "scripts"
        / "temporal_depth"
        / "precompute_depthpro.py"
    )
    spec = importlib.util.spec_from_file_location("precompute_depthpro_focal_policy", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


precompute_depthpro = _load_precompute_module()


def test_focal_calibration_samples_span_the_recording() -> None:
    indices = precompute_depthpro._calibration_frame_indices(1_001, 32)  # noqa: SLF001

    assert len(indices) == 32
    assert indices[0] == 0
    assert indices[-1] == 1_000
    assert np.all(np.diff(indices) > 0)


def test_recording_median_focal_is_constant_and_geometric() -> None:
    locked, segments = precompute_depthpro._compute_focal_lock(  # noqa: SLF001
        np.asarray([1_000.0, 2_000.0], dtype=np.float32),
        width=2_000,
        mode="median",
        zoom_window=1,
        zoom_threshold_log=0.0,
        zoom_min_run=1,
        clip_min_ratio=0.25,
        clip_max_ratio=2.0,
    )

    np.testing.assert_allclose(locked, np.sqrt(2_000_000.0), rtol=1e-6)
    assert np.array_equal(segments, np.zeros(2, dtype=np.int32))


def test_focal_only_calibrates_samples_without_a_full_depth_pass(tmp_path: Path) -> None:
    frames = []
    for index in range(5):
        path = tmp_path / f"{index}.png"
        Image.new("RGB", (8, 6), (index, index, index)).save(path)
        frames.append(path)

    class FocalModel:
        calls = 0

        def infer(self, image, f_px):
            assert f_px is None
            self.calls += 1
            return {"focallength_px": torch.tensor(4.0 * self.calls)}

    model = FocalModel()
    output = tmp_path / "calibration"
    precompute_depthpro.save_recording_focal(
        frames,
        output,
        prefix="mono",
        model=model,
        autocast_dtype=torch.float32,
        device=torch.device("cpu"),
        maximum_samples=2,
        focal_clip_min_ratio=0.25,
        focal_clip_max_ratio=3.0,
    )
    assert model.calls == 2
    np.testing.assert_allclose(
        np.load(output / "mono_focal_locked_px_series.npy"), np.full(5, np.sqrt(32.0))
    )
    metadata = json.loads((output / "mono_focal_calibration.json").read_text())
    assert metadata["sample_frame_indices"] == [0, 4]
    assert len(list(output.iterdir())) == 2


def test_dataset_depth_pass_uses_only_the_precalibrated_focal(tmp_path: Path) -> None:
    rgb_dir = tmp_path / "rgb"
    rgb_dir.mkdir()
    for index in range(2):
        Image.new("RGB", (8, 6), color=(index, index, index)).save(rgb_dir / f"{index}.png")

    class FakeDepthPro:
        def __init__(self) -> None:
            self.calls: list[float | None] = []
            self.calibration_focals = iter((4.0, 8.0))

        def infer(self, image: torch.Tensor, f_px: float | None) -> dict[str, torch.Tensor]:
            self.calls.append(f_px)
            focal = next(self.calibration_focals) if f_px is None else f_px
            return {
                "depth": torch.ones(image.shape[-2:], dtype=torch.float32),
                "focallength_px": torch.tensor(focal, dtype=torch.float32),
            }

    model = FakeDepthPro()

    class ProgressRecorder:
        def __init__(self) -> None:
            self.total = 0
            self.description = ""
            self.updates = 0
            self.closed = False

        def reset(self, *, total: int) -> None:
            self.total = total
            self.updates = 0

        def set_description_str(self, description: str) -> None:
            self.description = description

        def set_postfix_str(self, _: str, *, refresh: bool) -> None:
            assert not refresh

        def refresh(self) -> None:
            return

        def update(self, count: int = 1) -> None:
            self.updates += count

        def close(self) -> None:
            self.closed = True

    focal_progress = ProgressRecorder()
    depth_progress = ProgressRecorder()
    report = precompute_depthpro.process_dataset_dir(
        rgb_dir,
        tmp_path / "depth",
        None,
        prefix="mono",
        save_invdepth=False,
        gt_scale=1.0,
        output_format="npy",
        model=model,
        autocast_dtype=torch.float32,
        device=torch.device("cpu"),
        f_px=None,
        auto_focal=True,
        focal_lock_mode="median",
        focal_clip_min_ratio=0.25,
        focal_clip_max_ratio=3.0,
        focal_calibration_samples=2,
        focal_progress=focal_progress,
        progress=depth_progress,
        progress_label="test sequence",
    )

    locked = np.sqrt(32.0)
    assert model.calls[:2] == [None, None]
    np.testing.assert_allclose(model.calls[2:], [locked, locked], rtol=1e-6)
    np.testing.assert_allclose(
        np.load(tmp_path / "depth" / "mono_focal_px_series.npy"),
        [locked, locked],
        rtol=1e-6,
    )
    assert (focal_progress.description, focal_progress.updates, focal_progress.total) == (
        "Focal calibration",
        2,
        2,
    )
    assert focal_progress.closed
    assert (depth_progress.description, depth_progress.updates, depth_progress.total) == (
        "Depth estimation",
        2,
        2,
    )
    assert report is not None
    assert report["schema_version"] == "depth-pro-sequential-pass-v1"
    assert report["frame_count"] == 2
