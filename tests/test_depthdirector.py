from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from inpainter import InpaintMaskConfig
from inpainter import depthdirector as backend
from PIL import Image


def test_depth_encoding_matches_official_equation_and_hole_palette():
    from matplotlib import colormaps

    depth = np.array([[0, 1, 3], [10, np.nan, np.inf]], dtype=np.float32)
    actual = backend.depth_condition(depth, 1, 10)
    indices = np.array([[0, 43, 135], [255, 0, 0]], dtype=np.uint8)
    # Pin the mathematical convention independently, including the +0.5 offset.
    indices[0, 1] = int(np.log(1.5) / np.log(10.5) * 255)
    indices[0, 2] = int(np.log(3.5) / np.log(10.5) * 255)
    expected = (colormaps["Spectral_r"](indices)[..., :3][..., ::-1] * 255).astype(np.uint8)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("length", [1, 4, 5, 25, 81, 82, 124, 250])
def test_windows_cover_all_frames_and_do_not_cross_cuts(length):
    boundaries = [0, length, length + 13]
    windows = backend.frame_windows(boundaries, 81, 20)
    covered = set()
    for start, stop in windows:
        assert stop - start <= 81
        assert stop <= length or start >= length
        covered.update(range(start, stop))
    assert covered == set(range(length + 13))


@pytest.mark.parametrize(
    "settings",
    [
        {"width": 500},
        {"window_size": 80},
        {"window_size": 85},
        {"overlap": 81},
        {"steps": 0},
        {"seed": -1},
        {"prompt": " "},
    ],
)
def test_invalid_settings_rejected(settings):
    with pytest.raises(ValueError):
        backend.DepthDirectorConfig(model_root=Path("/models"), **settings)


def test_conditioning_geometry_mask_polarity_source_preservation_and_cache(tmp_path, monkeypatch):
    sequence = tmp_path / "sequence"
    (sequence / "image").mkdir(parents=True)
    depth_dir = tmp_path / "depth"
    depth_dir.mkdir()
    rgb = np.full((8, 12, 3), [60, 110, 150], dtype=np.uint8)
    for index in range(5):
        Image.fromarray(rgb).save(sequence / "image" / f"{index:06d}.png")
        np.save(depth_dir / f"{index:06d}.npy", np.full((8, 12), 2, dtype=np.float32))
    k = np.array([[20, 0, 5.5], [0, 20, 3.5], [0, 0, 1]], dtype=np.float32)
    np.save(sequence / "K.npy", np.repeat(k[None], 5, axis=0))
    monkeypatch.setattr(backend, "load_installation", lambda *a, **kw: {"test": True})
    calls = []

    def worker(command, **kwargs):
        job = json.loads(Path(command[-1]).read_text())
        assert job["windows"] == [[0, 5]]
        assert kwargs["env"]["HF_HUB_OFFLINE"] == "1"
        assert job["config"]["model_root"] == str(tmp_path / "model")
        calls.append(job)
        for index in range(5):
            Image.fromarray(np.concatenate((rgb, rgb + 10), axis=1)).save(
                sequence / "stereo_frames" / f"{index:06d}.png"
            )
        (sequence / "depthdirector/worker_report.json").write_text("{}")

    monkeypatch.setattr(backend.subprocess, "run", worker)
    config = backend.DepthDirectorConfig(model_root=tmp_path / "model", width=128)
    kwargs = dict(
        baseline_m=0.1,
        maximum_angle_deg=30,
        mask_config=InpaintMaskConfig(),
        device=torch.device("cpu"),
        fps=24,
        resume=True,
    )
    stereo, report = backend.render_and_complete(
        sequence, depth_dir, "{index:06d}.npy", [0, 5], config, **kwargs
    )
    assert report["shot_baselines"][0]["selected_baseline_m"] == 0.1
    target_depth = np.load(sequence / "right_depth/000000.npy")
    with Image.open(sequence / "right_visibility/000000.png") as image:
        visible = np.asarray(image) > 0
    np.testing.assert_array_equal(visible, target_depth > 0)
    assert visible[:, :-1].all() and not visible[:, -1].any()
    with Image.open(sequence / "inpaint_mask/000000.png") as image:
        assert (np.asarray(image)[:, -1] == 255).all()
    with Image.open(stereo / "000000.png") as image:
        np.testing.assert_array_equal(np.asarray(image)[:, :12], rgb)
    backend.render_and_complete(sequence, depth_dir, "{index:06d}.npy", [0, 5], config, **kwargs)
    assert len(calls) == 1
    (stereo / "000000.png").write_bytes(b"interrupted frame")
    backend.render_and_complete(sequence, depth_dir, "{index:06d}.npy", [0, 5], config, **kwargs)
    assert len(calls) == 2
    np.save(depth_dir / "000000.npy", np.ones((8, 12), dtype=np.float32))
    with pytest.raises(ValueError, match="inputs/settings changed"):
        backend.render_and_complete(
            sequence, depth_dir, "{index:06d}.npy", [0, 5], config, **kwargs
        )
