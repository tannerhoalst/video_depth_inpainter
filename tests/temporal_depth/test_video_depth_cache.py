from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from PIL import Image

from temporal_depth import video_depth_anything as video_depth


def test_resume_checks_model_source_timing_shots_and_every_depth_file(tmp_path, monkeypatch):
    frames = []
    for index in range(3):
        path = tmp_path / f"{index:06d}.png"
        Image.new("RGB", (4, 3), (index, index, index)).save(path)
        frames.append(path)
    installation = {"sha256": "first-model"}
    monkeypatch.setattr(video_depth, "load_installation", lambda *_: dict(installation))
    calls = []

    def infer(paths, boundaries, fps, destination, **kwargs):
        calls.append((boundaries, fps))
        for index in range(len(paths)):
            np.save(destination / f"{index:06d}.npy", np.full((3, 4), index + 1, np.float32))
        return {"seconds": 1.0}

    monkeypatch.setattr(video_depth, "infer_metric_video_depth", infer)
    destination = tmp_path / "depth"

    def run(fps=24, boundaries=None):
        return video_depth.run_metric_video_depth(
            frames,
            boundaries or [0, 3],
            fps,
            destination,
            model_root=tmp_path,
            device=torch.device("cpu"),
            resume=True,
        )

    assert "resumed" not in run()
    assert run()["resumed"]
    assert len(calls) == 1
    (destination / "000001.npy").unlink()
    assert "resumed" not in run()
    (destination / "000001.npy").write_bytes(b"corrupted depth")
    assert "resumed" not in run()
    Image.new("RGB", (4, 3), (100, 100, 100)).save(frames[1])
    assert "resumed" not in run()
    installation["sha256"] = "second-model"
    assert "resumed" not in run()
    assert "resumed" not in run(fps=30)
    assert "resumed" not in run(fps=30, boundaries=[0, 1, 3])
    assert len(calls) == 7
    assert run(fps=30, boundaries=[0, 1, 3])["resumed"]
    manifest = json.loads((destination / "manifest.json").read_text())
    assert manifest["identity"]["shot_boundaries"] == [0, 1, 3]


def test_interrupted_depth_does_not_leave_a_completed_cache(tmp_path, monkeypatch):
    frame = tmp_path / "000000.png"
    Image.new("RGB", (4, 3)).save(frame)
    monkeypatch.setattr(video_depth, "load_installation", lambda *_: {})

    def fail(*args, **kwargs):
        raise RuntimeError("interrupted")

    monkeypatch.setattr(video_depth, "infer_metric_video_depth", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        video_depth.run_metric_video_depth(
            [frame],
            [0, 1],
            24,
            tmp_path / "depth",
            model_root=tmp_path,
            device=torch.device("cpu"),
            resume=True,
        )
    assert not (tmp_path / "depth/manifest.json").exists()
