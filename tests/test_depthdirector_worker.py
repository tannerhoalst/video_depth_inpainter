from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
from inpainter.depthdirector import DepthDirectorConfig
from PIL import Image


def test_worker_padding_first_frame_policy_overlap_and_resumption(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[1] / "scripts/depthdirector_worker.py"
    spec = importlib.util.spec_from_file_location("depthdirector_worker_test", path)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    sequence = tmp_path / "sequence"
    for folder in (
        "image",
        "right_depth_condition",
        "source_depth_condition",
        "right_visibility",
        "metric_depth",
        "stereo_frames",
        "depthdirector",
    ):
        (sequence / folder).mkdir(parents=True)
    for index in range(8):
        rgb = np.full((32, 32, 3), index, dtype=np.uint8)
        for folder in (
            "image",
            "right_depth_condition",
            "source_depth_condition",
            "right_visibility",
        ):
            Image.fromarray(rgb).save(sequence / folder / f"{index:06d}.png")
        np.save(sequence / "metric_depth" / f"{index:06d}.npy", np.ones((32, 32), np.float32))
    calls = []

    def pipeline(**kwargs):
        calls.append(kwargs)
        assert kwargs["input_image"] is kwargs["concat_video"][0]
        assert kwargs["num_frames"] in (5, 9)
        assert len(kwargs["concat_video"]) == kwargs["num_frames"]
        assert kwargs["concat_video"][0] is kwargs["concat_video"][1]
        assert kwargs["warp_mask"][0].getpixel((0, 0)) == (255, 255, 255)
        assert kwargs["use_camera_encoder"]
        return [Image.fromarray(np.asarray(image) + 10) for image in kwargs["concat_video"]]

    monkeypatch.setattr(worker, "load_pipeline", lambda *args: (pipeline, {"test": 1}))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "test device")
    job = {
        "sequence": str(sequence),
        "config": DepthDirectorConfig(tmp_path).identity(),
        "size": [32, 32],
        "native_size": [32, 32],
        "device": "cpu",
        "windows": [[0, 5], [3, 8]],
        "identity_sha256": "inputs",
        "depth_dir": str(sequence / "metric_depth"),
        "depth_pattern": "{index:06d}.npy",
    }
    job_path = tmp_path / "job.json"
    job_path.write_text(json.dumps(job))
    monkeypatch.setattr(sys, "argv", [str(path), str(job_path)])
    worker.main()
    assert len(calls) == 2
    for index in range(8):
        with Image.open(sequence / "stereo_frames" / f"{index:06d}.png") as image:
            result = np.asarray(image)
        assert (result[:, :32] == index).all()
        assert (result[:, 32:] == index + 10).all()
    worker.main()
    assert len(calls) == 2
    # A short tail is padded for the temporal VAE, then trimmed before export.
    job["windows"] = [[0, 3]]
    job["identity_sha256"] = "short-tail"
    job_path.write_text(json.dumps(job))
    worker.main()
    assert len(calls) == 3
    assert calls[-1]["concat_video"][-1].getpixel((0, 0)) == (2, 2, 2)
    manifest = json.loads(
        (sequence / "depthdirector/window_000000_000003/complete.json").read_text()
    )
    assert len(manifest["frames"]) == 3
