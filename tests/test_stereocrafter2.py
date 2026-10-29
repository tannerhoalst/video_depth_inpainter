from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from inpainter import stereocrafter2 as backend
from inpainter.stereocrafter2 import StereoCrafter2Config, file_sha256, windows_for_shots
from PIL import Image


@pytest.mark.parametrize(
    "options",
    [
        {"width": 900},
        {"window_size": 80},
        {"window_size": 85},
        {"overlap": 81},
        {"steps": 0},
        {"seed": -1},
        {"memory_mode": "unknown"},
    ],
)
def test_invalid_model_settings(tmp_path, options):
    with pytest.raises(ValueError):
        StereoCrafter2Config(tmp_path, **options)


def test_windows_cover_every_frame_without_crossing_cuts():
    boundaries = [0, 3, 127, 136]
    windows = windows_for_shots(boundaries, 81, 20)
    covered = set()
    for start, stop in windows:
        assert stop > start
        assert stop - start <= 81
        assert not any(start < cut < stop for cut in boundaries)
        covered.update(range(start, stop))
    assert covered == set(range(136))
    with pytest.raises(ValueError):
        windows_for_shots([0, 3, 3], 81, 20)


@pytest.mark.parametrize("repair", [False, True])
def test_adapter_retains_inputs_and_rejects_stale_or_damaged_results(tmp_path, monkeypatch, repair):
    sequence = tmp_path / "sequence"
    for folder in ("image", "warped_right", "inpaint_mask"):
        (sequence / folder).mkdir(parents=True)
        for index in range(3):
            Image.new("RGB", (224, 128), (index + 10, 20, 30)).save(
                sequence / folder / f"{index:06d}.png"
            )
    for index in range(3):
        mask = np.zeros((128, 224), np.uint8)
        mask[30:35, 40:45] = 255
        mask[:, 200:] = 255
        Image.fromarray(mask).save(sequence / "inpaint_mask" / f"{index:06d}.png")
        rgb = np.full((128, 224, 3), 96, np.uint8)
        rgb[mask > 0] = 0
        Image.fromarray(rgb).save(sequence / "warped_right" / f"{index:06d}.png")
    installation = {"license": "research only", "test": True}
    monkeypatch.setattr(backend, "load_installation", lambda *a, **kw: installation)
    calls = []

    def execute(command, **kwargs):
        job = json.loads(Path(command[-1]).read_text())
        calls.append(job)
        assert kwargs["env"]["HF_HUB_OFFLINE"] == "1"
        assert job["windows"] == [[0, 3]]
        assert job["size"] == [224, 128]
        if repair:
            prepared = job["conditioning"]
            assert prepared["repaired_pixels_per_frame"] == [25, 25, 25]
            with Image.open(sequence / prepared["rgb_folder"] / "000000.png") as image:
                assert (np.asarray(image)[30:35, 40:45] > 90).all()
            with Image.open(sequence / prepared["mask_folder"] / "000000.png") as image:
                mask = np.asarray(image)
            assert not mask[30:35, 40:45].any()
            assert (mask[:, 200:] == 255).all()
        else:
            assert job["conditioning"] is None
        for index in range(3):
            Image.new("RGB", (448, 128), (60, 70, 80)).save(
                sequence / "stereo_frames" / f"{index:06d}.png"
            )
        (sequence / "stereocrafter2/worker_report.json").write_text("{}")

    monkeypatch.setattr(backend.subprocess, "run", execute)
    config = StereoCrafter2Config(tmp_path / "models", repair_small_holes=repair)
    before = {str(p): file_sha256(p) for p in sequence.rglob("*.png")}
    stereo, report = backend.run_inpainting(sequence, config, [0, 3], fps=24)
    assert report["fps"] == 24
    assert report["frame_count"] == 3
    assert report["right_composition_mode"] == "generated-full"
    assert all(file_sha256(Path(p)) == digest for p, digest in before.items())
    _, resumed = backend.run_inpainting(sequence, config, [0, 3], fps=24)
    assert resumed["resumed"] and len(calls) == 1
    (stereo / "000000.png").write_bytes(b"interrupted output")
    backend.run_inpainting(sequence, config, [0, 3], fps=24)
    assert len(calls) == 2
    Image.new("RGB", (224, 128), "black").save(sequence / "inpaint_mask/000000.png")
    with pytest.raises(ValueError, match="inputs/settings changed"):
        backend.run_inpainting(sequence, config, [0, 3], fps=24)


@pytest.mark.parametrize("prepared", [False, True])
def test_worker_source_context_padding_exact_left_and_independent_caches(
    tmp_path, monkeypatch, prepared
):
    path = Path(__file__).resolve().parents[1] / "scripts/stereocrafter2_worker.py"
    spec = importlib.util.spec_from_file_location("stereocrafter2_worker_test", path)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    sequence = tmp_path / "sequence"
    for folder in ("image", "warped_right", "inpaint_mask", "stereo_frames", "stereocrafter2"):
        (sequence / folder).mkdir(parents=True)
    if prepared:
        for folder in ("conditioning_rgb", "conditioning_mask"):
            (sequence / "stereocrafter2" / folder).mkdir()
    for index in range(11):
        for folder, value in (("image", index), ("warped_right", 40 + index)):
            Image.fromarray(np.full((32, 32, 3), value, np.uint8)).save(
                sequence / folder / f"{index:06d}.png"
            )
        mask = np.zeros((32, 32), np.uint8)
        mask[:, :8] = 255
        Image.fromarray(mask).save(sequence / "inpaint_mask" / f"{index:06d}.png")
        if prepared:
            Image.fromarray(np.full((32, 32, 3), 90 + index, np.uint8)).save(
                sequence / "stereocrafter2/conditioning_rgb" / f"{index:06d}.png"
            )
            Image.fromarray(mask).save(
                sequence / "stereocrafter2/conditioning_mask" / f"{index:06d}.png"
            )
    calls = []

    def infer(*args):
        cond, mask = args[4:6]
        calls.append((cond.clone(), mask.clone()))
        return torch.full_like(cond, min(len(calls), 4) / 5)

    monkeypatch.setattr(worker, "load_models", lambda *args: (None,) * 4)
    monkeypatch.setattr(worker, "infer_window", infer)
    for name in ("reset_peak_memory_stats", "max_memory_allocated", "max_memory_reserved"):
        monkeypatch.setattr(torch.cuda, name, lambda *args: 0)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *args: "test device")
    job = {
        "sequence": str(sequence),
        "config": StereoCrafter2Config(tmp_path, window_size=5, overlap=2).identity(),
        "size": [32, 32],
        "native_size": [32, 32],
        "device": "cpu",
        "windows": [[0, 5], [3, 8], [8, 11]],
        "identity_sha256": "fixture",
    }
    if prepared:
        job["conditioning"] = {
            "rgb_folder": "stereocrafter2/conditioning_rgb",
            "mask_folder": "stereocrafter2/conditioning_mask",
        }
    job_path = tmp_path / "job.json"
    job_path.write_text(json.dumps(job))
    monkeypatch.setattr(sys, "argv", [str(path), str(job_path)])
    worker.main()
    assert len(calls) == 3
    # White masks become neutral gray, while trusted RGB remains unchanged.
    assert torch.all(calls[0][0][..., :8] == 0.5)
    warp_base = 90 if prepared else 40
    assert calls[0][0][0, 0, 0, 0, 16].item() == pytest.approx(warp_base / 255)
    # Shared frames have identical source conditioning in both windows; generated
    # frames must never replace the original warped RGB or neutral masked holes.
    assert torch.equal(calls[1][0][:, :, :2], calls[0][0][:, :, 3:5])
    assert torch.all(calls[1][0][..., :8] == 0.5)
    assert torch.all(calls[1][1][..., :8] == 1)
    assert torch.all(calls[1][1][..., 8:] == 0)
    assert calls[1][0][0, 0, 2, 0, 16].item() == pytest.approx((warp_base + 5) / 255)
    # Neutral masked RGB also keeps VACE's normalized reactive branch zero.
    for cond, mask in calls:
        assert torch.count_nonzero((cond * 2 - 1) * mask).item() == 0
    # A cut resets conditioning; short clips repeat the final input to 4*k+1.
    tail = calls[2][0]
    assert tail.shape[2] == 5
    assert torch.equal(tail[:, :, 2], tail[:, :, 3])
    assert torch.equal(tail[:, :, 2], tail[:, :, 4])
    assert tail[0, 0, 0, 0, 16].item() == pytest.approx((warp_base + 8) / 255)
    assert len(list((sequence / "stereo_frames").glob("*.png"))) == 11
    for index in range(11):
        with Image.open(sequence / "stereo_frames" / f"{index:06d}.png") as image:
            rgb = np.asarray(image)
        assert (rgb[:, :32] == index).all()
        assert (rgb[:, 32:] == (51 if index < 5 else 102 if index < 8 else 153)).all()
    worker.main()
    assert len(calls) == 3
    # Generated frames are no longer inputs to later windows. An updated earlier
    # prediction must not invalidate independently cached later windows.
    directory = sequence / "stereocrafter2/window_000000_000005"
    changed = directory / "000003.png"
    Image.new("RGB", (32, 32), (204, 204, 204)).save(changed)
    manifest_path = directory / "complete.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["frames"][changed.name] = file_sha256(changed)
    manifest_path.write_text(json.dumps(manifest))
    worker.main()
    assert len(calls) == 3
    # A damaged cached window is repaired using the same original conditioning.
    (sequence / "stereocrafter2/window_000003_000008/000005.png").write_bytes(b"damaged")
    worker.main()
    assert len(calls) == 4
    assert torch.equal(calls[-1][0], calls[1][0])
    assert torch.equal(calls[-1][1], calls[1][1])
