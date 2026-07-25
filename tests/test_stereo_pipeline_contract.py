from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import torch
from PIL import Image


def _load_pipeline_module() -> ModuleType:
    path = Path(__file__).resolve().parents[1] / "scripts" / "run_stereo_pipeline.py"
    spec = importlib.util.spec_from_file_location("run_stereo_pipeline_contract", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


run_stereo_pipeline = _load_pipeline_module()


def test_sbs_frame_packing_is_left_then_right(tmp_path: Path) -> None:
    left = torch.zeros((1, 1, 3, 2, 3))
    right = torch.ones_like(left)

    run_stereo_pipeline._save_sbs(left, right, tmp_path, 0)  # noqa: SLF001

    with Image.open(tmp_path / "000000.png") as image:
        packed = np.asarray(image)
    assert packed.shape == (2, 6, 3)
    assert np.all(packed[:, :3] == 0)
    assert np.all(packed[:, 3:] == 255)


def test_optional_right_output_crops_the_right_half(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []

    def capture(*args: object, **kwargs: object) -> None:
        calls.append({"args": args, **kwargs})

    monkeypatch.setattr(run_stereo_pipeline, "_encode_video", capture)
    metadata = run_stereo_pipeline.VideoMetadata(12, 8, 30.0, "30/1")
    run_stereo_pipeline._encode_outputs(  # noqa: SLF001
        tmp_path / "frames",
        tmp_path / "source.mp4",
        tmp_path / "stereo.mkv",
        tmp_path / "right.mkv",
        metadata,
        Path("/usr/bin/ffmpeg"),
    )

    assert len(calls) == 2
    assert calls[0]["stereo_mode"] == "left_right"
    assert calls[1]["video_filter"] == "crop=iw/2:ih:iw/2:0"
    assert calls[1]["stereo_mode"] == "mono"


def test_release_config_rejects_out_of_scope_projection(tmp_path: Path) -> None:
    config = tmp_path / "release.yaml"
    config.write_text(
        "\n".join(
            (
                "temporal_depth_checkpoint: stabilizer.pt",
                f"temporal_depth_checkpoint_sha256: {'0' * 64}",
                "inpainter_checkpoint: m2svid.pt",
                "open_clip_checkpoint: open_clip.bin",
                "projection: spherical",
            )
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Unknown release config keys"):
        run_stereo_pipeline.ReleaseConfig.load(config)
