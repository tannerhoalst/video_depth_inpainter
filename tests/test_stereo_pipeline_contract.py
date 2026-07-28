from __future__ import annotations

import importlib.util
import json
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


def _write_release_config(path: Path, *extra: str) -> None:
    path.write_text(
        "\n".join(
            (
                "inpainter_checkpoint: m2svid.pt",
                "open_clip_checkpoint: open_clip.bin",
                *extra,
            )
        ),
        encoding="utf-8",
    )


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


def test_encode_video_caps_copied_audio_to_rendered_frame_duration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frames = tmp_path / "frames"
    frames.mkdir()
    for index in range(200):
        (frames / f"{index:06d}.png").touch()
    commands: list[list[str]] = []
    monkeypatch.setattr(run_stereo_pipeline, "_run", commands.append)

    run_stereo_pipeline._encode_video(  # noqa: SLF001
        frames,
        tmp_path / "source.mp4",
        tmp_path / "stereo.mkv",
        run_stereo_pipeline.VideoMetadata(960, 540, 25.0, "25/1"),
        Path("/usr/bin/ffmpeg"),
        stereo_mode="left_right",
    )

    [command] = commands
    assert command[command.index("-frames:v") + 1] == "200"
    assert command[command.index("-t") + 1] == "8.000000000"
    assert command[command.index("-pix_fmt") + 1] == "p010le"
    assert "-shortest" not in command


def test_viewable_sbs_export_is_h264_mp4_with_exact_duration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frames = tmp_path / "frames"
    frames.mkdir()
    for index in range(200):
        (frames / f"{index:06d}.png").touch()
    commands: list[list[str]] = []
    monkeypatch.setattr(run_stereo_pipeline, "_run", commands.append)
    output = tmp_path / "clip_Full_SBS.mp4"

    run_stereo_pipeline._encode_viewable_sbs(  # noqa: SLF001
        frames,
        tmp_path / "source.mp4",
        output,
        run_stereo_pipeline.VideoMetadata(960, 540, 25.0, "25/1"),
        Path("/usr/bin/ffmpeg"),
    )

    [command] = commands
    assert command[command.index("-frames:v") + 1] == "200"
    assert command[command.index("-t") + 1] == "8.000000000"
    assert command[command.index("-c:v") + 1] == "libx264"
    assert command[command.index("-pix_fmt") + 1] == "yuv420p"
    assert command[command.index("-c:a") + 1] == "aac"
    assert "-shortest" not in command
    assert command[-1] == str(output)


def test_default_viewable_output_is_named_for_full_sbs_detection() -> None:
    output = Path("artifacts/example_inpainted_sbs.mkv")

    viewable = run_stereo_pipeline._default_viewable_output(output)  # noqa: SLF001

    assert viewable == Path("artifacts/example_inpainted_Full_SBS.mp4")


def test_work_directory_identity_prevents_cross_video_resume(tmp_path: Path) -> None:
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    first = {
        "schema_version": "stereo-work-identity-v1",
        "source": {"path": "/videos/first.mp4"},
    }
    second = {
        "schema_version": "stereo-work-identity-v1",
        "source": {"path": "/videos/second.mp4"},
    }

    run_stereo_pipeline._claim_work_directory(work_dir, first)  # noqa: SLF001
    run_stereo_pipeline._claim_work_directory(work_dir, first)  # noqa: SLF001

    with pytest.raises(RuntimeError, match="cannot mix frames"):
        run_stereo_pipeline._claim_work_directory(work_dir, second)  # noqa: SLF001


def test_legacy_work_directory_is_left_untouched(tmp_path: Path) -> None:
    work_dir = tmp_path / "work"
    sequence = work_dir / "sequence"
    sequence.mkdir(parents=True)
    legacy_frame = sequence / "000000.png"
    legacy_frame.write_bytes(b"legacy")

    with pytest.raises(RuntimeError, match="legacy artifacts"):
        run_stereo_pipeline._claim_work_directory(  # noqa: SLF001
            work_dir,
            {"source": {"path": "/videos/new.mp4"}},
        )

    assert legacy_frame.read_bytes() == b"legacy"


def test_render_resume_requires_and_preserves_stage_report(
    tmp_path: Path,
) -> None:
    sequence = tmp_path / "sequence"
    image_dir = sequence / "image"
    output_dir = sequence / "stereo_frames"
    image_dir.mkdir(parents=True)
    output_dir.mkdir()
    (image_dir / "000000.png").touch()
    (output_dir / "000000.png").touch()
    release = run_stereo_pipeline.ReleaseConfig(
        inpainter_checkpoint=tmp_path / "m2svid.pt",
        open_clip_checkpoint=tmp_path / "open_clip.bin",
    )
    stage_identity = run_stereo_pipeline._render_stage_identity(  # noqa: SLF001
        release,
        frame_count=1,
        boundaries=[0, 1],
        stabilized_depth_dir=sequence / "stabilized_depth",
        skip_inpaint=True,
    )
    report = {
        "stage_identity": stage_identity,
        "known_pixel_max_absolute_error": 0.0,
        "mean_inpaint_mask_fraction": 0.03,
    }
    (sequence / "stereo_render_report.json").write_text(
        json.dumps(report),
        encoding="utf-8",
    )

    resumed_output, resumed_report = run_stereo_pipeline._render_and_inpaint(  # noqa: SLF001
        sequence,
        release,
        [0, 1],
        sequence / "stabilized_depth",
        device=torch.device("cpu"),
        skip_inpaint=True,
        resume=True,
    )

    assert resumed_output == output_dir
    assert resumed_report == {**report, "resumed": True}


def test_render_stage_identity_changes_with_completion_mode(tmp_path: Path) -> None:
    m2svid = tmp_path / "m2svid.pt"
    open_clip = tmp_path / "open_clip.bin"
    m2svid.write_bytes(b"m2svid")
    open_clip.write_bytes(b"open-clip")
    release = run_stereo_pipeline.ReleaseConfig(
        inpainter_checkpoint=m2svid,
        open_clip_checkpoint=open_clip,
    )
    common = {
        "frame_count": 5,
        "boundaries": [0, 5],
        "stabilized_depth_dir": tmp_path / "depth",
    }

    warp_only = run_stereo_pipeline._render_stage_identity(  # noqa: SLF001
        release,
        skip_inpaint=True,
        **common,
    )
    completed = run_stereo_pipeline._render_stage_identity(  # noqa: SLF001
        release,
        skip_inpaint=False,
        **common,
    )

    assert warp_only["completion_mode"] == "warp-only"
    assert completed["completion_mode"] == "M2SVid"
    assert "inpainter_checkpoint" not in warp_only
    assert completed["inpainter_checkpoint"]["size_bytes"] == len(b"m2svid")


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


def test_calibrated_prior_release_requires_no_attention_checkpoint(
    tmp_path: Path,
) -> None:
    config = tmp_path / "release.yaml"
    _write_release_config(
        config,
        "temporal_depth_mode: calibrated-prior",
        "temporal_depth_blend_ratio: 0.8",
    )

    release = run_stereo_pipeline.ReleaseConfig.load(config)

    assert release.temporal_depth_mode == "calibrated-prior"
    assert release.temporal_depth_checkpoint is None
    release.validate_assets(require_inpainter=False)


def test_learned_release_requires_checkpoint_identity(tmp_path: Path) -> None:
    config = tmp_path / "release.yaml"
    _write_release_config(config, "temporal_depth_mode: learned-stabilizer")

    with pytest.raises(ValueError, match="require a checkpoint"):
        run_stereo_pipeline.ReleaseConfig.load(config)


def test_geometry_adapter_release_requires_checkpoint_and_identity(
    tmp_path: Path,
) -> None:
    config = tmp_path / "release.yaml"
    _write_release_config(
        config,
        "geometry_adapter_checkpoint: adapter.pt",
    )

    with pytest.raises(ValueError, match="configured together"):
        run_stereo_pipeline.ReleaseConfig.load(config)


def test_render_stage_identity_records_stitching_and_geometry_adapter(
    tmp_path: Path,
) -> None:
    adapter = tmp_path / "adapter.pt"
    m2svid = tmp_path / "m2svid.pt"
    open_clip = tmp_path / "open_clip.bin"
    adapter.write_bytes(b"adapter")
    m2svid.write_bytes(b"m2svid")
    open_clip.write_bytes(b"clip")
    release = run_stereo_pipeline.ReleaseConfig(
        inpainter_checkpoint=m2svid,
        open_clip_checkpoint=open_clip,
        geometry_adapter_checkpoint=adapter,
        geometry_adapter_checkpoint_sha256="a" * 64,
    )

    identity = run_stereo_pipeline._render_stage_identity(  # noqa: SLF001
        release,
        frame_count=1,
        boundaries=[0, 1],
        stabilized_depth_dir=tmp_path / "depth",
        skip_inpaint=False,
    )

    assert identity["schema_version"] == "stereo-render-stage-v4"
    assert identity["inpainter_noise_policy"] == "global-frame-spatial-v1"
    assert identity["inpainter_blend_policy"] == "raised-cosine-halo-v1"
    assert identity["renderer_mask_dilation_px"] == 1
    assert identity["geometry_adapter_checkpoint"]["size_bytes"] == len(b"adapter")


def test_release_config_rejects_negative_mask_dilation(tmp_path: Path) -> None:
    config = tmp_path / "release.yaml"
    _write_release_config(config, "renderer_mask_dilation_px: -1")

    with pytest.raises(ValueError, match="mask_dilation"):
        run_stereo_pipeline.ReleaseConfig.load(config)


def test_masked_metric_accumulator_weights_selected_pixels_exactly() -> None:
    metric = run_stereo_pipeline._MaskedMean()  # noqa: SLF001
    values = torch.tensor([[[[[1.0, 3.0], [5.0, 7.0]], [[3.0, 5.0], [7.0, 9.0]]]]])
    mask = torch.tensor([[[[True, False], [False, True]]]])

    metric.add(values, mask)

    assert metric.count == 4
    assert metric.mean == pytest.approx(5.0)
