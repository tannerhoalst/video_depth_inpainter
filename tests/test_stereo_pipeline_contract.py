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


def test_sbs_frame_write_is_atomic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    left = torch.zeros((1, 1, 3, 2, 3))
    right = torch.ones_like(left)
    run_stereo_pipeline._save_sbs(left, right, tmp_path, 0)  # noqa: SLF001
    output = tmp_path / "000000.png"
    original = output.read_bytes()

    def fail_during_save(
        _image: Image.Image,
        handle: object,
        *_args: object,
        **_kwargs: object,
    ) -> None:
        handle.write(b"partial")  # type: ignore[attr-defined]
        raise RuntimeError("injected interrupted write")

    monkeypatch.setattr(Image.Image, "save", fail_during_save)

    with pytest.raises(RuntimeError, match="interrupted write"):
        run_stereo_pipeline._save_sbs(left, right, tmp_path, 0)  # noqa: SLF001

    assert output.read_bytes() == original
    assert list(tmp_path.glob(".000000.png.*.tmp")) == []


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


def test_work_identity_locks_one_recording_level_focal(tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
    source.write_bytes(b"video")

    identity = run_stereo_pipeline._work_identity(  # noqa: SLF001
        source,
        run_stereo_pipeline.VideoMetadata(2_880, 2_688, 60.0, "60/1"),
        working_width=1_280,
        max_frames=0,
    )

    assert identity["schema_version"] == "stereo-work-identity-v3"
    assert identity["depth_focal_policy"] == {
        "estimator": "depth-pro-fov",
        "input_domain": "source-left-unrectified",
        "scope": "recording",
        "aggregation": "geometric-median",
        "lock_mode": "median",
        "calibration_samples": 32,
        "minimum_focal_width_ratio": 0.25,
        "maximum_focal_width_ratio": 3.0,
    }
    assert identity["depth_runtime"] == {
        "precision": "bfloat16-autocast",
        "compile": False,
        "pipelined_io": True,
    }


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
    Image.new("RGB", (2, 2)).save(image_dir / "000000.png")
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
        temporal_depth_report={"method": "calibrated-prior"},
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
        temporal_depth_report={"method": "calibrated-prior"},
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
        "temporal_depth_report": {"method": "calibrated-prior"},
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


def test_render_stage_identity_invalidates_when_temporal_depth_changes(
    tmp_path: Path,
) -> None:
    release = run_stereo_pipeline.ReleaseConfig(
        inpainter_checkpoint=tmp_path / "m2svid.pt",
        open_clip_checkpoint=tmp_path / "open_clip.bin",
    )
    common = {
        "frame_count": 5,
        "boundaries": [0, 5],
        "stabilized_depth_dir": tmp_path / "depth",
        "skip_inpaint": True,
    }

    raw = run_stereo_pipeline._render_stage_identity(  # noqa: SLF001
        release,
        temporal_depth_report={"method": "raw-depth", "resumed": True},
        **common,
    )
    prior = run_stereo_pipeline._render_stage_identity(  # noqa: SLF001
        release,
        temporal_depth_report={
            "method": "calibrated-prior",
            "prior_config_sha256": "a" * 64,
            "shots": [{"start": 0, "stop": 5}],
        },
        **common,
    )

    assert raw != prior
    assert raw["temporal_depth"] == {"method": "raw-depth"}
    assert "shots" not in prior["temporal_depth"]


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


def test_raw_depth_release_requires_no_temporal_checkpoint(tmp_path: Path) -> None:
    config = tmp_path / "release.yaml"
    _write_release_config(
        config,
        "temporal_depth_mode: raw-depth",
        "temporal_depth_blend_ratio: 0.0",
    )

    release = run_stereo_pipeline.ReleaseConfig.load(config)

    assert release.temporal_depth_mode == "raw-depth"
    release.validate_assets(require_inpainter=False)


def test_checked_in_production_and_ablation_configs_declare_composition() -> None:
    config_dir = Path(__file__).resolve().parents[1] / "configs" / "pipeline"

    production = run_stereo_pipeline.ReleaseConfig.load(config_dir / "production.yaml")
    full_generated = run_stereo_pipeline.ReleaseConfig.load(
        config_dir / "full_generated_right_ablation.yaml"
    )
    masked_exact = run_stereo_pipeline.ReleaseConfig.load(
        config_dir / "masked_exact_right_ablation.yaml"
    )
    candidate = run_stereo_pipeline.ReleaseConfig.load(
        config_dir / "savannah_repaired_prior_ablation.yaml"
    )

    assert production.temporal_depth_mode == "raw-depth"
    assert production.temporal_depth_blend_ratio == 0
    assert production.inpainter_tile_size == 320
    assert production.right_composition_mode == "generated-full"
    assert full_generated.temporal_depth_mode == "raw-depth"
    assert full_generated.right_composition_mode == "generated-full"
    assert masked_exact.temporal_depth_mode == "raw-depth"
    assert masked_exact.right_composition_mode == "masked-exact"
    assert candidate.temporal_depth_mode == "calibrated-prior"
    assert candidate.temporal_depth_blend_ratio == 1
    assert candidate.temporal_depth_maximum_correction_log == 0.12


def test_raw_depth_mode_bypasses_temporal_processing(tmp_path: Path) -> None:
    sequence = tmp_path / "sequence"
    image_dir = sequence / "image"
    depth_dir = sequence / "depthpro"
    image_dir.mkdir(parents=True)
    depth_dir.mkdir()
    Image.new("RGB", (2, 2)).save(image_dir / "000000.png")
    raw_depth = np.full((2, 2), 3.25, dtype=np.float32)
    np.save(depth_dir / "mono_depth_000000.npy", raw_depth)
    release = run_stereo_pipeline.ReleaseConfig(
        inpainter_checkpoint=tmp_path / "m2svid.pt",
        open_clip_checkpoint=tmp_path / "open_clip.bin",
        temporal_depth_mode="raw-depth",
        temporal_depth_blend_ratio=0.0,
    )

    render_depth_dir, report = run_stereo_pipeline._stabilize_depth(  # noqa: SLF001
        sequence,
        release,
        [0, 1],
        device=torch.device("cpu"),
        fps=30.0,
        resume=False,
    )
    loaded = run_stereo_pipeline._load_depth_chunk(  # noqa: SLF001
        render_depth_dir,
        [0],
        torch.device("cpu"),
        filename_pattern="mono_depth_{index:06d}.npy",
    )

    assert render_depth_dir == depth_dir
    assert report["temporal_processing"] is False
    assert report["flow_processing"] is False
    np.testing.assert_array_equal(loaded.squeeze().numpy(), raw_depth)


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
        temporal_depth_report={"method": "calibrated-prior"},
        skip_inpaint=False,
    )

    assert identity["schema_version"] == "stereo-render-stage-v6"
    assert identity["right_composition_mode"] == "generated-full"
    assert identity["inpainter_noise_policy"] == "global-frame-spatial-v1"
    assert identity["inpainter_blend_policy"] == "raised-cosine-halo-v1"
    assert identity["renderer_mask_dilation_px"] == 1
    assert identity["geometry_adapter_checkpoint"]["size_bytes"] == len(b"adapter")


def test_release_config_rejects_negative_mask_dilation(tmp_path: Path) -> None:
    config = tmp_path / "release.yaml"
    _write_release_config(config, "renderer_mask_dilation_px: -1")

    with pytest.raises(ValueError, match="mask_dilation"):
        run_stereo_pipeline.ReleaseConfig.load(config)


def test_release_config_rejects_unknown_right_composition_mode(tmp_path: Path) -> None:
    config = tmp_path / "release.yaml"
    _write_release_config(config, "right_composition_mode: hallucinated")

    with pytest.raises(ValueError, match="right_composition_mode"):
        run_stereo_pipeline.ReleaseConfig.load(config)


def test_masked_metric_accumulator_weights_selected_pixels_exactly() -> None:
    metric = run_stereo_pipeline._MaskedMean()  # noqa: SLF001
    values = torch.tensor([[[[[1.0, 3.0], [5.0, 7.0]], [[3.0, 5.0], [7.0, 9.0]]]]])
    mask = torch.tensor([[[[True, False], [False, True]]]])

    metric.add(values, mask)

    assert metric.count == 4
    assert metric.mean == pytest.approx(5.0)
