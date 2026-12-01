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


def test_depthdirector_dispatch_preserves_source_geometry_settings(tmp_path, monkeypatch):
    from inpainter import depthdirector

    config_path = tmp_path / "release.yaml"
    _write_release_config(
        config_path,
        "inpainter_backend: depthdirector",
        "depthdirector: {model_root: models, width: 896, steps: 20}",
    )
    release = run_stereo_pipeline.ReleaseConfig.load(config_path)
    assert release.depthdirector_config().model_root == tmp_path / "models"
    calls = []

    def complete(*args, **kwargs):
        calls.append((args, kwargs))
        return tmp_path / "stereo_frames", {"backend": "depthdirector"}

    monkeypatch.setattr(depthdirector, "render_and_complete", complete)
    output, report = run_stereo_pipeline._render_and_inpaint(
        tmp_path,
        release,
        [0, 124],
        tmp_path / "depth",
        temporal_depth_report={},
        fps=24,
        device=torch.device("cpu"),
        skip_inpaint=False,
        resume=True,
        save_stages=True,
    )
    assert report["backend"] == "depthdirector"
    assert output == tmp_path / "stereo_frames"
    args, settings = calls[0]
    assert args[4].width == 896 and args[4].steps == 20
    assert settings["fps"] == 24
    assert settings["baseline_m"] == release.baseline_m
    assert settings["maximum_angle_deg"] == release.maximum_angular_parallax_deg


def test_stereocrafter2_reuses_renderer_and_resumes_without_overwriting_prediction(
    tmp_path, monkeypatch
):
    from inpainter import stereocrafter2

    config_path = tmp_path / "release.yaml"
    _write_release_config(
        config_path,
        "inpainter_backend: stereocrafter2",
        "stereocrafter2: {model_root: models, width: 128, steps: 10}",
        "baseline_m: 0.1",
        "maximum_angular_parallax_deg: 30",
        "renderer_uncertainty_band_px: 0",
        "renderer_mask_dilation_px: 0",
    )
    release = run_stereo_pipeline.ReleaseConfig.load(config_path)
    assert release.stereocrafter2_config().model_root == tmp_path / "models"
    depth = tmp_path / "depth"
    depth.mkdir()
    for index in range(6):
        np.save(depth / f"{index:06d}.npy", np.full((16, 32), 2, np.float32))
    intrinsic = np.array([[20, 0, 15.5], [0, 20, 7.5], [0, 0, 1]], np.float32)
    for name in ("baseline", "candidate"):
        sequence = tmp_path / name
        (sequence / "image").mkdir(parents=True)
        np.save(sequence / "K.npy", np.repeat(intrinsic[None], 6, axis=0))
        for index in range(6):
            rgb = np.full((16, 32, 3), [70 + index, 120, 200], np.uint8)
            Image.fromarray(rgb).save(sequence / "image" / f"{index:06d}.png")
    settings = dict(
        temporal_depth_report={},
        fps=24,
        device=torch.device("cpu"),
        resume=True,
        save_stages=True,
    )
    # The original warp-only path remains the reference for geometry and masks.
    run_stereo_pipeline._render_and_inpaint(
        tmp_path / "baseline", release, [0, 3, 6], depth, skip_inpaint=True, **settings
    )
    sequence = tmp_path / "candidate"
    calls = []

    def complete(sequence, config, boundaries, **kwargs):
        calls.append(kwargs)
        assert config.width == 128 and boundaries == [0, 3, 6]
        for folder in ("warped_right", "inpaint_mask"):
            for index in range(6):
                name = f"{index:06d}.png"
                with (
                    Image.open(sequence / folder / name) as actual,
                    Image.open(tmp_path / "baseline" / folder / name) as expected,
                ):
                    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))
        stereo = sequence / "stereo_frames"
        stereo.mkdir(exist_ok=True)
        for index in range(6):
            path = stereo / f"{index:06d}.png"
            if path.exists():
                with Image.open(path) as image:
                    assert image.getpixel((40, 0)) == (90, 90, 90)
            Image.new("RGB", (64, 16), (90, 90, 90)).save(path)
        return stereo, {"backend": "stereocrafter2-experimental", "frame_count": 6}

    monkeypatch.setattr(stereocrafter2, "run_inpainting", complete)
    _, report = run_stereo_pipeline._render_and_inpaint(
        sequence, release, [0, 3, 6], depth, skip_inpaint=False, **settings
    )
    assert report["inpainter"] == "StereoCrafter2"
    assert report["shot_baselines"][0]["selected_baseline_m"] == 0.1
    _, resumed = run_stereo_pipeline._render_and_inpaint(
        sequence, release, [0, 3, 6], depth, skip_inpaint=False, **settings
    )
    assert resumed["stereo_conditioning"]["resumed"]
    # A damaged mask must be regenerated, without touching completed right frames.
    (sequence / "inpaint_mask/000000.png").write_bytes(b"corrupted mask")
    _, repaired = run_stereo_pipeline._render_and_inpaint(
        sequence, release, [0, 3, 6], depth, skip_inpaint=False, **settings
    )
    assert not repaired["stereo_conditioning"].get("resumed", False)
    assert len(calls) == 3 and calls[0]["fps"] == 24


def test_stereocrafter2_validates_its_assets_without_loading_m2svid(tmp_path, monkeypatch):
    from inpainter import stereocrafter2

    path = tmp_path / "release.yaml"
    _write_release_config(
        path, "inpainter_backend: stereocrafter2", "stereocrafter2: {model_root: models}"
    )
    release = run_stereo_pipeline.ReleaseConfig.load(path)
    calls = []
    monkeypatch.setattr(stereocrafter2, "load_installation", lambda root: calls.append(root))
    release.validate_assets(require_inpainter=True)
    assert calls == [tmp_path / "models"]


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


def test_depth_backend_switch_cannot_reuse_the_previous_work_directory(tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    metadata = run_stereo_pipeline.VideoMetadata(64, 64, 24, "24")
    old = run_stereo_pipeline._work_identity(source, metadata, working_width=0, max_frames=0)
    new = run_stereo_pipeline._work_identity(
        source,
        metadata,
        working_width=0,
        max_frames=0,
        video_depth_identity={"sha256": "video-depth-model"},
    )
    work = tmp_path / "work"
    run_stereo_pipeline._claim_work_directory(work, old)
    with pytest.raises(RuntimeError, match="cannot mix frames"):
        run_stereo_pipeline._claim_work_directory(work, new)


@pytest.mark.parametrize("refinement", [None, "motion", "surface"])
def test_video_depth_mode_routes_metric_depth_without_requiring_framewise_depth(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    refinement: str | None,
) -> None:
    from temporal_depth import video_depth_anything

    sequence = tmp_path / "sequence"
    image_dir = sequence / "image"
    image_dir.mkdir(parents=True)
    Image.new("RGB", (4, 3)).save(image_dir / "000000.png")
    np.save(sequence / "K.npy", np.array([[[10, 0, 1.5], [0, 10, 1], [0, 0, 1]]], np.float64))
    release = run_stereo_pipeline.ReleaseConfig(
        inpainter_checkpoint=tmp_path / "inpaint.pt",
        open_clip_checkpoint=tmp_path / "clip.pt",
        temporal_depth_mode="video-depth-anything",
        video_depth_model_root=tmp_path / "model",
        depth_motion_stabilization=refinement == "motion",
        depth_surface_smoothing=refinement == "surface",
    )

    def run(frames, boundaries, fps, destination, **kwargs):
        assert frames == [image_dir / "000000.png"]
        assert boundaries == [0, 1] and fps == 24
        assert kwargs["model_root"] == tmp_path / "model"
        assert kwargs["resume"]
        assert destination == sequence / "video_depth_anything"
        destination.mkdir(exist_ok=True)
        np.save(destination / "000000.npy", np.full((3, 4), 2.0, np.float32))
        return {"method": "metric-video-depth-anything-large", "temporal_processing": True}

    monkeypatch.setattr(video_depth_anything, "run_metric_video_depth", run)
    depth_dir, report = run_stereo_pipeline._stabilize_depth(
        sequence, release, [0, 1], device=torch.device("cpu"), fps=24, resume=True
    )
    expected_folder = f"video_depth_{refinement}" if refinement else "video_depth_anything"
    assert depth_dir == sequence / expected_folder
    if refinement == "motion":
        assert report["motion_refinement"]["frame_count"] == 1
        assert report["flow_processing"]
        np.testing.assert_array_equal(
            np.load(depth_dir / "000000.npy"),
            np.load(sequence / "video_depth_anything/000000.npy"),
        )
    if refinement == "surface":
        assert report["surface_refinement"]["frame_count"] == 1
        np.testing.assert_allclose(np.load(depth_dir / "000000.npy"), 2, rtol=1e-5)
    assert report["temporal_processing"]
    assert not (sequence / "depthpro").exists()
    resumed_dir, resumed_report = run_stereo_pipeline._stabilize_depth(
        sequence, release, [0, 1], device=torch.device("cpu"), fps=24, resume=True
    )
    assert resumed_dir == depth_dir
    assert resumed_report == report


@pytest.mark.parametrize("field", ["depth_motion_stabilization", "depth_surface_smoothing"])
def test_depth_refinement_rejects_incompatible_depth_backend(tmp_path, field):
    config_path = tmp_path / "release.yaml"
    _write_release_config(config_path, f"{field}: true")
    with pytest.raises(ValueError, match="requires video-depth-anything"):
        run_stereo_pipeline.ReleaseConfig.load(config_path)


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
        fps=30.0,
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
        fps=30.0,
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
        "fps": 30.0,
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
        "fps": 30.0,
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
        fps=30.0,
        skip_inpaint=False,
    )

    assert identity["schema_version"] == "stereo-render-stage-v7"
    assert identity["inpainter_fps_condition"] == 30.0
    assert identity["right_composition_mode"] == "generated-full"
    assert identity["inpainter_noise_policy"] == "global-frame-spatial-v1"
    assert identity["inpainter_blend_policy"] == "raised-cosine-halo-v1"
    assert identity["renderer_mask_dilation_px"] == 1
    assert identity["geometry_adapter_checkpoint"]["size_bytes"] == len(b"adapter")


@pytest.mark.parametrize("fps,rate", [(24.0, "24/1"), (24000 / 1001, "24000/1001")])
def test_video_runner_conditions_on_source_fps_and_rejects_stale_render_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fps: float, rate: str
) -> None:
    source = tmp_path / "source.mp4"
    source.touch()
    config = tmp_path / "release.yaml"
    _write_release_config(config, "inpainter_tile_size: 64", "inpainter_tile_overlap: 16")
    (tmp_path / "m2svid.pt").touch()
    (tmp_path / "open_clip.bin").touch()
    sequence = tmp_path / "work" / "sequence"
    metadata = run_stereo_pipeline.VideoMetadata(64, 64, fps, rate)
    run_stereo_pipeline._claim_work_directory(  # noqa: SLF001
        sequence.parent,
        run_stereo_pipeline._work_identity(  # noqa: SLF001
            source, metadata, working_width=1280, max_frames=0
        ),
    )
    image_dir = sequence / "image"
    depth_dir = sequence / "depthpro"
    image_dir.mkdir(parents=True)
    depth_dir.mkdir()
    Image.new("RGB", (64, 64), (100, 140, 180)).save(image_dir / "000000.png")
    np.save(depth_dir / "mono_depth_000000.npy", np.full((64, 64), 5.0, dtype=np.float32))
    np.save(depth_dir / "mono_focal_locked_px_series.npy", np.array([64.0]))
    observed_fps: list[float] = []

    class CaptureModel:
        def generate(self, batch, **kwargs):
            observed_fps.append(float(batch["fps_id"].item()))
            return {"generated-video": batch["video"]}

    monkeypatch.setattr(
        run_stereo_pipeline.M2SVideoInpainter, "_ensure_model", lambda self: CaptureModel()
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(run_stereo_pipeline, "_probe", lambda *_: metadata)
    monkeypatch.setattr(run_stereo_pipeline, "_decode", lambda *args, **kwargs: None)
    monkeypatch.setattr(run_stereo_pipeline, "_encode_outputs", lambda *args: None)
    # These tools are never invoked by the mocked video I/O.
    ffmpeg, ffprobe = tmp_path / "ffmpeg", tmp_path / "ffprobe"
    ffmpeg.touch()
    ffprobe.touch()
    render = run_stereo_pipeline._render_and_inpaint  # noqa: SLF001

    def render_on_cpu(*args, **kwargs):
        kwargs["device"] = torch.device("cpu")
        return render(*args, **kwargs)

    monkeypatch.setattr(run_stereo_pipeline, "_render_and_inpaint", render_on_cpu)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_stereo_pipeline.py",
            "--input",
            str(source),
            "--output",
            str(tmp_path / "output.mp4"),
            "--release",
            str(config),
            "--work-dir",
            str(sequence.parent),
            "--ffmpeg",
            str(ffmpeg),
            "--ffprobe",
            str(ffprobe),
            "--resume",
            "--keep-work-dir",
            "--no-viewable-mp4",
        ],
    )

    run_stereo_pipeline.main()
    assert observed_fps == pytest.approx([fps])
    report_path = sequence / "stereo_render_report.json"
    report = json.loads(report_path.read_text())
    assert report["inpainter_fps_condition"] == fps
    assert report["stage_identity"]["inpainter_fps_condition"] == fps

    # Identical conditioning resumes without running the model.
    run_stereo_pipeline.main()
    assert observed_fps == pytest.approx([fps])

    # A cache generated with the former 30 fps assumption must be recomputed.
    report["stage_identity"]["inpainter_fps_condition"] = 30.0
    report_path.write_text(json.dumps(report))
    run_stereo_pipeline.main()
    assert observed_fps == pytest.approx([fps, fps])

    # Reports from before fps was recorded must also be recomputed.
    report["stage_identity"].pop("inpainter_fps_condition")
    report_path.write_text(json.dumps(report))
    run_stereo_pipeline.main()
    assert observed_fps == pytest.approx([fps, fps, fps])


def test_release_config_rejects_negative_mask_dilation(tmp_path: Path) -> None:
    config = tmp_path / "release.yaml"
    _write_release_config(config, "renderer_mask_dilation_px: -1")

    with pytest.raises(ValueError, match="mask_dilation"):
        run_stereo_pipeline.ReleaseConfig.load(config)


def test_saved_warp_and_masks_cover_overlapping_windows_and_missing_capture_invalidates_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sequence = tmp_path / "sequence"
    image_dir, depth_dir = sequence / "image", sequence / "depthpro"
    image_dir.mkdir(parents=True)
    depth_dir.mkdir()
    for index in range(39):
        Image.new("RGB", (64, 64), (40 + index,) * 3).save(image_dir / f"{index:06d}.png")
        depth = np.full((64, 64), 5, dtype=np.float32)
        depth[:, 32:] = 2
        np.save(depth_dir / f"{index:06d}.npy", depth)
    intrinsics = np.array([[64, 0, 32], [0, 64, 32], [0, 0, 1]])
    np.save(sequence / "K.npy", np.repeat(intrinsics[None], 39, axis=0))
    config = tmp_path / "release.yaml"
    _write_release_config(config, "inpainter_temporal_overlap: 20")
    (tmp_path / "m2svid.pt").touch()
    (tmp_path / "open_clip.bin").touch()
    release = run_stereo_pipeline.ReleaseConfig.load(config)

    class ConstantInpainter:
        geometry_adapter_metadata = None

        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, conditioning):
            return torch.full_like(conditioning.warped_right, 0.8)

        def spatial_tile_count(self, height, width):
            return 1

    monkeypatch.setattr(
        run_stereo_pipeline,
        "M2SVideoInpainter",
        ConstantInpainter,
    )
    kwargs = dict(
        temporal_depth_report={},
        fps=24,
        device=torch.device("cpu"),
        skip_inpaint=False,
        resume=True,
        save_stages=True,
    )
    stereo, _ = run_stereo_pipeline._render_and_inpaint(  # noqa: SLF001
        sequence, release, [0, 39], depth_dir, **kwargs
    )
    for directory in (stereo, sequence / "warped_right", sequence / "inpaint_mask"):
        assert len(list(directory.glob("*.png"))) == 39
    for index in range(39):
        with Image.open(stereo / f"{index:06d}.png") as image:
            sbs = np.asarray(image)
        with Image.open(sequence / "warped_right" / f"{index:06d}.png") as image:
            warp = np.asarray(image)
        with Image.open(sequence / "inpaint_mask" / f"{index:06d}.png") as image:
            mask = np.asarray(image)
        assert warp.shape == (64, 64, 3)
        assert abs(int(warp.max()) - int(sbs[:, :64].max())) <= 1
        assert not np.array_equal(warp, sbs[:, 64:])
        assert mask.shape == (64, 64)
        assert set(np.unique(mask)) == {0, 255}

    def fail_if_recomputed(*args, **kwargs):
        raise AssertionError("cache requires new render")

    monkeypatch.setattr(ConstantInpainter, "__init__", fail_if_recomputed)
    _, report = run_stereo_pipeline._render_and_inpaint(  # noqa: SLF001
        sequence, release, [0, 39], depth_dir, **kwargs
    )
    assert report["resumed"]
    (sequence / "inpaint_mask" / "000020.png").unlink()
    with pytest.raises(AssertionError, match="cache requires new render"):
        run_stereo_pipeline._render_and_inpaint(  # noqa: SLF001
            sequence, release, [0, 39], depth_dir, **kwargs
        )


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
