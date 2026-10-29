from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/generate_vr_video.py"
SPEC = importlib.util.spec_from_file_location("generate_vr_video", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def _template() -> dict:
    return {
        str(index): {"class_type": kind, "inputs": {}}
        for index, kind in enumerate(
            ["MiniMaxH3ImageToVideo", "RandomNoise", "BasicScheduler", "CreateVideo", "SaveVideo"]
        )
    }


def _args(tmp_path: Path) -> argparse.Namespace:
    return argparse.Namespace(
        prompt="A tree in a sunlit garden.",
        prompt_file=None,
        output=tmp_path / "scene_Full_SBS.mp4",
        h3_root=tmp_path / "h3",
        server="http://127.0.0.1:8188",
        width=1344,
        height=768,
        frames=124,
        steps=30,
        seed=17,
        tile_size=576,
        temporal_overlap=20,
        inpainter="m2svid",
        depthdirector_root=tmp_path / "depthdirector",
        depthdirector_width=1280,
        depthdirector_steps=30,
        depthdirector_window=81,
        depthdirector_overlap=20,
        stereocrafter2_root=tmp_path / "stereocrafter2",
        stereocrafter2_width=896,
        stereocrafter2_steps=10,
        stereocrafter2_window=81,
        stereocrafter2_overlap=20,
        stereocrafter2_repair_small_holes=False,
        stereo_work_dir=None,
        depth_model="depth-pro",
        depth_motion_stabilization=False,
        depth_surface_smoothing=False,
        video_depth_model_root=tmp_path / "video_depth_anything",
        generation_timeout=3600,
        save_stages=False,
        resume=False,
        dry_run=False,
    )


def test_workflow_preserves_literal_prompt_without_mutating_template(tmp_path: Path) -> None:
    original = _template()
    prompt = 'A sign reading "hello".\nLiteral $(command) and `text`.'
    workflow, save_id = runner.build_workflow(original, _args(tmp_path), prompt, "run-id")
    assert workflow["0"]["inputs"]["prompt"] == prompt
    assert workflow["0"]["inputs"]["length"] == 124
    assert workflow["3"]["inputs"]["fps"] == 24
    assert workflow[save_id]["inputs"]["filename_prefix"] == "vr_pipeline/run-id/source"
    assert original == _template()


@pytest.mark.parametrize(
    "server",
    ["https://remote.example", "http://example.com:8188", "http://127.0.0.1:8188?token=secret"],
)
def test_server_must_be_local(server: str) -> None:
    with pytest.raises(ValueError, match="local HTTP"):
        runner.ComfyClient(server)


@pytest.mark.parametrize(
    "option,value", [("--frames", "24"), ("--width", "64"), ("--generation-timeout", "nan")]
)
def test_cli_rejects_invalid_generation_settings(monkeypatch, option, value) -> None:
    monkeypatch.setattr(
        sys, "argv", [str(SCRIPT), "--prompt", "forest", "--output", "test.mp4", option, value]
    )
    with pytest.raises(SystemExit):
        runner.parse_args()


@pytest.mark.parametrize("flag", ["--depth-motion-stabilization", "--depth-surface-smoothing"])
def test_depth_refinement_cli_requires_video_depth(monkeypatch, flag):
    monkeypatch.setattr(
        sys,
        "argv",
        [str(SCRIPT), "--prompt", "forest", "--output", "test.mp4", flag],
    )
    with pytest.raises(SystemExit):
        runner.parse_args()


def test_cli_rejects_combining_unmeasured_depth_refinements(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPT),
            "--prompt",
            "forest",
            "--output",
            "test.mp4",
            "--depth-model",
            "video-depth-anything",
            "--depth-motion-stabilization",
            "--depth-surface-smoothing",
        ],
    )
    with pytest.raises(SystemExit):
        runner.parse_args()


def test_existing_h3_job_is_reused_without_duplicate_submission(tmp_path: Path) -> None:
    class Client:
        def request(self, route, payload=None):
            assert route == "/history/job-id"
            return {
                "job-id": {
                    "status": {"status_str": "success"},
                    "outputs": {"4": {"images": [{"filename": "source.mp4"}]}},
                }
            }

        def download(self, item, target):
            target.write_bytes(b"generated-source")

    source = tmp_path / "source.mp4"
    state = {"prompt_id": "job-id"}
    runner.generate_source(Client(), {}, "4", state, tmp_path / "run.json", source, 30)
    assert state["stage"] == "generated"
    assert state["source_sha256"] == runner.sha256(source)


def test_generator_failure_does_not_produce_a_source(tmp_path: Path) -> None:
    class Client:
        def request(self, route, payload=None):
            return {"job-id": {"status": {"status_str": "error", "messages": ["OOM"]}}}

    source = tmp_path / "source.mp4"
    with pytest.raises(RuntimeError, match="generation failed"):
        runner.generate_source(
            Client(), {}, "4", {"prompt_id": "job-id"}, tmp_path / "run.json", source, 30
        )
    assert not source.exists()


def test_gpu_release_waits_until_model_memory_is_freed(monkeypatch) -> None:
    events = []

    class Client:
        samples = iter([20 * 1024**3, 0])

        def require_idle(self):
            events.append("idle")

        def request(self, route, payload=None):
            events.append(route)
            if route == "/system_stats":
                return {"devices": [{"type": "cuda", "torch_vram_total": next(self.samples)}]}
            assert payload == {"unload_models": True, "free_memory": True}
            return {}

    monkeypatch.setattr(runner.time, "sleep", lambda _: events.append("wait"))
    runner.release_gpu(Client())
    assert events == ["idle", "/free", "idle", "/system_stats", "wait", "idle", "/system_stats"]


@pytest.mark.parametrize("save_stages", [False, True])
@pytest.mark.parametrize("depth_model", ["depth-pro", "video-depth-anything"])
@pytest.mark.parametrize("inpainter", ["m2svid", "stereocrafter2"])
def test_pipeline_releases_gpu_before_stereo_and_resumes_completed_run(
    tmp_path, monkeypatch, save_stages, depth_model, inpainter
) -> None:
    args = _args(tmp_path)
    args.save_stages = save_stages
    args.depth_model = depth_model
    args.inpainter = inpainter
    stages_dir = tmp_path / "scene_Full_SBS_stages"
    workflows = args.h3_root / "workflows"
    workflows.mkdir(parents=True)
    (workflows / "h3_garden.api.json").write_text(json.dumps(_template()))
    events = []
    monkeypatch.setattr(
        runner,
        "prepare_release",
        lambda tile, overlap, **settings: {
            "inpainter_tile_size": tile,
            "inpainter_temporal_overlap": overlap,
            "temporal_depth_mode": settings["depth_model"],
            "video_depth_model_root": str(settings["model_root"]),
            "stereocrafter2": {"model_root": str(args.stereocrafter2_root)},
            "inpainter_backend": inpainter,
        },
    )
    from inpainter import stereocrafter2

    from temporal_depth import video_depth_anything

    monkeypatch.setattr(
        video_depth_anything, "load_installation", lambda *args, **kwargs: {"sha256": "model"}
    )
    monkeypatch.setattr(
        stereocrafter2, "load_installation", lambda *args, **kwargs: {"sha256": "inpainter"}
    )
    monkeypatch.setattr(runner, "ensure_server", lambda *args: None)
    monkeypatch.setattr(runner, "release_gpu", lambda client: events.append("release"))

    def generate(client, workflow, save_id, state, state_path, source, timeout):
        events.append("generate")
        source.write_bytes(b"source")
        state["source_sha256"] = runner.sha256(source)

    def stereo(command, **kwargs):
        events.append("stereo")
        assert events[-2] == "release"
        assert command[command.index("--video-backend") + 1] == "pyav"
        assert command[command.index("--working-width") + 1] == "0"
        assert "--resume" in command
        release_path = Path(command[command.index("--release") + 1])
        assert yaml.safe_load(release_path.read_text())["temporal_depth_mode"] == depth_model
        assert yaml.safe_load(release_path.read_text())["inpainter_backend"] == inpainter
        assert ("--save-stages" in command) == save_stages
        if save_stages:
            assert command[command.index("--work-dir") + 1] == str(stages_dir / "raw")
            stages_dir.mkdir(exist_ok=True)
            video = stages_dir / "right_warp.mp4"
            video.write_bytes(b"warp")
            (stages_dir / "manifest.json").write_text(json.dumps({"videos": {"warp": str(video)}}))
        args.output.write_bytes(b"stereo")

    monkeypatch.setattr(runner, "generate_source", generate)
    monkeypatch.setattr(runner.subprocess, "run", stereo)
    monkeypatch.setattr(
        runner,
        "validate_video",
        lambda path, *args: {"audio_streams": 1, "sha256": runner.sha256(path)},
    )
    runner.run(args)
    assert events == ["generate", "release", "stereo"]
    args.resume = True
    runner.run(args)
    assert events == ["generate", "release", "stereo"]
    if save_stages:
        (stages_dir / "right_warp.mp4").unlink()
        runner.run(args)
        assert events == ["generate", "release", "stereo", "release", "stereo"]
    args.prompt = "A different scene."
    with pytest.raises(ValueError, match="settings differ"):
        runner.run(args)
    assert args.output.read_bytes() == b"stereo"


def test_video_depth_cli_selects_the_new_backend(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    config = tmp_path / "configs/pipeline/production.yaml"
    config.parent.mkdir(parents=True)
    config.write_text("temporal_depth_mode: raw-depth\n")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPT),
            "--prompt",
            "forest",
            "--output",
            str(tmp_path / "scene.mp4"),
            "--depth-model",
            "video-depth-anything",
            "--save-stages",
        ],
    )
    args = runner.parse_args()
    release = runner.prepare_release(
        args.tile_size,
        args.temporal_overlap,
        depth_model=args.depth_model,
        model_root=args.video_depth_model_root,
    )
    assert release["temporal_depth_mode"] == "video-depth-anything"
    assert release["video_depth_model_root"] == str(args.video_depth_model_root.resolve())
    assert args.save_stages


@pytest.mark.parametrize("refinement", ["motion-stabilization", "surface-smoothing"])
def test_stereocrafter2_cli_configures_generation_and_video_depth(
    monkeypatch, tmp_path, refinement
):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    config = tmp_path / "configs/pipeline/production.yaml"
    config.parent.mkdir(parents=True)
    config.write_text("inpainter_checkpoint: missing.pt\nopen_clip_checkpoint: missing.bin\n")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPT),
            "--prompt",
            "A forest",
            "--output",
            "scene.mp4",
            "--depth-model",
            "video-depth-anything",
            "--inpainter",
            "stereocrafter2",
            "--stereocrafter2-width",
            "1024",
            "--stereocrafter2-repair-small-holes",
            f"--depth-{refinement}",
            "--save-stages",
        ],
    )
    args = runner.parse_args()
    release = runner.prepare_release(
        args.tile_size,
        args.temporal_overlap,
        depth_model=args.depth_model,
        model_root=args.video_depth_model_root,
        inpainter=args.inpainter,
        depth_motion_stabilization=args.depth_motion_stabilization,
        depth_surface_smoothing=args.depth_surface_smoothing,
        stereocrafter2={
            "model_root": args.stereocrafter2_root,
            "width": args.stereocrafter2_width,
            "window_size": args.stereocrafter2_window,
            "overlap": args.stereocrafter2_overlap,
            "steps": args.stereocrafter2_steps,
            "repair_small_holes": args.stereocrafter2_repair_small_holes,
        },
    )
    assert release["inpainter_backend"] == "stereocrafter2"
    assert release["temporal_depth_mode"] == "video-depth-anything"
    assert release["stereocrafter2"]["width"] == 1024
    assert release["stereocrafter2"]["window_size"] == 81
    assert release["stereocrafter2"]["memory_mode"] == "bf16-offload"
    assert release["stereocrafter2"]["repair_small_holes"] is True
    assert release[f"depth_{refinement.replace('-', '_')}"] is True
    assert release["right_composition_mode"] == "generated-full"
    assert args.save_stages
