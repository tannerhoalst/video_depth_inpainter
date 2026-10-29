#!/usr/bin/env python3
"""Generate an H3 scene from text and convert it to a flat Full-SBS stereo MP4."""

from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(path)


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


class ComfyClient:
    def __init__(self, server: str):
        parsed = urllib.parse.urlsplit(server)
        if (
            parsed.scheme != "http"
            or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}
            or parsed.path not in {"", "/"}
            or parsed.query
            or parsed.fragment
            or parsed.username is not None
        ):
            raise ValueError(
                "--server must be a local HTTP ComfyUI address, e.g. http://127.0.0.1:8188"
            )
        self.server = server.rstrip("/")
        self.port = parsed.port or 80
        self.host = parsed.hostname
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(self, route: str, payload: dict | None = None) -> dict:
        data = None if payload is None else json.dumps(payload).encode()
        request = urllib.request.Request(
            self.server + route, data=data, headers={"Content-Type": "application/json"}
        )
        try:
            with self.opener.open(request, timeout=30) as response:
                body = response.read()
                return json.loads(body) if body else {}
        except urllib.error.HTTPError as error:
            raise RuntimeError(f"ComfyUI {route}: {error.read().decode()}") from error

    def queue_ids(self) -> set[str]:
        queue = self.request("/queue")
        return {entry[1] for key in ("queue_running", "queue_pending") for entry in queue[key]}

    def require_idle(self) -> None:
        if self.queue_ids():
            raise RuntimeError(
                "ComfyUI has another queued or running job. Wait, then use --resume."
            )

    def download(self, item: dict, target: Path) -> None:
        query = urllib.parse.urlencode(
            {key: item[key] for key in ("filename", "subfolder", "type")}
        )
        temporary = target.with_suffix(".partial.mp4")
        with self.opener.open(self.server + "/view?" + query, timeout=120) as response:
            with temporary.open("wb") as handle:
                while chunk := response.read(1024 * 1024):
                    handle.write(chunk)
        temporary.replace(target)


def build_workflow(template: dict, args: argparse.Namespace, prompt: str, run_id: str) -> tuple:
    workflow = copy.deepcopy(template)

    def node(kind: str) -> tuple[str, dict]:
        matches = [
            (key, value["inputs"]) for key, value in workflow.items() if value["class_type"] == kind
        ]
        if len(matches) != 1:
            raise ValueError(f"The installed H3 workflow must contain exactly one {kind} node.")
        return matches[0]

    _, scene = node("MiniMaxH3ImageToVideo")
    if any(key in scene for key in ("first_frame", "last_frame")):
        raise ValueError("Expected the installed text-only H3 workflow with no image inputs.")
    scene.update(prompt=prompt, width=args.width, height=args.height, length=args.frames)
    node("RandomNoise")[1]["noise_seed"] = args.seed
    node("BasicScheduler")[1]["steps"] = args.steps
    node("CreateVideo")[1]["fps"] = 24
    save_id, save = node("SaveVideo")
    save["filename_prefix"] = f"vr_pipeline/{run_id}/source"
    return workflow, save_id


def prepare_release(
    tile: int,
    overlap: int,
    *,
    depth_model: str = "depth-pro",
    model_root: Path | None = None,
    depth_motion_stabilization: bool = False,
    depth_surface_smoothing: bool = False,
    inpainter: str = "m2svid",
    depthdirector: dict | None = None,
    stereocrafter2: dict | None = None,
) -> dict:
    path = ROOT / "configs/pipeline/production.yaml"
    release = yaml.safe_load(path.read_text())
    for key, value in release.items():
        if key.endswith("_checkpoint") and value:
            asset = (path.parent / value).resolve()
            if not asset.is_file() and inpainter == "m2svid":
                raise FileNotFoundError(asset)
            release[key] = str(asset)
    release.update(inpainter_tile_size=tile, inpainter_temporal_overlap=overlap)
    if inpainter == "depthdirector":
        from inpainter.depthdirector import DepthDirectorConfig

        options = dict(depthdirector or {})
        options["model_root"] = Path(options["model_root"]).expanduser().resolve()
        release.update(
            inpainter_backend=inpainter,
            depthdirector=DepthDirectorConfig(**options).identity(),
            right_composition_mode="generated-full",
        )
    elif inpainter == "stereocrafter2":
        from inpainter.stereocrafter2 import StereoCrafter2Config

        options = dict(stereocrafter2 or {})
        options["model_root"] = Path(options["model_root"]).expanduser().resolve()
        release.update(
            inpainter_backend=inpainter,
            stereocrafter2=StereoCrafter2Config(**options).identity(),
            right_composition_mode="generated-full",
        )
    if depth_model == "video-depth-anything":
        if model_root is None:
            raise ValueError("Video Depth Anything requires a model installation path.")
        release.update(
            temporal_depth_mode="video-depth-anything",
            temporal_depth_blend_ratio=0.0,
            video_depth_model_root=str(model_root.expanduser().resolve()),
        )
    if depth_motion_stabilization and depth_surface_smoothing:
        raise ValueError("Choose one depth refinement; combining them has not been evaluated.")
    for name, enabled in (
        ("depth_motion_stabilization", depth_motion_stabilization),
        ("depth_surface_smoothing", depth_surface_smoothing),
    ):
        if enabled:
            if depth_model != "video-depth-anything":
                raise ValueError("Depth refinement requires video-depth-anything.")
            release[name] = True
    return release


def ensure_server(client: ComfyClient, root: Path, run_dir: Path) -> subprocess.Popen | None:
    try:
        client.request("/system_stats")
        return None
    except (urllib.error.URLError, TimeoutError):
        pass
    python = root / ".venv/bin/python"
    main = root / "ComfyUI/main.py"
    if not python.is_file() or not main.is_file():
        raise FileNotFoundError(f"H3 installation not found under {root}")
    command = [
        str(python),
        str(main),
        "--listen",
        client.host,
        "--port",
        str(client.port),
        "--models-directory",
        str(root / "models"),
        "--output-directory",
        str(root / "output"),
        "--user-directory",
        str(root / "user"),
        "--disable-all-custom-nodes",
        "--disable-partner-nodes",
        "--use-pytorch-cross-attention",
        "--reserve-vram",
        "2",
        "--disable-auto-launch",
        "--disable-product-tips",
    ]
    environment = dict(
        os.environ,
        HF_HOME=str(root / "cache/huggingface"),
        HF_HUB_DISABLE_TELEMETRY="1",
        DO_NOT_TRACK="1",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
    )
    log = run_dir / "comfyui.log"
    print(f"Starting local H3 server; log: {log}", flush=True)
    with log.open("a") as handle:
        process = subprocess.Popen(
            command,
            cwd=root / "ComfyUI",
            env=environment,
            stdout=handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"H3 server exited. See {log}")
        try:
            client.request("/system_stats")
            return process
        except (urllib.error.URLError, TimeoutError):
            time.sleep(2)
    raise TimeoutError(f"H3 server did not become ready. See {log}")


def generate_source(
    client: ComfyClient,
    workflow: dict,
    save_id: str,
    state: dict,
    state_path: Path,
    source: Path,
    timeout: float,
) -> None:
    prompt_id = state["prompt_id"]
    history = client.request("/history/" + prompt_id)
    if prompt_id not in history and prompt_id not in client.queue_ids():
        client.require_idle()
        response = client.request("/prompt", {"prompt": workflow, "prompt_id": prompt_id})
        if response.get("prompt_id") != prompt_id:
            raise RuntimeError(f"ComfyUI did not accept the requested job identifier: {response}")
        state["stage"] = "generating"
        write_json(state_path, state)
    start = time.monotonic()
    while True:
        history = client.request("/history/" + prompt_id)
        if prompt_id in history:
            result = history[prompt_id]
            write_json(source.parent / "generation_history.json", result)
            if result["status"]["status_str"] != "success":
                raise RuntimeError(f"H3 generation failed: {json.dumps(result['status'])}")
            candidates = result["outputs"].get(save_id, {}).get("images", [])
            videos = [item for item in candidates if item["filename"].endswith(".mp4")]
            if len(videos) != 1:
                raise RuntimeError("H3 did not return exactly one MP4 video.")
            client.download(videos[0], source)
            state.update(stage="generated", source_sha256=sha256(source))
            write_json(state_path, state)
            return
        elapsed = time.monotonic() - start
        if elapsed >= timeout:
            raise TimeoutError("H3 is still running. Use --resume to reconnect to this job.")
        if int(elapsed) % 20 < 2:
            print(f"H3 generation running ({elapsed:.0f}s elapsed)...", flush=True)
        time.sleep(2)


def release_gpu(client: ComfyClient) -> None:
    try:
        client.require_idle()
    except urllib.error.URLError:
        return
    print("Releasing H3 models from GPU memory...", flush=True)
    client.request("/free", {"unload_models": True, "free_memory": True})
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        client.require_idle()
        stats = client.request("/system_stats")
        devices = [device for device in stats["devices"] if device["type"] == "cuda"]
        if all(device["torch_vram_total"] <= 256 * 1024**2 for device in devices):
            return
        time.sleep(2)
    raise TimeoutError("H3 GPU memory was not released. Stereo processing has not started.")


def validate_video(path: Path, width: int, height: int, frames: int) -> dict:
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        if (stream.width, stream.height) != (width, height) or stream.average_rate != 24:
            raise ValueError(f"Unexpected video dimensions or frame rate: {path}")
        count = 0
        for count, frame in enumerate(container.decode(video=0), 1):
            if abs(float(frame.time) - (count - 1) / 24) > 1e-5:
                raise ValueError(f"Nonuniform frame timing in {path}")
        if count != frames:
            raise ValueError(f"Expected {frames} frames, decoded {count}: {path}")
        audio_streams = len(container.streams.audio)
    return {
        "width": width,
        "height": height,
        "fps": 24,
        "frames": count,
        "audio_streams": audio_streams,
        "sha256": sha256(path),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    prompt = parser.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--prompt", help="Scene description, optionally including audio direction.")
    prompt.add_argument(
        "--prompt-file", type=Path, help="Read a multiline UTF-8 prompt from a file."
    )
    parser.add_argument("--output", type=Path, required=True, help="Full-SBS .mp4 output path.")
    parser.add_argument("--h3-root", type=Path, default=Path.home() / "AI/minimax-h3")
    parser.add_argument("--server", default="http://127.0.0.1:8188")
    parser.add_argument("--width", type=int, default=1344)
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument(
        "--frames", type=int, default=124, help="H3 frame count: 5 + 17*k; 124 is 5.17s."
    )
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20261026)
    parser.add_argument("--tile-size", type=int, default=576)
    parser.add_argument("--temporal-overlap", type=int, default=20)
    parser.add_argument(
        "--inpainter", choices=("m2svid", "depthdirector", "stereocrafter2"), default="m2svid"
    )
    parser.add_argument(
        "--depthdirector-root",
        type=Path,
        default=Path.home() / ".local/share/video_depth_inpainter/depthdirector",
    )
    parser.add_argument("--depthdirector-width", type=int, default=1280)
    parser.add_argument("--depthdirector-steps", type=int, default=30)
    parser.add_argument("--depthdirector-window", type=int, default=81)
    parser.add_argument("--depthdirector-overlap", type=int, default=20)
    parser.add_argument(
        "--stereocrafter2-root",
        type=Path,
        default=Path.home() / ".local/share/video_depth_inpainter/stereocrafter2",
    )
    parser.add_argument("--stereocrafter2-width", type=int, default=896)
    parser.add_argument("--stereocrafter2-steps", type=int, default=10)
    parser.add_argument("--stereocrafter2-window", type=int, default=81)
    parser.add_argument("--stereocrafter2-overlap", type=int, default=20)
    parser.add_argument("--stereocrafter2-repair-small-holes", action="store_true")
    parser.add_argument(
        "--depth-motion-stabilization",
        action="store_true",
        help="Experimental motion-aligned depth refinement; requires video-depth-anything.",
    )
    parser.add_argument(
        "--depth-surface-smoothing",
        action="store_true",
        help="Smooth small depth-surface variations while preserving large depth boundaries; "
        "requires video-depth-anything.",
    )
    parser.add_argument(
        "--stereo-work-dir",
        type=Path,
        help="Override the automatic intermediate-file location beside --output. "
        "With --save-stages, defaults to <video_name>_stages/raw/ in the output folder.",
    )
    parser.add_argument(
        "--depth-model",
        choices=("depth-pro", "video-depth-anything"),
        default="depth-pro",
        help="Use the existing Depth Pro backend or the tested metric video-depth model.",
    )
    parser.add_argument(
        "--video-depth-model-root",
        type=Path,
        default=Path.home() / ".local/share/video_depth_inpainter/video-depth-anything",
        help="Local Video Depth Anything installation with its verified installation.json.",
    )
    parser.add_argument("--generation-timeout", type=float, default=3600)
    parser.add_argument(
        "--save-stages",
        action="store_true",
        help="Save left, depth, warp, mask, and completed right videos plus raw stage artifacts.",
    )
    parser.add_argument(
        "--resume", action="store_true", help="Resume the same prompt/settings/output."
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print the plan without starting models."
    )
    args = parser.parse_args()
    if (
        args.depth_motion_stabilization or args.depth_surface_smoothing
    ) and args.depth_model != "video-depth-anything":
        parser.error("Depth refinement requires --depth-model video-depth-anything.")
    if args.depth_motion_stabilization and args.depth_surface_smoothing:
        parser.error("Choose either --depth-motion-stabilization or --depth-surface-smoothing.")
    if args.width < 128 or args.height < 128 or args.width % 64 or args.height % 64:
        parser.error("Width and height must be multiples of 64 and at least 128 pixels.")
    if not 5 <= args.frames <= 3600 or (args.frames - 5) % 17:
        parser.error("H3 requires 5 + 17*k frames (e.g. 22, 39, 124, 243).")
    if (
        args.steps <= 0
        or not 0 <= args.seed < 2**64
        or not math.isfinite(args.generation_timeout)
        or args.generation_timeout <= 0
    ):
        parser.error("Use positive steps/timeout and a seed in [0, 2**64).")
    if args.tile_size < 128 or args.tile_size % 64 or not 0 <= args.temporal_overlap < 25:
        parser.error("Tile size must be a multiple of 64 >=128; overlap must be 0-24.")
    if args.output.suffix.lower() != ".mp4":
        parser.error("--output must end in .mp4.")
    return args


def run(args: argparse.Namespace) -> None:
    prompt = args.prompt_file.read_text(encoding="utf-8") if args.prompt_file else args.prompt
    if not prompt.strip():
        raise ValueError("The prompt must not be empty.")
    output = args.output.expanduser().resolve()
    stages_dir = output.parent / f"{output.stem}_stages" if args.save_stages else None
    h3_root = args.h3_root.expanduser().resolve()
    template = json.loads((h3_root / "workflows/h3_garden.api.json").read_text())
    release = prepare_release(
        args.tile_size,
        args.temporal_overlap,
        depth_model=args.depth_model,
        model_root=args.video_depth_model_root,
        depth_motion_stabilization=args.depth_motion_stabilization,
        depth_surface_smoothing=args.depth_surface_smoothing,
        inpainter=args.inpainter,
        depthdirector={
            "model_root": args.depthdirector_root,
            "width": args.depthdirector_width,
            "steps": args.depthdirector_steps,
            "window_size": args.depthdirector_window,
            "overlap": args.depthdirector_overlap,
            "seed": args.seed % (2**63),
            "prompt": prompt,
        }
        if args.inpainter == "depthdirector"
        else None,
        stereocrafter2={
            "model_root": args.stereocrafter2_root,
            "width": args.stereocrafter2_width,
            "steps": args.stereocrafter2_steps,
            "window_size": args.stereocrafter2_window,
            "overlap": args.stereocrafter2_overlap,
            "repair_small_holes": args.stereocrafter2_repair_small_holes,
            "seed": args.seed % (2**63),
        }
        if args.inpainter == "stereocrafter2"
        else None,
    )
    identity = {
        "prompt": prompt,
        "width": args.width,
        "height": args.height,
        "frames": args.frames,
        "steps": args.steps,
        "seed": args.seed,
        "output": str(output),
        "h3_root": str(h3_root),
        "server": args.server,
        "workflow_template": template,
        "release": release,
    }
    if args.save_stages:
        identity["save_stages"] = True
    if args.stereo_work_dir is not None:
        identity["stereo_work_dir"] = str(args.stereo_work_dir.expanduser().resolve())
    if args.inpainter == "depthdirector":
        from inpainter.depthdirector import load_installation

        identity["depthdirector_installation"] = load_installation(
            Path(release["depthdirector"]["model_root"]), verify_hashes=True
        )
    elif args.inpainter == "stereocrafter2":
        from inpainter.stereocrafter2 import load_installation

        identity["stereocrafter2_installation"] = load_installation(
            Path(release["stereocrafter2"]["model_root"]), verify_hashes=True
        )
    if args.depth_model == "video-depth-anything":
        from temporal_depth.video_depth_anything import load_installation

        identity["video_depth_installation"] = load_installation(
            Path(release["video_depth_model_root"]), verify_checkpoint=True
        )
    client = ComfyClient(args.server)
    if args.dry_run:
        build_workflow(template, args, prompt, "dry-run")
        print(
            json.dumps(
                {
                    "output": str(output),
                    "stages_directory": str(stages_dir) if stages_dir else None,
                    "per_eye": [args.width, args.height],
                    "duration_seconds": args.frames / 24,
                    "fps": 24,
                    "steps": args.steps,
                    "tile_size": args.tile_size,
                    "temporal_overlap": args.temporal_overlap,
                    "depth_model": args.depth_model,
                    "inpainter": args.inpainter,
                    "depthdirector": release.get("depthdirector"),
                    "stereocrafter2": release.get("stereocrafter2"),
                    "prompt": prompt,
                },
                indent=2,
            )
        )
        return
    run_dir = output.parent / f".{output.stem}.run"
    state_path = run_dir / "run.json"
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if not args.resume or state["identity"] != identity:
            raise ValueError(
                "Run already exists or settings differ. "
                "Use --resume with the same settings, or a new --output."
            )
        if state.get("stage") == "complete" and output.is_file():
            if sha256(output) != state["output"]["sha256"]:
                raise ValueError("Completed output was modified. Choose a new --output.")
            stages_complete = not args.save_stages or bool(state.get("stage_files"))
            for path, digest in state.get("stage_files", {}).items():
                if not Path(path).is_file():
                    stages_complete = False
                elif sha256(Path(path)) != digest:
                    raise ValueError(f"Completed stage output was modified: {path}")
            if stages_complete:
                print(f"Already complete: {output}")
                if stages_dir:
                    print(f"Stage outputs: {stages_dir}")
                return
    else:
        if output.exists() or (run_dir.exists() and any(run_dir.iterdir())):
            raise FileExistsError(f"Output or run directory already exists: {output}")
        if stages_dir is not None and stages_dir.exists() and any(stages_dir.iterdir()):
            raise FileExistsError(f"Stage directory already exists: {stages_dir}")
        run_dir.mkdir(parents=True, exist_ok=True)
        state = {"identity": identity, "prompt_id": str(uuid.uuid4()), "stage": "prepared"}
        write_json(state_path, state)
    workflow, save_id = build_workflow(template, args, prompt, state["prompt_id"])
    write_json(run_dir / "workflow.api.json", workflow)
    release_path = run_dir / "release.yaml"
    release_path.write_text(yaml.safe_dump(release, sort_keys=False))
    source = run_dir / "source.mp4"
    owned_server = None
    try:
        if not source.is_file() or not state.get("source_sha256"):
            owned_server = ensure_server(client, h3_root, run_dir)
            print(
                f"Generating {args.frames / 24:.2f}s H3 scene at {args.width}x{args.height}...",
                flush=True,
            )
            generate_source(
                client, workflow, save_id, state, state_path, source, args.generation_timeout
            )
        elif sha256(source) != state["source_sha256"]:
            raise ValueError("Cached H3 source was modified. Choose a new output path.")
        state["source"] = validate_video(source, args.width, args.height, args.frames)
        release_gpu(client)
        if owned_server is not None:
            owned_server.terminate()
            owned_server.wait(timeout=30)
            owned_server = None
        state["stage"] = "stereo"
        write_json(state_path, state)
        command = [
            sys.executable,
            str(ROOT / "scripts/run_stereo_pipeline.py"),
            "--input",
            str(source),
            "--output",
            str(output),
            "--release",
            str(release_path),
            "--work-dir",
            str(
                args.stereo_work_dir.expanduser().resolve()
                if args.stereo_work_dir
                else (stages_dir / "raw" if stages_dir else run_dir / "stereo_work")
            ),
            "--working-width",
            "0",
            "--video-backend",
            "pyav",
            "--no-viewable-mp4",
            "--resume",
        ]
        if args.save_stages:
            command.append("--save-stages")
        print(f"Running depth estimation, stereo warping, and {args.inpainter}...", flush=True)
        subprocess.run(
            command,
            cwd=ROOT,
            check=True,
            env=dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"),
        )
        state["output"] = validate_video(output, args.width * 2, args.height, args.frames)
        if state["source"]["audio_streams"] != state["output"]["audio_streams"]:
            raise ValueError("Output audio-stream count does not match the generated source.")
        if stages_dir is not None:
            manifest_path = stages_dir / "manifest.json"
            manifest = json.loads(manifest_path.read_text())
            state["stage_files"] = {str(manifest_path): sha256(manifest_path)}
            for path in manifest["videos"].values():
                video = validate_video(Path(path), args.width, args.height, args.frames)
                state["stage_files"][path] = video["sha256"]
        state["stage"] = "complete"
        write_json(state_path, state)
        print(f"\nVR video: {output}\nOriginal H3 video: {source}\nRun record: {state_path}")
        if stages_dir is not None:
            print(f"Stage outputs and raw depth: {stages_dir}")
        print("Player mode: flat 3D / Full SBS / left-right.")
    finally:
        if owned_server is not None and owned_server.poll() is None:
            print(f"H3 server remains available at {client.server}; log: {run_dir / 'comfyui.log'}")


def main() -> None:
    args = parse_args()
    lock_path = ROOT / "artifacts/.prompt_to_stereo.lock"
    lock_path.parent.mkdir(exist_ok=True)
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(
                "Another prompt-to-stereo run is already using this project GPU."
            ) from error
        run(args)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError, subprocess.CalledProcessError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
