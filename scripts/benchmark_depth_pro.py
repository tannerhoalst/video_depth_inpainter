#!/usr/bin/env python3
"""Benchmark and profile Depth Pro with reproducible CUDA stage measurements."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Sequence

import depth_pro
import numpy as np
import torch
from PIL import Image
from torch.profiler import ProfilerActivity, profile, record_function


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Machine-readable JSON report.")
    parser.add_argument(
        "--input",
        type=Path,
        help="Optional image; otherwise use seeded RGB noise.",
    )
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument(
        "--precision",
        choices=("float32", "bfloat16", "float16"),
        default="bfloat16",
    )
    parser.add_argument("--compile", action="store_true", help="Compile the invoked forward graph.")
    parser.add_argument(
        "--channels-last",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--flash-attention",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--focal-length-px",
        type=float,
        default=1500.0,
        help="Known focal length. Set to 0 to benchmark the FOV-estimation path.",
    )
    parser.add_argument("--torch-trace", type=Path, help="Optional Chrome-format PyTorch trace.")
    parser.add_argument(
        "--nsight-output",
        type=Path,
        help="Optional Nsight Systems output prefix; the CLI re-executes itself under nsys.",
    )
    parser.add_argument(
        "--nsight-timeout-seconds",
        type=float,
        default=300.0,
        help="Maximum time allowed for Nsight collection and report conversion.",
    )
    parser.add_argument("--_nsight-child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.width < 1 or args.height < 1:
        parser.error("--width and --height must be positive")
    if args.iterations < 1 or args.warmup < 0:
        parser.error("--iterations must be positive and --warmup non-negative")
    if args.focal_length_px < 0:
        parser.error("--focal-length-px must be non-negative")
    if args.nsight_timeout_seconds <= 0:
        parser.error("--nsight-timeout-seconds must be positive")
    return args


def _without_nsight_parent_args(argv: Sequence[str]) -> list[str]:
    child: list[str] = []
    skip_next = False
    for argument in argv:
        if skip_next:
            skip_next = False
            continue
        if argument == "--nsight-output":
            skip_next = True
            continue
        if argument.startswith("--nsight-output="):
            continue
        child.append(argument)
    return [*child, "--_nsight-child"]


def _run_under_nsight(args: argparse.Namespace) -> None:
    nsys = shutil.which("nsys")
    if nsys is None:
        raise FileNotFoundError("--nsight-output requires Nsight Systems (`nsys`) on PATH.")
    assert args.nsight_output is not None
    args.nsight_output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        nsys,
        "profile",
        "--force-overwrite=true",
        "--sample=none",
        "--trace=cuda,nvtx,osrt,cudnn,cublas",
        f"--output={args.nsight_output}",
        sys.executable,
        str(Path(__file__).resolve()),
        *_without_nsight_parent_args(sys.argv[1:]),
    ]
    process = subprocess.Popen(command, start_new_session=True)
    try:
        return_code = process.wait(timeout=args.nsight_timeout_seconds)
    except subprocess.TimeoutExpired as exc:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        raise TimeoutError(
            "Nsight Systems did not finish collection/report conversion within "
            f"{args.nsight_timeout_seconds:g}s."
        ) from exc
    if return_code != 0:
        raise subprocess.CalledProcessError(return_code, command)
    expected_report = args.nsight_output.with_suffix(".nsys-rep")
    if not expected_report.is_file():
        raise RuntimeError(
            "Nsight Systems exited without creating the requested .nsys-rep file. "
            "Run `nsys status --environment`; incomplete installations may leave only a "
            "temporary .qdstrm capture."
        )


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _git_metadata() -> dict[str, Any]:
    def run(*arguments: str) -> str | None:
        result = subprocess.run(
            ["git", *arguments],
            capture_output=True,
            text=True,
            check=False,
        )
        return result.stdout.strip() if result.returncode == 0 else None

    status = run("status", "--porcelain")
    return {
        "commit": run("rev-parse", "HEAD"),
        "dirty": bool(status) if status is not None else None,
    }


def _software_and_hardware(device: torch.device) -> dict[str, Any]:
    properties = torch.cuda.get_device_properties(device)
    driver_result = subprocess.run(
        [
            "nvidia-smi",
            f"--id={device.index or 0}",
            "--query-gpu=driver_version",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    def version(package: str) -> str | None:
        try:
            return importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            return None

    return {
        "system": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "git": _git_metadata(),
        },
        "software": {
            "torch": torch.__version__,
            "torchvision": version("torchvision"),
            "timm": version("timm"),
            "cuda_runtime": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "nvidia_driver": (
                driver_result.stdout.strip() if driver_result.returncode == 0 else None
            ),
        },
        "gpu": {
            "name": properties.name,
            "index": device.index or 0,
            "compute_capability": f"{properties.major}.{properties.minor}",
            "total_memory_bytes": properties.total_memory,
            "multiprocessor_count": properties.multi_processor_count,
        },
    }


def _input_frame(args: argparse.Namespace) -> torch.Tensor:
    if args.input is None:
        generator = torch.Generator(device="cpu").manual_seed(args.seed)
        return torch.randint(
            0,
            256,
            (3, args.height, args.width),
            dtype=torch.uint8,
            generator=generator,
            pin_memory=True,
        )
    with Image.open(args.input) as image:
        rgb = image.convert("RGB").resize((args.width, args.height), Image.Resampling.BILINEAR)
        array = np.asarray(rgb, dtype=np.uint8).copy()
    return torch.from_numpy(array).permute(2, 0, 1).contiguous().pin_memory()


def _event_pair() -> tuple[torch.cuda.Event, torch.cuda.Event]:
    return torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)


def _run_once(
    model: depth_pro.DepthPro,
    frame_cpu: torch.Tensor,
    *,
    device: torch.device,
    focal_length_px: float | None,
    annotate: bool,
) -> tuple[dict[str, float], torch.Tensor]:
    stage_events: dict[str, tuple[torch.cuda.Event, torch.cuda.Event]] = {}
    wall_start = time.perf_counter()

    h2d_start, h2d_end = _event_pair()
    stage_events["host_to_device"] = (h2d_start, h2d_end)
    context = record_function("host_to_device") if annotate else nullcontext()
    with context:
        h2d_start.record()
        frame_cuda = frame_cpu.to(device=device, non_blocking=True)
        h2d_end.record()

    preprocess_start, preprocess_end = _event_pair()
    stage_events["preprocess"] = (preprocess_start, preprocess_end)
    context = record_function("preprocess") if annotate else nullcontext()
    with context:
        preprocess_start.record()
        model_input = (
            frame_cuda.to(dtype=torch.float32).div_(255.0).mul_(2.0).sub_(1.0).unsqueeze(0)
        )
        preprocess_end.record()

    inference_start, inference_end = _event_pair()
    stage_events["inference"] = (inference_start, inference_end)
    context = record_function("depth_pro_inference") if annotate else nullcontext()
    with context:
        inference_start.record()
        prediction = model.infer(model_input, f_px=focal_length_px)
        inference_end.record()

    d2h_start, d2h_end = _event_pair()
    stage_events["device_to_host"] = (d2h_start, d2h_end)
    context = record_function("device_to_host") if annotate else nullcontext()
    with context:
        d2h_start.record()
        depth_cpu = torch.empty_like(prediction["depth"], device="cpu", pin_memory=True)
        depth_cpu.copy_(prediction["depth"], non_blocking=True)
        d2h_end.record()

    d2h_end.synchronize()
    timings = {
        name: start.elapsed_time(end) for name, (start, end) in stage_events.items()
    }
    timings["end_to_end_wall"] = (time.perf_counter() - wall_start) * 1000.0
    return timings, depth_cpu


def _summary(samples: Sequence[float]) -> dict[str, float]:
    ordered = sorted(samples)
    p95_index = min(len(ordered) - 1, max(0, int(np.ceil(0.95 * len(ordered))) - 1))
    return {
        "mean_ms": statistics.fmean(samples),
        "median_ms": statistics.median(samples),
        "minimum_ms": min(samples),
        "p95_ms": ordered[p95_index],
    }


def _benchmark(args: argparse.Namespace) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("Depth Pro benchmarking requires CUDA.")
    device = torch.device(f"cuda:{args.gpu_id}")
    torch.cuda.set_device(device)
    dtype = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }[args.precision]
    autocast_dtype = None if dtype == torch.float32 else dtype
    focal_length_px = args.focal_length_px or None

    setup_started = time.perf_counter()
    model, _ = depth_pro.create_model_and_transforms(
        device=device,
        precision=None,
        autocast_dtype=autocast_dtype,
        enable_flash_attention=args.flash_attention,
        compile_model=args.compile,
        channels_last=args.channels_last,
    )
    model.eval()
    model_setup_s = time.perf_counter() - setup_started
    frame_cpu = _input_frame(args)
    fused_attention_blocks = sum(
        1 for module in model.modules() if getattr(module, "fused_attn", False)
    )

    warmup_started = time.perf_counter()
    with torch.inference_mode():
        for _ in range(args.warmup):
            _run_once(
                model,
                frame_cpu,
                device=device,
                focal_length_px=focal_length_px,
                annotate=False,
            )
    warmup_s = time.perf_counter() - warmup_started

    torch.cuda.reset_peak_memory_stats(device)
    samples: dict[str, list[float]] = {
        "host_to_device": [],
        "preprocess": [],
        "inference": [],
        "device_to_host": [],
        "end_to_end_wall": [],
    }
    measured_started = time.perf_counter()
    last_depth: torch.Tensor | None = None
    try:
        with torch.inference_mode():
            for _ in range(args.iterations):
                timings, last_depth = _run_once(
                    model,
                    frame_cpu,
                    device=device,
                    focal_length_px=focal_length_px,
                    annotate=args._nsight_child,
                )
                for name, value in timings.items():
                    samples[name].append(value)
    finally:
        torch.cuda.synchronize(device)
    measured_s = time.perf_counter() - measured_started
    assert last_depth is not None

    peak_allocated = torch.cuda.max_memory_allocated(device)
    peak_reserved = torch.cuda.max_memory_reserved(device)
    report = {
        "schema_version": "depth-pro-benchmark-v1",
        **_software_and_hardware(device),
        "configuration": {
            "input": str(args.input.resolve()) if args.input is not None else "seeded-rgb-noise",
            "width": args.width,
            "height": args.height,
            "iterations": args.iterations,
            "warmup_iterations": args.warmup,
            "seed": args.seed,
            "precision": args.precision,
            "model_parameter_precision": "float32",
            "autocast": args.precision != "float32",
            "compile": args.compile,
            "compile_mode": "reduce-overhead" if args.compile else None,
            "compile_fullgraph": False if args.compile else None,
            "channels_last": args.channels_last,
            "flash_attention": args.flash_attention,
            "fused_attention_blocks": fused_attention_blocks,
            "focal_length_px": focal_length_px,
            "model_loading_included_in_throughput": False,
            "running_under_nsight": args._nsight_child,
        },
        "timing": {
            "model_setup_s": model_setup_s,
            "warmup_s": warmup_s,
            "measurement_wall_s": measured_s,
            "model_inference_fps_from_median": 1000.0 / statistics.median(samples["inference"]),
            "end_to_end_fps": args.iterations / measured_s,
            "stages": {name: _summary(values) for name, values in samples.items()},
        },
        "memory": {
            "peak_allocated_bytes": peak_allocated,
            "peak_reserved_bytes": peak_reserved,
        },
        "output": {
            "shape": list(last_depth.shape),
            "dtype": str(last_depth.dtype),
            "minimum_m": float(last_depth.min()),
            "maximum_m": float(last_depth.max()),
            "mean_m": float(last_depth.float().mean()),
        },
    }

    if args.torch_trace is not None:
        args.torch_trace.parent.mkdir(parents=True, exist_ok=True)
        with torch.inference_mode(), profile(
            activities=(ProfilerActivity.CPU, ProfilerActivity.CUDA),
            record_shapes=True,
            profile_memory=True,
        ) as torch_profile:
            _run_once(
                model,
                frame_cpu,
                device=device,
                focal_length_px=focal_length_px,
                annotate=True,
            )
        torch_profile.export_chrome_trace(str(args.torch_trace))
        report["torch_trace"] = str(args.torch_trace.resolve())

    _atomic_json(args.output, report)
    return report


def main() -> None:
    args = _parse_args()
    if args.nsight_output is not None and not args._nsight_child:
        _run_under_nsight(args)
        return
    report = _benchmark(args)
    timing = report["timing"]
    memory = report["memory"]
    print(
        f"Depth Pro: {timing['model_inference_fps_from_median']:.2f} model fps, "
        f"{timing['end_to_end_fps']:.2f} staged fps, "
        f"{memory['peak_allocated_bytes'] / 2**30:.2f} GiB peak allocated"
    )
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
