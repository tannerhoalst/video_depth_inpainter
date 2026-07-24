#!/usr/bin/env python3
"""Run the isolated, restartable geometry-to-Refiner pilot workflow."""

from __future__ import annotations

import argparse
import codecs
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Sequence

_STATE_SCHEMA = "pilot-training-state/v1"


@dataclass(frozen=True)
class Stage:
    name: str
    command: tuple[str, ...]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--state",
        type=Path,
        default=Path("artifacts/pilot_release/training_state.json"),
    )
    parser.add_argument("--start-at")
    parser.add_argument("--stop-after")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _stages(python: str) -> tuple[Stage, ...]:
    geometry_script = "scripts/geometry_engine/precompute_geometry.py"
    geometry_args = (
        "--config",
        "configs/geometry_engine/precompute.production.yaml",
        "--fps",
        "10",
        "--artifact-id",
        "geometry-v2-production",
        "--chunk-frames",
        "128",
        "--chunk-context",
        "8",
        "--resume",
    )
    return (
        Stage(
            "pilot_splits",
            (
                python,
                "scripts/pilot/build_pilot_splits.py",
                "--config",
                "configs/pilot/splits.yaml",
            ),
        ),
        Stage(
            "source_manifests",
            (
                python,
                "scripts/confidence/build_confidence_manifest.py",
                "--config",
                "configs/pilot/confidence_manifest.yaml",
                "--include-incomplete",
            ),
        ),
        *(
            Stage(
                f"geometry_{split}",
                (
                    python,
                    geometry_script,
                    "--manifest",
                    f"manifests/pilot/confidence/tartanairv2_{split}.json",
                    *geometry_args,
                ),
            )
            for split in ("train", "val", "test")
        ),
        Stage(
            "confidence_labels_and_mc",
            (
                python,
                "scripts/confidence/precompute_confidence_geometry_labels_corpus.py",
                "--config",
                "configs/pilot/precompute_geometry_labels.yaml",
            ),
        ),
        Stage(
            "confidence_manifests",
            (
                python,
                "scripts/confidence/build_confidence_manifest.py",
                "--config",
                "configs/pilot/confidence_manifest.yaml",
            ),
        ),
        Stage(
            "confidence_train",
            (
                python,
                "scripts/confidence/train_confidence_net.py",
                "--config",
                "configs/pilot/confidence_train.yaml",
            ),
        ),
        Stage(
            "confidence_calibrate",
            (
                python,
                "scripts/confidence/calibrate_confidence_net.py",
                "--config",
                "configs/pilot/confidence_calibrate.yaml",
            ),
        ),
        Stage(
            "confidence_evaluate",
            (
                python,
                "scripts/confidence/eval_confidence_net.py",
                "--config",
                "configs/pilot/confidence_eval.yaml",
            ),
        ),
        Stage(
            "confidence_predictions",
            (
                python,
                "scripts/confidence/precompute_confidence_predictions_splits.py",
                "--config",
                "configs/pilot/confidence_predictions.yaml",
            ),
        ),
        Stage(
            "refiner_manifests",
            (
                python,
                "scripts/refiner_ssm/build_joint_ssm_manifest.py",
                "--config",
                "configs/pilot/refiner_manifest.yaml",
            ),
        ),
        Stage(
            "refiner_inputs",
            (
                python,
                "scripts/refiner_ssm/precompute_ssm_corpus.py",
                "--config",
                "configs/pilot/refiner_precompute.yaml",
            ),
        ),
        Stage(
            "refiner_train",
            (
                python,
                "scripts/refiner_ssm/train_ssm_refiner_streaming.py",
                "--config",
                "configs/pilot/refiner_train.yaml",
            ),
        ),
        Stage(
            "refiner_evaluate",
            (
                python,
                "scripts/refiner_ssm/eval_ssm_refiner.py",
                "--config",
                "configs/pilot/refiner_eval.yaml",
            ),
        ),
        Stage(
            "refiner_report",
            (
                python,
                "scripts/refiner_ssm/check_refiner_promotion.py",
                "--evaluation",
                "reports/pilot/refiner_metrics_val.json",
                "--out",
                "reports/pilot/refiner_promotion_val.json",
                "--report-only",
            ),
        ),
    )


def _load_state(path: Path) -> dict[str, object]:
    if not path.exists():
        return {"schema": _STATE_SCHEMA, "completed": {}}
    state = json.loads(path.read_text(encoding="utf-8"))
    if state.get("schema") != _STATE_SCHEMA:
        raise ValueError(f"Unsupported pilot state schema in {path}.")
    if not isinstance(state.get("completed"), dict):
        raise ValueError(f"Invalid completed-stage mapping in {path}.")
    return state


def _write_state(path: Path, state: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _validate_calibration(root: Path) -> None:
    path = root / "artifacts/geometry_calibration/production_calibration.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not bool(payload.get("locked")) or int(payload.get("sample_count", 0)) < 1000:
        raise RuntimeError("Production geometry calibration is not locked from >=1000 pairs.")
    if not (root / "configs/geometry_engine/precompute.production.yaml").exists():
        raise FileNotFoundError("Missing locked production geometry configuration.")


def _select_stages(
    stages: Sequence[Stage], start_at: str | None, stop_after: str | None
) -> Sequence[Stage]:
    names = [stage.name for stage in stages]
    if start_at is not None and start_at not in names:
        raise ValueError(f"Unknown --start-at stage {start_at!r}; choose from {names}.")
    if stop_after is not None and stop_after not in names:
        raise ValueError(f"Unknown --stop-after stage {stop_after!r}; choose from {names}.")
    start = names.index(start_at) if start_at is not None else 0
    stop = names.index(stop_after) + 1 if stop_after is not None else len(stages)
    if stop < start:
        raise ValueError("--stop-after precedes --start-at.")
    return stages[start:stop]


def _run_stage(root: Path, stage: Stage, log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.setdefault("XDG_CACHE_HOME", "/tmp/video-depth-cache")
    environment.setdefault("PYTHONUNBUFFERED", "1")
    environment.setdefault("TQDM_MININTERVAL", "1")
    terminal_columns = shutil.get_terminal_size(fallback=(100, 24)).columns
    environment["TQDM_NCOLS"] = str(min(max(1, terminal_columns - 1), 120))
    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        log.write(f"\n[{datetime.now(UTC).isoformat()}] {' '.join(stage.command)}\n")
        process = subprocess.Popen(
            stage.command,
            cwd=root,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=False,
            bufsize=0,
        )
        assert process.stdout is not None
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        while chunk := os.read(process.stdout.fileno(), 64 * 1024):
            text = decoder.decode(chunk)
            sys.stdout.write(text)
            sys.stdout.flush()
            log.write(text)
        tail = decoder.decode(b"", final=True)
        if tail:
            sys.stdout.write(tail)
            sys.stdout.flush()
            log.write(tail)
        return_code = process.wait()
    if return_code != 0:
        raise subprocess.CalledProcessError(return_code, stage.command)


def main() -> None:
    args = _parse_args()
    root = Path(__file__).resolve().parents[1]
    _validate_calibration(root)
    stages = _select_stages(_stages(sys.executable), args.start_at, args.stop_after)
    state_path = args.state if args.state.is_absolute() else root / args.state
    state = _load_state(state_path)
    completed = state["completed"]
    assert isinstance(completed, dict)

    for stage_index, stage in enumerate(stages, start=1):
        command = list(stage.command)
        previous = completed.get(stage.name)
        if previous is not None:
            if not isinstance(previous, dict) or previous.get("command") != command:
                raise RuntimeError(
                    f"Completed stage {stage.name!r} was recorded with a different command."
                )
            print(f"[skip {stage_index}/{len(stages)}] {stage.name}", flush=True)
            continue
        print(
            f"[run {stage_index}/{len(stages)}] {stage.name}: {' '.join(command)}",
            flush=True,
        )
        if args.dry_run:
            continue
        _run_stage(root, stage, state_path.parent / "logs" / f"{stage.name}.log")
        completed[stage.name] = {
            "command": command,
            "completed_at": datetime.now(UTC).isoformat(),
        }
        _write_state(state_path, state)


if __name__ == "__main__":
    main()
