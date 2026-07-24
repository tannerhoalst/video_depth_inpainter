from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path


def _load_script(relative_path: str, module_name: str):
    script = Path(__file__).parents[1] / relative_path
    spec = importlib.util.spec_from_file_location(module_name, script)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    script_dir = str(script.parent)
    added_to_path = script_dir not in sys.path
    if added_to_path:
        sys.path.insert(0, script_dir)
    try:
        spec.loader.exec_module(module)
    finally:
        if added_to_path:
            sys.path.remove(script_dir)
        sys.modules.pop(spec.name, None)
    return module


def test_pilot_selector_prioritizes_short_scene_diversity(monkeypatch) -> None:
    module = _load_script("scripts/pilot/build_pilot_splits.py", "build_pilot_splits_test")
    entries = [
        {"name": "SceneA_easy_P000_lcam_front", "frames": 100},
        {"name": "SceneA_easy_P001_lcam_front", "frames": 20},
        {"name": "SceneB_easy_P000_lcam_front", "frames": 30},
        {"name": "SceneC_easy_P000_lcam_front", "frames": 40},
        {"name": "SceneD_easy_P000_lcam_front", "frames": 10},
    ]
    monkeypatch.setattr(module, "_frame_count", lambda entry: entry["frames"])

    selected = module.select_diverse_short_sequences(entries, 3)

    assert [entry["name"] for entry, _ in selected] == [
        "SceneD_easy_P000_lcam_front",
        "SceneA_easy_P001_lcam_front",
        "SceneB_easy_P000_lcam_front",
    ]


def test_pilot_label_filter_reads_requested_splits(tmp_path: Path) -> None:
    module = _load_script(
        "scripts/confidence/precompute_confidence_geometry_labels_corpus.py",
        "pilot_label_filter_test",
    )
    path = tmp_path / "splits.json"
    path.write_text(
        json.dumps(
            {
                "splits": {
                    "train": ["train_a", "train_b"],
                    "val": ["val_a"],
                    "test": ["test_a"],
                }
            }
        ),
        encoding="utf-8",
    )

    selected = module._selected_sequence_names(path, "train,val")

    assert selected == {"train_a", "train_b", "val_a"}


def test_pilot_workflow_is_isolated_and_complete() -> None:
    module = _load_script("scripts/run_pilot_training.py", "run_pilot_training_test")
    stages = module._stages("python")
    names = [stage.name for stage in stages]

    assert names == [
        "pilot_splits",
        "source_manifests",
        "geometry_train",
        "geometry_val",
        "geometry_test",
        "confidence_labels_and_mc",
        "confidence_manifests",
        "confidence_train",
        "confidence_calibrate",
        "confidence_evaluate",
        "confidence_predictions",
        "refiner_manifests",
        "refiner_inputs",
        "refiner_train",
        "refiner_evaluate",
        "refiner_report",
    ]
    assert "configs/geometry_engine/precompute.production.yaml" in stages[2].command
    assert "geometry-v2-production" in stages[2].command
    config_arguments = {
        argument for stage in stages for argument in stage.command if argument.endswith(".yaml")
    }
    assert config_arguments - {"configs/geometry_engine/precompute.production.yaml"} == {
        argument for argument in config_arguments if argument.startswith("configs/pilot/")
    }
    assert stages[-1].command[-1] == "--report-only"


def test_pilot_runner_propagates_terminal_width(
    tmp_path: Path,
    capsys,
    monkeypatch,
) -> None:
    module = _load_script("scripts/run_pilot_training.py", "run_pilot_width_test")
    monkeypatch.setattr(
        module.shutil,
        "get_terminal_size",
        lambda fallback: os.terminal_size((72, 24)),
    )
    stage = module.Stage(
        "terminal_width",
        (
            sys.executable,
            "-c",
            "import os; print(os.environ['TQDM_NCOLS'])",
        ),
    )

    module._run_stage(tmp_path, stage, tmp_path / "terminal_width.log")

    assert capsys.readouterr().out == "71\n"
