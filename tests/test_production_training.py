from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path


def _load_training_module():
    script = Path(__file__).parents[1] / "scripts" / "run_production_training.py"
    spec = importlib.util.spec_from_file_location("run_production_training", script)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(spec.name, None)
    return module


def test_production_stages_bootstrap_manifests_before_geometry() -> None:
    module = _load_training_module()
    stages = module._stages("python")
    names = [stage.name for stage in stages]

    assert names[:4] == [
        "source_manifests",
        "geometry_train",
        "geometry_val",
        "geometry_test",
    ]
    source_command = stages[0].command
    assert source_command[-1] == "--include-incomplete"


def test_production_stages_rebuild_strict_manifests_before_training() -> None:
    module = _load_training_module()
    stages = module._stages("python")
    names = [stage.name for stage in stages]

    labels = names.index("confidence_labels_and_mc")
    strict_manifests = names.index("confidence_manifests")
    confidence_train = names.index("confidence_train")
    assert labels < strict_manifests < confidence_train
    assert "--include-incomplete" not in stages[strict_manifests].command


def test_stage_runner_preserves_carriage_return_progress(tmp_path: Path, capsys) -> None:
    module = _load_training_module()
    stage = module.Stage(
        "progress",
        (
            sys.executable,
            "-c",
            (
                "import sys; "
                "sys.stdout.write('progress 0%\\rprogress 50%\\rprogress 100%\\n'); "
                "sys.stdout.flush()"
            ),
        ),
    )
    log_path = tmp_path / "progress.log"

    module._run_stage(tmp_path, stage, log_path)

    expected = "progress 0%\rprogress 50%\rprogress 100%\n"
    assert capsys.readouterr().out == expected
    assert expected.encode() in log_path.read_bytes()


def test_stage_runner_propagates_terminal_width(
    tmp_path: Path,
    capsys,
    monkeypatch,
) -> None:
    module = _load_training_module()
    monkeypatch.setattr(
        module.shutil,
        "get_terminal_size",
        lambda fallback: os.terminal_size((88, 24)),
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

    assert capsys.readouterr().out == "87\n"
