from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType


def _load_module() -> ModuleType:
    path = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "inpainter"
        / "run_mask_radius_ablation.py"
    )
    spec = importlib.util.spec_from_file_location("mask_radius_ablation_test", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ablation = _load_module()


def test_completed_report_requires_the_requested_radius(tmp_path: Path) -> None:
    report_path = tmp_path / "variant.report.json"
    report_path.write_text(
        json.dumps(
            {
                "renderer_mask_dilation_px": 2,
                "known_pixel_max_absolute_error": 0.0,
            }
        ),
        encoding="utf-8",
    )

    assert ablation._completed_report(report_path, 1) is None  # noqa: SLF001
    report = ablation._completed_report(report_path, 2)  # noqa: SLF001
    assert report is not None
    assert report["known_pixel_max_absolute_error"] == 0.0


def test_release_assets_are_resolved_before_variant_snapshot(tmp_path: Path) -> None:
    config = tmp_path / "release.yaml"
    config.write_text(
        "\n".join(
            (
                "inpainter_checkpoint: ../checkpoints/m2svid.pt",
                "open_clip_checkpoint: ../checkpoints/clip.bin",
                "geometry_adapter_checkpoint: null",
            )
        ),
        encoding="utf-8",
    )

    release = ablation._load_release(config)  # noqa: SLF001

    assert Path(release["inpainter_checkpoint"]).is_absolute()
    assert Path(release["open_clip_checkpoint"]).is_absolute()
    assert release["geometry_adapter_checkpoint"] is None
