from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np


def _load_module() -> ModuleType:
    path = Path(__file__).resolve().parents[1] / "scripts" / "export_stereo_diagnostics.py"
    spec = importlib.util.spec_from_file_location("export_stereo_diagnostics_test", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


diagnostics = _load_module()


def test_depth_colormap_uses_one_locked_range_and_marks_invalid_black() -> None:
    depth = np.array([[1.0, 2.0, 4.0, 0.0]], dtype=np.float32)

    rgb = diagnostics._depth_to_rgb(  # noqa: SLF001
        depth,
        near_m=1.0,
        far_m=4.0,
    )

    assert rgb.shape == (1, 4, 3)
    assert rgb.dtype == np.uint8
    assert not np.array_equal(rgb[0, 0], rgb[0, 2])
    np.testing.assert_array_equal(rgb[0, 3], np.zeros(3, dtype=np.uint8))


def test_overview_has_two_rows_and_three_columns() -> None:
    frame = np.zeros((12, 20, 3), dtype=np.uint8)

    overview = diagnostics._overview(  # noqa: SLF001
        [(str(index), frame) for index in range(6)],
        panel_width=10,
        panel_height=6,
    )

    assert overview.shape == (12, 30, 3)
    assert overview.dtype == np.uint8


def test_mask_visualization_is_magenta() -> None:
    mask = np.array([[False, True]])

    rgb = diagnostics._mask_rgb(mask)  # noqa: SLF001

    np.testing.assert_array_equal(rgb[0, 0], (0, 0, 0))
    np.testing.assert_array_equal(rgb[0, 1], (255, 0, 255))


def test_raw_depth_source_routes_depth_pro_directly() -> None:
    sequence = Path("/work/sequence")

    root, pattern = diagnostics._depth_source(sequence, "raw")  # noqa: SLF001

    assert root == sequence / "depthpro"
    assert pattern == "mono_depth_{index:06d}.npy"


def test_stabilized_depth_source_uses_refined_artifacts() -> None:
    sequence = Path("/work/sequence")

    root, pattern = diagnostics._depth_source(sequence, "stabilized")  # noqa: SLF001

    assert root == sequence / "stabilized_depth"
    assert pattern == "{index:06d}.npy"


def test_smoother_diagnostics_follow_render_identity_when_workdir_moves() -> None:
    root, pattern = diagnostics._depth_source(  # noqa: SLF001
        Path("/new/sequence"), "stabilized", Path("/original/sequence/rgbd-symmetric")
    )
    assert root == Path("/new/sequence/rgbd-symmetric")
    assert pattern.format(index=8) == "000008.npy"
