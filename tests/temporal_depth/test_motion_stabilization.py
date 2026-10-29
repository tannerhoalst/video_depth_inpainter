from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from temporal_depth.motion_stabilization import refine_depth_frame, run_motion_stabilization


def _grid(height=64, width=96):
    y, x = np.mgrid[:height, :width].astype(np.float32)
    return np.stack((x, y), axis=-1)


def test_consistent_neighbors_reduce_noise_without_changing_unsupported_border():
    grid = _grid()
    shape = grid.shape[:2]
    gray = np.full(shape, 100, np.float32)
    depth = np.full(shape, 1.02, np.float32)
    zero = np.zeros(shape, np.float32)
    frames = [(gray, np.ones(shape, np.float32), zero) for _ in range(5)]
    frames[2] = (gray, depth, zero)
    refined, supported = refine_depth_frame(
        2, 0, 5, frames.__getitem__, lambda *args: np.zeros_like(grid), grid
    )
    assert 1.0 < refined[30, 40] < 1.01
    assert supported[30, 40]
    assert np.array_equal(refined[:2], depth[:2])
    assert np.max(np.abs(refined / depth - 1)) <= 0.020001


@pytest.mark.parametrize("failure", ["appearance", "depth", "flow", "edge"])
def test_rejects_unreliable_matches_and_occlusions(failure):
    grid = _grid()
    shape = grid.shape[:2]
    gray = np.full(shape, 100, np.float32)
    depth = np.ones(shape, np.float32)
    edge = np.zeros(shape, np.float32)
    other_gray = np.zeros_like(gray) if failure == "appearance" else gray
    other_depth = np.full(shape, 2 if failure == "depth" else 1.04, np.float32)
    other_edge = np.ones_like(edge) if failure == "edge" else edge
    frames = [(gray, depth, edge), (other_gray, other_depth, other_edge)]
    flow = np.ones_like(grid) if failure == "flow" else np.zeros_like(grid)
    refined, supported = refine_depth_frame(0, 0, 2, frames.__getitem__, lambda *a: flow, grid)
    assert not supported.any()
    assert np.array_equal(refined, depth)


def test_single_frame_shot_never_reads_across_a_cut():
    grid = _grid()
    depth = np.full(grid.shape[:2], 1.2345, np.float32)

    def frame(index):
        assert index == 5
        return np.zeros_like(depth), depth, np.zeros_like(depth)

    def flow(*args):
        pytest.fail("No temporal flow is allowed across single-frame shot cuts.")

    refined, supported = refine_depth_frame(5, 5, 6, frame, flow, grid)
    assert np.array_equal(refined, depth) and not supported.any()


def test_experimental_edge_refinement_still_rejects_different_surfaces():
    grid = _grid()
    gray = np.full(grid.shape[:2], 100, np.float32)
    depth = np.full_like(gray, 0.7)
    other = np.full_like(gray, 0.72)
    other[:, 60:] = 3.0
    edge = np.ones_like(gray)
    frames = [(gray, depth, edge), (gray, other, edge)]
    callbacks = frames.__getitem__, lambda *args: np.zeros_like(grid)
    protected, _ = refine_depth_frame(0, 0, 2, *callbacks, grid)
    refined, supported = refine_depth_frame(
        0,
        0,
        2,
        *callbacks,
        grid,
        protect_depth_edges=False,
        maximum_relative_depth_change=0.05,
    )
    assert np.array_equal(protected, depth)
    assert 0.7 < refined[30, 40] < 0.72 and supported[30, 40]
    assert np.array_equal(refined[:, 60:], depth[:, 60:])
    assert not supported[:, 60:].any()


def test_motion_depth_cache_repairs_corruption_and_rejects_changed_inputs(tmp_path):
    depth_dir = tmp_path / "raw"
    depth_dir.mkdir()
    frames = []
    for index in range(2):
        path = tmp_path / f"{index:06d}.png"
        Image.new("RGB", (96, 64), (80, 100, 120)).save(path)
        frames.append(path)
        np.save(depth_dir / f"{index:06d}.npy", np.full((64, 96), 1 + index, np.float32))
    destination = tmp_path / "refined"
    report = run_motion_stabilization(frames, depth_dir, [0, 1, 2], destination)
    assert report["frame_count"] == 2
    assert run_motion_stabilization(frames, depth_dir, [0, 1, 2], destination)["resumed"]
    (destination / "000001.npy").write_bytes(b"interrupted output")
    repaired = run_motion_stabilization(frames, depth_dir, [0, 1, 2], destination)
    assert repaired["output_sha256"] == report["output_sha256"]
    np.save(depth_dir / "000000.npy", np.full((64, 96), 1.5, np.float32))
    with pytest.raises(ValueError, match="inputs/settings changed"):
        run_motion_stabilization(frames, depth_dir, [0, 1, 2], destination)


def test_requires_complete_ordered_shot_boundaries(tmp_path):
    with pytest.raises(ValueError, match="coverage"):
        run_motion_stabilization([], tmp_path, [0, 1], tmp_path / "unused")
    with pytest.raises(ValueError, match="increase"):
        run_motion_stabilization([Path("unused")] * 2, tmp_path, [0, 0, 2], tmp_path / "unused")
