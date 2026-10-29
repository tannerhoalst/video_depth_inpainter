import cv2
import numpy as np
import pytest
from temporal_depth.surface_smoothing import run_surface_smoothing, smooth_depth_surface


def test_surface_noise_is_reduced_without_blending_foreground_into_background():
    rng = np.random.default_rng(19)
    expected = np.full((80, 120), 30, np.float32)
    expected[:, 60:] = 100
    noisy = expected + rng.normal(0, 1, expected.shape).astype(np.float32)
    refined_depth = smooth_depth_surface(60 / noisy, 60)
    refined_disparity = 60 / refined_depth
    assert np.std(refined_disparity - expected) < 0.15 * np.std(noisy - expected)
    # Even immediately beside the boundary, the two surfaces retain their separation.
    np.testing.assert_allclose(refined_disparity[:, 59:61], expected[:, 59:61], atol=0.3)
    assert refined_depth.dtype == np.float32
    assert np.isfinite(refined_depth).all() and np.all(refined_depth >= 0.05)


@pytest.mark.parametrize("value", [np.nan, np.inf, 0, -1, 0.01])
def test_invalid_metric_depth_is_rejected(value):
    with pytest.raises(ValueError, match="metric optical-z"):
        smooth_depth_surface(np.full((16, 16), value, np.float32), 60)


def test_shot_baselines_cache_repair_and_input_identity(tmp_path):
    source = tmp_path / "raw"
    source.mkdir()
    depths = [np.full((32, 48), distance, np.float32) for distance in (0.6, 3)]
    for index, depth in enumerate(depths):
        np.save(source / f"{index:06d}.npy", depth)
    intrinsics = tmp_path / "K.npy"
    np.save(intrinsics, np.tile([[100, 0, 24], [0, 100, 16], [0, 0, 1]], (2, 1, 1)))
    destination = tmp_path / "refined"
    options = dict(requested_baseline_m=0.065, maximum_angular_parallax_deg=2)
    arguments = source, intrinsics, [0, 1, 2], destination
    original_threads = cv2.getNumThreads()
    report = run_surface_smoothing(*arguments, **options)
    assert cv2.getNumThreads() == original_threads
    selections = report["reference_baselines"]
    assert selections[0]["reference_baseline_m"] < selections[1]["reference_baseline_m"]
    for index, depth in enumerate(depths):
        np.testing.assert_allclose(np.load(destination / f"{index:06d}.npy"), depth, rtol=1e-5)
    assert run_surface_smoothing(*arguments, **options)["resumed"]
    (destination / "000001.npy").write_bytes(b"interrupted")
    repaired = run_surface_smoothing(*arguments, **options)
    assert repaired["output_sha256"] == report["output_sha256"]
    np.save(source / "000000.npy", depths[0] * 1.01)
    with pytest.raises(ValueError, match="inputs/settings changed"):
        run_surface_smoothing(*arguments, **options)


@pytest.mark.parametrize("boundaries", [[0, 0, 2], [0, 1], [1, 2]])
def test_invalid_shot_coverage_is_rejected(tmp_path, boundaries):
    intrinsics = tmp_path / "K.npy"
    np.save(intrinsics, np.tile(np.eye(3), (2, 1, 1)))
    with pytest.raises(ValueError, match="shot boundaries"):
        run_surface_smoothing(
            tmp_path,
            intrinsics,
            boundaries,
            tmp_path / "unused",
            requested_baseline_m=0.065,
            maximum_angular_parallax_deg=2,
        )
