from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from refiner_ssm.io_common import (
    apply_camera_convention,
    list_rgb_frames,
    load_depth_array,
    load_pose_array,
)


def test_list_rgb_frames_sorts_and_filters(tmp_path: Path) -> None:
    (tmp_path / "b.jpg").write_bytes(b"")
    (tmp_path / "a.png").write_bytes(b"")
    (tmp_path / "note.txt").write_text("x")

    files = list_rgb_frames(tmp_path)
    assert [path.name for path in files] == ["a.png", "b.jpg"]


def test_list_rgb_frames_raises_on_empty_dir(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="No RGB frames found"):
        _ = list_rgb_frames(tmp_path)


def test_load_depth_array_supports_npy_npz_and_images(tmp_path: Path) -> None:
    arr = np.arange(9, dtype=np.float32).reshape(3, 3)
    np.save(tmp_path / "depth.npy", arr)
    np.savez(tmp_path / "depth.npz", values=arr + 1.0)
    Image.fromarray(np.full((3, 3), 7, dtype=np.uint8)).save(tmp_path / "depth.png")

    npy = load_depth_array(tmp_path / "depth.npy")
    npz = load_depth_array(tmp_path / "depth.npz")
    img = load_depth_array(tmp_path / "depth.png")

    assert npy.dtype == np.float32
    assert npz.dtype == np.float32
    assert img.dtype == np.float32
    np.testing.assert_allclose(npy, arr)
    np.testing.assert_allclose(npz, arr + 1.0)
    np.testing.assert_allclose(img, np.full((3, 3), 7, dtype=np.float32))


def test_load_pose_array_validates_shape(tmp_path: Path) -> None:
    good = np.repeat(np.eye(4, dtype=np.float32)[None], 2, axis=0)
    bad = np.zeros((2, 4, 3), dtype=np.float32)
    np.save(tmp_path / "good.npy", good)
    np.save(tmp_path / "bad.npy", bad)

    loaded = load_pose_array(tmp_path / "good.npy")
    assert loaded.shape == (2, 4, 4)
    assert loaded.dtype == np.float32

    with pytest.raises(ValueError, match="Expected poses"):
        _ = load_pose_array(tmp_path / "bad.npy")


def test_apply_camera_convention_flips_y_and_z() -> None:
    poses = np.repeat(np.eye(4, dtype=np.float32)[None], 1, axis=0)
    converted = apply_camera_convention(poses)
    expected = poses.copy()
    expected[:, 1, 1] = -1.0
    expected[:, 2, 2] = -1.0
    np.testing.assert_allclose(converted, expected)
