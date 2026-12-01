import runpy
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

PREPARE = (
    Path(__file__).resolve().parents[2] / "scripts/data_prep_tartanairv2/prepare_tartanairv2.py"
)


@pytest.mark.parametrize("camera", ["lcam_front", "rcam_left", "lcam_custom0_pinhole"])
def test_prepare_metric_depth(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, camera: str) -> None:
    sequence = tmp_path / "raw/Scene/Data_easy/P000"
    images = sequence / f"image_{camera}"
    depths = sequence / f"depth_{camera}"
    images.mkdir(parents=True)
    depths.mkdir()
    (sequence / f"pose_{camera}.txt").write_text("".join(f"{i} 0 0 0 0 0 1\n" for i in range(3)))

    # A frontoparallel plane with distinct low and high mantissa bytes.
    z = np.full((3, 5), 3.1415927, dtype="<f4")
    source = z
    if camera == "lcam_custom0_pinhole":
        y, x = np.indices(z.shape, dtype=np.float32)
        source = z * np.sqrt(1 + ((x - 2) / 2) ** 2 + ((y - 1) / 2) ** 2)
    for frame in range(3):
        Image.new("RGB", (5, 3)).save(images / f"{frame:06d}_{camera}.png")
    assert cv2.imwrite(
        str(depths / f"000000_{camera}_depth.png"), source.view(np.uint8).reshape(3, 5, 4)
    )
    np.save(depths / f"000001_{camera}_depth.npy", source * 2)
    np.savez_compressed(depths / f"000002_{camera}_depth.npz", depth=source * 4)

    output = tmp_path / "prepared"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(PREPARE),
            "--tartanair-root",
            str(tmp_path / "raw"),
            "--out-root",
            str(output),
            "--camera-name",
            camera,
            "--fx",
            "2",
        ],
    )
    runpy.run_path(str(PREPARE), run_name="__main__")

    for frame in range(3):
        actual = np.load(output / f"Scene_easy_P000_{camera}/depth/{frame:06d}.npy")
        assert actual.dtype == np.float32
        np.testing.assert_array_max_ulp(
            actual, z * (2**frame), maxulp=1 if camera == "lcam_custom0_pinhole" else 0
        )

    prepared = output / f"Scene_easy_P000_{camera}"
    np.testing.assert_array_equal(np.load(prepared / "poses.npy")[:, 0, 3], np.arange(3))
    for frame in range(3):
        assert (prepared / f"image/{frame:06d}.png").resolve().stem == f"{frame:06d}_{camera}"

    monkeypatch.setattr(sys, "argv", [*sys.argv, "--max-frames", "1"])
    with pytest.raises(ValueError, match="fresh output directory"):
        runpy.run_path(str(PREPARE), run_name="__main__")
    assert np.load(prepared / "poses.npy").shape[0] == 3

    (depths / f"000002_{camera}_depth.npz").unlink()
    with pytest.raises(ValueError, match=r"missing depth for \[2"):
        runpy.run_path(str(PREPARE), run_name="__main__")
    (images / "000001_duplicate.jpg").touch()
    with pytest.raises(ValueError, match="Duplicate frame ID 1"):
        runpy.run_path(str(PREPARE), run_name="__main__")
