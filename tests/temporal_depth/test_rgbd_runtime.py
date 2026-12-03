import numpy as np
import pytest
import torch
from PIL import Image
from temporal_depth.rgbd_runtime import WEIGHTS, load_finalist, smooth_shots

from temporal_depth import rgbd_runtime


@pytest.mark.parametrize("method", WEIGHTS)
def test_shot_endpoints_match_direct_masked_inference(tmp_path, method):
    raw_dir = tmp_path / "depthpro"
    raw_dir.mkdir()
    images = []
    depths = []
    for i, metres in enumerate((1.0, 4.0, 9.0, 90.0)):
        image = tmp_path / f"{i}.png"
        Image.new("RGB", (9, 7), (0, 0, 0)).save(image)
        images.append(image)
        depth = np.full((7, 9), metres, dtype=np.float32)
        depth[0, 0] = 0.0
        np.save(raw_dir / f"mono_depth_{i:06d}.npy", depth)
        depths.append(torch.from_numpy(depth))
    device = torch.device("cpu")
    out = tmp_path / method
    kwargs = dict(method=method, device=device, resume=True)
    identity = smooth_shots(images, raw_dir, out, [0, 3, 4], **kwargs)
    model = load_finalist(method, device)
    for i in range(4):
        start, stop = (0, 3) if i < 3 else (3, 4)
        window = torch.zeros(1, 5, 7, 9)
        for slot, j in enumerate(range(i - 2, i + 3)):
            if start <= j < stop:
                window[0, slot] = depths[j]
        with torch.no_grad():
            expected = model(torch.zeros(1, 5, 3, 7, 9), window, window > 0)[0]
        np.testing.assert_allclose(np.load(out / f"{i:06d}.npy"), expected, rtol=1e-5)

    # Corrupt a completed output, then change an input. Both must invalidate cache reuse.
    path = out / "000003.npy"
    path.write_bytes(b"incomplete")
    assert smooth_shots(images, raw_dir, out, [0, 3, 4], **kwargs) == identity
    assert np.load(path)[1, 1] == pytest.approx(90.0)
    np.save(raw_dir / "mono_depth_000003.npy", np.full((7, 9), 30.0, np.float32))
    assert smooth_shots(images, raw_dir, out, [0, 3, 4], **kwargs) != identity
    assert np.load(path)[1, 1] == pytest.approx(30.0)


@pytest.mark.parametrize("method", WEIGHTS)
def test_tiling_matches_whole_frame_at_edges_and_seams(method):
    rng = torch.Generator().manual_seed(17)
    rgb = torch.rand(5, 3, 13, 17, generator=rng)
    depth = torch.rand(5, 13, 17, generator=rng) + 1
    valid = torch.rand(5, 13, 17, generator=rng) > 0.12
    device = torch.device("cpu")
    model = load_finalist(method, device)
    with torch.no_grad():
        expected = model(rgb[None], depth[None], valid[None])[0]
    tiled = rgbd_runtime._predict(model, rgb, depth, valid, device, tile=6)  # noqa: SLF001
    torch.testing.assert_close(tiled, expected)
