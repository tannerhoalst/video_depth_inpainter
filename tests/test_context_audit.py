from __future__ import annotations

import sys
from pathlib import Path

import av
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "inpainter"))
from audit_spatial_context import (  # noqa: E402
    AuditVideoWriter,
    pad_conditioning_to_tile,
    resize_conditioning,
    tile_layout,
)
from measure_context_audit import (  # noqa: E402
    masked_stats,
    pair_maps,
    seam_masks,
    weighted_summary,
)


def test_motion_compensation_removes_translation_but_retains_new_content():
    previous = torch.arange(30).reshape(1, 5, 6).float().expand(3, -1, -1)
    current = previous.roll(1, dims=-1).clone()
    flow = torch.zeros(2, 5, 6)
    flow[0] = -1
    error, valid = pair_maps(current, previous, flow, torch.ones(5, 6, dtype=torch.bool))
    assert not valid[:, 0].any()
    assert error[valid].max() < 1e-6
    current[:, 2, 3] += 5
    error, valid = pair_maps(current, previous, flow, valid)
    assert error[2, 3] == 5


def test_empty_region_is_missing_not_zero():
    assert masked_stats(torch.ones(2, 2), torch.zeros(2, 2, dtype=torch.bool)) == {
        "mean": None,
        "p95": None,
        "count": 0,
    }
    assert weighted_summary([], "error")["mean"] is None


def test_summary_is_pixel_weighted():
    rows = [{"error": {"mean": 1.0, "count": 1}}, {"error": {"mean": 3.0, "count": 3}}]
    assert weighted_summary(rows, "error")["mean"] == 2.5


@pytest.mark.parametrize("shape", [(540, 960), (960, 540), (580, 960)])
def test_aligned_layout_covers_frame_without_changing_tile_count(shape):
    original = tile_layout(*shape, 320)
    aligned = tile_layout(*shape, 320, aligned=True)
    assert aligned["count"] == original["count"]
    for dimension, axis in zip(shape, ("y_starts", "x_starts"), strict=True):
        starts = aligned[axis]
        assert starts[0] == 0
        assert all(x % 8 == 0 for x in starts)
        assert all(b - a <= 320 for a, b in zip(starts, starts[1:]))
        assert starts[-1] + 320 >= dimension


def test_seam_crossings_use_actual_balanced_tile_positions():
    flow = torch.zeros(2, 10, 30)
    flow[0] = -2
    layout = {"tile": 20, "x_starts": [0, 10], "y_starts": [0]}
    band, crossing = seam_masks(flow, layout, (10, 30))
    assert crossing[:, 10:12].all()
    assert crossing[:, 20:22].all()
    assert not crossing[:, :10].any()
    assert band[:, 10].all()


def test_low_resolution_preserves_aspect_and_thin_holes_with_shared_padding():
    left = torch.ones(1, 2, 3, 80, 160, dtype=torch.float16)
    warped = left * 0.5
    mask = torch.zeros(1, 2, 80, 160, dtype=torch.bool)
    mask[:, :, 20, 40] = True
    resized_left, resized_warp, resized_mask, crop = resize_conditioning(left, warped, mask, 64)
    assert crop == (32, 64)
    assert resized_left.shape == (1, 2, 3, 64, 64)
    assert resized_mask.any()
    assert torch.equal(resized_left, resized_warp * 2)
    assert mask.sum() == 2


def test_diagnostic_video_has_exact_frame_count_rate_and_even_dimensions(tmp_path):
    path = tmp_path / "inspection.mp4"
    writer = AuditVideoWriter(path, width=33, height=49, fps=25.0)
    try:
        for index in range(3):
            writer.write(np.full((49, 33, 3), 50 + index * 50, dtype=np.uint8))
    finally:
        writer.close()
    with av.open(str(path)) as reader:
        assert float(reader.streams.video[0].average_rate) == 25.0
        frames = list(reader.decode(video=0))
    assert len(frames) == 3
    assert all((frame.width, frame.height) == (34, 50) for frame in frames)


def test_native_576_padding_preserves_every_real_pixel_and_unlocks_requested_tile():
    left = torch.arange(960 * 540).reshape(1, 1, 1, 960, 540).float().expand(-1, -1, 3, -1, -1)
    warped = left + 1
    mask = torch.zeros(1, 1, 960, 540, dtype=torch.bool)
    mask[..., -1] = True
    padded_left, padded_warp, padded_mask = pad_conditioning_to_tile(left, warped, mask, 576)
    assert padded_left.shape == (1, 1, 3, 960, 576)
    assert torch.equal(padded_left[..., :540], left)
    assert torch.equal(padded_warp[..., :540], warped)
    assert torch.equal(padded_mask[..., :540], mask)
    assert torch.equal(padded_left[..., 540:], left[..., -1:].expand(-1, -1, -1, -1, 36))
    assert padded_mask[..., 540:].all()
    layout = tile_layout(*padded_left.shape[-2:], 576)
    assert layout == {"tile": 576, "y_starts": [0, 384], "x_starts": [0], "count": 2}
    unchanged = pad_conditioning_to_tile(left, warped, mask, 512)
    assert unchanged[0] is left and unchanged[1] is warped and unchanged[2] is mask
