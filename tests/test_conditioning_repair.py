import numpy as np
import pytest
from inpainter.conditioning_repair import repair_isolated_holes


def test_repairs_small_interior_gaps_and_preserves_known_pixels():
    rgb = np.full((80, 120, 3), (72, 104, 136), dtype=np.uint8)
    mask = np.zeros((80, 120), bool)
    mask[20:25, 20:25] = True
    mask[20:25, 28:33] = True  # Adjacent small holes can be filled together.
    damaged = rgb.copy()
    damaged[mask] = 0
    before = damaged.copy()
    repaired, subset = repair_isolated_holes(damaged, mask)
    assert np.array_equal(subset, mask)
    assert np.array_equal(damaged, before)
    assert np.array_equal(repaired[~mask], rgb[~mask])
    assert np.max(np.abs(repaired[mask].astype(int) - rgb[mask].astype(int))) <= 3


def test_preserves_borders_large_holes_and_their_neighboring_gaps():
    rgb = np.full((100, 140, 3), 128, np.uint8)
    mask = np.zeros((100, 140), bool)
    mask[:4, 10:14] = True
    mask[20:70, 20:50] = True
    mask[30:35, 53:58] = True  # Large missing region enters the support neighborhood.
    mask[70:86, 100:116] = True  # Small area, but too far from known support inside.
    rgb[mask] = 0
    repaired, subset = repair_isolated_holes(rgb, mask)
    assert not subset.any()
    assert np.array_equal(repaired, rgb)


@pytest.mark.parametrize("mask_value", [False, True])
def test_empty_or_entirely_missing_frames_are_unchanged(mask_value):
    rgb = np.full((32, 48, 3), 73, np.uint8)
    mask = np.full(rgb.shape[:2], mask_value, bool)
    repaired, subset = repair_isolated_holes(rgb, mask)
    assert not subset.any()
    assert np.array_equal(repaired, rgb)


def test_requires_matching_rgb_and_boolean_mask():
    with pytest.raises(ValueError, match="uint8"):
        repair_isolated_holes(np.zeros((10, 10, 3)), np.zeros((10, 10), bool))
    with pytest.raises(ValueError, match="matching RGB"):
        repair_isolated_holes(np.zeros((10, 10, 3), np.uint8), np.zeros((9, 10), bool))
