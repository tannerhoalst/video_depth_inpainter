from __future__ import annotations

import pytest
import torch
from refiner_ssm.guided_upsample import ConvexUpsampler


def test_convex_upsampler_stride4_shape_contract() -> None:
    upsampler = ConvexUpsampler(up_factor=4)
    delta_low = torch.randn((2, 3, 1, 5, 7), dtype=torch.float32)
    mask = torch.randn((2, 3, 4 * 4 * 9, 5, 7), dtype=torch.float32)
    out = upsampler(delta_low, mask)
    assert tuple(out.shape) == (2, 3, 1, 20, 28)
    assert torch.isfinite(out).all()


def test_convex_upsampler_rejects_bad_mask_channels() -> None:
    upsampler = ConvexUpsampler(up_factor=4)
    delta_low = torch.randn((1, 1, 1, 4, 4), dtype=torch.float32)
    bad_mask = torch.randn((1, 1, 9, 4, 4), dtype=torch.float32)
    with pytest.raises(ValueError, match="Expected mask channels 144"):
        _ = upsampler(delta_low, bad_mask)

