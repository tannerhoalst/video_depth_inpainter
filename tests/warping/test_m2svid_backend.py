from __future__ import annotations

from pathlib import Path

import pytest
import torch
from inpainter import (
    InpaintConditioning,
    M2SVideoConfig,
    M2SVideoInpainter,
    blend_temporal_overlap,
    temporal_window_starts,
)


def _conditioning(*, time: int, height: int, width: int, masked: bool) -> InpaintConditioning:
    left = torch.zeros((1, time, 3, height, width))
    warped = torch.full_like(left, 0.25)
    scalar = torch.zeros((1, time, height, width))
    boolean = torch.zeros_like(scalar, dtype=torch.bool)
    mask = torch.full_like(boolean, masked)
    return InpaintConditioning(
        left_video=left,
        warped_right=warped,
        target_depth=scalar,
        target_depth_valid=boolean,
        renderer_confidence=scalar,
        disocclusion=boolean,
        collision=boolean,
        edge_uncertainty=boolean,
        occluder_depth_lower_bound=scalar,
        occluder_bound_valid=boolean,
        mask=mask,
    )


class _FakeM2SVideoInpainter(M2SVideoInpainter):
    def _generate_window(
        self, left: torch.Tensor, warped: torch.Tensor, mask: torch.Tensor, seed: int
    ) -> torch.Tensor:
        del warped, mask, seed
        return torch.ones_like(left)


def test_temporal_and_spatial_stitching_normalizes_overlap_weights() -> None:
    inpainter = _FakeM2SVideoInpainter(
        M2SVideoConfig(tile_size=64, tile_overlap=16, temporal_overlap=5)
    )
    output = inpainter(_conditioning(time=30, height=96, width=96, masked=True))
    torch.testing.assert_close(output, torch.ones_like(output), atol=1e-6, rtol=0.0)


def test_tiles_without_holes_bypass_the_generator() -> None:
    conditioning = _conditioning(time=3, height=64, width=64, masked=False)
    inpainter = _FakeM2SVideoInpainter(M2SVideoConfig(tile_size=64, tile_overlap=16))
    output = inpainter(conditioning)
    torch.testing.assert_close(output, conditioning.warped_right, atol=0.0, rtol=0.0)


def test_spatial_tile_progress_reports_generated_and_copied_tiles() -> None:
    events: list[tuple[str, int, int, bool]] = []
    inpainter = _FakeM2SVideoInpainter(
        M2SVideoConfig(tile_size=64, tile_overlap=16),
        progress_callback=lambda *event: events.append(event),
    )

    inpainter(_conditioning(time=3, height=96, width=96, masked=False))

    assert inpainter.spatial_tile_count(96, 96) == 9
    assert events == [
        (phase, tile_index, 9, False)
        for tile_index in range(1, 10)
        for phase in ("start", "complete")
    ]


def test_missing_runtime_assets_fail_explicitly(tmp_path: Path) -> None:
    inpainter = M2SVideoInpainter(
        M2SVideoConfig(
            runtime_root=tmp_path / "runtime",
            model_config=tmp_path / "model.yaml",
            checkpoint=tmp_path / "model.pt",
            open_clip_checkpoint=tmp_path / "clip.bin",
        )
    )
    with pytest.raises(FileNotFoundError, match="Missing M2SVid runtime assets"):
        inpainter._ensure_model()  # noqa: SLF001


def test_default_runtime_is_packaged_with_licenses_and_model_config() -> None:
    config = M2SVideoConfig()

    assert config.runtime_root.is_dir()
    assert config.model_config.is_file()
    assert (config.runtime_root / "LICENSE-M2SVID").is_file()
    assert (config.runtime_root / "LICENSE-HI3D").is_file()
    assert (config.runtime_root / "PROVENANCE.md").is_file()


def test_released_checkpoint_mask_morphology_closes_small_known_islands() -> None:
    inpainter = M2SVideoInpainter(
        M2SVideoConfig(
            tile_size=64,
            tile_overlap=16,
            mask_closing_kernel=3,
            mask_dilation_kernel=1,
        )
    )
    mask = torch.ones((1, 1, 7, 7), dtype=torch.bool)
    mask[..., 3, 3] = False

    prepared = inpainter._prepare_mask(mask)  # noqa: SLF001

    assert prepared.all()


def test_rgb_zeroing_precedes_attention_mask_dilation() -> None:
    inpainter = M2SVideoInpainter(
        M2SVideoConfig(
            tile_size=64,
            tile_overlap=16,
            mask_closing_kernel=1,
            mask_dilation_kernel=3,
        )
    )
    mask = torch.zeros((1, 1, 7, 7), dtype=torch.bool)
    mask[..., 3, 3] = True

    rgb_zeroing, attention = inpainter._prepare_masks(mask)  # noqa: SLF001

    assert torch.equal(rgb_zeroing, mask)
    assert attention[..., 2:5, 2:5].all()
    assert int(attention.sum()) == 9


def test_temporal_window_schedule_has_declared_overlap_and_covers_tail() -> None:
    assert temporal_window_starts(55, 25, 5) == [0, 20, 30]


def test_temporal_overlap_blends_only_editable_pixels() -> None:
    previous = torch.zeros((1, 3, 1, 2, 2))
    current = torch.ones_like(previous)
    previous_mask = torch.zeros((1, 3, 2, 2), dtype=torch.bool)
    current_mask = torch.zeros_like(previous_mask)
    previous_mask[..., 0, 0] = True
    current_mask[..., 0, 0] = True
    current_mask[..., 0, 1] = True

    blended = blend_temporal_overlap(
        previous,
        current,
        previous_mask,
        current_mask,
    )

    assert torch.equal(blended[..., 1, 1], current[..., 1, 1])
    torch.testing.assert_close(
        blended[0, :, 0, 0, 0],
        torch.tensor([0.25, 0.5, 0.75]),
    )
    assert torch.equal(blended[..., 0, 1], previous[..., 0, 1])
