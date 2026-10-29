from __future__ import annotations

from pathlib import Path

import pytest
import torch
from inpainter import (
    GeometryAdapterConfig,
    InpaintConditioning,
    M2SVideoConfig,
    M2SVideoGeometryAdapter,
    M2SVideoInpainter,
    blend_temporal_overlap,
    build_geometry_conditioning,
    geometry_adapter_checkpoint_payload,
    load_geometry_adapter_checkpoint,
    temporal_window_starts,
)
from inpainter.geometry_adapter import sha256_file
from inpainter.m2svid import _load_inference_checkpoint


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
        self,
        left: torch.Tensor,
        warped: torch.Tensor,
        mask: torch.Tensor,
        initial_noise: torch.Tensor,
        conditioning_noise: torch.Tensor,
        geometry: torch.Tensor | None,
    ) -> torch.Tensor:
        del warped, mask, initial_noise, conditioning_noise, geometry
        return torch.ones_like(left)


def test_temporal_and_spatial_stitching_normalizes_overlap_weights() -> None:
    inpainter = _FakeM2SVideoInpainter(
        M2SVideoConfig(tile_size=64, tile_overlap=16, temporal_overlap=5)
    )
    output = inpainter(_conditioning(time=30, height=96, width=96, masked=True))
    torch.testing.assert_close(output, torch.ones_like(output), atol=1e-6, rtol=0.0)


def test_tiles_without_holes_bypass_the_generator() -> None:
    conditioning = _conditioning(time=3, height=64, width=64, masked=False)
    inpainter = _FakeM2SVideoInpainter(
        M2SVideoConfig(tile_size=64, tile_overlap=16, generate_all_tiles=False)
    )
    output = inpainter(conditioning)
    torch.testing.assert_close(output, conditioning.warped_right, atol=0.0, rtol=0.0)


def test_generate_all_tiles_returns_model_predictions_without_holes() -> None:
    events: list[tuple[str, int, int, bool]] = []
    conditioning = _conditioning(time=3, height=64, width=64, masked=False)
    inpainter = _FakeM2SVideoInpainter(
        M2SVideoConfig(
            tile_size=64,
            tile_overlap=16,
            generate_all_tiles=True,
        ),
        progress_callback=lambda *event: events.append(event),
    )

    output = inpainter(conditioning)

    torch.testing.assert_close(output, torch.ones_like(output), atol=0.0, rtol=0.0)
    assert events == [("start", 1, 1, True), ("complete", 1, 1, True)]


def test_spatial_tile_progress_reports_generated_and_copied_tiles() -> None:
    events: list[tuple[str, int, int, bool]] = []
    inpainter = _FakeM2SVideoInpainter(
        M2SVideoConfig(tile_size=64, tile_overlap=16, generate_all_tiles=False),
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

    assert config.tile_size == 320
    assert config.generate_all_tiles is True
    assert config.runtime_root.is_dir()
    assert config.model_config.is_file()
    assert (config.runtime_root / "LICENSE-M2SVID").is_file()
    assert (config.runtime_root / "LICENSE-HI3D").is_file()
    assert (config.runtime_root / "PROVENANCE.md").is_file()


@pytest.mark.parametrize("fps", [0.0, -1.0, float("nan"), float("inf")])
def test_frame_rate_conditioning_rejects_invalid_rates(fps: float) -> None:
    with pytest.raises(ValueError, match="fps_condition"):
        M2SVideoConfig(fps_condition=fps)


def test_inference_checkpoint_excludes_only_training_lpips_state(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    model = torch.nn.Linear(2, 1)
    expected_weight = torch.full_like(model.weight, 0.25)
    expected_bias = torch.full_like(model.bias, -0.5)
    checkpoint = tmp_path / "m2svid.pt"
    torch.save(
        {
            "module": {
                "module.weight": expected_weight,
                "module.bias": expected_bias,
                "module.loss_fn.lpips.scaling_layer.shift": torch.zeros(3),
            }
        },
        checkpoint,
    )

    excluded = _load_inference_checkpoint(model, checkpoint)

    assert excluded == 1
    torch.testing.assert_close(model.weight, expected_weight)
    torch.testing.assert_close(model.bias, expected_bias)
    output = capsys.readouterr().out
    assert "excluded 1 training-only LPIPS tensor" in output
    assert "unexpected" not in output.lower()


def test_inference_checkpoint_rejects_real_incompatibilities(tmp_path: Path) -> None:
    model = torch.nn.Linear(2, 1)
    checkpoint = tmp_path / "m2svid.pt"
    torch.save(
        {
            "module": {
                "module.weight": torch.zeros_like(model.weight),
                "module.not_a_model_parameter": torch.zeros(1),
            }
        },
        checkpoint,
    )

    with pytest.raises(RuntimeError, match="missing=.*bias.*unexpected=.*not_a_model_parameter"):
        _load_inference_checkpoint(model, checkpoint)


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
        torch.sin((torch.arange(3) + 0.5) / 3 * (torch.pi / 2)).square(),
    )
    assert torch.equal(blended[..., 0, 1], previous[..., 0, 1])


def test_global_frame_noise_is_identical_across_overlapping_windows() -> None:
    inpainter = M2SVideoInpainter(M2SVideoConfig(tile_size=64, tile_overlap=16))
    first = inpainter._initial_noise(  # noqa: SLF001
        torch.arange(20, 25).unsqueeze(0),
        8,
        12,
        device=torch.device("cpu"),
    )
    second = inpainter._initial_noise(  # noqa: SLF001
        torch.arange(23, 28).unsqueeze(0),
        8,
        12,
        device=torch.device("cpu"),
    )

    torch.testing.assert_close(first[:, 3:], second[:, :2], atol=0.0, rtol=0.0)


class _NoiseCaptureInpainter(M2SVideoInpainter):
    def __init__(self) -> None:
        super().__init__(M2SVideoConfig(tile_size=64, tile_overlap=16))
        self.noise_tiles: list[torch.Tensor] = []
        self.conditioning_noise_tiles: list[torch.Tensor] = []

    def _generate_window(
        self,
        left: torch.Tensor,
        warped: torch.Tensor,
        mask: torch.Tensor,
        initial_noise: torch.Tensor,
        conditioning_noise: torch.Tensor,
        geometry: torch.Tensor | None,
    ) -> torch.Tensor:
        del warped, mask, geometry
        self.noise_tiles.append(initial_noise.clone())
        self.conditioning_noise_tiles.append(conditioning_noise.clone())
        return torch.ones_like(left)


def test_spatial_tiles_crop_one_global_latent_field() -> None:
    inpainter = _NoiseCaptureInpainter()
    conditioning = _conditioning(time=1, height=96, width=96, masked=True)

    inpainter(conditioning)

    first = inpainter.noise_tiles[0]
    second = inpainter.noise_tiles[1]
    starts = inpainter._axis_starts(128, 64, 16)  # noqa: SLF001
    latent_overlap = (starts[0] + 64 - starts[1]) // 8
    torch.testing.assert_close(
        first[..., -latent_overlap:],
        second[..., :latent_overlap],
        atol=0.0,
        rtol=0.0,
    )
    conditioning_first = inpainter.conditioning_noise_tiles[0]
    conditioning_second = inpainter.conditioning_noise_tiles[1]
    torch.testing.assert_close(
        conditioning_first[..., -latent_overlap:],
        conditioning_second[..., :latent_overlap],
        atol=0.0,
        rtol=0.0,
    )
    assert not torch.equal(first, conditioning_first)


def test_zero_initialized_geometry_adapter_is_exactly_neutral() -> None:
    adapter = M2SVideoGeometryAdapter()
    geometry = torch.randn((1, 2, 9, 64, 64))

    residuals = adapter(geometry, latent_height=8, latent_width=8)

    assert tuple(residuals) == adapter.config.injection_blocks
    assert all(torch.count_nonzero(residual) == 0 for residual in residuals.values())


def test_geometry_conditioning_has_bounded_declared_channels() -> None:
    conditioning = _conditioning(time=2, height=8, width=8, masked=True)
    conditioning.target_depth.fill_(2.0)
    conditioning.target_depth_valid.fill_(True)
    conditioning.occluder_depth_lower_bound.fill_(3.0)
    conditioning.occluder_bound_valid.fill_(True)

    geometry = build_geometry_conditioning(
        conditioning,
        GeometryAdapterConfig(),
    )

    assert geometry.shape == (1, 2, 9, 8, 8)
    assert torch.isfinite(geometry).all()
    assert float(geometry[:, :, 0].abs().max()) <= 1.0
    assert float(geometry[:, :, 6].abs().max()) <= 1.0


def test_geometry_adapter_checkpoint_pins_exact_base_model(tmp_path: Path) -> None:
    base = tmp_path / "m2svid.pt"
    base.write_bytes(b"pinned-base")
    adapter = M2SVideoGeometryAdapter()
    checkpoint = tmp_path / "adapter.pt"
    torch.save(
        geometry_adapter_checkpoint_payload(
            adapter,
            base_checkpoint_sha256=sha256_file(base),
        ),
        checkpoint,
    )

    loaded, metadata = load_geometry_adapter_checkpoint(
        checkpoint,
        expected_checkpoint_sha256=sha256_file(checkpoint),
        base_checkpoint=base,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )

    assert loaded.config == adapter.config
    assert metadata["base_checkpoint_sha256"] == sha256_file(base)

    base.write_bytes(b"different-base")
    with pytest.raises(ValueError, match="different M2SVid"):
        load_geometry_adapter_checkpoint(
            checkpoint,
            expected_checkpoint_sha256=sha256_file(checkpoint),
            base_checkpoint=base,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
