from __future__ import annotations

import numpy as np
import pytest
import torch
from image_inpainter.cli import build_parser, resolve_settings, validate_paths
from image_inpainter.depth import VirtualDepthConfig, relative_to_virtual_depth
from image_inpainter.pipeline import StereoImagePipeline
from image_inpainter.text import (
    apply_text_depth,
    load_text_mask,
    refine_text_regions,
    select_caption_regions,
)
from image_inpainter.visualization import disparity_diagnostics, save_geometry_preview
from inpainter.pipeline import InpaintMaskConfig
from PIL import Image


def test_relative_calibration_preserves_order_and_is_scale_invariant():
    prediction = torch.linspace(1, 8, 240).reshape(12, 20)
    config = VirtualDepthConfig(1, 4)
    depth, metadata = relative_to_virtual_depth(prediction, config)
    scaled, _ = relative_to_virtual_depth(prediction * 100, config)
    torch.testing.assert_close(depth, scaled)
    assert depth.min() == 1 and depth.max() == 4
    assert (depth.flatten().diff() >= 0).all()
    assert metadata["units"] == "virtual-metres"
    assert not metadata["flat_prediction"]
    half, _ = relative_to_virtual_depth(prediction, VirtualDepthConfig(1, 4, 0.5))
    assert half.reciprocal().max() - half.reciprocal().min() == pytest.approx(0.375)
    flat, _ = relative_to_virtual_depth(prediction, VirtualDepthConfig(1, 4, 0))
    torch.testing.assert_close(flat, torch.full_like(flat, 1.6))


def test_relative_calibration_does_not_amplify_nearly_flat_noise():
    prediction = torch.ones(12, 20) + torch.linspace(0, 0.0001, 240).reshape(12, 20)
    depth, metadata = relative_to_virtual_depth(prediction, VirtualDepthConfig())
    assert metadata["flat_prediction"]
    assert depth.unique().numel() == 1


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf")])
def test_invalid_relative_depth_fails(value):
    prediction = torch.ones(8, 8)
    prediction[0, 0] = value
    with pytest.raises(ValueError, match="positive finite"):
        relative_to_virtual_depth(prediction, VirtualDepthConfig())


@pytest.mark.parametrize("settings", [(0, 4, 1), (4, 1, 1), (1, 4, 2), (1, 4, float("nan"))])
def test_invalid_virtual_calibration_fails(settings):
    with pytest.raises(ValueError):
        VirtualDepthConfig(*settings)


def test_disparity_diagnostics_distinguish_card_shift_from_relief(tmp_path):
    depth = np.full((12, 20), 2, dtype=np.float32)
    disparity, metadata = disparity_diagnostics(depth, 40, 0.1)
    np.testing.assert_array_equal(disparity, 2)
    assert metadata["near_flat"] and metadata["relief_p98_minus_p2_px"] == 0
    depth[:, 10:] = 4
    disparity, metadata = disparity_diagnostics(depth, 40, 0.1)
    assert not metadata["near_flat"]
    assert metadata["relief_p98_minus_p2_px"] == 1
    path = tmp_path / "geometry.png"
    save_geometry_preview(path, depth, disparity, "virtual-metres")
    with Image.open(path) as preview:
        assert preview.width > depth.shape[1]


def test_profile_defaults_and_explicit_overrides():
    parser = build_parser()
    base = ["--input", "input.png", "--output-dir", "out"]
    backend, _, composition, text = resolve_settings(parser.parse_args(base))
    assert (backend, composition, text) == ("depth-pro", "generated-full", "off")
    backend, _, composition, text = resolve_settings(
        parser.parse_args(base + ["--profile", "illustration"])
    )
    assert (backend, composition, text) == ("da3", "masked-exact", "preserve")
    backend, _, composition, text = resolve_settings(
        parser.parse_args(
            base
            + [
                "--profile",
                "illustration",
                "--depth-backend",
                "depth-pro",
                "--composition",
                "generated-full",
                "--text-mode",
                "off",
            ]
        )
    )
    assert (backend, composition, text) == ("depth-pro", "generated-full", "off")


@pytest.mark.parametrize(
    "options",
    [
        ["--text-depth-m", "1"],
        ["--depth-strength", "0.5"],
        ["--depth-backend", "da3", "--depth-resolution", "501"],
        ["--text-mask", "mask.png", "--text-mode", "off"],
    ],
)
def test_invalid_cli_combinations_fail_before_inference(options):
    args = build_parser().parse_args(["--input", "in.png", "--output-dir", "out", *options])
    with pytest.raises(ValueError):
        resolve_settings(args)


def test_manual_mask_scaling_and_protection_from_overwrite(tmp_path):
    source = tmp_path / "input.png"
    Image.new("RGB", (40, 24)).save(source)
    mask = np.zeros((24, 40), dtype=np.uint8)
    mask[:, 20:] = 255
    mask_path = tmp_path / "text_mask.png"
    Image.fromarray(mask).save(mask_path)
    loaded = load_text_mask(mask_path, Image.new("RGB", (20, 12)), [40, 24])
    assert loaded[:, 10:].all() and not loaded[:, :10].any()
    with pytest.raises(ValueError, match="match"):
        load_text_mask(mask_path, Image.new("RGB", (16, 16)), [32, 32])
    args = build_parser().parse_args(
        [
            "--input",
            str(source),
            "--output-dir",
            str(tmp_path),
            "--text-mask",
            str(mask_path),
            "--overwrite",
        ]
    )
    with pytest.raises(ValueError, match="Text-mask input"):
        validate_paths(args)


def test_text_refinement_keeps_foreground_without_copying_detection_rectangle():
    image = np.full((60, 100, 3), 240, dtype=np.uint8)
    image[20:40, 25:32] = (190, 20, 120)
    image[20:40, 50:57] = (190, 20, 120)
    mask, regions = refine_text_regions(image, np.array([[15, 10, 70, 50]]))
    assert mask[25, 28] and mask[25, 54]
    assert not mask[25, 40] and not mask[12, 20]
    assert regions[0]["status"] == "refined"
    empty, _ = refine_text_regions(image, np.empty((0, 4)))
    assert not empty.any()


def test_text_refinement_accepts_actual_detector_quadrilaterals():
    image = np.full((60, 100, 3), 240, dtype=np.uint8)
    image[20:40, 25:32] = (190, 20, 120)
    image[20:40, 50:57] = (190, 20, 120)
    mask, regions = refine_text_regions(image, np.array([[[15, 15], [70, 10], [72, 45], [17, 50]]]))
    assert mask[25, 28] and mask[25, 54]
    assert not mask[25, 40]
    assert len(regions[0]["polygon"]) == 4


def test_foreground_selection_leaves_small_background_lettering_at_scene_depth():
    boxes = np.array(
        [
            [[10, 10], [210, 10], [210, 70], [10, 70]],  # Prominent caption.
            [[10, 90], [510, 90], [510, 110], [10, 110]],  # Long but small background line.
        ],
        dtype=np.float32,
    )
    selected, decisions = select_caption_regions(boxes, image_height=768, min_height_fraction=0.07)
    np.testing.assert_array_equal(selected, boxes[:1])
    assert decisions[0]["selected"] and not decisions[1]["selected"]
    assert decisions[1]["reason"] == "small-background-text"
    all_regions, _ = select_caption_regions(boxes, 768, 0)
    np.testing.assert_array_equal(all_regions, boxes)


class FlatInpainter:
    def __call__(self, conditioning):
        return torch.full_like(conditioning.warped_right, 0.25)


def test_text_depth_and_preservation_follow_visible_target_coordinates():
    left = torch.ones(1, 3, 24, 40)
    left[:, :, 6:18, 16:24] = 0.8
    mask = torch.zeros(1, 24, 40, dtype=torch.bool)
    mask[:, 6:18, 16:24] = True
    original = torch.full_like(mask, 4, dtype=torch.float32)
    depth = apply_text_depth(original, mask, 2)
    assert (depth[mask] == 2).all() and (original == 4).all()
    k = torch.tensor([[40.0, 0, 19.5], [0, 40.0, 11.5], [0, 0, 1.0]])
    transform = torch.eye(4)
    transform[0, 3] = -0.1
    pipeline = StereoImagePipeline(
        FlatInpainter(),
        mask_config=InpaintMaskConfig(
            confidence_threshold=0,
            dilation_px=0,
            include_edge_uncertainty=False,
        ),
    )
    output = pipeline(left, depth, k, transform, text_mask=mask)
    # Text depth 2m gives a 2px left shift; background depth 4m gives 1px.
    assert output.text_preserve_mask[0, 10, 15]
    assert not output.text_preserve_mask[0, 10, 23]
    assert output.right[0, 0, 10, 15] == pytest.approx(0.8)
    assert output.right[0, 0, 10, 23] == pytest.approx(0.25)
    assert torch.equal(output.left, left)
    assert (output.generated_right == 0.25).all()


def test_occluded_text_is_not_restored_over_nearer_geometry():
    left = torch.ones(1, 3, 24, 40)
    mask = torch.zeros(1, 24, 40, dtype=torch.bool)
    mask[:, :, 10:12] = True
    left[:, :, :, 10:12] = 0.8
    depth = torch.full((1, 24, 40), 4.0)
    depth[:, :, 13:16] = 1.0  # Foreground shifts 4px over the text (which shifts 1px).
    k = torch.tensor([[40.0, 0, 19.5], [0, 40.0, 11.5], [0, 0, 1.0]])
    transform = torch.eye(4)
    transform[0, 3] = -0.1
    result = StereoImagePipeline(FlatInpainter())(left, depth, k, transform, text_mask=mask)
    assert not result.text_preserve_mask[0, 12, 9:11].any()
    assert (result.right[0, :, 12, 9:11] == 0.25).all()
