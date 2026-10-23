from __future__ import annotations

import hashlib
import importlib.util
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from image_inpainter import StereoGenConfig, StereoGenInpainter, StereoImagePipeline
from image_inpainter.cli import (
    build_parser,
    load_image,
    resolve_output_paths,
    save_rgb,
    validate_paths,
)
from image_inpainter.visualization import colorize_depth
from inpainter.pipeline import InpaintMaskConfig
from PIL import Image
from torch import nn
from torch.nn import functional as F


class ConstantInpainter:
    def __call__(self, conditioning):
        self.conditioning = conditioning
        return torch.full_like(conditioning.warped_right, 0.25)


def scene(height=24, width=32):
    left = torch.linspace(0, 1, width).expand(1, 3, height, width).clone()
    depth = torch.full((1, height, width), 2.0)
    intrinsics = torch.tensor([[40.0, 0, (width - 1) / 2], [0, 40.0, (height - 1) / 2], [0, 0, 1]])
    transform = torch.eye(4)
    transform[0, 3] = -0.1  # d = fx * B / Z = 2 pixels.
    return left, depth, intrinsics, transform


def test_image_geometry_composition_and_eye_order(tmp_path):
    inpainter = ConstantInpainter()
    pipeline = StereoImagePipeline(
        inpainter,
        composition_mode="masked-exact",
        mask_config=InpaintMaskConfig(
            confidence_threshold=0,
            include_edge_uncertainty=False,
            dilation_px=0,
        ),
    )
    left, depth, intrinsics, transform = scene()
    output = pipeline(left, depth, intrinsics, transform)
    assert torch.equal(output.left, left)
    torch.testing.assert_close(output.warped_right[..., :-2], left[..., 2:])
    assert output.inpaint_mask[..., -2:].all()
    assert not output.inpaint_mask[..., :-2].any()
    assert torch.equal(output.right[..., :-2], output.warped_right[..., :-2])
    assert (output.right[..., -2:] == 0.25).all()
    assert inpainter.conditioning.left_video.shape == (1, 1, 3, 24, 32)
    destination = tmp_path / "stereo.png"
    save_rgb(destination, output.side_by_side[0])
    with Image.open(destination) as image:
        assert image.size == (64, 24)
        assert image.info["icc_profile"]
        pixels = np.asarray(image)
    np.testing.assert_array_equal(
        pixels[:, :32], (left[0] * 255).round().byte().permute(1, 2, 0).numpy()
    )


def test_full_prediction_is_explicit_and_zero_baseline_preserves_masked_image():
    inputs = list(scene())
    inputs[-1] = torch.eye(4)
    exact = StereoImagePipeline(ConstantInpainter(), composition_mode="masked-exact")(*inputs)
    assert not exact.inpaint_mask.any()
    torch.testing.assert_close(exact.right, exact.left)
    full = StereoImagePipeline(ConstantInpainter())(*inputs)
    assert (full.right == 0.25).all()
    assert torch.equal(full.left, inputs[0])


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf")])
def test_image_rejects_invalid_metric_depth(value):
    left, depth, k, transform = scene()
    depth[0, 0, 0] = value
    with pytest.raises(ValueError, match="positive finite"):
        StereoImagePipeline(ConstantInpainter())(left, depth, k, transform)


class FakeVAE(nn.Module):
    config = SimpleNamespace(scaling_factor=0.5)

    def encode(self, image):
        self.encoded_input = image.clone()
        encoded = F.avg_pool2d(image, 8)
        encoded = torch.cat((encoded, encoded[:, :1]), dim=1)
        return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: encoded))

    def decode(self, latent):
        return SimpleNamespace(sample=F.interpolate(latent[:, :3], scale_factor=8))


class FakeUNet(nn.Module):
    def forward(self, value, timestep, encoder_hidden_states):
        self.input = value.clone()
        self.prompt = encoder_hidden_states
        return SimpleNamespace(sample=value[:, :4] * 0.1)


class FakeScheduler:
    def set_timesteps(self, count, device):
        self.timesteps = torch.arange(count, device=device)
        self.calls = 0

    def step(self, prediction, timestep, latent):
        self.calls += 1
        return SimpleNamespace(prev_sample=latent - prediction)


def test_stereogen_matches_released_conditioning_and_is_locally_seeded():
    capture = ConstantInpainter()
    StereoImagePipeline(capture)(*scene(height=17, width=25))
    conditioning = capture.conditioning
    model = StereoGenInpainter(
        StereoGenConfig(device="cpu", dtype=torch.float32, num_inference_steps=2)
    )
    model.vae, model.unet, model.scheduler = FakeVAE(), FakeUNet(), FakeScheduler()
    model.empty_text_embed = torch.zeros(1, 2, 16)
    global_rng = torch.random.get_rng_state().clone()
    first = model(conditioning)
    second = model(conditioning)
    assert torch.equal(first, second)
    assert torch.equal(global_rng, torch.random.get_rng_state())
    assert first.shape == conditioning.warped_right.shape
    assert torch.isfinite(first).all() and ((0 <= first) & (first <= 1)).all()
    assert model.scheduler.calls == 2
    assert model.unet.input.shape == (1, 9, 3, 4)
    assert model.unet.prompt.shape[1] == 2  # Do not pad the empty CLIP prompt to 77 tokens.
    padded = model.vae.encoded_input
    assert padded.shape[-2:] == (24, 32)
    expected = (conditioning.warped_right[:, 0] * 2 - 1).masked_fill(
        conditioning.mask[:, 0, None],
        0,
    )
    torch.testing.assert_close(padded[..., 3:20, 3:28], expected)
    expected_mask = F.interpolate(
        F.pad(conditioning.mask[:, 0, None].float(), (3, 4, 3, 4), mode="replicate"),
        size=(3, 4),
        mode="nearest",
    )
    assert torch.equal(model.unet.input[:, 4:5], expected_mask)
    model.config = replace(model.config, seed=667)
    assert not torch.equal(first, model(conditioning))
    rounded_warp = conditioning.warped_right.clone()
    rounded_warp[..., 0, 0] = 1 + torch.finfo(torch.float32).eps
    assert torch.isfinite(model(replace(conditioning, warped_right=rounded_warp))).all()
    rounded_warp[..., 0, 0] = 1.01
    with pytest.raises(ValueError, match="lie in"):
        model(replace(conditioning, warped_right=rounded_warp))


def test_missing_stereogen_assets_fail_without_network(tmp_path):
    model = StereoGenInpainter(
        StereoGenConfig(checkpoint=tmp_path, device="cpu", dtype=torch.float32)
    )
    with pytest.raises(FileNotFoundError, match="download_stereogen"):
        model._load_model()


@pytest.mark.parametrize(
    "changes",
    [
        {"num_inference_steps": 1},
        {"num_inference_steps": 1000},
        {"seed": -1},
        {"device": "cpu"},
        {"dtype": torch.int32},
    ],
)
def test_stereogen_configuration_validation(changes):
    with pytest.raises(ValueError):
        StereoGenConfig(**changes)


def test_orientation_and_resized_focal_calibration(tmp_path):
    source = Image.new("RGB", (40, 20), "red")
    exif = Image.Exif()
    exif[274] = 6
    path = tmp_path / "rotated.png"
    source.save(path, exif=exif)
    image, metadata = load_image(path, max_size=20, focal_px=100)
    assert image.size == (10, 20)
    assert metadata["original_size"] == [20, 40]
    assert metadata["focal_px"] == 50
    assert metadata["fy_over_fx"] == 1
    assert metadata["focal_source"] == "override"


def test_alpha_and_exif_focal(tmp_path):
    source = Image.new("RGBA", (32, 16), (255, 0, 0, 0))
    exif = Image.Exif()
    exif[41989] = 50
    path = tmp_path / "alpha.png"
    source.save(path, exif=exif)
    image, metadata = load_image(path, max_size=0, focal_px=None)
    assert image.getpixel((0, 0)) == (255, 255, 255)
    assert metadata["alpha_background"] == "white"
    assert metadata["focal_source"] == "exif-35mm"
    assert metadata["focal_px"] > 0


def test_cli_protects_input_existing_output_and_diagnostics(tmp_path):
    source = tmp_path / "input.png"
    Image.new("RGB", (16, 16)).save(source)
    parser = build_parser()
    args = parser.parse_args(["--input", str(source), "--output", str(source), "--overwrite"])
    with pytest.raises(ValueError, match="distinct"):
        validate_paths(args)
    args.output = tmp_path / "output.png"
    work = validate_paths(args)
    work.mkdir()
    (work / "depth.npy").touch()
    args.overwrite = False
    with pytest.raises(FileExistsError):
        validate_paths(args)
    args.overwrite = True
    assert validate_paths(args) == work
    args.right_output = work / "right_generated.png"
    with pytest.raises(ValueError, match="Diagnostic"):
        validate_paths(args)


def test_download_checksums_detect_same_size_corruption(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts/download_stereogen.py"
    spec = importlib.util.spec_from_file_location("download_stereogen", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    path = tmp_path / "asset"
    original = b"checkpoint contents"
    path.write_bytes(original)
    for algorithm in ("sha256", "sha1"):
        data = original if algorithm == "sha256" else f"blob {len(original)}\0".encode() + original
        asset = {
            "size": len(original),
            "algorithm": algorithm,
            "digest": hashlib.new(algorithm, data).hexdigest(),
        }
        assert module.verify_file(path, asset)
        path.write_bytes(b"x" * len(original))
        assert not module.verify_file(path, asset)
        path.write_bytes(original)


def test_output_folder_keeps_all_stages_together_and_protects_depth_preview(tmp_path):
    source = tmp_path / "input.png"
    Image.new("RGB", (16, 16)).save(source)
    folder = tmp_path / "stages"
    args = build_parser().parse_args(["--input", str(source), "--output-dir", str(folder)])
    assert resolve_output_paths(args) == (folder / "stereo.png", folder / "right.png", folder)
    assert validate_paths(args) == folder
    assert not folder.exists()  # Validation does not create or modify outputs.
    folder.mkdir()
    Image.new("RGB", (16, 16)).save(folder / "depth.png")
    with pytest.raises(FileExistsError, match="depth.png"):
        validate_paths(args)
    args.overwrite = True
    assert validate_paths(args) == folder
    args.input = folder / "depth.png"
    with pytest.raises(ValueError, match="Diagnostic"):
        validate_paths(args)


@pytest.mark.parametrize("option", ["--right-output", "--work-dir"])
def test_output_folder_rejects_split_destinations(tmp_path, option):
    args = build_parser().parse_args(
        [
            "--input",
            "photo.jpg",
            "--output-dir",
            str(tmp_path),
            option,
            "elsewhere",
        ]
    )
    with pytest.raises(ValueError, match="cannot be combined"):
        resolve_output_paths(args)


def test_depth_visualization_is_robust_and_preserves_metric_data():
    depth = np.linspace(1, 10, 100, dtype=np.float32).reshape(10, 10)
    depth[-1, -1] = 10000
    depth[0, 0] = np.nan
    original = depth.copy()
    rgb, metadata = colorize_depth(depth)
    assert rgb.shape == (10, 10, 3) and rgb.dtype == np.uint8
    assert (rgb[0, 0] == 0).all()
    assert rgb[0, 1].sum() < rgb[-1, -2].sum()
    assert metadata["far_m"] < 10  # One extreme outlier does not flatten the display.
    np.testing.assert_array_equal(rgb[-1, -1], rgb[-1, -2])  # Clipped display only.
    np.testing.assert_array_equal(depth, original)


def test_depth_visualization_handles_constant_and_invalid_depth():
    rgb, metadata = colorize_depth(np.full((8, 8), 3.0, dtype=np.float32))
    assert metadata["near_m"] == metadata["far_m"] == 3.0
    assert (rgb == rgb[0, 0]).all() and rgb.any()
    with pytest.raises(ValueError, match="positive finite"):
        colorize_depth(np.array([[0, -1], [np.inf, np.nan]]))
