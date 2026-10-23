"""Image-only depth estimation and explicit relative-to-virtual-depth calibration."""

from __future__ import annotations

import gc
import json
import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import Tensor, nn
from torch.nn import functional as F


def model_manifest(name: str) -> dict:
    return json.loads(Path(__file__).with_name("image_models.json").read_text())[name]


def validate_model_assets(checkpoint: Path, name: str) -> None:
    for filename, asset in model_manifest(name)["files"].items():
        path = checkpoint / filename
        if not path.is_file() or path.stat().st_size != asset["size"]:
            raise FileNotFoundError(
                f"Missing or incomplete model asset: {path}. "
                f"Run .venv/bin/python scripts/download_image_models.py --model {name}."
            )


@dataclass(frozen=True)
class VirtualDepthConfig:
    near_m: float = 1.0
    far_m: float = 4.0
    strength: float = 1.0

    def __post_init__(self) -> None:
        if not (0.05 < self.near_m < self.far_m <= 500):
            raise ValueError("Virtual depth requires 0.05 < near_m < far_m <= 500.")
        if not math.isfinite(self.strength) or not 0 <= self.strength <= 1:
            raise ValueError("depth_strength must be finite and lie in [0,1].")


def relative_to_virtual_depth(relative: Tensor, config: VirtualDepthConfig) -> tuple[Tensor, dict]:
    """Normalize inverse depth at p2/p98, then map it to bounded virtual inverse metres.

    DA3 predicts depth (larger = farther), not disparity. Strength scales relief
    around the inverse-depth midpoint, without increasing the configured range.
    A nearly constant prediction stays flat rather than amplifying numerical noise.
    """
    if relative.ndim != 2 or not torch.isfinite(relative).all() or (relative <= 0).any():
        raise ValueError("Relative depth must be a positive finite [H,W] tensor.")
    inverse = relative.float().reciprocal()
    low, high = torch.quantile(inverse, inverse.new_tensor([0.02, 0.98]))
    flat = bool((high - low) <= inverse.median().abs() * 1e-3)
    normalized = (
        torch.full_like(inverse, 0.5) if flat else ((inverse - low) / (high - low)).clamp(0, 1)
    )
    normalized = 0.5 + config.strength * (normalized - 0.5)
    depth = (1 / config.far_m + normalized * (1 / config.near_m - 1 / config.far_m)).reciprocal()
    return depth, {
        "units": "virtual-metres",
        "mapping": "p2-p98-inverse-depth",
        "relative_inverse_p2": float(low),
        "relative_inverse_p98": float(high),
        "near_m": config.near_m,
        "far_m": config.far_m,
        "strength": config.strength,
        "flat_prediction": flat,
    }


class DA3Mono(nn.Module):
    """Released DA3MONO-LARGE network, without the upstream scene-export stack."""

    def __init__(self) -> None:
        super().__init__()
        from ._vendor.da3.model.dinov2.dinov2 import DinoV2
        from ._vendor.da3.model.dpt import DPT

        # Keep the original state-dict hierarchy for strict checkpoint loading.
        self.model = nn.Module()
        self.model.backbone = DinoV2("vitl", [4, 11, 17, 23], cat_token=False)
        self.model.head = DPT(
            dim_in=1024, output_dim=1, features=256, out_channels=[256, 512, 1024, 1024]
        )

    def forward(self, image: Tensor) -> Tensor:
        features, _ = self.model.backbone(image, export_feat_layers=[])
        with torch.autocast(device_type=image.device.type, enabled=False):
            output = self.model.head(features, *image.shape[-2:], patch_start_idx=0)
        depth = output.depth.float()
        non_sky = output.sky < 0.3
        if non_sky.sum() > 10 and (~non_sky).sum() > 10:
            depth = torch.where(non_sky, depth, torch.quantile(depth[non_sky], 0.99))
        return depth[0, 0]


@torch.inference_mode()
def estimate_da3(
    image: Image.Image, checkpoint: Path, device: torch.device, resolution: int
) -> Tensor:
    from safetensors.torch import load_model

    from ._vendor.da3.utils.io.input_processor import InputProcessor

    validate_model_assets(checkpoint, "da3")
    if resolution < 56 or resolution % 14:
        raise ValueError("--depth-resolution must be a multiple of 14 and at least 56.")
    model = DA3Mono().eval().to(device)
    load_model(model, str(checkpoint / "model.safetensors"), strict=True, device=str(device))
    batch, _, _ = InputProcessor()([image], process_res=resolution, sequential=True)
    with torch.autocast(
        device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        relative = model(batch[None].to(device))
    # The upstream resize method covers the entire image; no crop or padding to undo.
    relative = F.interpolate(
        relative[None, None].float(),
        size=(image.height, image.width),
        mode="bilinear",
        align_corners=False,
    )[0, 0]
    del model, batch
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return relative


@torch.inference_mode()
def estimate_depth_pro(
    image: Image.Image, checkpoint: Path, device: torch.device, focal_px: float | None
) -> tuple[Tensor, float]:
    from depth_pro import create_model_and_transforms
    from depth_pro.depth_pro import DEFAULT_MONODEPTH_CONFIG_DICT

    config = replace(DEFAULT_MONODEPTH_CONFIG_DICT, checkpoint_uri=str(checkpoint))
    model, transform = create_model_and_transforms(config=config, device=device)
    model.eval()
    prediction = model.infer(transform(np.array(image)), f_px=focal_px)
    depth = prediction["depth"].float()
    focal = float(prediction["focallength_px"])
    del model, transform, prediction
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return depth, focal
