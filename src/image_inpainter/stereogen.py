"""Local StereoGen inference, following Windsrain/ZeroStereo's released algorithm.

The release uses a PNDM scheduler, posterior-mean VAE encoding, an unpadded empty
CLIP prompt, and no classifier-free guidance. These differ from the generic SD
inpainting pipeline. See LICENSE-StereoGen and stereogen_assets.json for provenance.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from inpainter.pipeline import InpaintConditioning
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class StereoGenConfig:
    checkpoint: Path = Path("checkpoints/stereogen")
    device: str = "cuda"
    dtype: torch.dtype = torch.float16
    num_inference_steps: int = 50
    seed: int = 666

    def __post_init__(self) -> None:
        # The release's steps_offset=1 makes 1000 steps index beyond the training schedule.
        if not 2 <= self.num_inference_steps < 1000:
            raise ValueError("num_inference_steps must lie in [2,999].")
        if not 0 <= self.seed < 2**63:
            raise ValueError("seed must lie in [0,2**63).")
        if self.dtype not in {torch.float32, torch.float16, torch.bfloat16}:
            raise ValueError("StereoGen requires a floating-point inference dtype.")
        if torch.device(self.device).type == "cpu" and self.dtype != torch.float32:
            raise ValueError("CPU inference requires float32.")


class StereoGenInpainter(nn.Module):
    """Complete one rectangular right-eye image; return the full prediction in [0,1].

    Implements the shared conditioning interface with T=1. Only the warped right
    image and edit mask condition the released model; geometry is used upstream by
    the renderer, not passed to an untrained conditioning adapter.
    """

    def __init__(self, config: StereoGenConfig | None = None) -> None:
        super().__init__()
        self.config = config or StereoGenConfig()
        self.vae: Any = None
        self.unet: Any = None
        self.scheduler: Any = None
        self.register_buffer("empty_text_embed", None, persistent=False)

    def validate_assets(self) -> None:
        """Fail before GPU work if the pinned local installation is incomplete."""
        root = Path(self.config.checkpoint)
        manifest = json.loads(Path(__file__).with_name("stereogen_assets.json").read_text())
        for relative, asset in manifest["files"].items():
            path = root / relative
            if not path.is_file() or path.stat().st_size != asset["size"]:
                raise FileNotFoundError(
                    f"Missing or incomplete StereoGen asset: {path}. "
                    "Run python scripts/download_stereogen.py first."
                )

    def _load_model(self) -> None:
        if self.unet is not None:
            return
        self.validate_assets()
        root = Path(self.config.checkpoint)
        try:
            from diffusers import AutoencoderKL, PNDMScheduler, UNet2DConditionModel
            from transformers import CLIPTextModel, CLIPTokenizer
        except ImportError as error:
            raise RuntimeError("Install the project's [image] extra to use StereoGen.") from error

        device = torch.device(self.config.device)
        dtype = self.config.dtype
        kwargs = {"local_files_only": True, "torch_dtype": dtype, "use_safetensors": True}
        tokenizer = CLIPTokenizer.from_pretrained(root / "tokenizer", local_files_only=True)
        text_encoder = CLIPTextModel.from_pretrained(root / "text_encoder", **kwargs).to(device)
        text_encoder.eval()
        with torch.inference_mode():
            tokens = tokenizer(
                "",
                padding="do_not_pad",
                max_length=tokenizer.model_max_length,
                truncation=True,
                return_tensors="pt",
            ).input_ids.to(device)
            self.empty_text_embed = text_encoder(tokens)[0].to(dtype)
        del text_encoder
        self.vae = AutoencoderKL.from_pretrained(root / "vae", **kwargs).to(device).eval()
        # VAE slicing bounds decoding memory for callers processing batches.
        self.vae.enable_slicing()
        self.scheduler = PNDMScheduler.from_pretrained(root / "scheduler", local_files_only=True)
        self.unet = UNet2DConditionModel.from_pretrained(root / "unet", **kwargs).to(device).eval()
        if self.unet.config.in_channels != 9 or self.vae.config.latent_channels != 4:
            raise ValueError("StereoGen requires a nine-channel UNet and four-channel VAE.")
        self.requires_grad_(False)

    @torch.inference_mode()
    def forward(self, conditioning: InpaintConditioning) -> Tensor:
        warped = conditioning.warped_right
        if warped.ndim != 5 or warped.shape[1:3] != (1, 3):
            raise ValueError("StereoGen expects warped_right with shape [B,1,3,H,W].")
        if conditioning.mask.shape != warped.shape[:2] + warped.shape[-2:]:
            raise ValueError("The edit mask must have shape [B,1,H,W].")
        if not warped.is_floating_point() or not torch.isfinite(warped).all():
            raise ValueError("Warped RGB must be finite floating-point data in [0,1].")
        # Normalized splat accumulation can exceed one by a few FP32 ulps.
        # Preserve the exact warp for composition, but bound the model's RGB input.
        if torch.any((warped < -1e-6) | (warped > 1 + 1e-6)):
            raise ValueError("Warped RGB must lie in [0,1].")
        self._load_model()
        device = torch.device(self.config.device)
        rgb = warped[:, 0].to(device=device, dtype=self.config.dtype).clamp(0, 1) * 2 - 1
        mask = conditioning.mask[:, 0, None].to(device=device, dtype=self.config.dtype)
        height, width = rgb.shape[-2:]
        dh, dw = -height % 8, -width % 8
        padding = (dw // 2, dw - dw // 2, dh // 2, dh - dh // 2)
        rgb = F.pad(rgb.masked_fill(mask.bool(), 0), padding, mode="replicate")
        mask = F.pad(mask, padding, mode="replicate")
        # Posterior mode is the mean, matching the release's encoder + quant_conv.
        encoded = self.vae.encode(rgb).latent_dist.mode() * self.vae.config.scaling_factor
        latent_mask = F.interpolate(mask, size=encoded.shape[-2:], mode="nearest")
        generator = torch.Generator(device=device).manual_seed(self.config.seed)
        latent = torch.randn(encoded.shape, device=device, dtype=encoded.dtype, generator=generator)
        self.scheduler.set_timesteps(self.config.num_inference_steps, device=device)
        prompt = self.empty_text_embed.expand(encoded.shape[0], -1, -1)
        for timestep in self.scheduler.timesteps:
            model_input = torch.cat((latent, latent_mask, encoded), dim=1)
            predicted_noise = self.unet(model_input, timestep, encoder_hidden_states=prompt).sample
            latent = self.scheduler.step(predicted_noise, timestep, latent).prev_sample
        decoded = self.vae.decode(latent / self.vae.config.scaling_factor).sample
        decoded = decoded[..., padding[2] : padding[2] + height, padding[0] : padding[0] + width]
        return ((decoded.clamp(-1, 1) + 1) * 0.5)[:, None].to(warped)
