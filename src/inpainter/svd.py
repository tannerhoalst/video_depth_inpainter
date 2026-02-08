# pyright: reportMissingImports=false
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class SVDInpaintConfig:
    model_id: str
    torch_dtype: torch.dtype = torch.bfloat16
    local_files_only: bool = True
    noise_std: float = 0.05
    use_lora: bool = True
    lora_rank: int = 128
    lora_alpha: int = 128
    lora_dropout: float = 0.0
    lora_target_modules: List[str] = field(
        default_factory=lambda: ["to_q", "to_k", "to_v", "to_out.0"]
    )


class SVDInpaintWrapper(nn.Module):
    def __init__(self, cfg: SVDInpaintConfig, device: torch.device) -> None:
        super().__init__()
        self.cfg = cfg
        self.device = device
        self.pipe = self._load_pipeline(cfg)
        self.pipe.to(device)
        self.unet = self.pipe.unet
        self.vae = self.pipe.vae
        self.scheduler = self.pipe.scheduler
        self.latent_scale = getattr(self.vae.config, "scaling_factor", 0.18215)
        if cfg.use_lora:
            self._apply_lora()

    def _load_pipeline(self, cfg: SVDInpaintConfig):
        try:
            from diffusers import StableVideoDiffusionInpaintPipeline
        except ImportError:
            StableVideoDiffusionInpaintPipeline = None
        try:
            from diffusers import StableVideoDiffusionPipeline
        except ImportError as exc:
            raise ImportError(
                "diffusers is required for SVD inpainting. Install via `pip install diffusers`."
            ) from exc
        pipeline_cls = StableVideoDiffusionInpaintPipeline or StableVideoDiffusionPipeline
        return pipeline_cls.from_pretrained(
            cfg.model_id,
            torch_dtype=cfg.torch_dtype,
            local_files_only=cfg.local_files_only,
        )

    def _apply_lora(self) -> None:
        try:
            from peft import LoraConfig, get_peft_model
        except ImportError as exc:
            raise ImportError(
                "peft is required for LoRA fine-tuning. Install via `pip install peft`."
            ) from exc
        lora_cfg = LoraConfig(
            r=self.cfg.lora_rank,
            lora_alpha=self.cfg.lora_alpha,
            lora_dropout=self.cfg.lora_dropout,
            target_modules=self.cfg.lora_target_modules,
            bias="none",
        )
        self.unet = get_peft_model(self.unet, lora_cfg)
        self.pipe.unet = self.unet

    def freeze_unet(self) -> None:
        for param in self.unet.parameters():
            param.requires_grad = False
        self.unet.eval()

    def enable_lora(self) -> None:
        for name, param in self.unet.named_parameters():
            if "lora" in name:
                param.requires_grad = True

    def freeze_vae(self) -> None:
        for param in self.vae.parameters():
            param.requires_grad = False
        self.vae.eval()

    def encode_frames(self, frames: torch.Tensor) -> torch.Tensor:
        if frames.dim() != 5:
            raise ValueError("frames must be shaped (B, T, 3, H, W).")
        frames = frames.to(device=self.device, dtype=self.cfg.torch_dtype)
        if self.cfg.noise_std > 0:
            frames = frames + self.cfg.noise_std * torch.randn_like(frames)
        frames = torch.clamp(frames, 0.0, 1.0)
        frames = frames * 2.0 - 1.0
        bsz, time, channels, height, width = frames.shape
        flat = frames.reshape(bsz * time, channels, height, width)
        latents = self.vae.encode(flat).latent_dist.sample()
        latents = latents * self.latent_scale
        latents = latents.reshape(bsz, time, -1, latents.shape[-2], latents.shape[-1])
        return latents.permute(0, 2, 1, 3, 4).contiguous()

    def decode_latents(self, latents: torch.Tensor) -> torch.Tensor:
        if latents.dim() != 5:
            raise ValueError("latents must be shaped (B, C, T, H, W).")
        latents = latents / self.latent_scale
        latents = latents.permute(0, 2, 1, 3, 4).contiguous()
        bsz, time, channels, height, width = latents.shape
        flat = latents.reshape(bsz * time, channels, height, width)
        frames = self.vae.decode(flat).sample
        frames = (frames / 2.0 + 0.5).clamp(0.0, 1.0)
        return frames.reshape(bsz, time, 3, frames.shape[-2], frames.shape[-1])

    @staticmethod
    def prepare_mask(mask: torch.Tensor, latents: torch.Tensor) -> torch.Tensor:
        if mask.dim() != 4:
            raise ValueError("mask must be shaped (B, T, H, W).")
        bsz, time, height, width = mask.shape
        _, _, t_lat, h_lat, w_lat = latents.shape
        if time != t_lat:
            raise ValueError("mask time dimension must match latents time dimension.")
        mask_5d = mask.float().unsqueeze(2).permute(0, 2, 1, 3, 4)
        mask_5d = F.interpolate(mask_5d, size=(t_lat, h_lat, w_lat), mode="nearest")
        return mask_5d

    def build_model_input(
        self,
        noisy_latents: torch.Tensor,
        mask_latents: torch.Tensor,
        masked_latents: torch.Tensor,
    ) -> torch.Tensor:
        in_channels = getattr(self.unet.config, "in_channels", noisy_latents.shape[1])
        expected = noisy_latents.shape[1] * 2 + 1
        if in_channels == expected:
            return torch.cat([noisy_latents, mask_latents, masked_latents], dim=1)
        return noisy_latents

    def predict_x0(
        self,
        noisy_latents: torch.Tensor,
        timesteps: torch.Tensor,
        model_input: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor],
    ) -> torch.Tensor:
        out = self.unet(model_input, timesteps, encoder_hidden_states=encoder_hidden_states)
        noise_pred = out.sample if hasattr(out, "sample") else out
        pred = self.scheduler.step(noise_pred, timesteps, noisy_latents).pred_original_sample
        return pred


__all__ = ["SVDInpaintConfig", "SVDInpaintWrapper"]
