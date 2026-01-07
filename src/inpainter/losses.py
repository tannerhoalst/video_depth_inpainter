from __future__ import annotations

from typing import Optional

import torch
from torch import nn


def masked_l1_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if pred.dim() != 5 or target.dim() != 5:
        raise ValueError("pred and target must be shaped (B, T, C, H, W).")
    if mask.dim() != 4:
        raise ValueError("mask must be shaped (B, T, H, W).")
    mask_f = mask.unsqueeze(2)
    diff = torch.abs(pred - target) * mask_f
    denom = torch.clamp(mask_f.sum(), min=1.0)
    return diff.sum() / denom


class MaskedLPIPS(nn.Module):
    def __init__(self, net: str = "vgg") -> None:
        super().__init__()
        try:
            import lpips  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "lpips is required for perceptual loss. Install via `pip install lpips`."
            ) from exc
        self.lpips = lpips.LPIPS(net=net)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if pred.dim() != 5 or target.dim() != 5:
            raise ValueError("pred and target must be shaped (B, T, C, H, W).")
        bsz, time, channels, height, width = pred.shape
        pred_f = pred.reshape(bsz * time, channels, height, width)
        target_f = target.reshape(bsz * time, channels, height, width)
        if mask is not None:
            if mask.dim() != 4:
                raise ValueError("mask must be shaped (B, T, H, W).")
            mask_f = mask.reshape(bsz * time, 1, height, width)
            pred_f = pred_f * mask_f
            target_f = target_f * mask_f
        pred_f = pred_f * 2.0 - 1.0
        target_f = target_f * 2.0 - 1.0
        loss = self.lpips(pred_f, target_f)
        return loss.mean()


__all__ = ["MaskedLPIPS", "masked_l1_loss"]
