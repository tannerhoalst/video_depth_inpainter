from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple


@dataclass
class SSMRefinerConfig:
    """Configuration for the VideoMamba-based SSM refiner."""

    in_channels: int = 8
    low_res_factor: int = 4
    spatial_channels: int = 64
    spatial_layers: int = 2
    temporal_embed_dim: int = 64
    temporal_depth: int = 6
    patch_size: int = 2
    ssm_cfg: Dict[str, int] = field(
        default_factory=lambda: {"d_state": 16, "d_conv": 4, "expand": 2}
    )
    drop_path_rate: float = 0.0
    rms_norm: bool = False
    fused_add_norm: bool = False
    residual_in_fp32: bool = True
    bimamba: bool = True

    clamp_scale: float = 0.1
    flicker_bias: float = 0.3
    err_u_clip: float = 1.0
    flicker_clip: float = 1.0

    guided_upsample_mode: str = "guided"
    guided_filter_radius: int = 4
    guided_filter_eps: float = 1e-3
    guided_filter_pad: str = "reflect"
    luma_weights: Tuple[float, float, float] = (0.2989, 0.5870, 0.1140)
    temporal_checkpoint: bool = False
