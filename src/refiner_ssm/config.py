from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple


@dataclass
class SSMRefinerConfig:
    """Configuration for the VideoMamba-based SSM refiner."""

    # Canonical refiner interface from docs/refiner_ssm.md Section 4.1.
    in_channels: int = 15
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
    bidirectional_enabled: bool = True
    bidirectional_merge_residual: bool = True

    clamp_scale: float = 0.1
    rho_log_mean: float = 0.0
    rho_log_std: float = 1.0
    rho_log_eps: float = 1e-6
    z_u_risk_clip: float = 8.0
    metric_risk_clip: float = 8.0
    f_flicker_clip: float = 1.0
    masked_pool_eps: float = 1e-6
    c_final_floor: float = 0.0
    m_dyn_tau: float = 1.0
    m_dyn_k: float = 8.0
    m_dyn_quantile: float = 0.95

    guided_upsample_mode: str = "convex"
    mask_hidden_channels: int = 256
    mask_use_highres_guidance: bool = True
    mask_include_b_covis_guidance: bool = True
    guided_filter_radius: int = 4
    guided_filter_eps: float = 1e-3
    guided_filter_pad: str = "reflect"
    luma_weights: Tuple[float, float, float] = (0.2126, 0.7152, 0.0722)
    temporal_checkpoint: bool = False
    pose_conditioning_enabled: bool = False
    pose_conditioning_dim: int = 6
    pose_conditioning_hidden: int = 64
    pose_conditioning_gain: float = 0.1
