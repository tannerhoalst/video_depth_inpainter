from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence, Tuple, cast

import torch
from timm.layers.drop import DropPath
from torch import nn
from torch.nn import functional as F
from torch.utils import checkpoint as ckpt

from .confidence_contract import (
    flatten_bt_hw,
    require_non_negative,
    require_positive_scale,
    require_prob_map,
)
from .config import SSMRefinerConfig
from .guided_upsample import (
    BilinearUpsampler,
    ConvexUpsampler,
    GuidedFilterConfig,
    GuidedFilterUpsampler,
)

try:
    from models.videomamba.videomamba import RMSNorm, create_block, layer_norm_fn, rms_norm_fn
except ImportError as exc:  # pragma: no cover - handled by runtime configuration
    RMSNorm = None
    create_block = None
    layer_norm_fn = None
    rms_norm_fn = None
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None


@dataclass
class SSMInputs:
    rho_pro: torch.Tensor
    conf_depth: torch.Tensor
    conf_covis_sharp: torch.Tensor
    err_u: torch.Tensor
    f_flicker: torch.Tensor
    m_dyn: Optional[torch.Tensor] = None
    c_final: Optional[torch.Tensor] = None
    b_covis: Optional[torch.Tensor] = None
    rgb: Optional[torch.Tensor] = None
    luma: Optional[torch.Tensor] = None
    luma_grad: Optional[torch.Tensor] = None
    r_warp_feat: Optional[torch.Tensor] = None
    r_warp_feat_low: Optional[torch.Tensor] = None
    r_warp_raw: Optional[torch.Tensor] = None
    r_warp_raw_low: Optional[torch.Tensor] = None
    q_pose: Optional[torch.Tensor] = None
    pose_rel: Optional[torch.Tensor] = None
    u_scale: Optional[torch.Tensor] = None

    def slice_time(self, start: int, end: int) -> "SSMInputs":
        def _slice_required(value: torch.Tensor) -> torch.Tensor:
            return value[:, start:end]

        def _slice_optional(value: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
            if value is None:
                return None
            return value[:, start:end]

        return SSMInputs(
            rho_pro=_slice_required(self.rho_pro),
            conf_depth=_slice_required(self.conf_depth),
            conf_covis_sharp=_slice_required(self.conf_covis_sharp),
            m_dyn=_slice_optional(self.m_dyn),
            c_final=_slice_optional(self.c_final),
            b_covis=_slice_optional(self.b_covis),
            err_u=_slice_required(self.err_u),
            f_flicker=_slice_required(self.f_flicker),
            rgb=_slice_optional(self.rgb),
            luma=_slice_optional(self.luma),
            luma_grad=_slice_optional(self.luma_grad),
            r_warp_feat=_slice_optional(self.r_warp_feat),
            r_warp_feat_low=_slice_optional(self.r_warp_feat_low),
            r_warp_raw=_slice_optional(self.r_warp_raw),
            r_warp_raw_low=_slice_optional(self.r_warp_raw_low),
            q_pose=_slice_optional(self.q_pose),
            pose_rel=_slice_optional(self.pose_rel),
            u_scale=self.u_scale,
        )


@dataclass
class SSMRefinerOutput:
    rho_final: torch.Tensor
    delta_rho_low: torch.Tensor
    delta_rho_up: torch.Tensor


class SpatialEncoder(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, layers: int) -> None:
        super().__init__()
        if layers < 1:
            raise ValueError("Spatial encoder must have at least one layer.")
        norm_groups = 8 if out_channels % 8 == 0 else 1
        blocks = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(norm_groups, out_channels),
            nn.SiLU(),
        ]
        for _ in range(layers - 1):
            blocks.extend(
                [
                    nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
                    nn.GroupNorm(norm_groups, out_channels),
                    nn.SiLU(),
                ]
            )
        self.net = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Patchify(nn.Module):
    def __init__(self, in_channels: int, embed_dim: int, patch_size: int) -> None:
        super().__init__()
        if patch_size < 1:
            raise ValueError("Patch size must be >= 1.")
        self.patch_size = patch_size
        self.proj = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )
        self.unproj = nn.ConvTranspose2d(
            embed_dim,
            in_channels,
            kernel_size=patch_size,
            stride=patch_size,
        )

    def _pad_to_patch(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        _, _, height, width = x.shape
        pad_h = (self.patch_size - height % self.patch_size) % self.patch_size
        pad_w = (self.patch_size - width % self.patch_size) % self.patch_size
        if pad_h == 0 and pad_w == 0:
            return x, (0, 0)
        return F.pad(x, (0, pad_w, 0, pad_h)), (pad_h, pad_w)

    def patchify(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int, int, int, int, int]]:
        bsz, time, channels, height, width = x.shape
        x = x.reshape(bsz * time, channels, height, width)
        x, (pad_h, pad_w) = self._pad_to_patch(x)
        height_pad, width_pad = x.shape[-2:]
        patches = self.proj(x)
        height_p, width_p = patches.shape[-2:]
        patches = patches.reshape(bsz, time, -1, height_p, width_p)
        tokens = patches.flatten(3).permute(0, 1, 3, 2)
        return tokens, (height, width, height_pad, width_pad, pad_h, pad_w)

    def unpatchify(
        self, tokens: torch.Tensor, meta: Tuple[int, int, int, int, int, int]
    ) -> torch.Tensor:
        height, width, height_pad, width_pad, _, _ = meta
        bsz, time, num_tokens, channels = tokens.shape
        height_p = height_pad // self.patch_size
        width_p = width_pad // self.patch_size
        patches = tokens.permute(0, 1, 3, 2).reshape(bsz * time, channels, height_p, width_p)
        x = self.unproj(patches)
        x = x[..., :height, :width]
        return x.reshape(bsz, time, -1, height, width)

    def grid_size(self, height: int, width: int) -> Tuple[int, int]:
        pad_h = (self.patch_size - height % self.patch_size) % self.patch_size
        pad_w = (self.patch_size - width % self.patch_size) % self.patch_size
        height_pad = height + pad_h
        width_pad = width + pad_w
        return height_pad // self.patch_size, width_pad // self.patch_size


class TemporalMambaCore(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        depth: int,
        ssm_cfg: dict,
        drop_path_rate: float,
        rms_norm: bool,
        fused_add_norm: bool,
        residual_in_fp32: bool,
        bimamba: bool,
    ) -> None:
        super().__init__()
        if create_block is None:
            raise ImportError("VideoMamba is required for TemporalMambaCore.") from _IMPORT_ERROR
        if rms_norm and RMSNorm is None:
            raise ImportError("rms_norm=True requires VideoMamba RMSNorm.")
        if fused_add_norm and (layer_norm_fn is None or rms_norm_fn is None or RMSNorm is None):
            raise ImportError("Fused add-norm requested but RMSNorm kernels are unavailable.")
        self.fused_add_norm = fused_add_norm
        self.residual_in_fp32 = residual_in_fp32
        self.rms_norm = rms_norm
        create_block_fn = cast(Callable[..., nn.Module], create_block)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        inter_dpr = [0.0] + dpr
        self.layers = nn.ModuleList(
            [
                create_block_fn(
                    embed_dim,
                    ssm_cfg=ssm_cfg,
                    rms_norm=rms_norm,
                    residual_in_fp32=residual_in_fp32,
                    fused_add_norm=fused_add_norm,
                    layer_idx=i,
                    bimamba=bimamba,
                    drop_path=inter_dpr[i],
                )
                for i in range(depth)
            ]
        )
        norm_cls: type[nn.Module]
        if rms_norm:
            norm_cls = cast(type[nn.Module], RMSNorm)
        else:
            norm_cls = nn.LayerNorm
        self.norm: Any = norm_cls(embed_dim, eps=1e-5)
        self.drop_path = DropPath(drop_path_rate) if drop_path_rate > 0 else nn.Identity()

    def _get_layer_state(self, ssm_state: Optional[Sequence[Any]], layer_idx: int) -> Optional[Any]:
        if ssm_state is None:
            return None
        if isinstance(ssm_state, dict):
            layer_state = ssm_state.get(layer_idx)
        elif isinstance(ssm_state, (list, tuple)):
            layer_state = ssm_state[layer_idx]
        else:
            raise TypeError("ssm_state must be a list, tuple, or dict indexed by layer id")
        return layer_state

    @staticmethod
    def _move_state(
        value: Any, device: Optional[torch.device], dtype: Optional[torch.dtype]
    ) -> Any:
        if torch.is_tensor(value):
            return value.to(device=device or value.device, dtype=dtype or value.dtype)
        if isinstance(value, dict):
            return {
                key: TemporalMambaCore._move_state(val, device, dtype) for key, val in value.items()
            }
        if isinstance(value, list):
            return [TemporalMambaCore._move_state(val, device, dtype) for val in value]
        if isinstance(value, tuple):
            return tuple(TemporalMambaCore._move_state(val, device, dtype) for val in value)
        return value

    def init_ssm_state(
        self,
        batch_size: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> Sequence[Any]:
        states: list[Any] = []
        for layer_mod in self.layers:
            layer = cast(nn.Module, layer_mod)
            mixer = getattr(layer, "mixer", None)
            allocate_state = getattr(mixer, "allocate_state", None)
            if callable(allocate_state):
                layer_state = allocate_state(batch_size, dtype=dtype, device=device)
            else:
                allocate_cache = getattr(layer, "allocate_inference_cache", None)
                if not callable(allocate_cache):
                    raise AttributeError("Temporal block does not provide state allocation hooks.")
                cache = allocate_cache(batch_size, max_seqlen=1, dtype=dtype)
                if isinstance(cache, tuple) and len(cache) == 2:
                    _, layer_state = cache
                else:
                    layer_state = cache
            layer_state = self._move_state(layer_state, device, dtype)
            states.append(layer_state)
        return states

    def forward(
        self,
        x: torch.Tensor,
        ssm_state: Optional[Sequence[Any]] = None,
        inference_params: Optional[object] = None,
    ) -> Tuple[torch.Tensor, Optional[Sequence[Any]]]:
        if inference_params is not None and ssm_state is not None:
            raise ValueError("Provide either inference_params or ssm_state, not both.")
        residual = None
        hidden_states = x
        new_states: Optional[list[Any]] = None
        return_tuple_state = False
        for idx, layer in enumerate(self.layers):
            if inference_params is not None:
                hidden_states, residual = layer(
                    hidden_states, residual, inference_params=inference_params, ssm_state=None
                )
            else:
                layer_state = self._get_layer_state(ssm_state, idx)
                is_full_state = isinstance(layer_state, (list, tuple)) and len(layer_state) == 2
                if is_full_state:
                    if new_states is None:
                        new_states = [None] * len(self.layers)
                        return_tuple_state = isinstance(ssm_state, tuple)
                    hidden_states, residual, layer_state = layer(
                        hidden_states,
                        residual,
                        inference_params=None,
                        state=layer_state,
                        return_state=True,
                    )
                    new_states[idx] = layer_state
                else:
                    hidden_states, residual = layer(
                        hidden_states, residual, inference_params=None, ssm_state=layer_state
                    )
        if not self.fused_add_norm:
            if residual is None:
                residual = hidden_states
            else:
                residual = residual + self.drop_path(hidden_states)
            hidden_states = self.norm(residual.to(dtype=self.norm.weight.dtype))
        else:
            use_rms_norm_fn = RMSNorm is not None and isinstance(self.norm, RMSNorm)
            fused_add_norm_fn = rms_norm_fn if use_rms_norm_fn else layer_norm_fn
            if fused_add_norm_fn is None:
                raise ImportError("Missing fused add-norm function for selected norm type.")
            hidden_states = fused_add_norm_fn(
                self.drop_path(hidden_states),
                self.norm.weight,
                self.norm.bias,
                eps=self.norm.eps,
                residual=residual,
                prenorm=False,
                residual_in_fp32=self.residual_in_fp32,
            )
        if new_states is not None:
            if return_tuple_state:
                ssm_state = tuple(new_states)
            else:
                ssm_state = new_states
        return cast(torch.Tensor, hidden_states), cast(Optional[Sequence[Any]], ssm_state)


class BiVideoMambaBlock(nn.Module):
    """Wrapper strategy: two distinct VideoMamba cores + gated bidirectional fusion."""

    def __init__(
        self,
        *,
        embed_dim: int,
        depth: int,
        ssm_cfg: dict,
        drop_path_rate: float,
        rms_norm: bool,
        fused_add_norm: bool,
        residual_in_fp32: bool,
        bimamba: bool,
        merge_residual: bool,
    ) -> None:
        super().__init__()
        self.mamba_fwd = TemporalMambaCore(
            embed_dim=embed_dim,
            depth=depth,
            ssm_cfg=ssm_cfg,
            drop_path_rate=drop_path_rate,
            rms_norm=rms_norm,
            fused_add_norm=fused_add_norm,
            residual_in_fp32=residual_in_fp32,
            bimamba=bimamba,
        )
        self.mamba_bwd = TemporalMambaCore(
            embed_dim=embed_dim,
            depth=depth,
            ssm_cfg=ssm_cfg,
            drop_path_rate=drop_path_rate,
            rms_norm=rms_norm,
            fused_add_norm=fused_add_norm,
            residual_in_fp32=residual_in_fp32,
            bimamba=bimamba,
        )
        self.gate_proj = nn.Linear(embed_dim * 2, embed_dim)
        self.merge_proj = nn.Linear(embed_dim * 2, embed_dim) if merge_residual else None

    def init_ssm_state(
        self,
        batch_size: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> Sequence[Any]:
        # Carry only the forward stream state across windows/chunks.
        return self.mamba_fwd.init_ssm_state(batch_size=batch_size, device=device, dtype=dtype)

    def forward(
        self,
        tokens: torch.Tensor,
        *,
        ssm_state: Optional[Sequence[Any]] = None,
        inference_params: Optional[object] = None,
        use_backward: bool = True,
    ) -> Tuple[torch.Tensor, Optional[Sequence[Any]]]:
        y_fwd, state_fwd = self.mamba_fwd(
            tokens,
            ssm_state=ssm_state,
            inference_params=inference_params,
        )
        if not use_backward:
            return y_fwd, state_fwd

        # Backward branch is window-local (no carried state).
        tokens_rev = torch.flip(tokens, dims=[1])
        y_bwd_rev, _ = self.mamba_bwd(tokens_rev, ssm_state=None, inference_params=None)
        y_bwd = torch.flip(y_bwd_rev, dims=[1])

        cat = torch.cat([y_fwd, y_bwd], dim=-1)
        gate = torch.sigmoid(self.gate_proj(cat))
        y_fused = gate * y_fwd + (1.0 - gate) * y_bwd
        if self.merge_proj is not None:
            y_fused = y_fused + self.merge_proj(cat)
        return y_fused, state_fwd


class ResidualHead(nn.Module):
    def __init__(
        self,
        in_channels: int,
        clamp_scale: float,
        flicker_bias: float,
        mask_channels: int = 0,
        mask_hidden_channels: int = 256,
        mask_guidance_channels: int = 0,
    ) -> None:
        super().__init__()
        norm_groups = 8 if in_channels % 8 == 0 else 1
        self.delta_net = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
            nn.GroupNorm(norm_groups, in_channels),
            nn.SiLU(),
            nn.Conv2d(in_channels, 1, kernel_size=3, padding=1),
        )
        self.mask_net = None
        self.mask_guidance_channels = int(mask_guidance_channels)
        if mask_channels > 0:
            hidden = mask_hidden_channels
            mask_in = in_channels + self.mask_guidance_channels
            self.mask_net = nn.Sequential(
                nn.Conv2d(mask_in, hidden, kernel_size=3, padding=1),
                nn.GroupNorm(8 if hidden % 8 == 0 else 1, hidden),
                nn.SiLU(),
                nn.Conv2d(hidden, mask_channels, kernel_size=1),
            )
        self.clamp_scale = clamp_scale
        self.flicker_bias = flicker_bias

    def forward(
        self,
        x: torch.Tensor,
        flicker: Optional[torch.Tensor] = None,
        mask_guidance: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        delta = self.delta_net(x)
        if flicker is not None and self.flicker_bias != 0.0:
            delta = delta * (1.0 + self.flicker_bias * flicker)
        if self.clamp_scale > 0:
            delta = torch.tanh(delta / self.clamp_scale) * self.clamp_scale
        mask = None
        if self.mask_net is not None:
            if self.mask_guidance_channels > 0:
                if mask_guidance is None:
                    mask_guidance = x.new_zeros(
                        (x.shape[0], self.mask_guidance_channels, x.shape[2], x.shape[3])
                    )
                mask_in = torch.cat([x, mask_guidance], dim=1)
            else:
                mask_in = x
            mask = self.mask_net(mask_in)
        return delta, mask


class PoseConditioning(nn.Module):
    def __init__(self, pose_dim: int, feat_dim: int, hidden_dim: int, gain: float) -> None:
        super().__init__()
        self.gain = float(gain)
        self.mlp = nn.Sequential(
            nn.Linear(pose_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, feat_dim * 2),
        )

    def forward(self, pose: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        fused = self.mlp(pose)
        gamma, beta = torch.chunk(fused, 2, dim=-1)
        gamma = torch.tanh(gamma) * self.gain
        beta = torch.tanh(beta) * self.gain
        return gamma, beta


class SSMRefiner(nn.Module):
    def __init__(self, config: SSMRefinerConfig) -> None:
        super().__init__()
        self.config = config
        self.spatial_encoder = SpatialEncoder(
            in_channels=config.in_channels,
            out_channels=config.spatial_channels,
            layers=config.spatial_layers,
        )
        self.patchify = Patchify(
            in_channels=config.spatial_channels,
            embed_dim=config.temporal_embed_dim,
            patch_size=config.patch_size,
        )
        self.temporal_core = BiVideoMambaBlock(
            embed_dim=config.temporal_embed_dim,
            depth=config.temporal_depth,
            ssm_cfg=config.ssm_cfg,
            drop_path_rate=config.drop_path_rate,
            rms_norm=config.rms_norm,
            fused_add_norm=config.fused_add_norm,
            residual_in_fp32=config.residual_in_fp32,
            bimamba=config.bimamba,
            merge_residual=bool(config.bidirectional_merge_residual),
        )
        upsample_mode = config.guided_upsample_mode
        mask_channels = 0
        mask_guidance_channels = 0
        if upsample_mode == "convex":
            mask_channels = config.low_res_factor * config.low_res_factor * 9
            if bool(config.mask_use_highres_guidance):
                mask_guidance_channels += 3
            if bool(config.mask_include_b_covis_guidance):
                mask_guidance_channels += 1
        self.residual_head = ResidualHead(
            in_channels=config.spatial_channels,
            clamp_scale=config.clamp_scale,
            flicker_bias=config.flicker_bias,
            mask_channels=mask_channels,
            mask_hidden_channels=config.mask_hidden_channels,
            mask_guidance_channels=mask_guidance_channels if upsample_mode == "convex" else 0,
        )
        if upsample_mode == "convex":
            self.guided_upsampler = ConvexUpsampler(config.low_res_factor)
        elif upsample_mode == "guided":
            gf_cfg = GuidedFilterConfig(
                radius=config.guided_filter_radius,
                eps=config.guided_filter_eps,
                pad_mode=config.guided_filter_pad,
            )
            self.guided_upsampler = GuidedFilterUpsampler(gf_cfg)
        else:
            self.guided_upsampler = BilinearUpsampler(mode=upsample_mode)
        self.pose_conditioning = (
            PoseConditioning(
                pose_dim=int(config.pose_conditioning_dim),
                feat_dim=int(config.spatial_channels),
                hidden_dim=int(config.pose_conditioning_hidden),
                gain=float(config.pose_conditioning_gain),
            )
            if bool(config.pose_conditioning_enabled)
            else None
        )

    @staticmethod
    def _checkpoint(fn: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor) -> torch.Tensor:
        try:
            return cast(torch.Tensor, ckpt.checkpoint(fn, x, use_reentrant=False))
        except TypeError:
            return cast(torch.Tensor, ckpt.checkpoint(fn, x))

    def init_ssm_state(
        self,
        batch_size: int,
        low_res_shape: Tuple[int, int],
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> Sequence[Any]:
        height_low, width_low = low_res_shape
        grid_h, grid_w = self.patchify.grid_size(height_low, width_low)
        return self.temporal_core.init_ssm_state(
            batch_size=batch_size * grid_h * grid_w,
            device=device,
            dtype=dtype,
        )

    def forward(
        self,
        inputs: SSMInputs,
        ssm_state: Optional[Sequence[Any]] = None,
        return_state: bool = False,
        inference_params: Optional[object] = None,
        use_backward: Optional[bool] = None,
    ) -> SSMRefinerOutput | Tuple[SSMRefinerOutput, Optional[Sequence[Any]]]:
        if inference_params is not None and (return_state or ssm_state is not None):
            raise ValueError("inference_params is mutually exclusive with ssm_state/return_state.")
        if use_backward is None:
            use_backward = bool(self.config.bidirectional_enabled)
        # Inference-params mode is strictly forward-only.
        if inference_params is not None:
            use_backward = False
        x_low, pack = self._pack_inputs(inputs)
        rho_full = self._ensure_5d(inputs.rho_pro, name="rho_pro")
        _, _, _, height, width = rho_full.shape
        bsz, time, _, height_low, width_low = x_low.shape

        x_low = x_low.reshape(bsz * time, x_low.shape[2], height_low, width_low)
        features = self.spatial_encoder(x_low)
        features = features.reshape(bsz, time, -1, height_low, width_low)

        tokens, meta = self.patchify.patchify(features)
        bsz, time, num_tokens, embed_dim = tokens.shape
        tokens = tokens.permute(0, 2, 1, 3).reshape(bsz * num_tokens, time, embed_dim)

        state = ssm_state if inference_params is None else None
        if state is None and return_state and inference_params is None:
            state = self.temporal_core.init_ssm_state(
                batch_size=bsz * num_tokens,
                device=tokens.device,
                dtype=tokens.dtype,
            )

        use_checkpoint = (
            self.config.temporal_checkpoint
            and self.training
            and torch.is_grad_enabled()
            and state is None
            and not return_state
            and inference_params is None
        )
        if use_checkpoint:
            tokens = self._checkpoint(
                lambda x: self.temporal_core(
                    x,
                    ssm_state=None,
                    use_backward=use_backward,
                )[0],
                tokens,
            )
            state = None
        else:
            tokens, state = self.temporal_core(
                tokens,
                ssm_state=state,
                inference_params=inference_params,
                use_backward=use_backward,
            )
        tokens = tokens.reshape(bsz, num_tokens, time, embed_dim).permute(0, 2, 1, 3)
        features = self.patchify.unpatchify(tokens, meta)

        features = features.reshape(bsz * time, features.shape[2], height_low, width_low)
        pose_rel = pack.get("pose_rel")
        if pose_rel is not None and self.pose_conditioning is not None:
            pose_flat = pose_rel.reshape(bsz * time, -1)
            gamma, beta = self.pose_conditioning(pose_flat)
            features = (
                features * (1.0 + gamma.unsqueeze(-1).unsqueeze(-1))
                + beta.unsqueeze(-1).unsqueeze(-1)
            )
        flicker_low = pack["f_flicker_low"].reshape(bsz * time, 1, height_low, width_low)
        mask_guidance = pack.get("mask_guidance_low")
        if mask_guidance is not None:
            mask_guidance = mask_guidance.reshape(
                bsz * time,
                mask_guidance.shape[2],
                height_low,
                width_low,
            )
        delta_low, up_mask = self.residual_head(
            features, flicker=flicker_low, mask_guidance=mask_guidance
        )
        delta_low = delta_low.reshape(bsz, time, 1, height_low, width_low)

        if isinstance(self.guided_upsampler, ConvexUpsampler):
            if up_mask is None:
                raise ValueError("Convex upsampling requires a predicted mask.")
            up_mask = up_mask.reshape(bsz, time, -1, height_low, width_low)
            delta_up = self.guided_upsampler(delta_low, up_mask)
            if delta_up.shape[-2:] != (height, width):
                delta_up = delta_up[..., :height, :width]
        else:
            guide_full = pack["luma_full"]
            guide_low = pack["luma_low"]
            b_covis_full = pack.get("b_covis_full")
            b_covis_low = pack.get("b_covis_low")
            if b_covis_full is not None:
                guide_full = torch.cat([guide_full, b_covis_full], dim=2)
            if b_covis_low is not None:
                guide_low = torch.cat([guide_low, b_covis_low], dim=2)
            if isinstance(self.guided_upsampler, GuidedFilterUpsampler):
                delta_up = self.guided_upsampler(delta_low, guide_full, guide_low)
            else:
                delta_up = self.guided_upsampler(delta_low, guide_full)
        rho_source = inputs.rho_pro
        if rho_source.dim() == 5:
            rho_source = rho_source[:, :, 0]
        if inputs.c_final is not None:
            c_final = flatten_bt_hw("c_final", inputs.c_final)
            require_prob_map("c_final", c_final)
            if c_final.shape != rho_source.shape:
                raise ValueError(
                    "c_final shape must match rho_pro after channel flattening; "
                    f"got {tuple(c_final.shape)} vs {tuple(rho_source.shape)}."
                )
        rho_final = rho_source + delta_up[:, :, 0]

        output = SSMRefinerOutput(
            rho_final=rho_final,
            delta_rho_low=delta_low,
            delta_rho_up=delta_up,
        )
        if return_state or ssm_state is not None:
            return output, state
        return output

    def forward_streaming(
        self,
        inputs: SSMInputs,
        state: Optional[Sequence[Any]] = None,
    ) -> Tuple[SSMRefinerOutput, Optional[Sequence[Any]]]:
        out = self.forward(
            inputs,
            ssm_state=state,
            return_state=True,
            use_backward=bool(self.config.bidirectional_use_backward_in_streaming),
        )
        if not isinstance(out, tuple):
            raise RuntimeError("Expected tuple output in streaming mode.")
        return out

    def forward_offline_window(
        self,
        inputs: SSMInputs,
        state_fwd: Optional[Sequence[Any]] = None,
    ) -> Tuple[SSMRefinerOutput, Optional[Sequence[Any]]]:
        out = self.forward(inputs, ssm_state=state_fwd, return_state=True, use_backward=True)
        if not isinstance(out, tuple):
            raise RuntimeError("Expected tuple output in offline-window mode.")
        return out

    def _pack_inputs(self, inputs: SSMInputs) -> Tuple[torch.Tensor, dict]:
        rho_pro = self._ensure_5d(inputs.rho_pro, name="rho_pro")
        conf_depth = self._ensure_5d(inputs.conf_depth, name="conf_depth")
        conf_covis_sharp = self._ensure_5d(inputs.conf_covis_sharp, name="conf_covis_sharp")
        b_covis = (
            self._ensure_5d(inputs.b_covis, name="b_covis") if inputs.b_covis is not None else None
        )
        err_u = self._ensure_5d(inputs.err_u, name="err_u")
        f_flicker = self._ensure_5d(inputs.f_flicker, name="f_flicker")
        q_pose = (
            self._ensure_5d(inputs.q_pose, name="q_pose")
            if inputs.q_pose is not None
            else None
        )
        pose_rel_t: Optional[torch.Tensor] = None
        require_prob_map("conf_depth", conf_depth[:, :, 0])
        require_prob_map("conf_covis_sharp", conf_covis_sharp[:, :, 0])
        if b_covis is not None:
            require_prob_map("b_covis", b_covis[:, :, 0])
        require_non_negative("err_u", err_u[:, :, 0])

        bsz, time, _, height, width = rho_pro.shape
        height_low = max(1, math.ceil(height / self.config.low_res_factor))
        width_low = max(1, math.ceil(width / self.config.low_res_factor))
        if inputs.pose_rel is not None:
            if inputs.pose_rel.dim() != 3:
                raise ValueError(
                    "pose_rel must be shaped (B,T,D), "
                    f"got {tuple(inputs.pose_rel.shape)}."
                )
            expected_dim = int(self.config.pose_conditioning_dim)
            if inputs.pose_rel.shape[2] != expected_dim:
                raise ValueError(
                    f"pose_rel last dim must be {expected_dim}, got {inputs.pose_rel.shape[2]}."
                )
            if inputs.pose_rel.shape[0] != bsz or inputs.pose_rel.shape[1] != time:
                raise ValueError(
                    "pose_rel batch/time mismatch: "
                    f"expected {(bsz, time)}, got {tuple(inputs.pose_rel.shape[:2])}."
                )
            pose_rel_t = inputs.pose_rel
        elif self.config.pose_conditioning_enabled:
            raise ValueError("pose_conditioning_enabled=True requires pose_rel in SSMInputs.")

        rho_low = self._resize_tensor(rho_pro, (height_low, width_low))
        rho_in_low = self._normalize_rho_input(rho_low)
        conf_depth_low = self._pool_tensor(conf_depth, (height_low, width_low), mode="avg")
        conf_covis_sharp_low = self._pool_tensor(
            conf_covis_sharp, (height_low, width_low), mode="min"
        )
        err_u_low = self._resize_tensor(err_u, (height_low, width_low))
        f_flicker_low = self._resize_tensor(f_flicker, (height_low, width_low))
        if q_pose is not None:
            q_pose_low = self._resize_tensor(q_pose, (height_low, width_low))
        else:
            q_pose_low = torch.ones_like(f_flicker_low)
        q_pose_low = torch.clamp(q_pose_low, 0.0, 1.0)

        if self.config.err_u_clip > 0:
            err_u_low = torch.clamp(err_u_low, max=self.config.err_u_clip)
        if inputs.u_scale is None:
            raise ValueError("u_scale is required for err_u normalization.")
        scale = inputs.u_scale.to(device=err_u_low.device, dtype=err_u_low.dtype)
        if scale.dim() == 0:
            scale = scale.view(1, 1, 1, 1, 1)
        elif scale.dim() == 1:
            scale = scale.view(-1, 1, 1, 1, 1)
        elif scale.dim() == 2 and scale.shape[1] == 1:
            scale = scale.view(-1, 1, 1, 1, 1)
        require_positive_scale("u_scale", scale)
        err_u_low = torch.clamp(err_u_low / (scale + 1e-8), 0.0, 1.0)
        f_flicker_low = self._normalize_clip(f_flicker_low, self.config.flicker_clip)

        if inputs.r_warp_feat_low is not None:
            r_warp_low = self._ensure_5d(inputs.r_warp_feat_low, name="r_warp_feat_low")
            if (r_warp_low.shape[-2], r_warp_low.shape[-1]) != (height_low, width_low):
                r_warp_low = self._resize_tensor(r_warp_low, (height_low, width_low))
        elif inputs.r_warp_feat is None:
            raise ValueError(
                "SSM input contract requires r_warp features; expected "
                "r_warp_feat_low or r_warp_feat."
            )
        else:
            r_warp_low = self._resize_tensor(
                self._ensure_5d(inputs.r_warp_feat, name="r_warp_feat"), (height_low, width_low)
            )
        if inputs.m_dyn is not None:
            m_dyn_low = self._ensure_5d(inputs.m_dyn, name="m_dyn")
            require_prob_map("m_dyn", m_dyn_low[:, :, 0])
            if (m_dyn_low.shape[-2], m_dyn_low.shape[-1]) != (height_low, width_low):
                m_dyn_low = self._resize_tensor(m_dyn_low, (height_low, width_low))
        else:
            if inputs.r_warp_raw_low is not None:
                r_warp_dyn_low = self._ensure_5d(inputs.r_warp_raw_low, name="r_warp_raw_low")
                if (r_warp_dyn_low.shape[-2], r_warp_dyn_low.shape[-1]) != (height_low, width_low):
                    r_warp_dyn_low = self._resize_tensor(r_warp_dyn_low, (height_low, width_low))
            elif inputs.r_warp_raw is not None:
                r_warp_dyn_low = self._resize_tensor(
                    self._ensure_5d(inputs.r_warp_raw, name="r_warp_raw"),
                    (height_low, width_low),
                )
            else:
                r_warp_dyn_low = r_warp_low
            m_dyn_low = self._derive_m_dyn_low(
                r_warp_dyn_low,
                conf_depth_low,
                conf_covis_sharp_low,
            )

        luma_full = self._build_luma_full(inputs, height, width)
        luma_low = self._resize_tensor(luma_full, (height_low, width_low))
        b_covis_full = None
        b_covis_low = None
        if b_covis is not None:
            b_covis_full = b_covis
            # Preserve thin 1-2px boundaries when mapping to low-res mask guidance.
            b_covis_low = self._pool_tensor(b_covis_full, (height_low, width_low), mode="max")
        hf_guidance_low: Optional[torch.Tensor] = None
        if self.config.guided_upsample_mode == "convex" and bool(
            self.config.mask_use_highres_guidance
        ):
            hf_full = self._sobel_features(luma_full)
            hf_guidance_low = self._pool_tensor(hf_full, (height_low, width_low), mode="max")

        mask_guidance_parts = []
        if self.config.guided_upsample_mode == "convex":
            if bool(self.config.mask_use_highres_guidance):
                if hf_guidance_low is None:
                    hf_guidance_low = torch.zeros(
                        (bsz, time, 3, height_low, width_low),
                        dtype=luma_low.dtype,
                        device=luma_low.device,
                    )
                mask_guidance_parts.append(hf_guidance_low)
            if bool(self.config.mask_include_b_covis_guidance):
                if b_covis_low is None:
                    b_covis_low = torch.zeros(
                        (bsz, time, 1, height_low, width_low),
                        dtype=luma_low.dtype,
                        device=luma_low.device,
                    )
                mask_guidance_parts.append(b_covis_low)
        mask_guidance_low = (
            torch.cat(mask_guidance_parts, dim=2) if mask_guidance_parts else None
        )

        if inputs.luma_grad is None:
            g_y_low = self._grad_mag(luma_low)
        else:
            g_y_full = self._ensure_5d(inputs.luma_grad, name="luma_grad")
            g_y_low = self._resize_tensor(g_y_full, (height_low, width_low))

        legacy_features = [
            rho_in_low,
            conf_depth_low,
            conf_covis_sharp_low,
            err_u_low,
            r_warp_low,
            luma_low,
            g_y_low,
            f_flicker_low,
        ]
        full_features = [
            rho_in_low,
            conf_depth_low,
            conf_covis_sharp_low,
            err_u_low,
            r_warp_low,
            m_dyn_low,
            luma_low,
            g_y_low,
            f_flicker_low,
        ]
        upgraded_features = [
            rho_in_low,
            conf_depth_low,
            conf_covis_sharp_low,
            err_u_low,
            r_warp_low,
            q_pose_low,
            m_dyn_low,
            luma_low,
            g_y_low,
            f_flicker_low,
        ]
        if int(self.config.in_channels) == 8:
            features_cat = legacy_features
        elif int(self.config.in_channels) == 9:
            features_cat = full_features
        elif int(self.config.in_channels) == 10:
            features_cat = upgraded_features
        else:
            raise ValueError(
                "Unsupported in_channels for SSM input pack; "
                f"expected 8 (legacy), 9 (legacy+mdyn), or 10 (upgraded), "
                f"got {self.config.in_channels}."
            )
        x_low = torch.cat(features_cat, dim=2)
        if x_low.shape[2] != int(self.config.in_channels):
            raise RuntimeError(
                "Input pack channel mismatch: "
                "packed "
                f"{x_low.shape[2]} channels but "
                f"config.in_channels={self.config.in_channels}."
            )
        pack = {
            "luma_full": luma_full,
            "luma_low": luma_low,
            "f_flicker_low": f_flicker_low,
            "q_pose_low": q_pose_low,
            "m_dyn_low": m_dyn_low,
            "b_covis_full": b_covis_full,
            "b_covis_low": b_covis_low,
            "hf_guidance_low": hf_guidance_low,
            "mask_guidance_low": mask_guidance_low,
            "pose_rel": pose_rel_t,
        }
        return x_low, pack

    def _normalize_rho_input(self, rho_low: torch.Tensor) -> torch.Tensor:
        mode = str(getattr(self.config, "rho_input_mode", "log_zscore")).strip().lower()
        if mode == "tanh":
            scale = max(float(self.config.rho_input_scale), 1e-6)
            return torch.tanh(rho_low / scale)
        if mode == "log_zscore":
            eps = max(float(self.config.rho_log_eps), 1e-8)
            rho_log = torch.log(torch.clamp(rho_low, min=0.0) + eps)
            mean = float(self.config.rho_log_mean)
            std = max(float(self.config.rho_log_std), 1e-6)
            return (rho_log - mean) / std
        raise ValueError(f"Unsupported rho_input_mode={self.config.rho_input_mode!r}.")

    def _derive_m_dyn_low(
        self,
        r_warp_low: torch.Tensor,
        conf_depth_low: torch.Tensor,
        conf_covis_sharp_low: torch.Tensor,
    ) -> torch.Tensor:
        # m_dyn = sigmoid(k * (r_norm - tau)) * c_depth * c_covis_sharp
        # where r_norm is robustly normalized by a per-frame high quantile.
        r = torch.clamp(r_warp_low, min=0.0)
        q = float(self.config.m_dyn_quantile)
        q = min(max(q, 0.5), 0.999)
        bsz, time, _, _, _ = r.shape
        r_flat = r[:, :, 0].reshape(bsz, time, -1)
        qv = torch.quantile(r_flat, q, dim=-1, keepdim=True).clamp_min(1e-6)
        r_norm = (r_flat / qv).reshape_as(r[:, :, 0])
        k_dyn = float(self.config.m_dyn_k)
        tau_dyn = float(self.config.m_dyn_tau)
        m_dyn = torch.sigmoid(k_dyn * (r_norm - tau_dyn))
        m_dyn = m_dyn * conf_depth_low[:, :, 0] * conf_covis_sharp_low[:, :, 0]
        return torch.clamp(m_dyn, 0.0, 1.0).unsqueeze(2)

    def _build_luma_full(self, inputs: SSMInputs, height: int, width: int) -> torch.Tensor:
        if inputs.luma is not None:
            return self._ensure_5d(inputs.luma, name="luma")
        if inputs.rgb is None:
            raise ValueError("Either luma or rgb must be provided to build the input pack.")
        rgb = inputs.rgb
        if rgb.dim() != 5 or rgb.shape[2] != 3:
            raise ValueError("rgb must be shaped (B, T, 3, H, W).")
        r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
        luma = (
            self.config.luma_weights[0] * r
            + self.config.luma_weights[1] * g
            + self.config.luma_weights[2] * b
        )
        return luma.unsqueeze(2)

    @staticmethod
    def _normalize_clip(x: torch.Tensor, clip_value: float) -> torch.Tensor:
        if clip_value <= 0:
            return x
        return torch.clamp(x / clip_value, 0.0, 1.0)

    @staticmethod
    def _ensure_5d(
        x: torch.Tensor,
        *,
        name: str,
        expected_channels: int = 1,
    ) -> torch.Tensor:
        if x.dim() == 4:
            return x.unsqueeze(2)
        if x.dim() == 5:
            if x.shape[2] != expected_channels:
                raise ValueError(
                    f"{name} must have {expected_channels} channel(s), got shape {tuple(x.shape)}."
                )
            return x
        raise ValueError(
            f"{name} must be shaped (B,T,H,W) or (B,T,C,H,W), got {tuple(x.shape)}."
        )

    @staticmethod
    def _resize_tensor(x: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
        bsz, time, channels, height, width = x.shape
        x = x.reshape(bsz * time, channels, height, width)
        x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
        return x.reshape(bsz, time, channels, size[0], size[1])

    @staticmethod
    def _pool_tensor(x: torch.Tensor, size: Tuple[int, int], mode: str) -> torch.Tensor:
        bsz, time, channels, height, width = x.shape
        x = x.reshape(bsz * time, channels, height, width)
        if mode == "avg":
            pooled = F.adaptive_avg_pool2d(x, output_size=size)
        elif mode == "max":
            pooled = F.adaptive_max_pool2d(x, output_size=size)
        elif mode == "min":
            pooled = -F.adaptive_max_pool2d(-x, output_size=size)
        else:
            raise ValueError(f"Unsupported pool mode: {mode}")
        return pooled.reshape(bsz, time, channels, size[0], size[1])

    @staticmethod
    def _grad_mag(x: torch.Tensor) -> torch.Tensor:
        bsz, time, channels, height, width = x.shape
        x = x.reshape(bsz * time, channels, height, width)
        dx = x[..., :, 1:] - x[..., :, :-1]
        dy = x[..., 1:, :] - x[..., :-1, :]
        dx = F.pad(dx, (0, 1, 0, 0))
        dy = F.pad(dy, (0, 0, 0, 1))
        grad = torch.sqrt(dx * dx + dy * dy + 1e-6)
        return grad.reshape(bsz, time, channels, height, width)

    @staticmethod
    def _sobel_features(x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 5 or x.shape[2] != 1:
            raise ValueError("Sobel guidance expects luma tensor shaped (B,T,1,H,W).")
        bsz, time, _, height, width = x.shape
        x4d = x.reshape(bsz * time, 1, height, width)
        kernel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
            device=x4d.device,
            dtype=x4d.dtype,
        ).view(1, 1, 3, 3) / 8.0
        kernel_y = torch.tensor(
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
            device=x4d.device,
            dtype=x4d.dtype,
        ).view(1, 1, 3, 3) / 8.0
        sobel_x = F.conv2d(x4d, kernel_x, padding=1)
        sobel_y = F.conv2d(x4d, kernel_y, padding=1)
        grad_mag = torch.sqrt(sobel_x.square() + sobel_y.square() + 1e-6)
        out = torch.cat([sobel_x.abs(), sobel_y.abs(), grad_mag], dim=1)
        return out.reshape(bsz, time, 3, height, width)
