# Copyright (C) 2024 Apple Inc. All Rights Reserved.
# Depth Pro: Sharp Monocular Metric Depth in Less Than a Second


from __future__ import annotations

import logging
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Tuple, Union, cast

import torch
from torch import nn
from torchvision.transforms import (
    Compose,
    ConvertImageDtype,
    Lambda,
    Normalize,
    ToTensor,
)

from .network.decoder import MultiresConvDecoder
from .network.encoder import DepthProEncoder
from .network.fov import FOVNetwork
from .network.vit_factory import VIT_CONFIG_DICT, ViTConfig, ViTPreset, create_vit

LOGGER = logging.getLogger(__name__)


@dataclass
class DepthProConfig:
    """Configuration for DepthPro."""

    patch_encoder_preset: ViTPreset
    image_encoder_preset: ViTPreset
    decoder_features: int

    checkpoint_uri: Optional[str] = None
    fov_encoder_preset: Optional[ViTPreset] = None
    use_fov_head: bool = True


DEFAULT_MONODEPTH_CONFIG_DICT = DepthProConfig(
    patch_encoder_preset="dinov2l16_384",
    image_encoder_preset="dinov2l16_384",
    checkpoint_uri="./checkpoints/depth_pro.pt",
    decoder_features=256,
    use_fov_head=True,
    fov_encoder_preset="dinov2l16_384",
)


def create_backbone_model(preset: ViTPreset) -> Tuple[nn.Module, ViTConfig]:
    """Create and load a backbone model given a config.

    Args:
    ----
        preset: A backbone preset to load pre-defind configs.

    Returns:
    -------
        A Torch module and the associated config.

    """
    if preset in VIT_CONFIG_DICT:
        config = VIT_CONFIG_DICT[preset]
        model = create_vit(preset=preset, use_pretrained=False)
    else:
        raise KeyError(f"Preset {preset} not found.")

    return model, config


def create_model_and_transforms(
    config: DepthProConfig = DEFAULT_MONODEPTH_CONFIG_DICT,
    device: Union[torch.device, str, None] = None,
    precision: Optional[torch.dtype] = None,
    autocast_dtype: Optional[torch.dtype] = None,
    enable_flash_attention: bool = True,
    compile_model: bool = False,
    channels_last: bool = True,
) -> Tuple[DepthPro, Compose]:
    """Create a DepthPro model and load weights from `config.checkpoint_uri`.

    Args:
    ----
        config: The configuration for the DPT model architecture.
        device: Torch device to load the model onto. If None, default to CUDA.
        precision: Optional model parameter precision. If None, keep weights in FP32.
        autocast_dtype: Optional dtype for autocast during inference (default: BF16 on CUDA).
        enable_flash_attention: Toggle fused/scaled-dot-product attention where available.
        compile_model: Whether to wrap the model with torch.compile for faster inference.
        channels_last: Use channels-last memory layout when running on CUDA.

    Returns:
    -------
        The Torch DepthPro model and associated Transform.

    """
    if device is None:
        resolved_device = torch.device("cuda")
    elif isinstance(device, str):
        resolved_device = torch.device(device)
    else:
        resolved_device = device
    device = resolved_device
    if device.type != "cuda":
        raise RuntimeError(
            "DepthPro production runtime requires CUDA execution. "
            f"Got device={device.type!r}."
        )
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required but not available in this environment.")

    if autocast_dtype is None:
        autocast_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    if precision is None:
        precision = torch.float32

    _configure_sdp_backends(enable_flash_attention)

    patch_encoder, patch_encoder_config = create_backbone_model(preset=config.patch_encoder_preset)
    image_encoder, _ = create_backbone_model(preset=config.image_encoder_preset)

    fov_encoder = None
    if config.use_fov_head and config.fov_encoder_preset is not None:
        fov_encoder, _ = create_backbone_model(preset=config.fov_encoder_preset)

    dims_encoder = patch_encoder_config.encoder_feature_dims
    hook_block_ids = patch_encoder_config.encoder_feature_layer_ids
    encoder = DepthProEncoder(
        dims_encoder=dims_encoder,
        patch_encoder=patch_encoder,
        image_encoder=image_encoder,
        hook_block_ids=hook_block_ids,
        decoder_features=config.decoder_features,
    )
    decoder = MultiresConvDecoder(
        dims_encoder=[config.decoder_features] + list(encoder.dims_encoder),
        dim_decoder=config.decoder_features,
    )
    model = DepthPro(
        encoder=encoder,
        decoder=decoder,
        last_dims=(32, 1),
        use_fov_head=config.use_fov_head,
        fov_encoder=fov_encoder,
    )

    # Configure timm's SDPA dispatch explicitly so performance ablations are truthful.
    fused_blocks = _configure_fused_attention(
        model,
        enabled=enable_flash_attention and device.type == "cuda",
    )
    LOGGER.info(
        "%s fused attention on %d blocks",
        "Enabled" if enable_flash_attention and device.type == "cuda" else "Disabled",
        fused_blocks,
    )

    model = model.to(device)

    if precision in {torch.half, torch.bfloat16}:
        model = model.to(dtype=precision)

    if channels_last and device.type == "cuda":
        model = cast(DepthPro, cast(Any, model).to(memory_format=torch.channels_last))
        setattr(model, "_channels_last", True)
    else:
        setattr(model, "_channels_last", False)

    setattr(model, "_autocast_dtype", autocast_dtype if autocast_dtype != torch.float32 else None)
    setattr(model, "_enable_autocast", getattr(model, "_autocast_dtype") is not None)

    transform = Compose(
        [
            ToTensor(),
            Lambda(lambda x: x.to(device)),
            Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
            ConvertImageDtype(autocast_dtype if autocast_dtype is not None else precision),
        ]
    )

    if config.checkpoint_uri is not None:
        state_dict = torch.load(config.checkpoint_uri, map_location="cpu")
        missing_keys, unexpected_keys = model.load_state_dict(state_dict=state_dict, strict=True)

        if len(unexpected_keys) != 0:
            raise KeyError(f"Found unexpected keys when loading monodepth: {unexpected_keys}")

        # fc_norm is only for the classification head,
        # which we would not use. We only use the encoding.
        missing_keys = [key for key in missing_keys if "fc_norm" not in key]
        if len(missing_keys) != 0:
            raise KeyError(f"Keys are missing when loading monodepth: {missing_keys}")

    if compile_model:
        model.compile_for_inference()

    return model, transform


class DepthPro(nn.Module):
    """DepthPro network."""

    def __init__(
        self,
        encoder: DepthProEncoder,
        decoder: MultiresConvDecoder,
        last_dims: tuple[int, int],
        use_fov_head: bool = True,
        fov_encoder: Optional[nn.Module] = None,
    ):
        """Initialize DepthPro.

        Args:
        ----
            encoder: The DepthProEncoder backbone.
            decoder: The MultiresConvDecoder decoder.
            last_dims: The dimension for the last convolution layers.
            use_fov_head: Whether to use the field-of-view head.
            fov_encoder: A separate encoder for the field of view.

        """
        super().__init__()

        self.encoder = encoder
        self.decoder = decoder

        dim_decoder = decoder.dim_decoder
        self.head = nn.Sequential(
            nn.Conv2d(dim_decoder, dim_decoder // 2, kernel_size=3, stride=1, padding=1),
            nn.ConvTranspose2d(
                in_channels=dim_decoder // 2,
                out_channels=dim_decoder // 2,
                kernel_size=2,
                stride=2,
                padding=0,
                bias=True,
            ),
            nn.Conv2d(
                dim_decoder // 2,
                last_dims[0],
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.ReLU(True),
            nn.Conv2d(last_dims[0], last_dims[1], kernel_size=1, stride=1, padding=0),
            nn.ReLU(),
        )

        # Set the final convolution layer's bias to be 0.
        last_conv = cast(nn.Conv2d, self.head[4])
        if last_conv.bias is not None:
            last_conv.bias.data.fill_(0)

        # Set the FOV estimation head.
        if use_fov_head:
            self.fov = FOVNetwork(num_features=dim_decoder, fov_encoder=fov_encoder)

    @property
    def img_size(self) -> int:
        """Return the internal image size of the network."""
        return self.encoder.img_size

    def forward(
        self,
        x: torch.Tensor,
        *,
        estimate_focal_length: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Decode by projection and fusion of multi-resolution encodings.

        Args:
        ----
            x (torch.Tensor): Input image.

        Returns:
        -------
            The canonical inverse depth map [m] and the optional estimated field of view [deg].

        """
        _, _, H, W = x.shape
        assert H == self.img_size and W == self.img_size

        encodings = self.encoder(x)
        features, features_0 = self.decoder(encodings)
        canonical_inverse_depth = self.head(features)

        fov_deg = None
        if estimate_focal_length and hasattr(self, "fov"):
            fov_deg = self.fov.forward(x, features_0.detach())

        return canonical_inverse_depth, fov_deg

    def compile_for_inference(self) -> None:
        """Compile the bound forward method that :meth:`infer` actually invokes.

        Wrapping the module with ``torch.compile(model)`` only compiles calls through
        ``model(...)``. Depth Pro's public inference API calls the custom ``infer`` method, so the
        compiled module wrapper is bypassed. Replacing this bound forward callable keeps the public
        API and state-dict layout unchanged while ensuring inference enters the compiled graph.
        """
        if getattr(self, "_inference_compiled", False):
            return
        compiled_forward = torch.compile(self.forward, mode="reduce-overhead", fullgraph=False)
        setattr(self, "forward", compiled_forward)
        setattr(self, "_inference_compiled", True)

    @torch.inference_mode()
    def infer(
        self,
        x: torch.Tensor,
        f_px: Optional[Union[float, torch.Tensor]] = None,
        interpolation_mode="bilinear",
    ) -> Mapping[str, torch.Tensor]:
        """Infer depth and fov for a given image.

        If the image is not at network resolution, it is resized to 1536x1536 and
        the estimated depth is resized to the original image resolution.
        Note: if the focal length is given, the estimated value is ignored and the provided
        focal length is use to generate the metric depth values.

        Args:
        ----
            x (torch.Tensor): Input image
            f_px (torch.Tensor): Optional focal length in pixels corresponding to `x`.
            interpolation_mode (str): Interpolation function for downsampling/upsampling.

        Returns:
        -------
            Tensor dictionary (torch.Tensor): depth [m], focallength [pixels].

        """
        if len(x.shape) == 3:
            x = x.unsqueeze(0)

        if getattr(self, "_channels_last", False):
            x = x.to(memory_format=torch.channels_last)

        autocast_dtype = getattr(self, "_autocast_dtype", None)
        use_autocast = autocast_dtype is not None and x.device.type != "cpu"
        amp_ctx = (
            torch.autocast(device_type=x.device.type, dtype=autocast_dtype)
            if use_autocast
            else nullcontext()
        )

        _, _, H, W = x.shape
        resize = H != self.img_size or W != self.img_size

        if resize:
            x = nn.functional.interpolate(
                x,
                size=(self.img_size, self.img_size),
                mode=interpolation_mode,
                align_corners=False,
            )

        focal_length_px: torch.Tensor | None
        if f_px is None:
            focal_length_px = None
        elif torch.is_tensor(f_px):
            focal_length_px = f_px.to(device=x.device, dtype=torch.float32)
        else:
            focal_length_px = torch.tensor(float(f_px), device=x.device, dtype=torch.float32)

        with amp_ctx:
            canonical_inverse_depth, fov_deg = self.forward(
                x,
                estimate_focal_length=focal_length_px is None,
            )

        if focal_length_px is None:
            if fov_deg is None:
                raise RuntimeError("FOV head is required when focal length is not provided.")
            focal_length_px = 0.5 * W / torch.tan(
                0.5 * torch.deg2rad(fov_deg.to(torch.float))
            )

        # Metric depth remains FP32 even when the network executes under BF16/FP16 autocast.
        inverse_depth = canonical_inverse_depth.float() * (W / focal_length_px)
        focal_length_px = focal_length_px.squeeze()

        if resize:
            inverse_depth = nn.functional.interpolate(
                inverse_depth, size=(H, W), mode=interpolation_mode, align_corners=False
            )

        depth = 1.0 / torch.clamp(inverse_depth, min=1e-4, max=1e4)

        return {
            "depth": depth.squeeze(),
            "focallength_px": focal_length_px,
        }


def _configure_sdp_backends(enable_flash_attention: bool) -> None:
    """Enable fast scaled-dot-product attention kernels when available."""
    if not enable_flash_attention or not torch.cuda.is_available():
        return
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        torch.backends.cuda.enable_math_sdp(True)
        LOGGER.info("Enabled CUDA SDP backends (flash & mem-efficient).")
    except AttributeError:
        try:
            torch.backends.cuda.sdp_kernel(
                enable_flash=True, enable_mem_efficient=True, enable_math=True
            )
            LOGGER.info("Configured torch.backends.cuda.sdp_kernel for fused attention.")
        except Exception as exc:  # pragma: no cover - best effort
            LOGGER.warning("Could not configure SDP backends: %s", exc)


def _configure_fused_attention(module: nn.Module, *, enabled: bool) -> int:
    """Set timm attention blocks to a reproducible fused or explicit attention path."""
    configured = 0
    for sub in module.modules():
        if hasattr(sub, "fused_attn"):
            try:
                setattr(sub, "fused_attn", enabled)
                configured += 1
            except Exception:
                continue
    return configured
