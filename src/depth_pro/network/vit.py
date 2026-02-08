# Copyright (C) 2024 Apple Inc. All Rights Reserved.


from typing import Any, Callable, Sequence, cast

try:
    from timm.layers.pos_embed import resample_abs_pos_embed
except ImportError as err:
    print("ImportError: {0}".format(err))
    resample_abs_pos_embed = None
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint


def make_vit_b16_backbone(
    model: Any,
    encoder_feature_dims: Sequence[int],
    encoder_feature_layer_ids: Sequence[int],
    vit_features: int,
    start_index: int = 1,
    use_grad_checkpointing: bool = False,
) -> nn.Module:
    """Make a ViTb16 backbone for the DPT model."""
    if use_grad_checkpointing:
        model.set_grad_checkpointing()

    vit_model = nn.Module()
    vit_module = cast(Any, vit_model)
    vit_module.hooks = encoder_feature_layer_ids
    vit_module.model = model
    vit_module.features = encoder_feature_dims
    vit_module.vit_features = vit_features
    backbone = cast(Any, vit_module.model)
    backbone.start_index = start_index
    backbone.patch_size = backbone.patch_embed.patch_size
    backbone.is_vit = True
    backbone.forward = backbone.forward_features

    return vit_model


def forward_features_eva_fixed(self: Any, x: torch.Tensor) -> torch.Tensor:
    """Encode features."""
    x = self.patch_embed(x)
    x, rot_pos_embed = self._pos_embed(x)
    for blk in self.blocks:
        if self.grad_checkpointing:
            x = cast(torch.Tensor, checkpoint(blk, x, rot_pos_embed))
        else:
            x = blk(x, rot_pos_embed)
    x = self.norm(x)
    return x


def resize_vit(model: Any, img_size: Sequence[int]) -> Any:
    """Resample the ViT module to the given size."""
    if resample_abs_pos_embed is None:
        raise ImportError("timm positional embedding resampler is unavailable.")
    resample_fn = cast(Callable[..., torch.Tensor], resample_abs_pos_embed)
    patch_size = model.patch_embed.patch_size
    model.patch_embed.img_size = img_size
    grid_size = tuple([s // p for s, p in zip(img_size, patch_size)])
    model.patch_embed.grid_size = grid_size

    pos_embed = resample_fn(
        model.pos_embed,
        grid_size,  # img_size
        num_prefix_tokens=(
            0 if getattr(model, "no_embed_class", False) else model.num_prefix_tokens
        ),
    )
    model.pos_embed = torch.nn.Parameter(pos_embed)

    return model


def resize_patch_embed(model: Any, new_patch_size: tuple[int, int] = (16, 16)) -> Any:
    """Resample the ViT patch size to the given one."""
    # interpolate patch embedding
    if hasattr(model, "patch_embed"):
        old_patch_size = model.patch_embed.patch_size

        if new_patch_size[0] != old_patch_size[0] or new_patch_size[1] != old_patch_size[1]:
            patch_embed_proj = model.patch_embed.proj.weight
            patch_embed_proj_bias = model.patch_embed.proj.bias
            use_bias = True if patch_embed_proj_bias is not None else False
            _, _, h, w = patch_embed_proj.shape

            new_patch_embed_proj = torch.nn.functional.interpolate(
                patch_embed_proj,
                size=[new_patch_size[0], new_patch_size[1]],
                mode="bicubic",
                align_corners=False,
            )
            new_patch_embed_proj = (
                new_patch_embed_proj * (h / new_patch_size[0]) * (w / new_patch_size[1])
            )

            model.patch_embed.proj = nn.Conv2d(
                in_channels=model.patch_embed.proj.in_channels,
                out_channels=model.patch_embed.proj.out_channels,
                kernel_size=new_patch_size,
                stride=new_patch_size,
                bias=use_bias,
            )

            if use_bias:
                model.patch_embed.proj.bias = patch_embed_proj_bias

            model.patch_embed.proj.weight = torch.nn.Parameter(new_patch_embed_proj)

            model.patch_size = new_patch_size
            model.patch_embed.patch_size = new_patch_size
            model.patch_embed.img_size = (
                int(model.patch_embed.img_size[0] * new_patch_size[0] / old_patch_size[0]),
                int(model.patch_embed.img_size[1] * new_patch_size[1] / old_patch_size[1]),
            )

    return model
