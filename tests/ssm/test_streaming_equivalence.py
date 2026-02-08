import importlib

import pytest
import torch
from ssm.runtime import SSMRuntimeConfig, refine_sequence_streaming

from ssm import SSMInputs, SSMRefiner, SSMRefinerConfig

try:
    importlib.import_module("models.videomamba.videomamba")
except ImportError:
    pytest.skip("VideoMamba is required for SSM streaming tests.", allow_module_level=True)
if not torch.cuda.is_available():
    pytest.skip("CUDA is required for VideoMamba streaming tests.", allow_module_level=True)


def _build_inputs(
    batch: int, time: int, height: int, width: int, device: torch.device
) -> SSMInputs:
    torch.manual_seed(0)
    rho_pro = torch.rand(batch, time, height, width, device=device)
    conf_depth = torch.rand(batch, time, height, width, device=device)
    conf_covis_sharp = torch.rand(batch, time, height, width, device=device)
    err_u = torch.rand(batch, time, height, width, device=device)
    f_flicker = torch.rand(batch, time, height, width, device=device)
    r_warp = torch.rand(batch, time, height, width, device=device)
    rgb = torch.rand(batch, time, 3, height, width, device=device)
    return SSMInputs(
        rho_pro=rho_pro,
        conf_depth=conf_depth,
        conf_covis_sharp=conf_covis_sharp,
        err_u=err_u,
        f_flicker=f_flicker,
        r_warp_feat=r_warp,
        rgb=rgb,
        u_scale=torch.tensor(1.0, device=device),
    )


def test_streaming_chunk_matches_full_sequence():
    device = torch.device("cuda")
    config = SSMRefinerConfig(
        low_res_factor=2,
        spatial_channels=8,
        spatial_layers=1,
        temporal_embed_dim=8,
        temporal_depth=1,
        patch_size=2,
        ssm_cfg={"d_state": 4, "d_conv": 2, "expand": 1},
        guided_upsample_mode="bilinear",
        flicker_bias=0.0,
    )
    model = SSMRefiner(config).to(device)
    model.eval()

    inputs = _build_inputs(batch=1, time=4, height=8, width=8, device=device)
    runtime_cfg_full = SSMRuntimeConfig(
        keyframe_interval=64,
        state_decay=0.05,
        state_decay_interval=64,
        state_reset_interval=0,
        streaming_chunk_len=0,
    )
    runtime_cfg_chunked = SSMRuntimeConfig(
        keyframe_interval=64,
        state_decay=0.05,
        state_decay_interval=64,
        state_reset_interval=0,
        streaming_chunk_len=2,
    )

    rho_full, _ = refine_sequence_streaming(model, inputs, runtime_cfg_full)
    rho_stream, _ = refine_sequence_streaming(model, inputs, runtime_cfg_chunked)

    torch.testing.assert_close(rho_stream, rho_full, rtol=0.0, atol=1e-5)
