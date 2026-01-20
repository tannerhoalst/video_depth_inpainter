import importlib

import pytest
import torch

from ssm import SSMInputs, SSMRefiner, SSMRefinerConfig
from ssm.runtime import SSMRuntimeConfig, refine_sequence, refine_sequence_streaming


try:
    importlib.import_module("models.videomamba.videomamba")
except ImportError:
    pytest.skip("VideoMamba is required for SSM streaming tests.", allow_module_level=True)


def _build_inputs(batch: int, time: int, height: int, width: int) -> SSMInputs:
    torch.manual_seed(0)
    rho_pro = torch.rand(batch, time, height, width)
    conf_depth = torch.rand(batch, time, height, width)
    conf_covis = torch.rand(batch, time, height, width)
    err_u = torch.rand(batch, time, height, width)
    f_flicker = torch.rand(batch, time, height, width)
    rgb = torch.rand(batch, time, 3, height, width)
    return SSMInputs(
        rho_pro=rho_pro,
        conf_depth=conf_depth,
        conf_covis=conf_covis,
        err_u=err_u,
        f_flicker=f_flicker,
        rgb=rgb,
        u_scale=torch.tensor(1.0),
    )


def test_streaming_chunk_matches_full_sequence():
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
    model = SSMRefiner(config)
    model.eval()

    inputs = _build_inputs(batch=1, time=4, height=8, width=8)
    runtime_cfg = SSMRuntimeConfig(
        keyframe_interval=0,
        state_decay=0.0,
        state_decay_interval=0,
        state_reset_interval=0,
        streaming_chunk_len=2,
    )

    rho_full, _ = refine_sequence(model, inputs, runtime_cfg)
    rho_stream, _ = refine_sequence_streaming(model, inputs, runtime_cfg)

    torch.testing.assert_close(rho_stream, rho_full, rtol=0.0, atol=1e-5)
