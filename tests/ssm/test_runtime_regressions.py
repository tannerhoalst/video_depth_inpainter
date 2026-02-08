from types import SimpleNamespace

import pytest
import torch
from ssm.runtime import SSMRuntimeConfig, refine_sequence_streaming

from ssm import SSMInputs


class _DummyStreamingModel:
    def __init__(self) -> None:
        self.config = SimpleNamespace(low_res_factor=2, c_final_floor=0.0)
        self.training = True
        self.forward_calls = 0

    def eval(self) -> "_DummyStreamingModel":
        self.training = False
        return self

    def train(self) -> "_DummyStreamingModel":
        self.training = True
        return self

    def init_ssm_state(
        self,
        batch_size: int,
        low_res_shape: tuple[int, int],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> list[torch.Tensor]:
        h, w = low_res_shape
        return [torch.zeros((batch_size, 1, h, w), device=device, dtype=dtype)]

    def forward_streaming(
        self,
        inputs: SSMInputs,
        ssm_state: list[torch.Tensor],
    ) -> tuple[SimpleNamespace, list[torch.Tensor]]:
        self.forward_calls += 1
        return SimpleNamespace(rho_final=inputs.rho_pro + 1.0), ssm_state


def _make_inputs(
    *,
    batch: int = 1,
    time: int = 3,
    height: int = 4,
    width: int = 4,
    conf_time: int | None = None,
) -> SSMInputs:
    conf_time = time if conf_time is None else conf_time
    rho_pro = torch.rand(batch, time, height, width)
    conf_depth = torch.rand(batch, conf_time, height, width)
    conf_covis = torch.rand(batch, conf_time, height, width)
    err_u = torch.rand(batch, conf_time, height, width)
    f_flicker = torch.rand(batch, conf_time, height, width)
    return SSMInputs(
        rho_pro=rho_pro,
        conf_depth=conf_depth,
        conf_covis=conf_covis,
        err_u=err_u,
        f_flicker=f_flicker,
        u_scale=torch.tensor(1.0),
    )


def test_runtime_empty_sequence_returns_empty_output_and_preserves_train_state() -> None:
    model = _DummyStreamingModel()
    inputs = _make_inputs(time=0)
    cfg = SSMRuntimeConfig(streaming_chunk_len=2)

    out, state = refine_sequence_streaming(model, inputs, cfg)

    assert out.shape == (1, 0, 4, 4)
    assert state is not None
    assert model.forward_calls == 0
    assert model.training is True


def test_runtime_rejects_c_final_time_mismatch() -> None:
    model = _DummyStreamingModel()
    inputs = _make_inputs(time=3)
    cfg = SSMRuntimeConfig()
    bad_c_final = torch.ones(1, 2, 4, 4)

    with pytest.raises(ValueError, match="c_final time dimension mismatch"):
        _ = refine_sequence_streaming(model, inputs, cfg, c_final=bad_c_final)

    assert model.forward_calls == 0
    assert model.training is True


def test_runtime_rejects_confidence_time_mismatch_when_building_c_final() -> None:
    model = _DummyStreamingModel()
    inputs = _make_inputs(time=3, conf_time=2)
    cfg = SSMRuntimeConfig()

    with pytest.raises(ValueError, match="conf_depth time dimension mismatch"):
        _ = refine_sequence_streaming(model, inputs, cfg)

    assert model.forward_calls == 0
    assert model.training is True


class _StateAccumulatorModel:
    def __init__(self) -> None:
        self.config = SimpleNamespace(low_res_factor=1, c_final_floor=0.0)
        self.training = True

    def eval(self) -> "_StateAccumulatorModel":
        self.training = False
        return self

    def train(self) -> "_StateAccumulatorModel":
        self.training = True
        return self

    def init_ssm_state(
        self,
        batch_size: int,
        low_res_shape: tuple[int, int],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> list[torch.Tensor]:
        h, w = low_res_shape
        return [torch.zeros((batch_size, 1, h, w), device=device, dtype=dtype)]

    def forward_streaming(
        self,
        inputs: SSMInputs,
        ssm_state: list[torch.Tensor],
    ) -> tuple[SimpleNamespace, list[torch.Tensor]]:
        state = ssm_state[0]
        outs = []
        for _ in range(inputs.rho_pro.shape[1]):
            state = state + 1.0
            outs.append(state.squeeze(1))
        return SimpleNamespace(rho_final=torch.stack(outs, dim=1)), [state]


def test_runtime_keyframe_state_reset_changes_future_state_trajectory() -> None:
    model = _StateAccumulatorModel()
    inputs = _make_inputs(time=4, height=2, width=2)

    cfg_no_reset = SSMRuntimeConfig(
        keyframe_interval=2,
        keyframe_weight=0.0,
        use_keyframe_weight_floor=False,
        state_reset_on_keyframe=False,
        state_decay=0.0,
        state_decay_interval=0,
        state_reset_interval=0,
        streaming_chunk_len=0,
    )
    cfg_reset = SSMRuntimeConfig(
        keyframe_interval=2,
        keyframe_weight=0.0,
        use_keyframe_weight_floor=False,
        state_reset_on_keyframe=True,
        state_decay=0.0,
        state_decay_interval=0,
        state_reset_interval=0,
        streaming_chunk_len=0,
    )

    rho_no_reset, _ = refine_sequence_streaming(model, inputs, cfg_no_reset)
    rho_reset, _ = refine_sequence_streaming(model, inputs, cfg_reset)

    expected_no_reset = torch.tensor([1.0, 2.0, 3.0, 4.0]).view(1, 4, 1, 1).expand_as(rho_no_reset)
    expected_reset = torch.tensor([1.0, 2.0, 1.0, 2.0]).view(1, 4, 1, 1).expand_as(rho_reset)
    torch.testing.assert_close(rho_no_reset, expected_no_reset, rtol=0.0, atol=0.0)
    torch.testing.assert_close(rho_reset, expected_reset, rtol=0.0, atol=0.0)
