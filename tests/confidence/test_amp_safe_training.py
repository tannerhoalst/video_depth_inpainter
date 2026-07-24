from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from confidence.network.confidence_net import ConfidenceNet, ConfidenceNetConfig


def _load_training_module():
    script = Path(__file__).parents[2] / "scripts" / "confidence" / "train_confidence_net.py"
    spec = importlib.util.spec_from_file_location("confidence_amp_training_test", script)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(spec.name, None)
    return module


def test_probability_heads_expose_matching_logits() -> None:
    model = ConfidenceNet(
        ConfidenceNetConfig(
            in_channels=12,
            base_channels=8,
            num_levels=2,
            dilations=(1,),
            covis_boundary_channels=8,
        )
    ).eval()

    with torch.no_grad():
        outputs = model(torch.randn((2, 12, 16, 20), dtype=torch.float32))

    for probability_key, logits_key in (
        ("c_covis_sharp_prev", "c_covis_sharp_prev_logits"),
        ("c_covis_sharp_next", "c_covis_sharp_next_logits"),
        ("b_covis", "b_covis_logits"),
    ):
        torch.testing.assert_close(
            outputs[probability_key],
            torch.sigmoid(outputs[logits_key]),
        )


def test_weighted_logits_bce_is_bf16_autocast_safe() -> None:
    module = _load_training_module()
    logits = torch.randn((2, 1, 8, 10), dtype=torch.float32, requires_grad=True)
    target = torch.rand_like(logits)
    weight = torch.rand_like(logits)

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        loss = module._weighted_bce_with_logits(logits, target, weight)

    expected_map = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    expected = (expected_map * weight).sum() / (weight.sum() + 1e-6)
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def test_captured_progress_uses_runner_width(monkeypatch) -> None:
    module = _load_training_module()
    monkeypatch.setattr(module.sys, "stderr", SimpleNamespace(isatty=lambda: False))
    monkeypatch.setenv("TQDM_NCOLS", "79")

    assert module._progress_layout() == {"dynamic_ncols": False, "ncols": 79}


def test_live_metrics_are_compact() -> None:
    module = _load_training_module()
    losses = {
        name: torch.tensor(value)
        for name, value in {
            "total": 1.23456,
            "m_nll": 0.23456,
            "c": 0.34567,
            "b": 0.45678,
            "eu_invalid": 0.56789,
        }.items()
    }

    assert module._live_metrics(losses) == {
        "loss": "1.2346",
        "m": "0.2346",
        "c": "0.3457",
        "b": "0.4568",
        "eu": "0.5679",
    }


def test_full_confidence_loss_backward_is_bf16_autocast_safe() -> None:
    module = _load_training_module()
    model = ConfidenceNet(
        ConfidenceNetConfig(
            in_channels=12,
            base_channels=8,
            num_levels=2,
            dilations=(1,),
            covis_boundary_channels=8,
        )
    )
    batch_size, height, width = 2, 16, 20
    ones = torch.ones((batch_size, height, width), dtype=torch.float32)
    batch = {
        "features": torch.randn((batch_size, 12, height, width), dtype=torch.float32),
        "m_gt": ones,
        "labels_m_eu_prev": ones,
        "labels_m_eu_next": ones,
        "labels_valid_prev": ones,
        "labels_valid_next": ones,
        "labels_y_m": torch.randn_like(ones),
        "labels_y_u_prev": torch.randn_like(ones),
        "labels_y_u_next": torch.randn_like(ones),
        "labels_covis_dist": torch.rand_like(ones) * 8.0,
        "labels_c_covis_prev": torch.rand_like(ones),
        "labels_c_covis_next": torch.rand_like(ones),
        "labels_b_covis": torch.rand_like(ones),
    }
    args = SimpleNamespace(
        tex_weight_a=0.2,
        tex_weight_b=0.8,
        v_m_min=-6.0,
        v_m_max=1.4,
        v_u_min=-6.0,
        v_u_max=1.4,
        student_t_nu=3.0,
        e_u_cap=35.0,
        eps_u=0.01,
        sigma_bnd=4.0,
        lambda_bnd=2.0,
        w_pos=3.0,
        lambda_conf_temp_m=0.0,
        lambda_conf_temp_bnd=0.0,
        lambda_conf_temp_eu=0.0,
        alpha_smooth=10.0,
        lambda_metric=1.0,
        lambda_sigma_m=0.0001,
        lambda_covis=1.0,
        lambda_boundary=0.25,
        lambda_eu=0.75,
        lambda_eu_invalid=0.05,
        lambda_sigma=0.0001,
        lambda_smooth=0.05,
    )

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        losses = module.forward_loss(batch, model, args)

    assert torch.isfinite(losses["total"])
    losses["total"].backward()
    gradients = [parameter.grad for parameter in model.parameters()]
    assert all(gradient is not None for gradient in gradients)
    assert all(torch.isfinite(gradient).all() for gradient in gradients if gradient is not None)
