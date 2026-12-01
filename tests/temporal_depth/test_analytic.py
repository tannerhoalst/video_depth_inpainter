from __future__ import annotations

import json
from dataclasses import asdict, replace

import pytest
import torch

from temporal_depth import (
    ANALYTIC_REPORT_SCHEMA_VERSION,
    AnalyticOverfitConfig,
    TemporalDepthStabilizerConfig,
    load_compatible_analytic_report,
    run_analytic_overfit,
)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA qualification needs a GPU"
            ),
        ),
    ],
)
def test_analytic_gate_is_deterministic_and_reports_finite_metrics(device) -> None:
    config = AnalyticOverfitConfig(
        model=TemporalDepthStabilizerConfig(
            channels=(8, 8, 8),
            attention_samples=1,
        ),
        steps=3,
        batch_size=3,
        height=32,
        width=32,
        device=device,
        amp_dtype="float32" if device == "cpu" else "bfloat16",
    )

    rng = torch.get_rng_state()
    mode = torch.get_deterministic_debug_mode()
    benchmark = torch.backends.cudnn.benchmark
    first = run_analytic_overfit(config, enforce=False, show_progress=False)
    second = run_analytic_overfit(config, enforce=False, show_progress=False)

    assert torch.equal(torch.get_rng_state(), rng)
    assert torch.get_deterministic_debug_mode() == mode
    assert torch.backends.cudnn.benchmark == benchmark
    assert first == second
    assert first["supported_fraction"] > 0
    assert first["conflicting_context_rejected"]
    assert first["raw_flicker"] > 0
    assert first["refined_flicker"] >= 0


def test_reusable_analytic_report_requires_exact_passed_identity(tmp_path) -> None:
    config = AnalyticOverfitConfig(device="cpu", amp_dtype="float32")
    path = tmp_path / "analytic.json"
    payload = {
        "schema_version": ANALYTIC_REPORT_SCHEMA_VERSION,
        "config": json.loads(json.dumps(asdict(config))),
        "passed": True,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")

    assert load_compatible_analytic_report(path, config) == payload
    with pytest.raises(ValueError, match="configuration"):
        load_compatible_analytic_report(
            path,
            replace(config, steps=config.steps + 1),
        )

    payload["passed"] = False
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="did not pass"):
        load_compatible_analytic_report(path, config)
