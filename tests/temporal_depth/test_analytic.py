from __future__ import annotations

from temporal_depth import (
    AnalyticOverfitConfig,
    TemporalDepthStabilizerConfig,
    run_analytic_overfit,
)


def test_analytic_gate_is_deterministic_and_reports_finite_metrics() -> None:
    config = AnalyticOverfitConfig(
        model=TemporalDepthStabilizerConfig(
            channels=(8, 8, 8),
            attention_samples=1,
        ),
        steps=1,
        batch_size=3,
        height=32,
        width=32,
        device="cpu",
        amp_dtype="float32",
    )

    first = run_analytic_overfit(config, enforce=False, show_progress=False)
    second = run_analytic_overfit(config, enforce=False, show_progress=False)

    assert first == second
    assert first["raw_flicker"] > 0
    assert first["refined_flicker"] >= 0
