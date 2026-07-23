from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

LOCKED_BASELINES = (
    "raw_depth_pro",
    "simple_ema",
    "geometry_aware_robust",
    "refiner_ssm",
)
LOWER_IS_BETTER = (
    "temporal_stability_mc",
    "disparity_flicker_px",
    "warp_hole_ratio",
)
HIGHER_IS_BETTER = ("depth_boundary_f1",)


@dataclass(frozen=True)
class PromotionPolicy:
    min_relative_improvement: float = 0.001
    max_mae_relative_regression: float = 0.02

    def __post_init__(self) -> None:
        if not 0.0 <= self.min_relative_improvement < 1.0:
            raise ValueError("min_relative_improvement must lie in [0,1).")
        if self.max_mae_relative_regression < 0.0:
            raise ValueError("max_mae_relative_regression must be non-negative.")


def _metric(group: Mapping[str, Any], name: str, metric: str) -> float:
    values = group.get(name)
    if not isinstance(values, Mapping) or metric not in values:
        raise ValueError(f"Missing locked metric summary['{name}']['{metric}'].")
    return float(values[metric])


def evaluate_refiner_promotion(
    summary: Mapping[str, Any],
    policy: PromotionPolicy = PromotionPolicy(),
) -> dict[str, Any]:
    """Evaluate the fail-closed release gate against all non-learned baselines."""
    missing = [name for name in LOCKED_BASELINES if name not in summary]
    if missing:
        raise ValueError(f"Missing locked baseline groups: {missing}.")

    candidate = "refiner_ssm"
    competitors = LOCKED_BASELINES[:-1]
    gates: dict[str, dict[str, Any]] = {}

    for metric in LOWER_IS_BETTER:
        candidate_value = _metric(summary, candidate, metric)
        best_baseline = min(_metric(summary, name, metric) for name in competitors)
        allowed_max = best_baseline * (1.0 - policy.min_relative_improvement)
        gates[metric] = {
            "pass": candidate_value <= allowed_max,
            "candidate": candidate_value,
            "best_non_learned_baseline": best_baseline,
            "allowed_max": allowed_max,
            "direction": "lower",
        }

    for metric in HIGHER_IS_BETTER:
        candidate_value = _metric(summary, candidate, metric)
        best_baseline = max(_metric(summary, name, metric) for name in competitors)
        required_min = best_baseline * (1.0 + policy.min_relative_improvement)
        gates[metric] = {
            "pass": candidate_value >= required_min,
            "candidate": candidate_value,
            "best_non_learned_baseline": best_baseline,
            "required_min": required_min,
            "direction": "higher",
        }

    candidate_mae = _metric(summary, candidate, "mae_rho")
    raw_mae = _metric(summary, "raw_depth_pro", "mae_rho")
    mae_limit = raw_mae * (1.0 + policy.max_mae_relative_regression)
    gates["mae_rho"] = {
        "pass": candidate_mae <= mae_limit,
        "candidate": candidate_mae,
        "raw_depth_pro": raw_mae,
        "allowed_max": mae_limit,
        "direction": "lower_guardrail",
    }

    promoted = all(bool(gate["pass"]) for gate in gates.values())
    return {
        "promoted": promoted,
        "decision": "promote" if promoted else "reject",
        "policy": {
            "min_relative_improvement": policy.min_relative_improvement,
            "max_mae_relative_regression": policy.max_mae_relative_regression,
        },
        "gates": gates,
    }


__all__ = [
    "HIGHER_IS_BETTER",
    "LOCKED_BASELINES",
    "LOWER_IS_BETTER",
    "PromotionPolicy",
    "evaluate_refiner_promotion",
]
