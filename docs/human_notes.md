add determerminism tests for confidence module. (we already have one for the ssm module)

remaining improvements that can be made to the videomamba repo: 
  - Determinism: seed control + torch/cudnn determinism flags in training scripts.
  - Performance: optional fused kernels gating + profile notes for chunk size tradeoffs.



___________________________________________________________________________
  › Please do a deep technical audit of the SSM refiner pipeline in this repo.

    Context:
    - Read `AGENTS.md`
    - Read `docs/ssm/ssm_todo_updated.md`
    - Read `docs/confidence/confidence_todo_updated.md` only where it affects SSM inputs/gating.

    Scope:
    - `src/ssm/*`
    - `scripts/ssm/*`
    - `configs/ssm/*`
    - related tests in `tests/ssm/*`
    mismatches.
    2. Prioritize findings by severity, with exact file:line references.
    3. For each finding: explain impact, root cause, and concrete fix.
    4. Implement fixes for High/Medium issues.
    - Keep unrelated files untouched.
    - Do not revert pre-existing user changes.





› • Please do a deep technical audit of the Confidence module pipeline in this repo.
    Scope:
    - `src/confidence/*`
    - `scripts/confidence/*`
    - `configs/confidence/*`
    What I need:
    1. Find correctness bugs, data/label leakage risks, train/infer mismatch, calibration errors, and performance/
    efficiency issues.
    2. Verify that training, precompute, calibration, and eval pipelines are logically consistent and runnable end-
    7. Run lint + tests and report results.

    Output format:
    - Findings first (High → Medium → Low), then assumptions/questions, then change summary.
    - Keep unrelated files untouched.




› You are a senior ML systems auditor. Do a deep, adversarial technical audit of the depth+confidence+SSM pipeline in this repo, with one goal: verify and improve cross-module synergy, correctness, and optimality.

    - docs/confidence/confidence_todo_updated.md
    - docs/ssm/ssm_todo_updated.md

    Scope:
    - src/ssm/*
    - scripts/confidence/*
    - scripts/ssm/*
    - configs/confidence/*
    - tests/ssm/*
    - integration points between modules (manifests, dataset loading, runtime wiring, calibration, training/eval scripts)

    2) Verify SSM uses confidence/depth signals correctly:
       - conf_covis_sharp, conf_depth, err_u, b_covis, f_flicker, calibration, u_scale
       - c_final construction and usage consistency in train/eval/runtime
    3) Verify proper use of GT depth and geometry during training:
    5) Detect train/eval/runtime mismatches and dead/unreachable/suboptimal code paths.
    6) Propose and implement optimal upgrades with strict fail-fast behavior over silent fallback.

    Output format (strict):
    - Then assumptions/questions
    - Then concise change summary

    Implementation requirements:
    - Prefer elegant, minimal, high-signal changes.
    - Remove/forbid legacy compatibility paths that can hide incorrect behavior.
    - If a fallback must remain, justify it and add explicit validation + test coverage.

    Success criteria:
    - Confidence + depth + SSM form a coherent, strict, and optimal pipeline.
    - No silent contract drift.
    - No “works but wrong” fallback behavior.