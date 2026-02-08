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
  You are a senior ML systems auditor. Perform an adversarial, implementation-level audit of the SSM pipeline with one goal: detect and fix cross-module contract drift, correctness bugs,
  train/eval/runtime mismatch, and silent fallback behavior.

  Scope:
  - src/ssm/**
  - scripts/ssm/**
  - scripts/confidence/**
  - configs/confidence/**
  - tests/ssm/**
  - docs/confidence/confidence_todo_updated.md
  - docs/ssm/ssm_todo_updated.md

  Hard requirements:
  1. Treat this as a code review + fix task, not a summary task.
  2. Prefer fail-fast behavior over silent fallback.
  3. Remove or forbid legacy compatibility paths that can hide wrong behavior.
  4. If fallback must remain, justify it and add explicit validation + regression tests.
  5. Verify coherence of confidence/depth/SSM contracts end-to-end:
  - conf_depth, conf_covis_sharp, b_covis, err_u/e_u, u_scale
  - c_final construction and usage consistency in training, eval, runtime, benchmarks, determinism tools
  - GT depth, m_gt, poses, K usage in losses and metrics
  6. Hunt for train/eval/runtime drift by checking all call sites, not just core modules.
  7. Validate by running tests (at least tests/ssm, plus targeted new tests for each fix).

  Audit method you must follow:
  - First: enumerate findings by severity with exact file:line references.
  - Then: implement fixes.
  - Then: add/adjust regression tests.
  - Then: rerun tests and report results.
  - Explicitly list any residual risks if no further fixes are made.

  Output format (strict):
  1. Findings (severity-ordered, with file:line)
  2. Assumptions/questions
  3. Concise change summary
  4. Test evidence (commands run + pass/fail)