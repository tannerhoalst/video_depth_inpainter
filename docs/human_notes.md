add determerminism tests for confidence module. (we already have one for the ssm module)

remaining improvements that can be made to the videomamba repo: 
  - Determinism: seed control + torch/cudnn determinism flags in training scripts.
  - Performance: optional fused kernels gating + profile notes for chunk size tradeoffs.



___________________________________________________________________________
  › Please do a deep technical audit of the SSM refiner pipeline in this repo.

    Context:
    - Read `AGENTS.md`
    - Read `docs/refiner_ssm/refiner_ssm_todo_updated.md`
    - Read `docs/confidence/confidence_todo_updated.md` only where it affects SSM inputs/gating.
  You are a senior ML systems auditor. Perform an adversarial, implementation-level audit of the SSM pipeline with one goal: detect and fix cross-module contract drift, correctness bugs,
  train/eval/runtime mismatch, and silent fallback behavior.

  Scope:
  - src/refiner_ssm/**
  - scripts/refiner_ssm/**
  - scripts/confidence/**
  - configs/confidence/**
  - tests/refiner_ssm/**
  - docs/confidence/confidence_todo_updated.md
  - docs/refiner_ssm/refiner_ssm_todo_updated.md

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
  7. Validate by running tests (at least tests/refiner_ssm, plus targeted new tests for each fix).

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























  What is still left to implement (important)

  1. Add warp-consistency pose supervision in training.

  - Right now pose loss is only direct regression (L_trans/L_rot), no L_warp_hat term yet.
  - File: scripts/confidence/train_confidence_net.py:226

  2. Add optional photometric reprojection auxiliary loss.

  - This is in the strategy doc, not yet in code.
  - File: scripts/confidence/train_confidence_net.py

  3. Implement pose conditioning into refiner_ssm (Geometry Correction Gate).

  - Current SSMInputs has no pose token/channel.
  - File: src/refiner_ssm/model.py:40
  - Doc target: docs/refiner_ssm/refiner_ssm_todo_updated.md:227

  4. Implement Stage 2b training path (frozen pose model, predicted-pose adaptation).

  - Doc exists, training flow does not yet explicitly run this branch.
  - File: scripts/refiner_ssm/train_ssm_refiner_streaming.py

  5. Make pose_rel a strict contract artifact (not just emitted).

  - Precompute writes it, but refiner loaders/precompute validation don’t require it.
  - Files: src/refiner_ssm/data.py, src/refiner_ssm/precompute_inputs.py
  - Doc target: docs/pose_ssm/pose_ssm_todo_updated.md:176

  6. Add pose-specific eval and jitter benchmarking.

  - No dedicated pose_ssm eval script yet.
  - Add scripts like:
      - scripts/pose_ssm/eval_pose_ssm.py
      - scripts/pose_ssm/benchmark_pose_jitter.py

  7. Add regression tests for pose artifacts and conditioning.

  - Tests should assert schema/shape/value checks for pose_rel and pose-conditioned refiner path.
  - Extend: tests/confidence/*, tests/refiner_ssm/*

  Suggested implementation order

  1. L_warp_hat + optional photometric loss.
  2. Pose token conditioning in refiner_ssm.
  3. Stage 2b adaptation training.
  4. Strict pose_rel contract checks.
  5. Pose eval + jitter benchmarks + tests.






