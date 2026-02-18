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

› can you review my implementation of the video depth refiner SSM? does everything look optimal and logically correct? im about to use it in my project that refines depth per frame into
  a consistent video depth map, and i need to ensure that everything looks optimal,
  before i make that leap

  also the venv should have all my requirements installed in it, if you need to test
  anything

  also im mostly looking for logic bugs, edge cases, that sort of implementation bug

  the implementation of this repo is supposed to be like a depth refiner, that takes in a depthmap that is flickery depth and low confidence between frames, and outputs a flicker free, 
  and temporally strong video depth map... that is the goal... do you think i have that? 



can you also ensure that similar katex upgrades are applied to :

docs/refiner_ssm.md
docs/pose_ssm.md

in the same way you did for that confidence file please

please resume those changes you were working on


