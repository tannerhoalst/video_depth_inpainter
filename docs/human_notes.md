add determerminism tests for confidence module. (we already have one for the ssm module)

remaining improvements that can be made to the videomamba repo: 
  - Determinism: seed control + torch/cudnn determinism flags in training scripts.
  - Performance: optional fused kernels gating + profile notes for chunk size tradeoffs.



___________________________________________________________________________







please read agents.md file for context. also please read any other docs refereced for context.

then please read reports/ssm to see the evaluation of me trainng the ssm refiner model...

scripts ran for training and eval:

1. Recalibrate confidence for SSM domain:

python scripts/confidence/calibrate_confidence_net.py \
  --config configs/confidence/calibrate_ssm.yaml

2. Recompute confidence predictions with that calibration:

python scripts/confidence/precompute_confidence_predictions_splits.py \
  --config configs/confidence/precompute_confidence_predictions_splits.yaml

3. Recompute SSM precompute inputs (now includes raw warp):

python scripts/ssm/precompute_ssm_corpus.py \
  --config configs/ssm/precompute.yaml

4. Quick guard check (should print True True):

python - <<'PY'
from pathlib import Path
print(Path("calibrations/confidence_ssm.json").exists(),
      Path("/mnt/vrdata/depth_ground_truth/tartanairv2_prepared/HongKong_easy_P001_lcam_front/ssm/
mono_r_warp_raw_000001.npy").exists())
PY

5. Then run full training:

python scripts/ssm/train_ssm_refiner_streaming.py \
  --config configs/ssm/train.yaml

python scripts/ssm/eval_ssm_refiner.py \
  --config configs/ssm/eval.yaml

would you say that the ssm can now refine video depth maps properly? would you say that is is now removing the flicker, and is more temporally coherent? are there any depth improvements?

would you say these ressults are successful? how do these results compare to reports/ssm_old ?







Please do a deep bug audit of the SSM refiner pipeline in this repo, focused on implementation bugs (not
  architecture ideas). I want concrete, reproducible findings with file/line references and fixes.

  Scope:
  - scripts/ssm/train_ssm_refiner_streaming.py
  - scripts/ssm/eval_ssm_refiner.py
  - src/ssm/data.py
  - src/ssm/model.py
  - src/ssm/losses.py
  - src/ssm/metrics.py
  - src/ssm/runtime.py
  - src/ssm/geometry.py
  - configs/ssm/train.yaml
  - configs/ssm/eval.yaml
  - ssm precompute/corpus paths used by the above

  What to prioritize:
  1) Train/eval mismatch bugs (feature construction, calibration, masking, runtime logic).
  2) Silent numerical bugs (shape/layout mismatches, wrong units/scales, clamping/normalization mistakes, invalid
  masking).
  3) Temporal-loss integrity bugs (loss terms accidentally zeroed, wrong warp/mask usage, impossible gradients).
  4) Streaming-state bugs (state carry/reset/decay behavior across windows/sequences).
  5) Metric-selection bugs (checkpoint metric differs from offline eval behavior).
  6) Data leakage or wrong-source usage (GT used where prediction-only expected, or vice versa).

  Required output format:
  - Findings first, ordered by severity.
  - For each finding:
    - Title
    - Why it is a bug
    - Exact evidence (file + line refs)
    - Minimal reproduction/check command
    - Concrete fix (prefer patch-ready diff snippet)
    - Expected impact
  - Then list “No issue found” checks you explicitly validated.
  - Then list residual risks/unknowns.

  Constraints:
  - Do not modify files unless I explicitly ask after review.
  - Be skeptical and verify with targeted commands/tests instead of speculation.
  - If unsure, say so and provide the smallest experiment to disambiguate.






› can you please review the ssm refiner module and all its related code and its implementation in the codebase

  please ensure that all confidence related code is elegent , effective , beautiful , and efficient .

  please ensure that training the confidence module will work properly, and that the implementation is logically correct , and that the plan makes sense , and that the pipeline will work .

  feel free to read agents.md for more context