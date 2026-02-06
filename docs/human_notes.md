add determerminism tests for confidence module. (we already have one for the ssm module)

remaining improvements that can be made to the videomamba repo: 
  - Determinism: seed control + torch/cudnn determinism flags in training scripts.
  - Performance: optional fused kernels gating + profile notes for chunk size tradeoffs.



___________________________________________________________________________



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



please read agents.md file for context. also please read any other docs refereced for context.

then please read reports/ssm to see the evaluation of me trainng the ssm refiner model...

scripts ran for training and eval:

python scripts/ssm/train_ssm_refiner_streaming.py \
  --config configs/ssm/train.yaml

python scripts/ssm/eval_ssm_refiner.py \
  --config configs/ssm/eval.yaml

would you say the results from this training evaluation are strong enough to move on to the next phase (training the ssm)? would you say these confidence net training results are
successful? does it make the depth have less flicker? is the depth smoother temporally? does the depth prediction itself get better overall after the ssm? is it better than the identity? 

how do these results compare to reports/ssm_old ?