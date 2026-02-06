add determerminism tests for confidence module. (we already have one for the ssm module)

remaining improvements that can be made to the videomamba repo: 
  - Determinism: seed control + torch/cudnn determinism flags in training scripts.
  - Performance: optional fused kernels gating + profile notes for chunk size tradeoffs.



___________________________________________________________________________



1. Recalibrate confidence for your SSM domain:

python scripts/confidence/calibrate_confidence_net.py \
  --config configs/confidence/calibrate_ssm.yaml

2. Recompute confidence predictions (pred/) using that new calibration:

python scripts/confidence/precompute_confidence_predictions_splits.py \
  --config configs/confidence/precompute_confidence_predictions_splits.yaml \
  --calibration calibrations/confidence_ssm.json

3. Recompute SSM precomputed inputs (now includes r_warp_raw):

python scripts/ssm/precompute_ssm_corpus.py \
  --config configs/ssm/precompute.yaml

4. Train SSM refiner (curriculum + best ckpt by temporal_stability_mc):

python scripts/ssm/train_ssm_refiner_streaming.py \
  --config configs/ssm/train.yaml

5. Evaluate best checkpoint:

python scripts/ssm/eval_ssm_refiner.py \
  --config configs/ssm/eval.yaml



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