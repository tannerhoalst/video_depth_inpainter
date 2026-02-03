add determerminism tests for confidence module. (we already have one for the ssm module)

remaining improvements that can be made to the videomamba repo: 
  - Determinism: seed control + torch/cudnn determinism flags in training scripts.
  - Performance: optional fused kernels gating + profile notes for chunk size tradeoffs.



___________________________________________________________________________



ok so i reran all the scripts. the new eval 3 epoch is saved under "reports/confidence" 

# Recompute labels (delta_u_tol changed)

source .venv/bin/activate
python scripts/confidence/precompute_confidence_geometry_labels_corpus.py \
  --config reports/confidence_sweep/best/precompute_geometry.json

# train 3 epochs (writes confnet_epoch002.pt)
python scripts/confidence/train_confidence_net.py \
  --config reports/confidence_sweep/best/train.json \
  --epochs 3

# calibrate on the 3‑epoch ckpt
python scripts/confidence/calibrate_confidence_net.py \
  --config configs/confidence/calibrate.yaml \
  --ckpt checkpoints/confidence/confnet_epoch002.pt

# eval on the 3‑epoch ckpt
python scripts/confidence/eval_confidence_net.py \
  --config configs/confidence/eval.yaml \
  --ckpt checkpoints/confidence/confnet_epoch002.pt


can you tell me if the new confidence training evaluation/results looks better now, with those changes that we have made?

would you say i am now ready to do full training? or do we need to make another adjustment?

___________________________________________________________________________

# Tiny ConfidenceNet sweep (delta_u_tol x lambda_eu)

The new sweep runner keeps all sweep outputs in reports/confidence_sweep/ and uses a small subset.

Example:

source .venv/bin/activate
python scripts/confidence/run_confidence_sweep.py
















### Baseline pilot (2 epochs)

python scripts/confidence/precompute_confidence_geometry_labels_corpus.py \
  --config configs/confidence/precompute_geometry.yaml

python scripts/confidence/train_confidence_net.py \
  --config configs/confidence/train.yaml \
  --epochs 2 \
  --save-dir checkpoints/confidence_baseline_pilot

python scripts/confidence/calibrate_confidence_net.py \
  --config configs/confidence/calibrate.yaml \

python scripts/confidence/eval_confidence_net.py \
  --config configs/confidence/eval.yaml \
  --ckpt checkpoints/confidence_baseline_pilot/confnet_epoch001.pt \
  --calibration calibrations/confidence_baseline_pilot.json \
  --out reports/confidence_baseline_pilot/metrics.json \
  --per-seq-csv reports/confidence_baseline_pilot/metrics_per_sequence.csv

### Sweep‑best pilot (2 epochs)

python scripts/confidence/precompute_confidence_geometry_labels_corpus.py \
  --config reports/confidence_sweep/best/precompute_geometry.json

python scripts/confidence/train_confidence_net.py \
  --config reports/confidence_sweep/best/train.json \
  --epochs 2 \
  --save-dir checkpoints/confidence_sweep_best_pilot

python scripts/confidence/calibrate_confidence_net.py \
  --config configs/confidence/calibrate.yaml \
  --ckpt checkpoints/confidence_sweep_best_pilot/confnet_epoch001.pt \
  --out calibrations/confidence_sweep_best_pilot.json

python scripts/confidence/eval_confidence_net.py \
  --config configs/confidence/eval.yaml \
  --ckpt checkpoints/confidence_sweep_best_pilot/confnet_epoch001.pt \
  --calibration calibrations/confidence_sweep_best_pilot.json \
  --out reports/confidence_sweep_best_pilot/metrics.json \
  --per-seq-csv reports/confidence_sweep_best_pilot/metrics_per_sequence.csv