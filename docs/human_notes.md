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
















okay, i just ran these three commands that you gave me. can you verify that the outputs they created look solid? can you verify that the logic is correct of these scripts based on these outputs, and that we have everything properly and professionaly setup? :

1. Build manifest (required for global E_u clip):

python scripts/confidence/build_confidence_manifest.py \
  --config configs/confidence/manifest.yaml

2. Recompute labels with global clip:

python scripts/confidence/precompute_confidence_geometry_labels_corpus.py \
  --config reports/confidence_sweep/best/precompute_geometry.json

3. Run label diagnostics (optional but recommended):

python scripts/confidence/label_health_check.py \
  --manifest manifests/confidence/tartanairv2_train.json \
  --out reports/confidence/label_health.json \
  --plot-dir reports/confidence/label_plots
