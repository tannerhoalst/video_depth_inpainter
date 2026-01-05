Setup and installation:
```shell
python3 -m venv .venv
source .venv/bin/activate

pip install ninja setuptools wheel packaging
pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu130 -U
pip install --no-build-isolation -U --pre --extra-index-url https://download.pytorch.org/whl/nightly/cu130 -e .

#when reinstalling a certain package, eg:
pip install --force-reinstall --no-deps "video-mamba @ git+https://github.com/tannerhoalst/VideoMamba@main"
#example two:
python -m pip install --no-build-isolation -e ".[dev]"

source get_pretrained_models.sh
```
Visualization:
```shell
python scripts/depth_infer.py \
  /home/thoalst/Pictures/Screenshots/savannah-bond-4.jpg \
  --out /mnt/vrdata/depth_maps/depth_pro/savannah.png \
  --device cuda \
  --precision auto \
  --compile 

LD_LIBRARY_PATH=/home/thoalst/ffmpeg-8.0/lib:/home/thoalst/ffmpeg-8.0/lib64:$LD_LIBRARY_PATH \
PATH=/home/thoalst/ffmpeg-8.0/bin:$PATH \
python scripts/video_depth_infer.py \
  --video /home/thoalst/Videos/kendra.mp4 \
  --out-dir /mnt/vrdata/depth_maps/depth_pro \
  --format mp4 \
  --gpu-id 0 \
  --bitrate 10M \
  --gop 30 \
  --preset P5 \
  --surface-count 8 \
  --precision float16 \
  --compile
```

Project Title: Temporal Refinement of Metric Depth for VR via State-Space Models (Mamba)

Bullet Points for your Resume:

 - Designed a modular pipeline to convert SOTA monocular depth (Depth Pro) into temporally stable video depth for VR, eliminating flicker while preserving metric scale.

 - Engineered a custom "Confidence Discriminator" using depth accuracy + covisibility supervision to detect geometric anomalies in featureless regions (eg. white walls).

 - Implemented a Mamba (SSM) residual generator with state-passing for infinite-context inference, outperforming standard sliding-window approaches.

 - Solved "Identity Collapse" using a synthetic noise injection strategy and self-distillation, reducing temporal flicker energy (Eflicker​) by X% while maintaining <1% metric error.

ConfidenceNet pipeline commands (linear runbook)

Data prep (Hypersim scenes):
```shell
source .venv/bin/activate

python scripts/data_prep_hypersim/improved_hypersim_download.py \
  --root /mnt/vrdata/depth_ground_truth/hypersim \
  --total-scenes 100 \
  --val-scenes 10 \
  --test-scenes 10 \
  --skip-existing-scenes \
  --split-out /mnt/vrdata/depth_ground_truth/hypersim/splits/hypersim_100_scenes.json

# Splits are written to the JSON above plus train.txt/val.txt/test.txt in the same folder.
# The script excludes known missing cam_00 scenes and can replace any missing cam_00 entries to keep counts.
# Use --required-cams for a different camera or --no-fill-missing to disable replacement.

python scripts/data_prep_hypersim/prepare_hypersim.py \
  --hypersim-root /mnt/vrdata/depth_ground_truth/hypersim \
  --all-scenes \
  --cams cam_00 \
  --out-root /mnt/vrdata/depth_ground_truth/hypersim_prepared_cam00 \
  --write-poses \
  --workers 4 \
  --skip-existing
```
Recommended dataset size: 40-100 total Hypersim scenes split across train/val/test to balance diversity and disk usage.

Data prep (TartanAir v2, longer sequences):
```shell
source .venv/bin/activate

python scripts/data_prep_tartanairv2/download.py \
  --root /mnt/vrdata/depth_ground_truth/tartanairv2 \
  --env ArchVizTinyHouseDay,Downtown,ModernCityDowntown,ForestEnv,GreatMarsh,ConstructionSite,AbandonedFactory,OldTownSummer \
  --difficulty easy \
  --modalities image,depth \
  --cameras lcam_front \
  --unzip \
  --num-workers 4

python scripts/data_prep_tartanairv2/prepare_tartanairv2.py \
  --tartanair-root /mnt/vrdata/depth_ground_truth/tartanairv2 \
  --out-root /mnt/vrdata/depth_ground_truth/tartanairv2_prepared \
  --camera-name lcam_front \
  --difficulty easy \
  --stride 1 \
  --workers 4
```

Precompute (Hypersim + TartanAir v2 corpus: DepthPro + geometry + confidence labels; required before training):
```shell
source .venv/bin/activate

python scripts/confidence/precompute_confidence_corpus.py \
  --root /mnt/vrdata/depth_ground_truth/hypersim_prepared_cam00 \
         /mnt/vrdata/depth_ground_truth/tartanairv2_prepared \
  --pattern "*" \
  --workers 4 \
  --prefix mono \
  --baseline-default 0.065 \
  --delta-u-tol 1.5 \
  --lowres-factor 4 \
  --covis-band-px -1 \
  --covis-smooth-eps 0.02 \
  --covis-depth-edge-quantile 0.9 \
  --u-scale-percentile 95 \
  --u-scale-max-samples 2000000 \
  --seed 0 \
  --gpu-id 0 \
  --precision auto \
  --occlusion-tol 0.01 \
  --min-depth 0.0001 \
  --eps 1e-8 

# covis-band-px=-1 auto-uses 2 * lowres-factor (so 8 px when lowres-factor=4).
# If c_final mass is too low, loosen labels further: increase --delta-u-tol and/or set a larger --covis-band-px.
# If DepthPro/geometry are already computed, you can relabel only:
#   --no-depthpro --no-geometry

# Other toggles:
# --also-next
# --compile
# --no-save-invdepth
# --no-depthpro
# --no-geometry
# --no-labels
# --dry-run
# --fail-fast
# Omit the TartanAir root if you only want Hypersim.
# Use --baseline-default if your prepared sequences do not include baseline.txt.
```

Build manifest (Hypersim + TartanAir v2):
```shell
source .venv/bin/activate

python scripts/build_confidence_manifest.py \
  --out-dir manifests/confidence \
  --out-prefix hypersim_tartanair \
  --hypersim-root /mnt/vrdata/depth_ground_truth/hypersim_prepared_cam00 \
  --hypersim-split-json /mnt/vrdata/depth_ground_truth/hypersim/splits/hypersim_100_scenes.json \
  --tartanair-root /mnt/vrdata/depth_ground_truth/tartanairv2_prepared \
  --tartanair-split-default train
```

Train (Hypersim + TartanAir v2):
```shell
source .venv/bin/activate

python scripts/train_confidence_net.py \
  --manifest manifests/confidence/hypersim_tartanair_train.json \
  --dataset-weights "hypersim=1.0,tartanairv2=1.0" \
  --batch-size 4 --epochs 5 --lr 1e-3 \
  --lambda-eu 1.0 \
  --lambda-smooth 0.02 \
  --lambda-prior 0.01 \
  --augment \
  --depth-loss bce \
  --eu-log-eps 1e-3 \
  --prior-anneal-epochs 5 \
  --save-dir checkpoints/confidence
```
If c_final mass is still low after retrain, try reducing --lambda-prior/--lambda-smooth in addition to loosening labels.

Calibrate (temperature scaling + e_u scale/bias):
```shell
source .venv/bin/activate

python scripts/confidence/calibrate_confidence_net.py \
  --ckpt checkpoints/confidence/confnet_epoch004.pt \
  --manifest manifests/confidence/hypersim_tartanair_val.json \
  --out calibrations/confidence.json \
  --eu-log-eps 1e-3 \
  --covis-calibration isotonic \
  --max-pixels 3000000 \
  --log-interval 20 \
  --seed 0
```
Keep --eu-log-eps identical across train/calibrate/eval.

Evaluate (metrics + plots):
```shell
source .venv/bin/activate

python scripts/confidence/eval_confidence_net.py \
  --ckpt checkpoints/confidence/confnet_epoch004.pt \
  --manifest manifests/confidence/hypersim_tartanair_test.json \
  --calibration calibrations/confidence.json \
  --plot-dir reports/confidence/plots \
  --curves-out reports/confidence/curves.npz \
  --out reports/confidence/metrics.json \
  --per-seq-csv reports/confidence/metrics_per_sequence.csv \
  --c-final-sweep-steps 19 \
  --c-final-target-warp 0.1 \
  --eu-log-eps 1e-3 \
  --ause-max-pixels 3000000 \
  --seed 0
```
Note: --ause-max-pixels only affects AUSE/curves; ECE/Brier/VR/hist are streaming-exact.


SSM refiner pipeline commands (linear runbook)

Prereqs:
- Run the ConfidenceNet precompute steps above on the same sequences (DepthPro + geometry + confidence labels).

Precompute SSM inputs (corpus-level, optional but recommended):
```shell
source .venv/bin/activate

python scripts/ssm/precompute_ssm_corpus.py \
  --config configs/ssm/precompute.yaml
```
This writes to `<seq>/ssm/` and is consumed only when you pass `--use-precomputed-ssm` at train/eval time.
Edit `configs/ssm/precompute.yaml` to point at your prepared roots and precompute flags.

Build manifest (Hypersim):
```shell
source .venv/bin/activate

python scripts/ssm/build_ssm_manifests.py \
  --out-dir manifests/ssm \
  --hypersim-root /mnt/vrdata/depth_ground_truth/hypersim_prepared_cam00 \
  --split-json /mnt/vrdata/depth_ground_truth/hypersim/splits/hypersim_100_scenes.json \
  --out-prefix hypersim_ssm
```
This script is Hypersim-only; TartanAir v2 is added later via the joint manifest step.

Reuse the prepared TartanAir v2 data from the ConfidenceNet section; no re-download needed here.

Build TartanAir v2 splits (train/val/test):
```shell
source .venv/bin/activate

python scripts/data_prep_tartanairv2/build_splits.py \
  --root /mnt/vrdata/depth_ground_truth/tartanairv2_prepared \
  --val-fraction 0.1 \
  --test-fraction 0.1 \
  --seed 0 \
  --out /mnt/vrdata/depth_ground_truth/tartanairv2_prepared/splits/tartanairv2_splits.json
```

Build joint manifests (Hypersim + TartanAir v2; recommended to avoid forgetting):
```shell
source .venv/bin/activate

python scripts/ssm/build_joint_ssm_manifest.py \
  --manifests manifests/ssm/hypersim_ssm_train.json \
  --tartanair-root /mnt/vrdata/depth_ground_truth/tartanairv2_prepared \
  --tartanair-split-json /mnt/vrdata/depth_ground_truth/tartanairv2_prepared/splits/tartanairv2_splits.json \
  --tartanair-split train \
  --dataset-weights "hypersim=1.0,tartanairv2=1.0" \
  --out manifests/ssm/hypersim_tartanair_ssm_train.json \
  --shuffle-seed 0

python scripts/ssm/build_joint_ssm_manifest.py \
  --manifests manifests/ssm/hypersim_ssm_val.json \
  --tartanair-root /mnt/vrdata/depth_ground_truth/tartanairv2_prepared \
  --tartanair-split-json /mnt/vrdata/depth_ground_truth/tartanairv2_prepared/splits/tartanairv2_splits.json \
  --tartanair-split val \
  --out manifests/ssm/hypersim_tartanair_ssm_val.json \
  --shuffle-seed 0

python scripts/ssm/build_joint_ssm_manifest.py \
  --manifests manifests/ssm/hypersim_ssm_test.json \
  --tartanair-root /mnt/vrdata/depth_ground_truth/tartanairv2_prepared \
  --tartanair-split-json /mnt/vrdata/depth_ground_truth/tartanairv2_prepared/splits/tartanairv2_splits.json \
  --tartanair-split test \
  --out manifests/ssm/hypersim_tartanair_ssm_test.json \
  --shuffle-seed 0
```
Note: ConfidenceNet manifests are not schema-compatible with SSM; use the SSM manifests as inputs here.
`--dataset-weights` balances the joint train manifest by repeating sequences per dataset ratio.

Train (joint Hypersim + TartanAir v2, multi-sequence):
```shell
source .venv/bin/activate

python scripts/ssm/train_ssm_refiner_streaming.py \
  --config configs/ssm/train.yaml
```
Prefer joint training over sequential fine-tuning unless you explicitly want domain adaptation.
Edit `configs/ssm/train.yaml` if you change manifest paths or training hyperparameters.

Evaluate (manifest-driven):
```shell
source .venv/bin/activate

python scripts/ssm/eval_ssm_refiner.py \
  --config configs/ssm/eval.yaml
```
Edit `configs/ssm/eval.yaml` to switch between val/test manifests or checkpoints.
