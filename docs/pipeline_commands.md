Setup and installation:
```shell
# Create and activate the venv.
python3 -m venv .venv
source .venv/bin/activate

# Install core deps (CUDA nightly).
pip install scikit-build-core cmake ninja packaging
pip install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu130 -U
pip install --no-build-isolation -U --pre --extra-index-url https://download.pytorch.org/whl/nightly/cu130 -e .

# When reinstalling a specific package:
pip install --force-reinstall --no-deps "video-mamba @ git+https://github.com/tannerhoalst/VideoMamba@main"
# Example two:
python -m pip install --no-build-isolation -e ".[dev]"

# Fetch pretrained models.
source get_pretrained_models.sh
```

Visualization:
```shell
# single image
python scripts/visualization/depth_infer.py \
  /home/thoalst/Pictures/Screenshots/savannah-bond-4.jpg \
  --out /mnt/vrdata/depth_maps/depth_pro/savannah.png \
  --device cuda \
  --precision auto \
  --compile

# video
LD_LIBRARY_PATH=/home/thoalst/ffmpeg-8.0/lib:/home/thoalst/ffmpeg-8.0/lib64:$LD_LIBRARY_PATH \
PATH=/home/thoalst/ffmpeg-8.0/bin:$PATH \
python scripts/visualization/video_depth_infer.py \
  --video /mnt/vrdata/girl2.mp4 \
  --out-dir /mnt/vrdata/test \
  --format mp4 \
  --gpu-id 0 \
  --bitrate 10M \
  --gop 30 \
  --preset P5 \
  --surface-count 8 \
  --precision float16 \
  --compile

# refined video
LD_LIBRARY_PATH=/home/thoalst/ffmpeg-8.0/lib:/home/thoalst/ffmpeg-8.0/lib64:$LD_LIBRARY_PATH \
PATH=/home/thoalst/ffmpeg-8.0/bin:$PATH \
python scripts/visualization/video_ssm_refine.py \
  --video /mnt/vrdata/girl2.mp4 \
  --out-dir /mnt/vrdata/test \
  --format mp4 \
  --gpu-id 0 \
  --bitrate 10M \
  --gop 30 \
  --preset P5 \
  --surface-count 8 \
  --precision float16 \
  --compile

LD_LIBRARY_PATH=/home/thoalst/ffmpeg-8.0/lib:/home/thoalst/ffmpeg-8.0/lib64:$LD_LIBRARY_PATH \
PATH=/home/thoalst/ffmpeg-8.0/bin:$PATH \
python scripts/visualization/side_by_side_videos.py \
  --video-1 /mnt/vrdata/test/girl2_depth.mp4 \
  --video-2 /mnt/vrdata/test/girl2_ssm.mp4 \
  --out-dir /mnt/vrdata/test
```



ConfidenceNet pipeline commands (linear runbook)

Data prep:
```shell
source .venv/bin/activate

# Hypersim.
# Recommended dataset size: 40-100 total Hypersim scenes split across train/val/test to balance diversity and disk usage.
python scripts/data_prep_hypersim/improved_hypersim_download.py \
  --root /mnt/vrdata/depth_ground_truth/hypersim \
  --total-scenes 100 \
  --val-scenes 10 \
  --test-scenes 10 \
  --split-out /mnt/vrdata/depth_ground_truth/hypersim/splits/hypersim_100_scenes.json

python scripts/data_prep_hypersim/prepare_hypersim.py \
  --hypersim-root /mnt/vrdata/depth_ground_truth/hypersim \
  --all-scenes \
  --cams cam_00 \
  --out-root /mnt/vrdata/depth_ground_truth/hypersim_prepared_cam00 \
  --write-poses \
  --workers 4

# TartanAir v2, longer sequences.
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
  --workers 4 \
  --baseline 0.065
```

Precompute (Hypersim + TartanAir v2 corpus: DepthPro + geometry + confidence labels; required before training):
```shell
source .venv/bin/activate

# Edit configs/confidence/precompute.yaml for roots, label strictness, and compute flags.
python scripts/confidence/precompute_confidence_corpus.py \
  --config configs/confidence/precompute.yaml

# Hypersim-only refresh (geometry + labels, skips DepthPro; do NOT use this flag for TartanAir v2).
python scripts/confidence/precompute_confidence_corpus.py \
  --root /mnt/vrdata/depth_ground_truth/hypersim_prepared_cam00 \
  --pattern "*" \
  --no-depthpro \
  --hypersim-convention

# Hypersim geometry-only recompute (fixes camera convention + Euclidean depth).
python scripts/confidence/precompute_dataset_geometry.py \
  --depth-dir /mnt/vrdata/depth_ground_truth/hypersim_prepared_cam00/ai_022_010_cam_00/depth \
  --intrinsics-npy /mnt/vrdata/depth_ground_truth/hypersim_prepared_cam00/ai_022_010_cam_00/K.npy \
  --poses-npz /mnt/vrdata/depth_ground_truth/hypersim_prepared_cam00/ai_022_010_cam_00/poses.npy \
  --out-dir /mnt/vrdata/depth_ground_truth/hypersim_prepared_cam00/ai_022_010_cam_00/geometry \
  --prefix mono \
  --hypersim-convention
```

Build TartanAir v2 splits (shared for ConfidenceNet + SSM):
```shell
source .venv/bin/activate

# Shared splits used by ConfidenceNet + SSM.
python scripts/data_prep_tartanairv2/build_splits.py \
  --root /mnt/vrdata/depth_ground_truth/tartanairv2_prepared \
  --group-by prefix \
  --seed 0 \
  --val-count 2 \
  --test-count 2
```

Build manifest (Hypersim + TartanAir v2):
```shell
source .venv/bin/activate

# Edit configs/confidence/manifest.yaml to point at your prepared roots and split JSONs.
python scripts/build_confidence_manifest.py \
  --config configs/confidence/manifest.yaml
```

Train (Hypersim + TartanAir v2):
```shell
source .venv/bin/activate

# Edit configs/confidence/train.yaml to tune dataset weights and loss terms.
python scripts/train_confidence_net.py \
  --config configs/confidence/train.yaml
```

Calibrate (temperature scaling + e_u scale/bias):
```shell
source .venv/bin/activate

# Keep eu_log_eps identical across train/calibrate/eval.
# Writes calibrations/confidence.json by default (used in eval below).
python scripts/confidence/calibrate_confidence_net.py \
  --config configs/confidence/calibrate.yaml
```

Evaluate (metrics):
```shell
source .venv/bin/activate

# Edit configs/confidence/eval.yaml to switch manifests, thresholds, and outputs.
python scripts/confidence/eval_confidence_net.py \
  --config configs/confidence/eval.yaml
```



SSM refiner pipeline commands:

Prereqs:
```shell
# Ensure ConfidenceNet is trained + calibrated, then precompute ConfidenceNet predictions
# for the same sequences used by SSM (writes confidence/pred).
```

Build joint ssm manifests (Hypersim + TartanAir v2):
```shell
source .venv/bin/activate

# Hypersim needs its own split-aware, scene/camera-aware manifest builder.
# TartanAir v2 is added directly in the joint manifest step from the prepared root + split JSON.
# Reuse the prepared TartanAir v2 data from the ConfidenceNet section; no re-download needed here.
# Use the TartanAir v2 splits generated above in the ConfidenceNet section.
python scripts/ssm/build_ssm_manifests.py \
  --out-dir manifests/ssm \
  --hypersim-root /mnt/vrdata/depth_ground_truth/hypersim_prepared_cam00 \
  --split-json /mnt/vrdata/depth_ground_truth/hypersim/splits/hypersim_100_scenes.json \
  --out-prefix hypersim_ssm

python scripts/ssm/build_joint_ssm_manifest.py \
  --manifests manifests/ssm/hypersim_ssm_{split}.json \
  --tartanair-root /mnt/vrdata/depth_ground_truth/tartanairv2_prepared \
  --tartanair-split-json /mnt/vrdata/depth_ground_truth/tartanairv2_prepared/splits/tartanairv2_splits.json \
  --splits train,val,test \
  --dataset-weights "hypersim=1.0,tartanairv2=1.0" \
  --dataset-weights-splits train \
  --out manifests/ssm/hypersim_tartanair_ssm_{split}.json \
  --shuffle-seed 0
```

Precompute ConfidenceNet predictions (SSM inputs):
```shell
source .venv/bin/activate

# Writes confidence/pred for train/val/test manifests.
python scripts/confidence/precompute_confidence_predictions_splits.py \
  --manifest-template manifests/ssm/hypersim_tartanair_ssm_{split}.json \
  --splits train,val,test
```

Precompute SSM inputs (corpus-level, optional but recommended):
```shell
source .venv/bin/activate

# Writes to <seq>/ssm/ and is consumed only when you pass --use-precomputed-ssm at train/eval time.
# Edit configs/ssm/precompute.yaml to point at your prepared roots and precompute flags.
# confidence_subdir should be set to "pred" to consume ConfidenceNet predictions.
# Run per-dataset so Hypersim uses the pose convention fix.
python scripts/ssm/precompute_ssm_corpus.py \
  --config configs/ssm/precompute.yaml \
  --root /mnt/vrdata/depth_ground_truth/hypersim_prepared_cam00 \
  --hypersim-convention

python scripts/ssm/precompute_ssm_corpus.py \
  --config configs/ssm/precompute.yaml \
  --root /mnt/vrdata/depth_ground_truth/tartanairv2_prepared
```

Train (joint Hypersim + TartanAir v2, multi-sequence):
```shell
source .venv/bin/activate

# Prefer joint training over sequential fine-tuning unless you explicitly want domain adaptation.
# Use manifest-driven runs for Hypersim so dataset tags apply.
# Edit configs/ssm/train_tuned.yaml if you change manifest paths or training hyperparameters.
python scripts/ssm/train_ssm_refiner_streaming.py \
  --config configs/ssm/train_tuned.yaml
```

Evaluate (manifest-driven):
```shell
source .venv/bin/activate

# Edit configs/ssm/eval.yaml to switch between val/test manifests or checkpoints.
python scripts/ssm/eval_ssm_refiner.py \
  --config configs/ssm/eval.yaml
```
