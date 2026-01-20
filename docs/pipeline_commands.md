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
U_SCALE=1.0  # set to the global u_scale computed from training data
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
  --compile \
  --u-scale "$U_SCALE"

LD_LIBRARY_PATH=/home/thoalst/ffmpeg-8.0/lib:/home/thoalst/ffmpeg-8.0/lib64:$LD_LIBRARY_PATH \
PATH=/home/thoalst/ffmpeg-8.0/bin:$PATH \
python scripts/visualization/side_by_side_videos.py \
  --video-1 /mnt/vrdata/test/girl2_depth.mp4 \
  --video-2 /mnt/vrdata/test/girl2_ssm.mp4 \
  --out-dir /mnt/vrdata/test
```



ConfidenceNet pipeline commands (full dataset)

Download + prepare dataset:
```shell
source .venv/bin/activate

# Edit configs/data_prep/tartanairv2_download.yaml for paths/env lists.
# TartanAir v2, longer sequences.
python scripts/data_prep_tartanairv2/download.py \
  --config configs/data_prep/tartanairv2_download.yaml

# Edit configs/data_prep/tartanairv2_prepare.yaml for roots/filters.
python scripts/data_prep_tartanairv2/prepare_tartanairv2.py \
  --config configs/data_prep/tartanairv2_prepare.yaml
  
# Note: TartanAir v2 poses are converted from NED (x forward, y right, z down)
# to CV (x right, y down, z forward) during prepare. 
```

Build dataset splits (shared for ConfidenceNet + SSM):
```shell
source .venv/bin/activate

# Edit configs/data_prep/tartanairv2_splits.yaml for root/counts.
# Shared splits used by ConfidenceNet + SSM.
python scripts/data_prep_tartanairv2/build_splits.py \
  --config configs/data_prep/tartanairv2_splits.yaml
```

Precompute DepthPro outputs (prepared dataset mode, required for u_scale):
```shell
source .venv/bin/activate

# Edit configs/confidence/depthpro_precompute.yaml for roots/gpu.
python scripts/confidence/precompute_dataset_depthpro.py \
  --config configs/confidence/depthpro_precompute.yaml
```

Compute global u_scale (once, from training split):
```shell
source .venv/bin/activate

# Edit configs/confidence/compute_u_scale.yaml for roots/splits/out path.
python scripts/confidence/compute_u_scale.py \
  --config configs/confidence/compute_u_scale.yaml
```

Precompute geometry + confidence labels (uses fixed u_scale; required before training):
```shell
source .venv/bin/activate

# Edit configs/confidence/precompute.yaml for roots, label strictness, u_scale, and skip_depthpro.
# If you ran precompute_dataset_depthpro above, keep skip_depthpro: true.
# Set u_scale to the value from the compute_u_scale step (e.g., from u_scale.json).
# DepthPro uses fixed intrinsics (f=320, cx=cy=320 at 640x640) and emits g_invdepth.
# Geometry writes geometry/maps (M_prev) and geometry/masks (m_covis_prev).
# Labels include covis_boundary + covis_dist.
python scripts/confidence/precompute_confidence_corpus.py \
  --config configs/confidence/precompute.yaml
```

Build manifest (TartanAir v2):
```shell
source .venv/bin/activate

# Edit configs/confidence/manifest.yaml to point at your prepared roots and split JSONs.
python scripts/confidence/build_confidence_manifest.py \
  --config configs/confidence/manifest.yaml
```

Train (TartanAir v2, full dataset):
```shell
source .venv/bin/activate

# Edit configs/confidence/train.yaml to tune loss terms (lambda_boundary, w_pos, lambda_bnd, sigma_bnd).
python scripts/confidence/train_confidence_net.py \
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
# Boundary metrics (precision/recall/F1) are included in the report.
python scripts/confidence/eval_confidence_net.py \
  --config configs/confidence/eval.yaml
```

ConfidenceNet pipeline scripts used:
- scripts/data_prep_tartanairv2/download.py
- scripts/data_prep_tartanairv2/prepare_tartanairv2.py
- scripts/confidence/compute_u_scale.py
- scripts/confidence/precompute_confidence_corpus.py
- scripts/confidence/precompute_dataset_depthpro.py
- scripts/confidence/precompute_dataset_geometry.py
- scripts/confidence/precompute_dataset_confidence_labels.py
- scripts/data_prep_tartanairv2/build_splits.py
- scripts/confidence/build_confidence_manifest.py
- scripts/confidence/train_confidence_net.py
- scripts/confidence/calibrate_confidence_net.py
- scripts/confidence/eval_confidence_net.py



SSM refiner pipeline commands:

Prereqs:
```shell
# Train + calibrate ConfidenceNet, then precompute predictions for the same sequences SSM will use.
# This writes confidence/pred, which SSM consumes when confidence_subdir=pred.
# Ensure geometry/maps contains M_prev (and geometry/masks contains m_covis_prev).
# Ensure confidence/meta/{prefix}_u_scale.npy matches the global u_scale.
```

Build SSM manifests (TartanAir v2 only):
```shell
source .venv/bin/activate

# TartanAir v2 only (no Hypersim branches).
# Reuse the prepared TartanAir v2 data from the ConfidenceNet section.
# Use the same splits you generated for ConfidenceNet.
# Edit configs/ssm/build_joint_manifest.yaml for roots/splits/out path.
python scripts/ssm/build_joint_ssm_manifest.py \
  --config configs/ssm/build_joint_manifest.yaml
```

Precompute ConfidenceNet predictions (SSM inputs):
```shell
source .venv/bin/activate

# Writes confidence/pred for train/val/test manifests (includes b_covis + c_covis_sharp).
# Edit configs/confidence/precompute_confidence_predictions_splits.yaml for ckpt/calibration/gpu.
python scripts/confidence/precompute_confidence_predictions_splits.py \
  --config configs/confidence/precompute_confidence_predictions_splits.yaml
```

Precompute SSM inputs (corpus-level, optional but recommended):
```shell
source .venv/bin/activate

# Writes to <seq>/ssm/ (r_warp, f_flicker); only used when use_precomputed_ssm is true.
# Edit configs/ssm/precompute.yaml for root and precompute flags.
# confidence_subdir should be "pred" to consume ConfidenceNet predictions.
python scripts/ssm/precompute_ssm_corpus.py \
  --config configs/ssm/precompute.yaml
```

Train (TartanAir v2, multi-sequence):
```shell
source .venv/bin/activate

# stride/low_res_factor defaults to 8; reduce to 4 only if edges blur in qual eval.
# If you skipped SSM precompute, set use_precomputed_ssm: false in configs/ssm/train.yaml.
# Edit configs/ssm/train.yaml if you change manifest paths or training hyperparameters.
python scripts/ssm/train_ssm_refiner_streaming.py \
  --config configs/ssm/train.yaml
```

Evaluate (manifest-driven):
```shell
source .venv/bin/activate

# Edit configs/ssm/eval.yaml to switch between val/test manifests or checkpoints.
# If you skipped SSM precompute, set use_precomputed_ssm: false in configs/ssm/eval.yaml.
python scripts/ssm/eval_ssm_refiner.py \
  --config configs/ssm/eval.yaml
```

SSM refiner pipeline scripts used:
- scripts/ssm/build_joint_ssm_manifest.py
- scripts/confidence/precompute_confidence_predictions_splits.py
- scripts/ssm/precompute_ssm_corpus.py
- scripts/ssm/train_ssm_refiner_streaming.py
- scripts/ssm/eval_ssm_refiner.py
