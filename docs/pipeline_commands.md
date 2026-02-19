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
source scripts/get_pretrained_models.sh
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

# Edit configs/confidence/precompute_depthpro.yaml for roots/gpu.
python scripts/confidence/precompute_dataset_depthpro.py \
  --config configs/confidence/precompute_depthpro.yaml
```


Compute global u_scale (once, from training split):
```shell
source .venv/bin/activate

# Edit configs/confidence/precompute_u_scale.yaml for roots/splits/out path (writes u_scale.json).
python scripts/confidence/compute_u_scale.py \
  --config configs/confidence/precompute_u_scale.yaml
```

Optional tiny sweep (2x2) to pick delta_u_tol + lambda_eu:
```shell
source .venv/bin/activate

# Run without constraints first to see the Pareto front:
python scripts/confidence/run_confidence_sweep.py 
```

Precompute geometry + confidence labels (pass A bootstrap; uses fixed u_scale; requires DepthPro outputs):
```shell
source .venv/bin/activate

# Edit configs/confidence/precompute_geometry.yaml for roots, label strictness, and u_scale_path.
# Keep eu_clip_global: false for this first pass so label generation does not depend on manifests.
# Set u_scale_path to the u_scale.json from the compute_u_scale step (no manual copy).
# DepthPro uses fixed intrinsics (f=320, cx=cy=320 at 640x640) and emits g_invdepth.
# Geometry writes geometry/maps (M_prev) and geometry/masks (m_covis_prev).
# Labels include covis_boundary + covis_dist + r_warp_teacher.
# eu_clip_pct clamps E_u label outliers per sequence (see config).
python scripts/confidence/precompute_confidence_geometry_labels_corpus.py \
  --config configs/confidence/precompute_geometry.yaml
```

Build manifest (TartanAir v2):
```shell
source .venv/bin/activate

# Edit configs/confidence/manifest.yaml to point at your prepared roots and split JSONs.
python scripts/confidence/build_confidence_manifest.py \
  --config configs/confidence/manifest.yaml
```

Optional: rerun labels with global E_u clipping (pass B):
```shell
source .venv/bin/activate

# After manifests exist, you can enable eu_clip_global: true and set eu_clip_manifest
# (usually manifests/confidence/tartanairv2_train.json), then rerun label precompute.
python scripts/confidence/precompute_confidence_geometry_labels_corpus.py \
  --config configs/confidence/precompute_geometry.yaml
```

Label health check (no checkpoint required):
```shell
source .venv/bin/activate

# Reads labels directly and reports c_depth + e_u stats.
python scripts/confidence/label_health_check.py \
  --manifest manifests/confidence/tartanairv2_train.json \
  --out reports/confidence/label_health.json \
  --plot-dir reports/confidence/label_plots
```

Train (TartanAir v2, full dataset):
```shell
source .venv/bin/activate

# Edit reports/confidence_sweep/best/train.json to tune loss terms (lambda_boundary, w_pos, lambda_bnd, sigma_bnd).
# Keep lambda_proxy enabled (r_warp_proxy supervision from labels/*_r_warp_teacher_XXXXXX.npy).
python scripts/confidence/train_confidence_net.py \
  --config reports/confidence_sweep/best/train.json
```

  - total: weighted sum of the losses used for backprop.
  - d: depth confidence loss (c_depth vs target). For your config it’s BCE.
  - c: covisibility loss (c_covis vs target), weighted BCE with boundary emphasis.
  - b: occlusion boundary loss (b_covis vs target), BCE.
  - eu: reprojection error regression loss on log(E_u + eps), Huber.
  - sm: edge‑aware smoothness regularizer on c_depth and c_covis.
  - pr: prior regularizer pulling c_depth toward p0_depth (annealed over prior_anneal_epochs).
  - gn: diagnostic only — mean spatial gradient magnitude of c_depth (not part of total).

    - d (depth BCE / Huber / L1)
      - Theoretical range: [0, ∞)
      - Typical scale: ~0.1–1.5 for BCE on probabilistic targets
      - Objective: push c_depth to match target c*_depth (confidence about depth accuracy).
  - c (covis weighted BCE)
      - Theoretical range: [0, ∞)
      - Typical scale: ~0.1–1.5, but can be higher due to weighting near boundaries/occlusions.
      - Objective: c_covis should match covisibility target (valid temporal warp).
  - b (boundary BCE)
      - Theoretical range: [0, ∞)
      - Typical scale: ~0.05–0.8 (often lower because boundary pixels are sparse).
      - Objective: predict occlusion boundary map b_covis.
  - eu (Huber on log reprojection error)
      - Theoretical range: [0, ∞)
      - Typical scale: ~0.5–3.0 in log‑space (can be larger early).
      - Objective: predict log(E_u + eps) where E_u is reprojection error in pixels.
  - sm (edge‑aware smoothness)
      - Theoretical range: [0, ∞)
      - Typical scale: small, ~0.001–0.1 (depends on image gradients).
      - Objective: keep confidence maps spatially smooth except at image edges.
  - pr (prior L1)
      - Theoretical range: [0, 1] if c_depth ∈ [0,1]
      - Typical scale: ~0.1–0.6 early, decays as confidence matches prior.
      - Objective: nudge c_depth toward p0_depth (0.5 by default), annealed.
  - gn (grad norm diagnostic)
      - Theoretical range: [0, ~1.5] if c_depth ∈ [0,1]
      - Typical scale: ~0.0005–0.05 in your log
      - Objective: not optimized, just a metric.

Calibrate (temperature scaling + e_u scale/bias):
```shell
source .venv/bin/activate

# Keep eu_log_eps identical across train/calibrate/eval.
# depth_calibration and covis_calibration are configured in configs/confidence/calibrate.yaml.
# eu_log_min/max clamp log(E_u + eps) to avoid overflow in exp().
# Writes calibrations/confidence.json by default (used in eval + SSM prediction precompute below).
python scripts/confidence/calibrate_confidence_net.py \
  --config configs/confidence/calibrate.yaml
```

Evaluate (metrics):
```shell
source .venv/bin/activate

# Edit configs/confidence/eval.yaml to switch manifests, thresholds, and outputs.
# Guardrails (min_warp_fraction, min_cdepth_median) fail fast if confidence mass collapses.
# label_hist_bins adds c_depth p50/p95; label_eu_percentiles uses reservoir samples for E_u percentiles.
# Boundary metrics (precision/recall/F1) are included in the report.
python scripts/confidence/eval_confidence_net.py \
  --config configs/confidence/eval.yaml
```

ConfidenceNet pipeline scripts used:
- scripts/data_prep_tartanairv2/download.py
- scripts/data_prep_tartanairv2/prepare_tartanairv2.py
- scripts/confidence/compute_u_scale.py
- scripts/confidence/precompute_confidence_geometry_labels_corpus.py
- scripts/confidence/precompute_dataset_depthpro.py
- scripts/confidence/precompute_dataset_geometry.py
- scripts/confidence/precompute_dataset_confidence_labels.py
- scripts/data_prep_tartanairv2/build_splits.py
- scripts/confidence/build_confidence_manifest.py
- scripts/confidence/train_confidence_net.py
- scripts/confidence/calibrate_confidence_net.py
- scripts/confidence/eval_confidence_net.py


PoseSSM pipeline commands:

Build PoseSSM manifests (strict schema + pose fields):
```shell
source .venv/bin/activate

python scripts/pose_ssm/build_pose_ssm_manifest.py \
  --config configs/pose_ssm/build_manifest.yaml
```

Train PoseSSM:
```shell
source .venv/bin/activate

python scripts/pose_ssm/train_pose_ssm.py \
  --config configs/pose_ssm/train.yaml
```

Precompute PoseSSM artifacts (`pose_rel`, `r_warp_hat`) for split manifests:
```shell
source .venv/bin/activate

# Use split precompute so train/val/test all get pose_rel + r_warp_hat.
python scripts/pose_ssm/precompute_pose_ssm_predictions_splits.py \
  --config configs/pose_ssm/precompute_splits.yaml
```

Evaluate PoseSSM:
```shell
source .venv/bin/activate

python scripts/pose_ssm/eval_pose_ssm.py \
  --config configs/pose_ssm/eval.yaml
```

Long-run trajectory jitter benchmark:
```shell
source .venv/bin/activate

python scripts/pose_ssm/benchmark_pose_jitter.py \
  --manifest manifests/pose_ssm/tartanairv2_pose_ssm_val.json \
  --ckpt checkpoints/pose_ssm/pose_ssm_epoch019.pt \
  --out reports/pose_ssm/pose_jitter.json
```

PoseSSM pipeline scripts used:
- scripts/pose_ssm/build_pose_ssm_manifest.py
- scripts/pose_ssm/train_pose_ssm.py
- scripts/pose_ssm/precompute_pose_ssm_predictions.py
- scripts/pose_ssm/precompute_pose_ssm_predictions_splits.py
- scripts/pose_ssm/eval_pose_ssm.py
- scripts/pose_ssm/benchmark_pose_jitter.py


SSM refiner pipeline commands:

Prereqs:
```shell
# Train + calibrate ConfidenceNet, then precompute predictions for the same sequences SSM will use.
# This writes confidence/pred, which SSM consumes when confidence_subdir=pred.
# Use a single calibration artifact path across the pipeline (default: calibrations/confidence.json).
# Ensure geometry/maps contains M_prev (and geometry/masks contains m_covis_prev).
# Ensure confidence/meta/{prefix}_u_scale.npy matches the global u_scale.
```

Precompute ConfidenceNet predictions (SSM inputs):
```shell
source .venv/bin/activate

# Writes confidence/pred for train/val/test confidence manifests
# (includes c_depth/c_covis/b_covis/c_covis_sharp/e_u).
# Edit configs/confidence/precompute_confidence_predictions_splits.yaml for ckpt/calibration/gpu/manifests.
python scripts/confidence/precompute_confidence_predictions_splits.py \
  --config configs/confidence/precompute_confidence_predictions_splits.yaml
```

Precompute PoseSSM predictions (required when using r_warp_hat fallback and/or pose conditioning):
```shell
source .venv/bin/activate

# Use split precompute so train/val/test all have complete pose artifacts.
python scripts/pose_ssm/precompute_pose_ssm_predictions_splits.py \
  --config configs/pose_ssm/precompute_splits.yaml
```

Build SSM manifests (TartanAir v2 only):
```shell
source .venv/bin/activate

# TartanAir v2 only (no Hypersim branches).
# Reuse the prepared TartanAir v2 data from the ConfidenceNet section.
# Use the same splits you generated for ConfidenceNet.
# This step validates that confidence/pred is already present
# (c_depth/c_covis/b_covis/c_covis_sharp/e_u).
# Edit configs/refiner_ssm/build_joint_manifest.yaml for roots/splits/out path.
python scripts/refiner_ssm/build_joint_ssm_manifest.py \
  --config configs/refiner_ssm/build_joint_manifest.yaml
```

Precompute SSM inputs (corpus-level, required for streaming training):
```shell
source .venv/bin/activate

# Writes to <seq>/refiner_ssm/ (r_warp_raw, r_warp, f_flicker); consumed by streaming SSM training (use_precomputed_ssm=true).
# Training policy: geometry-backed only (K.npy + poses.npy required for r_warp_raw).
# Optional inference tooling can still enable proxy fallback separately.
# Edit configs/refiner_ssm/precompute.yaml for root and precompute flags.
# confidence_subdir should be "pred" to consume ConfidenceNet predictions.
python scripts/refiner_ssm/precompute_ssm_corpus.py \
  --config configs/refiner_ssm/precompute.yaml
```

Train (TartanAir v2, multi-sequence):
```shell
source .venv/bin/activate

# stride/low_res_factor defaults to 4.
# Streaming training requires precomputed SSM temporal inputs (r_warp_raw/f_flicker coverage in <seq>/refiner_ssm).
# Keep use_precomputed_ssm: true in configs/refiner_ssm/train.yaml.
# Curriculum safety is hard-phased in trainer code:
# - epoch 0-4: GT + anchor only
# - epoch 5-9: + flicker + temp
# - epoch 10+: + smooth + drift + edge_static + dyn_spatial
# For the default geometry-backed training path, keep pose_conditioning_enabled=false and stage2b_enable=false.
# If you enable either one, make sure pose_rel artifacts are precomputed for every split.
# Stage 2b knobs:
# - stage2b_enable
# - stage2b_teacher_prob
# - stage2b_pose_ckpt (optional online predicted branch source)
# Pose conditioning knobs:
# - pose_conditioning_enabled
# - pose_conditioning_dim
# - pose_conditioning_hidden
# - pose_conditioning_gain
# Best-checkpoint selection includes an MAE guardrail:
# checkpoint_max_mae_regression limits allowed refined MAE drift vs DepthPro on val.
# Edit configs/refiner_ssm/train.yaml if you change manifest paths or training hyperparameters.
python scripts/refiner_ssm/train_ssm_refiner_streaming.py \
  --config configs/refiner_ssm/train.yaml
```

Evaluate (manifest-driven):
```shell
source .venv/bin/activate

# Edit configs/refiner_ssm/eval.yaml to switch between val/test manifests or checkpoints.
# If you skipped SSM precompute, set use_precomputed_ssm: false in configs/refiner_ssm/eval.yaml.
python scripts/refiner_ssm/eval_ssm_refiner.py \
  --config configs/refiner_ssm/eval.yaml
```

SSM refiner pipeline scripts used:
- scripts/refiner_ssm/build_joint_ssm_manifest.py
- scripts/confidence/precompute_confidence_predictions_splits.py
- scripts/refiner_ssm/precompute_ssm_corpus.py
- scripts/refiner_ssm/train_ssm_refiner_streaming.py
- scripts/refiner_ssm/eval_ssm_refiner.py
