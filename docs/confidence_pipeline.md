# Confidence pipeline

## Big picture flow
1. Precompute everything you can once (Depth Pro outputs + geometry masks + labels).
2. Build train/val/test manifests so you can keep splits clean.
3. Train ConfidenceNet on train.
4. Calibrate outputs on val (post-hoc).
5. Evaluate on test with exact streaming metrics + AUSE curves.

---

## 0) Data prep (Hypersim scenes)

### scripts/data_prep_hypersim/improved_hypersim_download.py
Purpose: Download a curated Hypersim subset with explicit train/val/test splits.

What it does:
- Downloads scenes and writes a split JSON plus train/val/test txt files.
- Skips known missing cam_00 scenes and optionally backfills missing entries.
- Uses a fixed seed so splits are reproducible.

Why it matters:
- Establishes a consistent split before any preprocessing or training.
- Avoids leakage across train/val/test.

### scripts/data_prep_hypersim/prepare_hypersim.py
Purpose: Normalize raw Hypersim into the prepared sequence layout.

What it does:
- Builds image/ and writes K.npy + poses.
- Prepares depth and geometry inputs required by later steps.
- Outputs a per-scene folder that downstream scripts expect.

Why it matters:
- All ConfidenceNet preprocessing assumes this directory structure.
- Keeps data access fast and consistent.

---

## 1) scripts/confidence/precompute_confidence_corpus.py
Purpose: Build all per-frame inputs and supervision so training is fast and deterministic.

What it does (per sequence):
- Runs Depth Pro to get depth/inv-depth (unless --no-depthpro).
- Computes covisibility masks with geometry + poses (unless --no-geometry).
- Builds confidence labels:
  - c_depth from inverse-depth error and --delta-u-tol.
  - c_covis softened by --covis-band-px.
  - e_u reprojection error proxy.
- Stores metadata like sigma_rho and u_scale.

Why it matters:
- This is where you control label strictness and label smoothness.
- Any changes to --delta-u-tol, --covis-band-px, or --lowres-factor require re-running this step.

---

## 2) scripts/build_stage_manifests.py
Purpose: Create explicit train/val/test manifest files.

What it does:
- Scans prepared sequences under --hypersim-root.
- Uses the Hypersim split JSON to write:
  - manifests/confidence/hypersim_train.json
  - .../hypersim_val.json
  - .../hypersim_test.json

Why it matters:
- Keeps splits clean and reproducible.
- Lets you calibrate on val and evaluate on test.

---

## 3) scripts/train_confidence_net.py
Purpose: Train the ConfidenceNet model using precomputed features and labels.

What it does:
- Loads features and labels from the manifest.
- Uses BCE for c_depth and c_covis.
- Uses log-space Huber loss for e_u with --eu-log-eps.
- Applies augmentations if --augment.
- Saves checkpoints to checkpoints/confidence.

Key knobs:
- --lambda-eu 0.75 to keep the error head important.
- --lambda-prior / --lambda-smooth to control conservativeness of confidences.

---

## 4) scripts/confidence/calibrate_confidence_net.py
Purpose: Post-hoc calibration on a validation split.

What it does:
- Fits temperature scaling for c_depth.
- Fits isotonic mapping for c_covis (recommended).
- Fits linear scale/bias in log-space for e_u.
- Writes calibrations/confidence.json.

Why it matters:
- Fixes overconfidence or mis-scaling without retraining.
- Uses val split to avoid bias.

---

## 5) scripts/confidence/eval_confidence_net.py
Purpose: Produce metrics, curves, and plots on test.

What it does:
- Applies calibration from the JSON.
- Computes:
  - Streaming-exact ECE, Brier, VR proxy, and histogram.
  - Reservoir-approx AUSE/curves (--ause-max-pixels).
- Produces reliability plots, sparsification curves, histogram.

Why it matters:
- Gives you trustworthy calibration metrics and a clear gating threshold sweep.
- The --c-final-sweep-steps + --c-final-target-warp help pick a deployment threshold.

---

## Intuition for the flow
- Precompute creates a stable dataset with ground-truth supervision for confidence.
- Train learns to predict that confidence from cheap temporal features.
- Calibrate aligns predicted confidence to actual correctness.
- Eval validates that the confidence behaves as expected on unseen scenes.
