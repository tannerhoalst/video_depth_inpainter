# confidence_todo.md — Temporal ConfidenceNet (Depth Accuracy + Covisibility + Reprojection Error, Calibrated)

A lightweight offline temporal CNN that ingests Depth Pro outputs across 3 frames (t-1, t, t+1) plus cheap appearance/difference features, and predicts confidence signals used for temporal refinement and warp gating. A geometry-grounded Mamba pose branch predicts relative camera motion when external poses are unavailable.

Outputs:
- ĉ_depth(x,t) in [0,1]: is Depth Pro accurate here
- ĉ_covis(x,t) in [0,1]: is this pixel covisible / warpable over time (not occluded / not out-of-FOV)
- b̂_covis(x,t) in [0,1]: occlusion boundary probability (used to sharpen ĉ_covis)
- ê_u(x,t) >= 0: expected reprojection error in pixels (aux regression, improves calibration)
- T̂_{t-1->t} = (R̂, t̂): estimated relative camera pose from MambaPose
- r̂_warp(x,t) >= 0: geometry-grounded warp disagreement computed from T̂_{t-1->t}

Runtime usage:
- Default gating uses sharpened covis:
  c_final(x,t) = ĉ_depth(x,t) * c_covis_sharp(x,t)

Notes:
- Calibrate depth confidence using an acceptable pixel reprojection tolerance δu_tol (not a guessed sigma).
- Covisibility is temporal (t-1 -> t), not left-right stereo visibility.
  - If you want higher confidence mass, increase δu_tol (less strict) and/or increase covis_band_px.
- Auxiliary reprojection regression (ê_u) is the primary geometry-violation severity signal for SSM gating.
- Tie sigma_rho to pixel density (δu_tol and focal length) so confidence tracks the display and sensor scale.
- Pipeline mode is offline-only: this model uses future context (t+1) and is intended for precompute before SSM.
- When runtime poses are unavailable (in-the-wild video), estimate T̂_{t-1->t} with MambaPose and compute r̂_warp via explicit reprojection.

---

## 0. Notation

For pixel x at time t:

Depth Pro:
- D_pro(x,t): depth in meters
- ρ_pro(x,t) = 1 / (D_pro(x,t) + ε)

Ground truth (TartanAir v2):
- D_gt(x,t): GT depth in meters
- ρ_gt(x,t) = 1 / (D_gt(x,t) + ε)

Images:
- RGB_t(x): input
- Y_t(x): luminance in [0,1]

Errors:
- E_ρ(x,t) = |ρ_pro(x,t) - ρ_gt(x,t)|
- E_u(x,t) ≈ f * B * E_ρ(x,t)   (pixel reprojection error proxy)

Camera:
- f: focal length in pixels
- B: baseline in meters (use a fixed virtual constant for monocular data)
- δu_tol: acceptable pixel error (e.g., 1.0 px or 0.5 px)
- T_{t-1->t}: relative camera transform from frame t-1 to t
- W_{t-1->t}(·; T): warp operator parameterized by relative pose T

Masks:
- m_gt(x,t): valid GT depth mask
- m_covis_prev(x,t): covisible mask for t-1 -> t (GT geometry based)
- M_prev(x,t) = (u_prev, v_prev, vflag): dense prev-frame correspondence map, vflag in {0,1}

Targets:
- c*_depth(x,t): depth accuracy confidence target
- c*_covis(x,t): covisibility target (soft, boundary-aware)
- b*_covis(x,t): occlusion boundary target (binary or thin band)
- d_covis(x,t): distance-to-boundary map (for loss weighting)
- E_u(x,t): reprojection error regression target

---

## Phase 1 — Data setup (TartanAir v2)

Primary goal: high-quality visuals with reliable GT depth and poses. Stereo data is not required.
Use TartanAir v2 for long sequences, pose-rich supervision, and domain diversity.

Use multiple scenes to reduce overfitting:
- Train: many TartanAir v2 trajectories
- Test: held-out scenes/envs within TartanAir v2

Required folders per sequence (prepared):
- image/ (RGB frames)
- depth/ (GT depth)
- K.npy (3x3 intrinsics; fixed for TartanAir v2, used for geometry/labels)
- poses.npy (T_wc per frame; required for covisibility masks)
- baseline B (use a fixed virtual constant for monocular; used only for sigma_rho / E_u scaling)

After preprocessing, each sequence also contains:
- geometry/maps/ (M_prev dense prev-frame correspondence with vflag)
- geometry/masks/ (m_covis_prev binary visibility mask from vflag)

---

## Phase 2 — Precompute Depth Pro predictions

Script: scripts/confidence/precompute_dataset_depthpro.py

For each frame t:
- Run Depth Pro on RGB_t (from image/) with known TartanAir v2 intrinsics:
  K = [[320, 0, 320], [0, 320, 320], [0, 0, 1]] at 640x640, zero distortion.
- Save:
  - depthpro/<prefix>_depth_t.npy
  - depthpro/<prefix>_invdepth_t.npy
- Precompute inverse-depth gradients from Depth Pro (faster training/IO)
  - depthpro/<prefix>_g_invdepth_t.npy  (|∇ρ_pro|)
- Build and save m_gt_t for valid GT pixels.

---

## Phase 3 — Precompute dense prev-frame correspondence (covisibility + valid history)

Script: scripts/confidence/precompute_dataset_geometry.py

Goal: compute dense correspondences to the previous frame and a validity flag indicating
whether the history is actually visible (in-FOV, non-occluded).

Given perfect simulated GT depth and poses, we can deterministically test what is visible
between frames using standard pinhole geometry.

Compute for each pixel x in frame t (t > 0):
1) Back-project x with D_gt(x,t) into 3D in camera-t coordinates.
2) Transform that 3D point into camera-(t-1) coordinates via relative pose.
3) Project into frame t-1 with intrinsics to get (u_prev, v_prev).
4) Mark vflag = 1 if all of the following hold, else vflag = 0:
   - strict frustum check: (u_prev, v_prev) inside [0..W-1, 0..H-1] before rounding
   - depth test (occlusion): projected depth from t is <= D_gt at (u_prev, v_prev) in t-1
     (use bilinear sampling for D_gt at subpixel coords)

This simultaneously handles:
- off-screen history from camera motion (translation/rotation),
- occlusions due to foreground/background geometry,
- thin-structure visibility in a principled way.

Store:
- geometry/maps/<prefix>_M_prev_t.npy  (H x W x 3, float32)
  - channel 0: u_prev (float)
  - channel 1: v_prev (float)
  - channel 2: vflag in {0,1}
- geometry/masks/<prefix>_m_covis_prev_t.npy  (vflag as binary mask)

Poses are required to compute m_covis.

---

## Phase 4 — Label generation (depth, covisibility, reprojection error)

Script: scripts/confidence/precompute_dataset_confidence_labels.py

### 4.1 Depth accuracy target c*_depth(x,t) (calibrated to pixels)

Compute:
E_ρ(x,t) = |ρ_pro - ρ_gt|

Calibrate sigma_rho from delta u tol:
- δu ≈ f * B * δρ
- choose δu_tol (default 1.0 px; try 0.5 px for stricter warp)
- sigma_rho = δu_tol / (f * B)
Notes:
- If labels are trained at full-res but runtime gating is at low-res by factor s,
  define δu_tol_low = δu_tol / s for consistency.
  Set s = 4 (so δu_tol_low = δu_tol / 4).

Then:
c*_depth(x,t) = exp( -E_ρ(x,t)^2 / (2 * sigma_rho^2) )

Mask:
- apply only where m_gt=1

Save:
- labels/c_depth_t.npy
- meta/sigma_rho.npy

### 4.2 Covisibility target c*_covis(x,t)

Use dense prev-frame correspondence map:
- Base binary mask is vflag from M_prev(x,t):
  c*_covis(x,t) = M_prev(x,t).vflag

Softening near boundaries (thin-structure aware):
- Build a boundary band from occlusion edges and/or depth discontinuities in D_gt.
- Use inverse-depth gradients with a quantile threshold to detect depth edges.
- Set b*_covis as a thin band around the occlusion boundary (binary or soft).
- Set c*_covis in [0,1] via distance transform from the occlusion boundary.
  - d_covis is the distance map used for boundary-weighted loss.
Use boundary band = 2 low-res pixels. For full-res labels with downsample factor s,
set covis_band_px = 2 * s (e.g., s=4 -> covis_band_px=8).
  - Larger covis_band_px = softer labels = higher confidence mass.

Save:
- labels/c_covis_t.npy
- labels/covis_boundary_t.npy  (b*_covis)
- labels/covis_dist_t.npy  (d_covis, distance-to-boundary in pixels)

### 4.3 Auxiliary reprojection error regression target E_u(x,t)

Compute pixel error proxy:
E_u(x,t) = f * B * E_ρ(x,t)

Save:
- labels/e_u_t.npy
- compute u_scale (95th percentile of E_u over training) and save meta/u_scale.npy

---

## Phase 5 — ConfidenceNet input feature construction

File naming convention (labels + masks):
- <prefix>_<name>_<frame>.npy
- example: view_c_depth_000123.npy

All features are per-pixel channels computed at the target resolution for each frame.
We avoid optical flow at offline inference/precompute. Use 3 frames (t-1, t, t+1) to capture temporal
inconsistency and boundary motion without expensive flow.

Recommended features (C_in = 10):
1) ρ_norm_t  (normalized inverse depth at t -> gives the model the current geometric scale)
2) gρ_t = |∇ρ_t|  (depth gradients at t -> strong occlusion/boundary cues)
3) ρ_diff_prev = |ρ_t - ρ_{t-1}| / (|ρ_t| + ε)  (depth change vs t-1 -> temporal instability)
4) ρ_diff_next = |ρ_{t+1} - ρ_t| / (|ρ_t| + ε)  (depth change vs t+1 -> temporal instability)
5) Y_t  (current luminance -> texture/flatness context)
6) gY_t = |∇Y_t|  (image gradients -> boundary alignment cues)
7) Y_diff_prev = |Y'_t - Y'_{t-1}|  (appearance flicker vs t-1)
8) Y_diff_next = |Y'_{t+1} - Y'_t|  (appearance flicker vs t+1)
9) gρ_{t-1}  (depth edges at t-1 -> prior boundary context)
10) gρ_{t+1}  (depth edges at t+1 -> future boundary context)

Normalization:
- ρ_norm_t = clamp(ρ_t / ρ_scale, 0, 1), tune ρ_scale from depth range
- For Y diffs use local contrast normalization (stabilize exposure shifts):
  Y' = (Y - μ_local) / (σ_local + ε)
  
Notes:
- Depth diffs are normalized by |ρ_t| + ε for scale robustness.
- Use Depth Pro inverse-depth for gρ channels at train and inference (avoid GT feature leakage).
- Use precomputed g_invdepth for gρ channels (avoid recomputing gradients in the dataloader).
- Treat gρ_t, gρ_{t-1}, gρ_{t+1} as explicit depth-edge cues for the covisibility head.

---

## Phase 6 — ConfidenceNet architecture (shared trunk + multi-head)

Purpose: define a lightweight shared backbone that predicts depth accuracy, covisibility,
occlusion boundaries, and reprojection error from the per-pixel feature stack.

Shared trunk:
- Stem: Conv(C_in -> 32)
- Context: small dilated/residual stack (d=1,2,4)
- Encoder-decoder: 3-level U-Net (lightweight)

Heads:
- Head depth: 1ch sigmoid -> ĉ_depth
- Head covis: 1ch sigmoid -> ĉ_covis
- Head boundary: 1ch sigmoid -> b̂_covis  (occlusion boundary)
- Head error: 1ch linear -> log(ê_u + ε) (train in log-space)

Post-processing (not a learned head):
- c_covis_sharp = clamp( ĉ_covis - β * b̂_covis, 0, 1 )
    - Suggested β = 0.5 (tune); small runtime cost, improves edge behavior.

---

## Phase 6b — Downstream SSM input pack (low-res, 8ch)

Compute per frame t at the SSM's low resolution:
1) ρ_pro_low(t)  (raw geometry estimate the SSM will refine)
2) ĉ_depth_low(t)  (how accurate Depth Pro is at this pixel; use Average Pooling, not Nearest, to preserve uncertainty)
3) ĉ_covis_low(t)  (is temporal warping even valid here; use Min Pooling or Average Pooling to strictly propagate occlusions)
4) ê_u_low(t)  (expected reprojection error -> reliability weight, normalize/clamp to [0,1])
5) r_temporal_low(t):
      - if poses+intrinsics are available:
        r_temporal_low(t) = r_warp_low(t) = ĉ_covis_low(t-1) * |ρ_pro_low(t) - warp(ρ_pro_low(t-1) -> t)|
      - if poses are unavailable:
        - predict T̂_{t-1->t} with MambaPose
        - compute r_temporal_low(t) = r_warp_hat_low(t)
          = ĉ_covis_low(t-1) * |ρ_pro_low(t) - warp(ρ_pro_low(t-1) -> t; T̂_{t-1->t})|
6) Y_low(t)  (appearance context for texture/lighting shifts)
7) gY_low(t) (luminance gradient magnitude -> boundary cue)
8) f_flicker_low(t) = ĉ_covis_low(t) * min(1, |ρ_diff_prev_low| / ρdiff_scale)
      - (flicker proxy from depth changes, gated by covisibility)

Notes:
- r_warp uses poses + intrinsics; compute at low-res for speed when geometry is available.
- r_warp must ignore pixels that violate the t-1 -> t frustum/in-bounds check even if the z-buffer passes.
- Keep an unweighted r_warp_raw for debugging and for supervising MambaPose-derived r_warp_hat.
- Runtime SSM should consume a unified channel name (`r_temporal`) even if the source differs (`r_warp` vs `r_warp_hat`).
- Normalize e_u by a percentile or fixed scale, then clamp to [0,1].
- Lock u_scale at train time (e.g., 95th percentile of E_u) and reuse at inference.
- Set ρdiff_scale from a training percentile of |ρ_diff_prev_low|.
- f_flicker_low is derived for SSM from temporal depth differences and covisibility gating; it is not a ConfidenceNet head output.
- Confidence precompute artifact contract for SSM (`confidence/pred/`):
  - `<prefix>_c_depth_<frame>.npy`
  - `<prefix>_c_covis_<frame>.npy`
  - `<prefix>_b_covis_<frame>.npy`
  - `<prefix>_c_covis_sharp_<frame>.npy`
  - `<prefix>_e_u_<frame>.npy`
  - `<prefix>_pose_rel_<frame>.npy`  (6-DoF relative pose estimate, e.g., se(3) vector)
  - `<prefix>_r_warp_hat_<frame>.npy`
- Any confidence/e_u calibration must be applied before writing these artifacts; SSM runtime does not recalibrate them.

---

## Phase 6c — Mamba Pose Estimator (geometry-grounded temporal disagreement)

Goal:
- replace the blind temporal disagreement proxy with explicit relative-pose estimation and reprojection.

Architecture (MambaPose):
- input per pair: concat[RGB_{t-1}, RGB_t, ρ_pro_{t-1}, ρ_pro_t]
- spatial encoder: lightweight shared conv encoder (siamese-compatible)
- temporal logic: Mamba block over frame-pair features with carried hidden state h_pose
- pose head: regress 6-DoF relative motion ξ̂_{t-1->t} (translation + rotation parameterization)

Outputs:
- T̂_{t-1->t} (relative pose estimate)
- r_warp_hat(x,t) = |ρ_pro(x,t) - W_{t-1->t}(ρ_pro(x,t-1); T̂_{t-1->t})|

Supervision:
- pose supervision (when GT poses are available):
  `L_pose = Huber(ξ̂_{t-1->t} - ξ_{t-1->t}^{gt})`
- reprojection consistency supervision:
  `L_warp_hat = Huber(log(r_warp_hat + eps) - log(r_warp_teacher + eps))`
- apply valid temporal support masking (`m_covis_prev` / `vflag`) to avoid supervising invalid warps.

In-the-wild workflow:
1) ingest RGB_{t-1}, RGB_t and Depth Pro inverse depth ρ_pro_{t-1}, ρ_pro_t
2) predict T̂_{t-1->t} with MambaPose
3) warp ρ_pro_{t-1} into frame t with T̂_{t-1->t}
4) compute r_warp_hat for SSM input channel `r_temporal`

Runtime policy:
- if poses+K are available: use true `r_warp`.
- otherwise: compute `r_warp_hat` from predicted T̂_{t-1->t}.
- keep the SSM input interface stable via the unified `r_temporal` channel.

---

## Phase 7 — Training losses

Purpose: define how each head is supervised and how regularizers encourage stable,
edge-respecting confidence maps. Each loss directly teaches a specific behavior.

Let all losses be masked by m_gt unless otherwise noted.

Depth confidence:
L_depth = BCE( ĉ_depth, c*_depth )  (calibrates ĉ_depth to probabilistic accuracy)
or
L_depth = Huber( ĉ_depth - c*_depth )  (robust regression baseline)
Notes:
- c*_depth is probability-like; BCE improves calibration near 0/1 compared to L1.
- L1 encourages median fitting; keep it only as a baseline if needed.

Covisibility:
Define weights:
- m_occ = 1 - M_prev.vflag  (binary occluded mask)
- w_class = 1 + (w_pos - 1) * m_occ, with w_pos = 3.0
- w_bnd = 1 + λ * exp( -d_covis / σ ), with λ = 2.0, σ = max(1, covis_band_px / 2)

Weighted loss:
L_covis = mean( m_gt * w_class * w_bnd * BCE( ĉ_covis, c*_covis ) )
         (teaches visibility with emphasis on occlusions and edge cases)

Boundary head:
L_boundary = BCE( b̂_covis, b*_covis )  (localizes occlusion edges for sharper covis)

Aux reprojection error:
L_eu = Huber( log(ê_u + ε) - log(E_u + ε) )  (regresses error magnitude in a stable scale)

Edge-aware smoothness (confidence maps):
L_smooth = mean( |∇ĉ_depth| * exp(-α gY_t) )
         + mean( |∇ĉ_covis| * exp(-α gY_t) )
         (suppresses speckle while preserving edges)
Suggested α: 10 (tune)
Notes:
- If α is too high, confidence can copy image texture edges (mask-like behavior on flat but textured regions).
- Monitor grad_norm of ĉ_depth during training; if it spikes with image texture, lower α or reduce λ_smooth.

Conservative prior regularization:
p0_depth = 0.5
L_prior = mean( m_gt * |ĉ_depth - p0_depth| )
        (keeps confidence from saturating too early)
Notes:
- To avoid over-flattening or suppressing legitimate high-confidence regions, anneal λ_prior -> 0 or apply only in early epochs.
  - If c_final mass is too low, reduce λ_prior/λ_smooth or loosen label strictness (δu_tol, covis_band_px).

Total:
L_total = L_depth
        + λ_covis L_covis
        + λ_boundary L_boundary
        + λ_eu L_eu
        + λ_smooth L_smooth
        + λ_prior L_prior

Suggested start:
- λ_covis=1.0, λ_boundary=0.25, λ_eu=0.75, λ_smooth=0.05, λ_prior=0.05

---

## Phase 8 — Training strategy (TartanAir v2)

- Use diverse TartanAir v2 trajectories (indoor/outdoor, varying motion) to reduce overfitting.
- Use a virtual baseline (e.g., 0.065 m) to keep sigma_rho / E_u numeric for monocular data.
- Keep strict scene/env splits within TartanAir v2 (no leakage).
- Augment RGB before computing Y/gY/Y_diffs:
  - compression artifacts (JPEG/H.264-like blockiness)
  - exposure flicker / gain shifts
  - blur, noise
  - mild sharpening halos
- Use temporally consistent augments across (t-1, t, t+1), with small per-frame exposure jitter.
- Script: scripts/confidence/train_confidence_net.py (enable --augment)
- Log grad_norm for confidence heads; watch for texture-copied confidence maps when tuning α and λ_smooth.

---

## Phase 9 — Evaluation

Purpose: measure calibration, ranking quality, and downstream warp safety before deployment.

Depth + error:
- AUSE/sparsification on E_ρ and E_u
- calibration: reliability diagram / ECE-style metric for ĉ_depth

Covisibility head:
- accuracy vs c*_covis
- focus: disocclusions, thin structures, boundaries
- boundary head: F1 / precision / recall vs b*_covis

Downstream VR proxy:
- c_final = ĉ_depth * c_covis_sharp to gate warping vs no-warp
- measure hole/occlusion area and visible artifact proxy
- visualize overlays and per-frame histograms
Script: scripts/confidence/eval_confidence_net.py
Use --plot-dir for reliability diagrams + sparsification curves (requires matplotlib).
  - Use --c-final-sweep (or --c-final-sweep-steps) to pick a threshold by warp_fraction.
  - Use --c-final-target-warp to select the closest sweep threshold.
Notes:
- Use a held-out validation split for calibration and a separate test split for evaluation.
- AUSE/curves use a fixed-size reservoir (see --ause-max-pixels); streaming metrics (ECE/Brier/VR/hist) are exact.
- Eval JSON includes run metadata (ckpt/manifest/calibration hashes); per-sequence CSV summaries are supported.

---

## Phase 10 — Post-hoc calibration (free win)

Purpose: align predicted confidences with true error rates without retraining.

Temperature scaling on a validation set:
- depth head logits -> calibrated ĉ_depth
- covis head logits -> calibrated ĉ_covis

Calibrate ê_u with a simple scale/bias fit.
Script: scripts/confidence/calibrate_confidence_net.py
Notes:
- For covisibility overconfidence, use --covis-calibration isotonic (monotonic post-hoc mapping).
- For depth confidence calibration drift, you can also use --depth-calibration isotonic.
- ê_u is calibrated in log space; keep eu_log_eps consistent between training, calibration, and eval.

---

## Training log fields (train_confidence_net.py)

The tqdm postfix during training reports per-batch loss terms (not epoch averages). All losses are
dimensionless and are averaged over valid pixels unless otherwise noted. Only `total` is used for
backprop; `gn` is a diagnostic.

Log fields:
- total: weighted sum of the losses used for backprop.
- d: depth confidence loss (c_depth vs target). For your config it is BCE.
- c: covisibility loss (c_covis vs target), weighted BCE with boundary emphasis.
- b: occlusion boundary loss (b_covis vs target), BCE.
- eu: reprojection error regression loss on log(E_u + eps), Huber.
- sm: edge-aware smoothness regularizer on c_depth and c_covis.
- pr: prior regularizer pulling c_depth toward p0_depth (annealed over prior_anneal_epochs).
- gn: diagnostic only - mean spatial gradient magnitude of c_depth (not part of total).

Theoretical ranges and typical scales (very rough, per-batch):
- d (depth BCE / Huber / L1)
  - Theoretical range: [0, +inf)
  - Typical scale: ~0.1-1.5 for BCE on probabilistic targets
  - Objective: push c_depth to match target c*_depth (confidence about depth accuracy).
- c (covis weighted BCE)
  - Theoretical range: [0, +inf)
  - Typical scale: ~0.1-1.5, can be higher due to boundary/occlusion weighting
  - Objective: c_covis should match covisibility target (valid temporal warp).
- b (boundary BCE)
  - Theoretical range: [0, +inf)
  - Typical scale: ~0.05-0.8 (often lower because boundary pixels are sparse)
  - Objective: predict occlusion boundary map b_covis.
- eu (Huber on log reprojection error)
  - Theoretical range: [0, +inf)
  - Typical scale: ~0.5-3.0 in log-space (can be larger early)
  - Objective: predict log(E_u + eps) where E_u is reprojection error in pixels.
- sm (edge-aware smoothness)
  - Theoretical range: [0, +inf)
  - Typical scale: ~0.001-0.1 (depends on image gradients)
  - Objective: keep confidence maps spatially smooth except at image edges.
- pr (prior L1)
  - Theoretical range: [0, 1] if c_depth in [0, 1]
  - Typical scale: ~0.1-0.6 early, decays as confidence matches prior
  - Objective: nudge c_depth toward p0_depth (0.5 by default), annealed.
- gn (grad norm diagnostic)
  - Theoretical range: [0, ~1.5] if c_depth in [0, 1]
  - Typical scale: ~0.0005-0.05 in typical runs
  - Objective: not optimized, just a metric.

Weighted objective (from training config):
- total = d + lambda_covis * c + lambda_boundary * b + lambda_eu * eu
         + lambda_smooth * sm + lambda_prior * pr * prior_weight
  - where prior_weight decays to 0 over prior_anneal_epochs.

---

## TODO checklist

Data
- [x] TartanAir v2 loader: RGB, GT depth, intrinsics, poses, baseline (fixed virtual constant)
- [x] Precompute Depth Pro depth/inv-depth
- [x] Build valid GT masks m_gt
- [x] Precompute M_prev maps + m_covis_prev masks
- [x] Enforce strict t-1 -> t frustum/in-bounds checks in covisibility + r_warp

Labels
- [x] Calibrate sigma_rho from δu_tol, f, B
- [x] Generate c*_depth, c*_covis, E_u targets
- [x] Generate b*_covis boundary targets + d_covis distance maps

Model
- [x] Implement feature stack (C_in=10 base)
- [x] Implement ConfidenceNet (+ ê_u)
- [x] Add occlusion boundary head (b̂_covis) + inference sharpening
- [ ] MambaPose estimator head (predict T̂_{t-1->t})

Train/Eval
- [x] Train with augmentations
- [x] Temporal-consistent augmentations across 3-frame context
- [x] Boundary-weighted covisibility loss (class + edge weighting)
- [x] Evaluate AUSE + calibration + downstream VR proxy
- [x] Reliability + sparsification plots (matplotlib)
- [x] Temperature scaling calibration
- [x] Integrate runtime gating: c_final = ĉ_depth * c_covis_sharp
- [x] Track grad_norm of ĉ_depth and tune α/λ_smooth to avoid texture-copy artifacts
- [ ] Supervise MambaPose and r_warp_hat with geometry teacher poses/warps on training data
