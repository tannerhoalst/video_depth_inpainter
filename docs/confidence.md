# confidence.md — Temporal ConfidenceNet (Dual Depth Confidence + Covisibility + Reprojection Error)

A lightweight offline temporal CNN that ingests Depth Pro outputs across 3 frames (t-1, t, t+1) plus cheap appearance/difference features, and predicts confidence signals used for temporal refinement and warp gating. A geometry-grounded Mamba pose branch predicts relative camera motion when external poses are unavailable.

Outputs:
- ĉ_warp(x,t) in [0,1]: warp-safety confidence (temporal reprojection reliability under camera motion)
- ĉ_metric(x,t) in [0,1]: per-frame metric confidence (Depth Pro metric accuracy at frame `t`)
- ĉ_covis_prev(x,t) in [0,1]: probability that the 3D point at pixel `x` in frame `t` is visible when reprojected into frame `t-1`
- ĉ_covis_next(x,t) in [0,1]: probability that the 3D point at pixel `x` in frame `t` is visible when reprojected into frame `t+1`
- c_covis_sharp_prev(x,t), c_covis_sharp_next(x,t): direction-aware boundary-sharpened covis 
- c_covis_sharp_bi(x,t) = max(c_covis_sharp_prev, c_covis_sharp_next)
- b̂_covis(x,t) in [0,1]: occlusion boundary probability (used to sharpen covis heads)
- ê_u(x,t) >= 0: expected reprojection error in pixels (aux regression, improves calibration)
- T̂_{t-1->t} = (R̂, t̂): estimated relative camera pose from MambaPose
- q̂_pose(t) in [0,1]: scalar reliability of the predicted pose
- r̂_warp_prev(x,t) >= 0: disagreement from warping t-1 into t with predicted pose
- r̂_warp_next(x,t) >= 0: disagreement from warping t+1 into t with predicted pose
- r̂_temporal(x,t) >= 0: occlusion-robust disagreement `min(prev,next)` with validity-aware masking
- r̂_temporal_max(x,t) >= 0: dynamic-sensitive disagreement `max(prev,next)` with validity-aware masking
- valid_prev(x,t), valid_next(x,t) in {0,1}: directional temporal validity masks

Runtime usage:
- Default gating uses logit-space fusion (not raw product):
  - `z_final = w_d * logit(ĉ_warp) + w_c * logit(c_covis_sharp_bi) - w_u * ê_u_norm + b`
  - `c_final = sigmoid(z_final)`
  - defaults: `w_d=w_c=w_u=1, b=0` (or learn via 1x1 fusion head)
- Downstream weighting contract:
  - temporal weighting / multi-view weighting: `w_temporal ≈ stopgrad(ĉ_warp * covis_bi)`
  - per-frame do-no-harm anchor: `w_anchor_frame ≈ stopgrad(ĉ_metric)`

Notes:
- Confidence semantics are split by design (not optional):
  - `ĉ_warp`: temporal warp reliability, supervised from reprojection error (`E_u_bi`)
  - `ĉ_metric`: per-frame metric correctness, supervised from metric depth error (`E_ρ` or scale-normalized relative error)
- Calibrate warp confidence using an acceptable pixel reprojection tolerance `δu_tol` (not a guessed sigma).
- Covisibility is temporal (prev/next time neighbors), not left-right stereo visibility.
  - Direction convention: both covis heads are defined on pixels in frame `t`; they differ only by which neighbor frame is queried (`t-1` vs `t+1`).
  - If you want higher confidence mass, increase δu_tol (less strict) and/or increase covis_band_px.
- Auxiliary reprojection regression (ê_u) is the primary geometry-violation severity signal for SSM gating.
- `ĉ_warp` labels should be generated directly from true pixel reprojection error under GT pose, not from a virtual-baseline proxy.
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
- E_u_prev_raw(x,t): pixel reprojection error into frame t-1 (DepthPro vs GT)
- E_u_next_raw(x,t): pixel reprojection error into frame t+1 (DepthPro vs GT)
- valid_prev(x,t): GT covisible + in-bounds checks (see Phase 4.1)
- valid_next(x,t): GT covisible + in-bounds checks (see Phase 4.1)
- E_u_prev_eff(x,t) = where(valid_prev(x,t), E_u_prev_raw(x,t), +inf)
- E_u_next_eff(x,t) = where(valid_next(x,t), E_u_next_raw(x,t), +inf)
- E_u_bi(x,t) = min(E_u_prev_eff(x,t), E_u_next_eff(x,t))
- m_eu(x,t) = 1[E_u_bi(x,t) < +inf]

Camera:
- δu_tol: acceptable pixel error (e.g., 1.0 px or 0.5 px)
- T_{t-1->t}: relative camera transform from frame t-1 to t
- T_{t->t-1}: relative camera transform from frame t to frame t-1
- T_{t->t+1}: relative camera transform from frame t to frame t+1
- W_{t-1->t}(·; T): warp operator parameterized by relative pose T

Warp operator contracts (canonical):
- warp_depth_to_target(D_src, T_{src->t}, K):
  - Uses forward splat + z-buffer in depth units (meters).
  - Returns D_t (depth in camera-t coordinates), valid_t (0/1, filled + in-bounds + z>0).
- warp_invdepth_to_target(ρ_src, T_{src->t}, K):
  - D_src = 1 / (ρ_src + eps)
  - D_t, valid_t = warp_depth_to_target(D_src, T_{src->t}, K)
  - ρ_t = 1 / (D_t + eps)
  - Returns ρ_t, valid_t.

Masks:
- m_gt(x,t): valid GT depth mask
- m_covis_prev(x,t): GT binary target for "pixel `x` in frame `t` is visible in frame `t-1`"
- m_covis_next(x,t): GT binary target for "pixel `x` in frame `t` is visible in frame `t+1`"
- M_prev(x,t) = (u_prev, v_prev, vflag): dense prev-frame correspondence map, vflag in {0,1}
- M_next(x,t) = (u_next, v_next, vflag_next): dense next-frame correspondence map, vflag_next in {0,1}

Targets:
- c*_warp(x,t): warp-safety confidence target
- c*_metric(x,t): per-frame metric confidence target
- c*_covis_prev(x,t): covisibility target for the prev query (`t` pixel visible in `t-1`)
- c*_covis_next(x,t): covisibility target for the next query (`t` pixel visible in `t+1`)
- b*_covis(x,t): occlusion boundary target (binary or thin band)
- d_covis(x,t): distance-to-boundary map (for loss weighting)
- E_u(x,t): reprojection error regression target (usually E_u_bi)

### Inference (in-the-wild) — focal lock + zoom-aware piecewise focal

If Depth Pro provides a per-frame focal estimate `f_pred(t)` (or FOV-derived focal), use robust
log-median locking as the default, and switch to piecewise-constant lock when zoom is detected.

Base (zoom-rare content):
- `focal_clip = exp( median_t( log(f_pred(t)) ) )` over frames where `f_pred(t) > 0`
- optional clamp: `focal_clip ∈ [0.5*W, 2.0*W]`, then round to int pixels

Then enforce consistent metric scaling across frames by rescaling Depth Pro depth:
- `D_pro_scaled(x,t) = D_pro(x,t) * ( focal_clip / (f_pred(t) + eps) )`
- `ρ_pro_scaled(x,t) = 1 / (D_pro_scaled(x,t) + eps)`

Zoom/change-point handling (required when focal drift is persistent):
- `l_t = log(max(f_pred(t), eps))`
- compute robust local baseline `l_med_win(t)` in a centered window
- mark candidate zoom frames where `|l_t - l_med_win(t)| > τ_zoom`
- keep only persistent runs (minimum duration `N_persist`) to reject one-frame spikes
- split clip into segments at persistent change points
- lock one focal per segment:
  - `focal_seg(k) = exp( median_{t in segment k}(l_t) )`
- use segment-specific intrinsics and depth scaling for all warps/MC features inside each segment

Contract:
- For in-the-wild inference, any warps / MC residual features / reprojection disagreement should use:
  - `ρ_pro_scaled` (not raw `ρ_pro`)
  - `K_clip = [[focal_clip, 0, W/2], [0, focal_clip, H/2], [0, 0, 1]]` in no-zoom mode
  - `K_seg = [[focal_seg(k), 0, W/2], [0, focal_seg(k), H/2], [0, 0, 1]]` in segmented zoom mode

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

After preprocessing, each sequence also contains:
- geometry/maps/ (M_prev and M_next dense correspondence maps with validity flags)
- geometry/masks/ (m_covis_prev and m_covis_next binary visibility masks from validity flags)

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

## Phase 3 — Precompute dense bidirectional correspondence (covisibility + valid history)

Script: scripts/confidence/precompute_dataset_geometry.py

Goal: compute dense correspondences to both neighboring frames and validity flags indicating
whether temporal support is actually visible (in-FOV, non-occluded).

Given perfect simulated GT depth and poses, we can deterministically test what is visible
between frames using standard pinhole geometry.

Compute for each pixel x in frame t:
1) Back-project x with D_gt(x,t) into 3D in camera-t coordinates.
2) Transform that 3D point into camera-(t-1) and camera-(t+1) coordinates via relative poses.
3) Project into frame t-1 and frame t+1 with intrinsics to get (u_prev, v_prev), (u_next, v_next).
4) Mark vflag_prev / vflag_next = 1 if all of the following hold, else 0:
   - strict frustum check: (u_prev, v_prev) inside [0..W-1, 0..H-1] before rounding
   - depth test (occlusion): projected depth from t is <= D_gt at (u_prev, v_prev) in t-1
     (use bilinear sampling for D_gt at subpixel coords)
   - apply the same rules for (u_next, v_next) against frame t+1

This simultaneously handles:
- off-screen history from camera motion (translation/rotation),
- occlusions due to foreground/background geometry,
- thin-structure visibility in a principled way.

Store:
- geometry/maps/<prefix>_M_prev_t.npy  (H x W x 3, float32)
  - channel 0: u_prev (float)
  - channel 1: v_prev (float)
  - channel 2: vflag_prev in {0,1}
- geometry/maps/<prefix>_M_next_t.npy  (H x W x 3, float32)
  - channel 0: u_next (float)
  - channel 1: v_next (float)
  - channel 2: vflag_next in {0,1}
- geometry/masks/<prefix>_m_covis_prev_t.npy  (vflag as binary mask)
- geometry/masks/<prefix>_m_covis_next_t.npy  (vflag_next as binary mask)

Poses are required to compute m_covis.

---

## Phase 3.5 — Precompute motion-compensated residual features (GT pose teacher)

Script: scripts/confidence/precompute_dataset_mc_features.py

Goal:
- Build pose-conditioned motion-compensated residual feature maps for ConfidenceNet training.
- Use perfect GT poses from TartanAir v2.
- Use Depth Pro depth only (no GT depth leakage into features).

Inputs per frame t (offline precompute path):
- Depth Pro depth D_pro_t, D_pro_{t-1}, D_pro_{t+1}
- Intrinsics K
- GT poses -> relative transforms T_{t-1->t}, T_{t+1->t}

Inputs per frame t (online dataloader path for photometric MC channels):
- RGB_t, RGB_{t-1}, RGB_{t+1}
- Y_t, Y_{t-1}, Y_{t+1} (luminance in [0,1], after augmentation)
- Y'_t, Y'_{t-1}, Y'_{t+1} (local-contrast normalized luminance, after augmentation)
- Intrinsics K
- same relative transforms T_{t-1->t}, T_{t+1->t}

Outputs per frame t (at feature resolution, for example 160x160):
- mc/rho_resid_prev_filled_t.npy  (depth MC residual with explicit invalid fill)
- mc/rho_resid_next_filled_t.npy  (depth MC residual with explicit invalid fill)
- mc/valid_prev_t.npy         (valid mask for prev warp)
- mc/valid_next_t.npy         (valid mask for next warp)

Definitions (ASCII):

Let:
- rho_t(x) = 1 / (D_pro_t(x) + eps)

(1) Depth warp (forward warp with z-buffer, using Depth Pro depth at source frame)
- forward-warp points from frame (t-1) into frame t using:
  - D_pro_{t-1}
  - T_{t-1->t}
  - K
- splat into target depth map D_{t-1->t} with z-buffer (keep nearest depth)
- rho_{t-1->t}(x) = 1 / (D_{t-1->t}(x) + eps)
- valid_prev_depth(x) = 1 if D_{t-1->t}(x) is filled else 0

Then:
- rho_resid_prev_raw(x,t) = abs(rho_t(x) - rho_{t-1->t}(x))
- rho_resid_prev_filled(x,t) = where(valid_prev_depth(x)==1, rho_resid_prev_raw(x,t), rho_invalid_fill)
  where rho_invalid_fill is a high clipped value in normalized space (recommended: 1.0)

Similarly for next:
- rho_{t+1->t}, valid_next_depth, rho_resid_next_raw, rho_resid_next_filled

(2) Image warp (backward/pull warp, using Depth Pro depth at target frame)
Compute Y'_{t-1->t}(x) as:
- for each target pixel x in frame t:
  - backproject using D_pro_t(x)
  - transform with T_{t->t-1} = inverse(T_{t-1->t})
  - project into frame (t-1) to get (u_prev, v_prev)
  - sample Y'_{t-1} at (u_prev, v_prev)

Validity:
- valid_prev_img(x) = 1 if (u_prev, v_prev) is in bounds and projected depth > 0

Then:
- Y_resid_prev_raw(x,t) = abs(Y'_t(x) - Y'_{t-1->t}(x))
- Y_resid_prev_filled(x,t) = where(valid_prev_img(x)==1, Y_resid_prev_raw(x,t), Y_invalid_fill)
  where Y_invalid_fill is a high clipped value in normalized space (recommended: 1.0)

Similarly for next:
- Y'_{t+1->t}, valid_next_img, Y_resid_next_raw, Y_resid_next_filled

(3) Final validity masks to store:
- valid_prev(x) = valid_prev_depth(x) * valid_prev_img(x)
- valid_next(x) = valid_next_depth(x) * valid_next_img(x)

Notes:
- These MC features use GT pose but Depth Pro depth, so residuals still spike when Depth Pro is wrong.
- This is not optical flow; it is rigid reprojection from pose + depth.
- Invalid warp itself is informative; do not silently encode invalid as zero residual.
- Recommended sim-to-real hardening: add small SE(3) noise during MC feature precompute:
  T_noisy = exp(SE3_noise) * T_gt

MC feature compute policy (updated for augmentation consistency):
- Precompute offline (always valid):
  - rho_resid_prev_filled_mc, rho_resid_next_filled_mc
  - valid_prev_mc, valid_next_mc
- Compute online in the dataloader after temporally-consistent RGB augmentation:
  - Y_t, gY_t
  - Y'_t, Y'_{t-1}, Y'_{t+1}
  - Y_resid_prev_filled_mc, Y_resid_next_filled_mc (same pose+depth warp logic)
- Rationale:
  - Photometric augmentation changes Y/Y', so precomputed Y_resid_* would become inconsistent with augmented inputs.

---

## Phase 4 — Label generation (depth, covisibility, reprojection error)

Script: scripts/confidence/precompute_dataset_confidence_labels.py

### 4.1 Warp-safety target c*_warp(x,t) from true pose-conditioned reprojection (validity-gated)

For each pixel x at frame t, compute GT- and DepthPro-implied correspondences under GT poses:
- (u_gt_prev, v_gt_prev) = project(T_{t->t-1} * backproject(x, D_gt(x,t), K), K)
- (u_pro_prev, v_pro_prev) = project(T_{t->t-1} * backproject(x, D_pro(x,t), K), K)

Define raw pixel reprojection error:
- E_u_prev_raw(x,t) = sqrt((u_pro_prev - u_gt_prev)^2 + (v_pro_prev - v_gt_prev)^2)

Validity gates (E_u_prev is meaningful only when all are true):
- valid_prev(x,t) = (M_prev.vflag == 1)
                 AND in_bounds(u_gt_prev, v_gt_prev)
                 AND in_bounds(u_pro_prev, v_pro_prev)

Then:
- E_u_prev_eff(x,t) = where(valid_prev(x,t), E_u_prev_raw(x,t), +inf)

Similarly for next:
- E_u_next_raw(x,t) is computed from:
  (u_gt_next, v_gt_next) = project(T_{t->t+1} * backproject(x, D_gt(x,t), K), K)
  (u_pro_next, v_pro_next) = project(T_{t->t+1} * backproject(x, D_pro(x,t), K), K)
  E_u_next_raw(x,t) = sqrt((u_pro_next - u_gt_next)^2 + (v_pro_next - v_gt_next)^2)
- valid_next(x,t) = (M_next.vflag_next == 1)
                 AND in_bounds(u_gt_next, v_gt_next)
                 AND in_bounds(u_pro_next, v_pro_next)
- E_u_next_eff(x,t) = where(valid_next(x,t), E_u_next_raw(x,t), +inf)

Bidirectional label:
- E_u_bi(x,t) = min(E_u_prev_eff(x,t), E_u_next_eff(x,t))
- m_eu(x,t) = 1[E_u_bi(x,t) < +inf]

Texture-disambiguation gate for depth-confidence supervision (required):
- gY_t(x) = |∇Y_t(x)| (compute from luminance with Sobel/Scharr)
- choose texture noise floor τ_tex from training statistics (recommended: robust low-percentile + margin)
- m_tex(x,t) = 1[gY_t(x) >= τ_tex]
- optional soft variant for smoother weighting:
  - w_tex(x,t) = clamp((gY_t(x) - τ_tex) / (τ_tex_hi - τ_tex + eps), 0, 1)

Warp-safety confidence target directly in pixel space:
- c*_warp(x,t) = exp(-(E_u_bi(x,t)^2) / (2 * δu_tol^2))

Training mask:
- hard-gated default: use (m_gt * m_eu * m_tex) for supervising c*_warp
- optional soft weighting: use (m_gt * m_eu * w_tex)

Notes:
- this prevents out-of-FOV pixels from receiving incorrect high depth-confidence labels.
- this avoids aperture-problem supervision on textureless regions where reprojection-like cues are ambiguous.
- if c*_warp must be defined everywhere, add a fallback label policy for pixels with m_eu=0 or m_tex=0.
- preferred training implementation: write ignore-index (or mask=0) where m_tex=0 so these pixels are "unknown", not forced high-confidence.

Save:
- labels/c_warp_t.npy
- meta/delta_u_tol.npy

### 4.1b Metric target c*_metric(x,t) from per-frame depth error

Build a per-frame metric accuracy target that does not depend on temporal reprojection validity.

Recommended target definitions (choose one and keep fixed across train/eval):
- inverse-depth error form:
  - `E_ρ(x,t) = |ρ_pro(x,t) - ρ_gt(x,t)|`
  - `c*_metric(x,t) = exp(-(E_ρ(x,t)^2) / (2 * δρ_tol^2))`
- scale-normalized relative-depth form:
  - `E_rel(x,t) = |log(D_pro(x,t)+eps) - log(D_gt(x,t)+eps)|`
  - `c*_metric(x,t) = exp(-(E_rel(x,t)^2) / (2 * δrel_tol^2))`

Training mask:
- `m_metric = m_gt` (metric head is per-frame; do not require temporal validity)

Save:
- labels/c_metric_t.npy

### 4.2 Covisibility target(s) c*_covis_prev(x,t), c*_covis_next(x,t)

Use dense neighboring-frame correspondence maps:
- Prev-query target (is frame-`t` pixel visible in `t-1`):
  Base binary mask is vflag from M_prev(x,t):
  c*_covis_prev(x,t) = M_prev(x,t).vflag
- Next-query target (is frame-`t` pixel visible in `t+1`):
  Base binary mask is vflag_next from M_next(x,t):
  c*_covis_next(x,t) = M_next(x,t).vflag_next

Softening near boundaries (thin-structure aware):
- Build a boundary band from occlusion edges and/or depth discontinuities in D_gt.
- Use inverse-depth gradients with a quantile threshold to detect depth edges.
- Set b*_covis as a thin band around the occlusion boundary (binary or soft).
- Set c*_covis_prev and c*_covis_next in [0,1] via distance transform from the occlusion boundary.
  - d_covis is the distance map used for boundary-weighted loss.
Use boundary band = 2 low-res pixels. For full-res labels with downsample factor s,
set covis_band_px = 2 * s (e.g., s=4 -> covis_band_px=8).
  - Larger covis_band_px = softer labels = higher confidence mass.

Save:
- labels/c_covis_prev_t.npy
- labels/c_covis_next_t.npy
- labels/covis_boundary_t.npy  (b*_covis)
- labels/covis_dist_t.npy  (d_covis, distance-to-boundary in pixels)

### 4.3 Auxiliary reprojection error regression target E_u(x,t)

Aux head target:
- e_u_target(x,t) = E_u(x,t)   (or log(E_u + eps) for stability)
- default upgraded label: E_u = E_u_bi

Save:
- labels/e_u_t.npy
- compute u_scale (95th percentile of E_u over training) and save meta/u_scale.npy

---

## Phase 5 — ConfidenceNet input feature construction

File naming convention (labels + masks):
- <prefix>_<name>_<frame>.npy
- example: view_c_warp_000123.npy

All features are per-pixel channels computed at the target resolution for each frame.
Motion-compensated residual features are mandatory in this pipeline.

Recommended features (base C_in = 14):
1) ρ_norm_t  (normalized inverse depth at t -> gives the model the current geometric scale)
2) gρ_t = |∇ρ_t|  (depth gradients at t -> strong occlusion/boundary cues)
3) rho_resid_prev_filled_mc  (filled depth MC residual from Phase 3.5)
4) rho_resid_next_filled_mc  (filled depth MC residual from Phase 3.5)
5) Y_t  (current luminance -> texture/flatness context)
6) gY_t = |∇Y_t|  (image gradients -> boundary alignment cues)
7) Y_resid_prev_filled_mc  (online after augmentation, with explicit invalid fill)
8) Y_resid_next_filled_mc  (online after augmentation, with explicit invalid fill)
9) gρ_{t-1}  (depth edges at t-1 -> prior boundary context)
10) gρ_{t+1}  (depth edges at t+1 -> future boundary context)
11) valid_prev_mc  (valid mask for prev MC warp)
12) valid_next_mc  (valid mask for next MC warp)
13) u_norm = 2 * (u / (W-1)) - 1
14) v_norm = 2 * (v / (H-1)) - 1
Optional 15) textureness_t = w_tex (or m_tex) from Phase 4.1 for explicit low-texture awareness (C_in = 15 if enabled)

Normalization:
- ρ_norm_t = clamp(ρ_t / ρ_scale, 0, 1), tune ρ_scale from depth range
- For Y residuals use local contrast normalization (stabilize exposure shifts):
  Y' = (Y - μ_local) / (σ_local + ε)
- rho_resid_*_filled_mc: normalize by robust training scale (for example P95), then clamp to [0,1]
- Y_resid_*_filled_mc: clamp to [0,1] if needed
- valid_*_mc are binary {0,1}

Notes:
- MC residual channels remove expected parallax under camera motion and concentrate on inconsistency.
- Keep residual magnitude and validity channels separate; invalid warps should remain explicit evidence.
- Use Depth Pro inverse-depth for gρ channels at train and inference (avoid GT feature leakage).
- Use precomputed g_invdepth for gρ channels (avoid recomputing gradients in the dataloader).
- Treat gρ_t, gρ_{t-1}, gρ_{t+1} as explicit depth-edge cues for the covisibility head.
- Optional textureness channel is recommended when reprojection supervision includes photometric or mixed cues in weak-texture footage.
- Update stem conv input channels to match the configured feature count (`C_in = 14` base, `15` with textureness).

## Pose source policy for MC features

Training on TartanAir v2 (perfect poses):
- Build MC features using GT relative poses T_{t-1->t}, T_{t+1->t} from poses.npy.
- Optional hardening: add small SE(3) noise during MC precompute to mimic pose error.

Inference on in-the-wild video (no external poses):
- Stage 1 (pose bootstrap): run MambaPose using bootstrap static masks that do not depend on ConfidenceNet outputs
  (for example parallax-only `m_parallax` and/or a lightweight blind dynamic heuristic).
- Stage 2 (scale alignment): align bootstrap poses to Depth Pro geometry using the Scale Alignment Logic
  in `refiner_ssm.md` Section 4.1b to obtain `T_aligned`.
- Stage 3 (confidence): build MC features from `T_aligned` and run ConfidenceNet.
- Optional Stage 4 (one refinement pass): rebuild static masks from predicted confidence and rerun MambaPose + alignment once.
  This pass is optional and should not be required for baseline inference.

Inference with external poses:
- Use external poses to build MC features (preferred).

---

## Phase 6 — ConfidenceNet architecture (shared trunk + multi-head)

Purpose: define a lightweight shared backbone that predicts depth accuracy, covisibility,
occlusion boundaries, and reprojection error from the per-pixel feature stack.

Shared trunk:
- Stem: Conv(C_in -> 32)
- Context: small dilated/residual stack (d=1,2,4)
- Encoder-decoder: 3-level U-Net (lightweight)

Heads:
- Head warp confidence: 1ch sigmoid -> ĉ_warp
- Head metric confidence: 1ch sigmoid -> ĉ_metric
- Boundary feature branch: lightweight conv head producing boundary-aware features for covis heads
- Head covis prev: 1ch sigmoid -> c_covis_sharp_prev (direction-aware, boundary-aware)
- Head covis next: 1ch sigmoid -> c_covis_sharp_next (direction-aware, boundary-aware)
- Head boundary (aux): 1ch sigmoid -> b̂_covis  (occlusion boundary regularizer + refiner cue)
- Head error: 1ch linear -> log(ê_u + ε) (train in log-space)

Post-processing:
- no fixed posthoc subtraction (`ĉ_covis - β*b̂_covis`) in the upgraded recipe
- covis sharpness is learned inside directional covis heads with boundary-weighted supervision
- c_covis_sharp_bi = max(c_covis_sharp_prev, c_covis_sharp_next)

---

## Phase 6b — Downstream SSM input pack (low-res, 11ch total; optimized)

Compute per frame `t` at SSM low resolution. This pack condenses reliability, geometry, and dynamics into the most orthogonal signals possible to save VRAM and improve training convergence.

Input Features (11 channels):

1) `ρ_in_low(t)`: normalized inverse depth (raw geometry).
   - preprocessing: `(log(ρ_pro_low + ε) - μ) / σ`

2) `ê_u_norm_low(t)`: expected reprojection error (Safety Signal).
   - why: replaces `ĉ_warp` in the Refiner SSM input. A regression target (`ê_u`) provides a more linear signal than sigmoid-saturated confidence; the SSM can learn any squashing internally if it needs it.
   - normalization: percentile-normalized to [0,1] (lock `u_scale` at train time and reuse at inference).

3) `c_covis_sharp_bi_low(t)`: bidirectional temporal support (Visibility Signal).
   - pooling: average pooling (preserves partial visibility).

4) `r_temporal_low(t)`: occlusion-robust disagreement (`min(prev, next)` with validity-aware +inf masking).
   - why: primary signal for "does the geometry align?".

5) `r_temporal_max_low(t)`: dynamic-sensitive disagreement (`max(prev, next)` with validity-aware +inf masking).
   - why: replaces raw directional `r_prev/r_next` in the Refiner SSM input. If max is high but min is low, it is likely occlusion. If min is also high (or max is huge), it is likely a dynamic object.

6) `valid_prev_low(t)`: validity mask (0/1).

7) `valid_next_low(t)`: validity mask (0/1).

8) `m_dyn_low(t)`: dynamic probability mask (heuristic precompute).

9) `Y_low(t)`: appearance context (luminance).

10) `gY_low(t)`: texture gradients (edges).

11) `f_flicker_low(t)`: symmetric flicker proxy.

Outputs passed to downstream losses (but NOT concatenated into the Refiner SSM input):
- `ĉ_metric(t)`: used for `w_anchor_frame` (do-no-harm weighting).
- `b̂_covis(t)`: used for convex upsampling guidance and `L_edge_align`.

Directional disagreement construction (precompute logic):
1) compute `r_prev_raw` and `r_next_raw` using aligned poses (GT/external poses, or MambaPose + scale alignment).
2) apply validity gates:
   - `r_prev_eff = where(valid_prev==1, r_prev_raw, +inf)`
   - `r_next_eff = where(valid_next==1, r_next_raw, +inf)`
3) condense to min/max channels:
   - `r_temporal_low = min(r_prev_eff, r_next_eff)`
   - `r_temporal_max_low = max(r_prev_eff, r_next_eff)`
4) numeric fills for the SSM input tensor:
   - `r_temporal_low = where(isfinite(r_temporal_low), r_temporal_low, 0)`
   - `r_temporal_max_low = where(isfinite(r_temporal_max_low), r_temporal_max_low, 0)`

Why this looks better:
- Ortho-normalization: avoids correlated duplicates (`ĉ_warp` vs `ê_u`).
- Explicit directionality: uses best-case (`r_min`) and worst-case (`r_max`) error plus validity flags, instead of forcing the SSM to infer directionality from redundant raw channels.
- VRAM savings: removes dense correlated channels across time, reducing memory bandwidth and improving effective batch/window scaling.

Symmetric flicker proxy (bidirectional, validity-aware):
- `rho_resid_prev_abs = abs(rho_resid_prev_filled_mc_low)`
- `rho_resid_next_abs = abs(rho_resid_next_filled_mc_low)`
- `rho_resid_bi = where(valid_prev_low * valid_next_low == 1,`
  `0.5 * (rho_resid_prev_abs + rho_resid_next_abs),`
  `where(valid_prev_low==1, rho_resid_prev_abs, where(valid_next_low==1, rho_resid_next_abs, 0)))`
- `f_flicker_low = c_covis_sharp_bi_low * min(1, rho_resid_bi / rhoresid_scale)`

Artifact contract notes:
- Confidence precompute artifacts for downstream SSM/losses (`confidence/pred/`) still include the full ConfidenceNet outputs (including auxiliary heads); the Refiner SSM input pack is a subset constructed from them:
  - `<prefix>_c_warp_<frame>.npy`
  - `<prefix>_c_metric_<frame>.npy`
  - `<prefix>_b_covis_<frame>.npy`
  - `<prefix>_c_covis_sharp_bi_<frame>.npy`
  - `<prefix>_e_u_<frame>.npy`
  - `<prefix>_r_temporal_<frame>.npy`
  - `<prefix>_r_temporal_max_<frame>.npy`
  - `<prefix>_valid_prev_<frame>.npy`
  - `<prefix>_valid_next_<frame>.npy`
  - optional diagnostics/pose branch artifacts:
    - `<prefix>_pose_rel_<frame>.npy`  (6-DoF relative pose estimate, e.g., se(3) vector)
    - `<prefix>_q_pose_<frame>.npy`
    - `<prefix>_r_warp_hat_prev_<frame>.npy`
    - `<prefix>_r_warp_hat_next_<frame>.npy`
- Any confidence/e_u calibration must be applied before writing these artifacts; the Refiner SSM does not recalibrate them.
- MC feature precompute artifact contract for ConfidenceNet input (`confidence/mc/`):
  - `<prefix>_rho_resid_prev_filled_<frame>.npy`
  - `<prefix>_rho_resid_next_filled_<frame>.npy`
  - `<prefix>_valid_prev_<frame>.npy`
  - `<prefix>_valid_next_<frame>.npy`
- `Y/gY/Y_resid_*` are computed online in the dataloader after photometric augmentation.

---

## Phase 6c — Mamba Pose Integration (SSM Geometry Fallback)

Goal:
- Provide explicit relative-pose estimation (`T̂_{t-1->t}`) to drive MC features and SSM warping when external poses are unavailable.

Architecture:
- Refer to `pose_ssm.md` for the full MambaPose specification, losses, and training details.
- This module is trained/precomputed separately but acts as a critical dependency for the ConfidenceNet inference path on in-the-wild video.

In-the-wild workflow (ConfidenceNet + MambaPose):
1) Ingest `RGB_{t-1}`, `RGB_t` and Depth Pro inverse depth `ρ_pro_{t-1}`, `ρ_pro_t`
2) Pose bootstrap: run MambaPose with heuristic masks only (no confidence dependency) to get `T̂_raw`.
3) Run translation-scale alignment (`refiner_ssm.md`, Section 4.1b) on `T̂_raw` to produce `T̂_aligned`.
4) Online feature generation: use `T̂_aligned` to compute the MC feature stack (`rho_resid_filled_mc`, `valid_mc`) required by ConfidenceNet (Phase 5).
5) SSM input generation: use `T̂_aligned` to compute directional temporal disagreement for the Refiner
   (`r_warp_hat_prev`, `r_warp_hat_next`, `r_temporal`, `r_temporal_max`, `valid_prev`, `valid_next`).
6) Optional refinement pass: after ConfidenceNet predicts static/high-confidence masks, rerun steps 2-5 once for tighter geometry.

Runtime contract:
- If poses+K are available: use them.
- If unavailable: use MambaPose `T̂`.
- Always output the directional temporal set (`prev/next/min/max + validity`) to the Refiner (abstracting away the source).

---

## Phase 7 — Training losses

Purpose: define how each head is supervised and how regularizers encourage stable,
edge-respecting confidence maps. Each loss directly teaches a specific behavior.

Use the explicit masks below; do not assume m_gt-only masking for all terms.

Masking policy (important):
- m_base = m_gt
- m_eu = 1[E_u_bi < +inf] (at least one valid temporal support direction)
- m_tex = 1[gY_t >= τ_tex] (from Phase 4.1)
- m_metric = m_gt
- L_warp must use mask (m_base * m_eu * m_tex).
- L_metric must use mask m_metric.
- L_eu must use mask (m_base * m_eu).
- Temporal consistency masks:
  - L_conf_temp_metric uses (m_base * M_prev.vflag)
  - L_conf_temp_bnd uses (m_base * M_prev.vflag)
  - L_conf_temp_eu uses (m_base * M_prev.vflag)

Dual depth-confidence supervision (default):
- Warp-safety head:
  - `L_warp = mean( (m_base * m_eu * m_tex) * BCE(ĉ_warp, c*_warp) )`
  - robust regression alternative: `Huber(ĉ_warp - c*_warp)`
- Metric head:
  - `L_metric = mean( m_metric * BCE(ĉ_metric, c*_metric) )`
  - robust regression alternative: `Huber(ĉ_metric - c*_metric)`
Notes:
- `ĉ_warp` is the temporal reliability signal; it is not the same quantity as per-frame metric accuracy.
- `ĉ_metric` should be used for per-frame anchoring / do-no-harm behavior.

Covisibility:
Define weights:
- m_occ_prev = 1 - M_prev.vflag
- m_occ_next = 1 - M_next.vflag_next
- w_class_prev = 1 + (w_pos - 1) * m_occ_prev, with w_pos = 3.0
- w_class_next = 1 + (w_pos - 1) * m_occ_next, with w_pos = 3.0
- w_bnd = 1 + λ * exp( -d_covis / σ ), with λ = 2.0, σ = max(1, covis_band_px / 2)

Weighted loss:
L_covis_prev = mean( m_gt * w_class_prev * w_bnd * BCE( c_covis_sharp_prev, c*_covis_prev ) )
L_covis_next = mean( m_gt * w_class_next * w_bnd * BCE( c_covis_sharp_next, c*_covis_next ) )
L_covis = 0.5 * (L_covis_prev + L_covis_next)
(teaches visibility with emphasis on occlusions and edge cases)

Directional-boundary upgrade:
- feed boundary features into both covis heads (direction-specific), rather than subtracting a shared boundary map posthoc.
- keep boundary-weighted covis loss (`w_bnd`) as the primary sharpening mechanism.

Boundary head (auxiliary):
L_boundary = BCE( b̂_covis, b*_covis )  (regularizes boundary features and provides downstream edge prior)

Aux reprojection error:
L_eu = mean( (m_base * m_eu) * Huber( log(ê_u + ε) - log(E_u + ε) ) )  (regresses error magnitude in a stable scale)

Edge-aware smoothness (confidence maps):
L_smooth = 0.5 * mean( |∇ĉ_warp| * exp(-α gY_t) )
         + 0.5 * mean( |∇ĉ_metric| * exp(-α gY_t) )
         + 0.5 * mean( |∇ĉ_covis_prev| * exp(-α gY_t) )
         + 0.5 * mean( |∇ĉ_covis_next| * exp(-α gY_t) )
         (suppresses speckle while preserving edges)
Suggested α: 10 (tune)
Notes:
- If α is too high, confidence can copy image texture edges (mask-like behavior on flat but textured regions).
- Monitor grad_norm of `ĉ_warp` and `ĉ_metric` during training; if they spike with image texture, lower α or reduce λ_smooth.

Conservative prior regularization:
p0_depth = 0.5
L_prior = 0.5 * mean( m_gt * |ĉ_warp - p0_depth| )
        + 0.5 * mean( m_gt * |ĉ_metric - p0_depth| )
        (keeps confidence from saturating too early)
Notes:
- To avoid over-flattening or suppressing legitimate high-confidence regions, anneal λ_prior -> 0 or apply only in early epochs.
  - If c_final mass is too low, reduce λ_prior/λ_smooth or loosen label strictness (δu_tol, covis_band_px).

Motion-compensated temporal consistency (apply to per-frame heads only):
- Metric confidence temporal consistency (recommended):
  c_prev_to_t(x,t) = sample(ĉ_metric(t-1), u_prev(x,t), v_prev(x,t))
  valid_prev = m_base * M_prev.vflag(x,t)
  L_conf_temp_metric = mean(valid_prev * abs(ĉ_metric(x,t) - c_prev_to_t(x,t)))
- Optional boundary temporal stability:
  b_prev_to_t(x,t) = sample(b̂_covis(t-1), u_prev(x,t), v_prev(x,t))
  L_conf_temp_bnd = mean(valid_prev * abs(b̂_covis(x,t) - b_prev_to_t(x,t)))
- Optional reprojection-error temporal stability:
  eu_prev_to_t(x,t) = sample(ê_u(t-1), u_prev(x,t), v_prev(x,t))
  L_conf_temp_eu = mean(valid_prev * abs(ê_u(x,t) - eu_prev_to_t(x,t)))
- Do NOT apply this loss directly to ĉ_covis_prev/ĉ_covis_next (pair semantics change across timesteps).
- implementation note: compute adjacent center-frame forwards (center=t and center=t-1), then warp t-1 predictions into t.

Total:
L_total = L_warp
        + λ_metric L_metric
        + λ_covis L_covis
        + λ_boundary L_boundary
        + λ_eu L_eu
        + λ_conf_temp_metric L_conf_temp_metric
        + λ_conf_temp_bnd L_conf_temp_bnd
        + λ_conf_temp_eu L_conf_temp_eu
        + λ_smooth L_smooth
        + λ_prior L_prior

Suggested start:
- λ_metric=1.0, λ_covis=1.0, λ_boundary=0.25, λ_eu=0.75, λ_conf_temp_metric=0.1, λ_conf_temp_bnd=0.0, λ_conf_temp_eu=0.0, λ_smooth=0.05, λ_prior=0.05

---

## Phase 8 — Training strategy (TartanAir v2)

- Use diverse TartanAir v2 trajectories (indoor/outdoor, varying motion) to reduce overfitting.
- Compute E_u labels from GT-pose-conditioned reprojection; do not rely on virtual-baseline scaling.
- Keep strict scene/env splits within TartanAir v2 (no leakage).
- Augment RGB before computing Y/gY and Y_resid_* channels:
  - compression artifacts (JPEG/H.264-like blockiness)
  - exposure flicker / gain shifts
  - blur, noise
  - mild sharpening halos
- Keep depth-based MC channels (`rho_resid_*_filled`, `valid_*`) from offline precompute.
- Use temporally consistent augments across (t-1, t, t+1), with small per-frame exposure jitter.
- Script: scripts/confidence/train_confidence_net.py (enable --augment)
- Log grad_norm for confidence heads; watch for texture-copied confidence maps when tuning α and λ_smooth.

---

## Phase 9 — Evaluation

Purpose: measure calibration, ranking quality, and downstream warp safety before deployment.

Depth + error:
- AUSE/sparsification on E_ρ and E_u
- calibration: reliability diagram / ECE-style metrics for `ĉ_warp` and `ĉ_metric`

Covisibility head:
- accuracy vs c*_covis_prev and c*_covis_next
- focus: disocclusions, thin structures, boundaries
- boundary head: F1 / precision / recall vs b*_covis

Downstream VR proxy:
- c_final from logit-space fusion of ĉ_warp, c_covis_sharp_bi, and ê_u to gate warping vs no-warp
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
- warp head logits -> calibrated ĉ_warp
- metric head logits -> calibrated ĉ_metric
- covis head logits -> calibrated ĉ_covis_prev and ĉ_covis_next

Calibrate ê_u with a simple scale/bias fit.
Script: scripts/confidence/calibrate_confidence_net.py
Notes:
- For covisibility overconfidence, use --covis-calibration isotonic (monotonic post-hoc mapping).
- For warp/metric confidence calibration drift, use depth-calibration isotonic per head.
- ê_u is calibrated in log space; keep eu_log_eps consistent between training, calibration, and eval.

---

## Training log fields (train_confidence_net.py)

The tqdm postfix during training reports per-batch loss terms (not epoch averages). All losses are
dimensionless and are averaged over valid pixels unless otherwise noted. Only `total` is used for
backprop; `gn` is a diagnostic.

Log fields:
- total: weighted sum of the losses used for backprop.
- d_warp: warp-confidence loss (c_warp vs target).
- d_metric: metric-confidence loss (c_metric vs target).
- c: covisibility loss (combined prev/next heads vs targets), weighted BCE with boundary emphasis.
- b: occlusion boundary loss (b_covis vs target), BCE.
- eu: reprojection error regression loss on log(E_u + eps), Huber.
- ct_metric: motion-compensated temporal consistency loss for ĉ_metric.
- ct_bnd: optional motion-compensated temporal consistency loss for b̂_covis.
- ct_eu: optional motion-compensated temporal consistency loss for ê_u.
- sm: edge-aware smoothness regularizer on warp/metric/covis heads.
- pr: prior regularizer pulling warp/metric confidences toward p0_depth (annealed over prior_anneal_epochs).
- gn_warp, gn_metric: diagnostic only; mean spatial gradient magnitude of warp/metric heads (not part of total).

Theoretical ranges and typical scales (very rough, per-batch):
- d_warp / d_metric (confidence BCE / Huber / L1)
  - Theoretical range: [0, +inf)
  - Typical scale: ~0.1-1.5 for BCE on probabilistic targets
  - Objective: fit `c_warp` to `c*_warp` and `c_metric` to `c*_metric`.
- c (covis weighted BCE)
  - Theoretical range: [0, +inf)
  - Typical scale: ~0.1-1.5, can be higher due to boundary/occlusion weighting
  - Objective: c_covis_prev/c_covis_next should match covisibility targets (valid temporal warp).
- b (boundary BCE)
  - Theoretical range: [0, +inf)
  - Typical scale: ~0.05-0.8 (often lower because boundary pixels are sparse)
  - Objective: predict occlusion boundary map b_covis.
- eu (Huber on log reprojection error)
  - Theoretical range: [0, +inf)
  - Typical scale: ~0.5-3.0 in log-space (can be larger early)
  - Objective: predict log(E_u + eps) where E_u is reprojection error in pixels.
- ct_metric / ct_bnd / ct_eu (temporal consistency)
  - Theoretical range: [0, +inf)
  - Typical scale: ~0.01-0.5
  - Objective: reduce flicker of per-frame heads under motion-compensated warping.
- sm (edge-aware smoothness)
  - Theoretical range: [0, +inf)
  - Typical scale: ~0.001-0.1 (depends on image gradients)
  - Objective: keep confidence maps spatially smooth except at image edges.
- pr (prior L1)
  - Theoretical range: [0, 1] if c_warp/c_metric in [0, 1]
  - Typical scale: ~0.1-0.6 early, decays as confidence matches prior
  - Objective: nudge warp/metric heads toward p0_depth (0.5 by default), annealed.
- gn_warp / gn_metric (grad norm diagnostic)
  - Theoretical range: [0, ~1.5] if c_warp/c_metric in [0, 1]
  - Typical scale: ~0.0005-0.05 in typical runs
  - Objective: not optimized, just a metric.

Weighted objective (from training config):
- total = d_warp + lambda_metric * d_metric + lambda_covis * c + lambda_boundary * b + lambda_eu * eu
         + lambda_conf_temp_metric * ct_metric
         + lambda_conf_temp_bnd * ct_bnd
         + lambda_conf_temp_eu * ct_eu
         + lambda_smooth * sm + lambda_prior * pr * prior_weight
  - where prior_weight decays to 0 over prior_anneal_epochs.

---

## TODO checklist

Data
- [x] TartanAir v2 loader: RGB, GT depth, intrinsics, poses
- [x] Precompute Depth Pro depth/inv-depth
- [x] Build valid GT masks m_gt
- [x] Precompute M_prev maps + m_covis_prev masks
- [ ] Precompute M_next maps + m_covis_next masks
- [ ] Precompute motion-compensated residual features (rho_resid_*_filled, valid_*) from GT poses
- [ ] Compute Y/gY/Y_resid_* online after photometric augmentation (dataloader path)
- [x] Enforce strict frustum/in-bounds checks in covisibility + r_warp

Labels
- [x] Replace virtual-baseline E_u proxy with true pose-conditioned E_u labels
- [ ] Generate c*_warp from pixel-space E_u with δu_tol
- [ ] Generate c*_metric from per-frame metric depth error
- [ ] Generate bidirectional covis targets c*_covis_prev/c*_covis_next
- [x] Generate b*_covis boundary targets + d_covis distance maps

Model
- [ ] Add position priors (u_norm, v_norm); use C_in=14 base (or 15 with textureness channel)
- [x] Replace unwarped temporal diff channels with mandatory MC residual channels
- [x] Implement ConfidenceNet (+ ê_u)
- [ ] Split covisibility into prev/next heads with bidirectional runtime fusion
- [x] Add occlusion boundary head (b̂_covis) + boundary-aware directional covis heads
- [ ] MambaPose estimator head (predict T̂_{t-1->t}) + q_pose reliability head

Train/Eval
- [x] Train with augmentations
- [x] Temporal-consistent augmentations across 3-frame context
- [x] Boundary-weighted covisibility loss (class + edge weighting)
- [ ] Add motion-compensated temporal consistency loss for confidence maps
- [x] Evaluate AUSE + calibration + downstream VR proxy
- [x] Reliability + sparsification plots (matplotlib)
- [x] Temperature scaling calibration
- [ ] Integrate upgraded runtime gating: logit-fusion c_final(ĉ_warp, c_covis_sharp_bi, ê_u)
- [x] Track grad_norm of `ĉ_warp`/`ĉ_metric` and tune α/λ_smooth to avoid texture-copy artifacts
- [ ] Supervise MambaPose + q_pose + r_warp_hat (+ optional cycle consistency) with geometry teacher signals
