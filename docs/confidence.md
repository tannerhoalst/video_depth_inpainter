# confidence.md — Temporal ConfidenceNet (Depth Accuracy + Covisibility + Reprojection Error, Calibrated)

A lightweight offline temporal CNN that ingests Depth Pro outputs across 3 frames (t-1, t, t+1) plus cheap appearance/difference features, and predicts confidence signals used for temporal refinement and warp gating. A geometry-grounded Mamba pose branch predicts relative camera motion when external poses are unavailable.

Outputs:
- ĉ_depth(x,t) in [0,1]: is Depth Pro accurate here
- ĉ_covis_prev(x,t) in [0,1]: is this pixel in frame t visible in frame t-1
- ĉ_covis_next(x,t) in [0,1]: is this pixel in frame t visible in frame t+1
- c_covis_bi(x,t) = max(ĉ_covis_prev, ĉ_covis_next): any temporal support indicator
- b̂_covis(x,t) in [0,1]: occlusion boundary probability (used to sharpen covis heads)
- ê_u(x,t) >= 0: expected reprojection error in pixels (aux regression, improves calibration)
- T̂_{t-1->t} = (R̂, t̂): estimated relative camera pose from MambaPose
- q̂_pose(t) in [0,1]: scalar reliability of the predicted pose
- r̂_warp(x,t) >= 0: geometry-grounded warp disagreement computed from T̂_{t-1->t}

Runtime usage:
- Default gating uses sharpened covis:
  c_final(x,t) = ĉ_depth(x,t) * c_covis_sharp_bi(x,t)

Notes:
- Calibrate depth confidence using an acceptable pixel reprojection tolerance δu_tol (not a guessed sigma).
- Covisibility is temporal (t-1 -> t and t+1 -> t), not left-right stereo visibility.
  - If you want higher confidence mass, increase δu_tol (less strict) and/or increase covis_band_px.
- Auxiliary reprojection regression (ê_u) is the primary geometry-violation severity signal for SSM gating.
- Depth confidence labels should be generated directly from true pixel reprojection error under GT pose, not from a virtual-baseline proxy.
- Pipeline mode is offline-only: this model uses future context (t+1) and is intended for precompute before SSM.
- When runtime poses are unavailable (in-the-wild video), estimate T̂_{t-1->t} with MambaPose and compute r̂_warp via explicit reprojection.

### Inference (in-the-wild) — clip-level focal lock (zoom rare)

If Depth Pro provides a per-frame focal estimate `f_pred(t)` (or FOV-derived focal), lock a single
focal for the whole clip using a robust log-median:

- `focal_clip = exp( median_t( log(f_pred(t)) ) )` over frames where `f_pred(t) > 0`
- (optional) clamp: `focal_clip ∈ [0.5*W, 2.0*W]`, then round to int pixels

Then enforce consistent metric scaling across frames by rescaling Depth Pro depth:

- `D_pro_scaled(x,t) = D_pro(x,t) * ( focal_clip / (f_pred(t) + eps) )`
- `ρ_pro_scaled(x,t) = 1 / (D_pro_scaled(x,t) + eps)`

Contract:
- For in-the-wild inference, any warps / MC residual features / reprojection disagreement should use:
  - `ρ_pro_scaled` (not raw `ρ_pro`)
  - `K_clip = [[focal_clip, 0, W/2], [0, focal_clip, H/2], [0, 0, 1]]`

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
- m_covis_prev(x,t): covisible mask for t-1 -> t (GT geometry based)
- m_covis_next(x,t): covisible mask for t+1 -> t (GT geometry based)
- M_prev(x,t) = (u_prev, v_prev, vflag): dense prev-frame correspondence map, vflag in {0,1}
- M_next(x,t) = (u_next, v_next, vflag_next): dense next-frame correspondence map, vflag_next in {0,1}

Targets:
- c*_depth(x,t): depth accuracy confidence target
- c*_covis_prev(x,t): covisibility target for t-1 -> t
- c*_covis_next(x,t): covisibility target for t+1 -> t
- b*_covis(x,t): occlusion boundary target (binary or thin band)
- d_covis(x,t): distance-to-boundary map (for loss weighting)
- E_u(x,t): reprojection error regression target (usually E_u_bi)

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
- baseline B is optional legacy metadata and is not required for E_u labels in the upgraded pipeline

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
- mc/rho_resid_prev_t.npy     (abs(rho_t - rho_{t-1->t}))
- mc/rho_resid_next_t.npy     (abs(rho_t - rho_{t+1->t}))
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
- rho_resid_prev(x,t) = valid_prev_depth(x) * abs(rho_t(x) - rho_{t-1->t}(x))

Similarly for next:
- rho_{t+1->t}, valid_next_depth, rho_resid_next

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
- Y_resid_prev(x,t) = valid_prev_img(x) * abs(Y'_t(x) - Y'_{t-1->t}(x))

Similarly for next:
- Y'_{t+1->t}, valid_next_img, Y_resid_next

(3) Final validity masks to store:
- valid_prev(x) = valid_prev_depth(x) * valid_prev_img(x)
- valid_next(x) = valid_next_depth(x) * valid_next_img(x)

Notes:
- These MC features use GT pose but Depth Pro depth, so residuals still spike when Depth Pro is wrong.
- This is not optical flow; it is rigid reprojection from pose + depth.
- Recommended sim-to-real hardening: add small SE(3) noise during MC feature precompute:
  T_noisy = exp(SE3_noise) * T_gt

MC feature compute policy (updated for augmentation consistency):
- Precompute offline (always valid):
  - rho_resid_prev_mc, rho_resid_next_mc
  - valid_prev_mc, valid_next_mc
- Compute online in the dataloader after temporally-consistent RGB augmentation:
  - Y_t, gY_t
  - Y'_t, Y'_{t-1}, Y'_{t+1}
  - Y_resid_prev_mc, Y_resid_next_mc (same pose+depth warp logic)
- Rationale:
  - Photometric augmentation changes Y/Y', so precomputed Y_resid_* would become inconsistent with augmented inputs.

---

## Phase 4 — Label generation (depth, covisibility, reprojection error)

Script: scripts/confidence/precompute_dataset_confidence_labels.py

### 4.1 Depth accuracy target c*_depth(x,t) from true pose-conditioned pixel reprojection (validity-gated)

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

Depth confidence target directly in pixel space:
- c*_depth(x,t) = exp(-(E_u_bi(x,t)^2) / (2 * δu_tol^2))

Training mask:
- use (m_gt * m_eu) for supervising c*_depth (recommended)

Notes:
- this prevents out-of-FOV pixels from receiving incorrect high depth-confidence labels.
- if c*_depth must be defined everywhere, add a fallback label policy for pixels with m_eu=0.

Save:
- labels/c_depth_t.npy
- meta/delta_u_tol.npy

### 4.2 Covisibility target(s) c*_covis_prev(x,t), c*_covis_next(x,t)

Use dense neighboring-frame correspondence maps:
- Base binary mask is vflag from M_prev(x,t):
  c*_covis_prev(x,t) = M_prev(x,t).vflag
- Base binary mask is vflag_next from M_next(x,t):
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
