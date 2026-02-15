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

### Inference (in-the-wild) — clip-level focal lock (zoom rare)

If Depth Pro provides a per-frame focal estimate `f_pred(t)` (or FOV-derived focal), lock a single
focal for the whole clip using a robust log-median:

- `focal_clip = exp( median_t( log(f_pred(t)) ) )` over frames where `f_pred(t) > 0`
- (optional) clamp: `focal_clip ∈ [0.5*W, 2.0*W]`, then round to int pixels

Then enforce consistent metric scaling across frames by rescaling Depth Pro depth:
S
- `D_pro_scaled(x,t) = D_pro(x,t) * ( focal_clip / (f_pred(t) + eps) )`
- `ρ_pro_scaled(x,t) = 1 / (D_pro_scaled(x,t) + eps)`

Contract:
- For in-the-wild inference, any warps / MC residual features / reprojection disagreement should use:
  - `ρ_pro_scaled` (not raw `ρ_pro`)
  - `K_clip = [[focal_clip, 0, W/2], [0, focal_clip, H/2], [0, 0, 1]]`WS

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

---

## Phase 5 — ConfidenceNet input feature construction

File naming convention (labels + masks):
- <prefix>_<name>_<frame>.npy
- example: view_c_depth_000123.npy

All features are per-pixel channels computed at the target resolution for each frame.
Motion-compensated residual features are mandatory in this pipeline.

Recommended features (C_in = 14):
1) ρ_norm_t  (normalized inverse depth at t -> gives the model the current geometric scale)
2) gρ_t = |∇ρ_t|  (depth gradients at t -> strong occlusion/boundary cues)
3) rho_resid_prev_mc = |ρ_t - ρ_{t-1->t}|  (from Phase 3.5)
4) rho_resid_next_mc = |ρ_t - ρ_{t+1->t}|  (from Phase 3.5)
5) Y_t  (current luminance -> texture/flatness context)
6) gY_t = |∇Y_t|  (image gradients -> boundary alignment cues)
7) Y_resid_prev_mc = |Y'_t - Y'_{t-1->t}|  (computed online after augmentation, using Phase 3.5 warp logic)
8) Y_resid_next_mc = |Y'_t - Y'_{t+1->t}|  (computed online after augmentation, using Phase 3.5 warp logic)
9) gρ_{t-1}  (depth edges at t-1 -> prior boundary context)
10) gρ_{t+1}  (depth edges at t+1 -> future boundary context)
11) valid_prev_mc  (valid mask for prev MC warp)
12) valid_next_mc  (valid mask for next MC warp)
13) u_norm = 2 * (u / (W-1)) - 1
14) v_norm = 2 * (v / (H-1)) - 1

Normalization:
- ρ_norm_t = clamp(ρ_t / ρ_scale, 0, 1), tune ρ_scale from depth range
- For Y residuals use local contrast normalization (stabilize exposure shifts):
  Y' = (Y - μ_local) / (σ_local + ε)
- rho_resid_*_mc: normalize by robust training scale (for example P95), then clamp to [0,1]
- Y_resid_*_mc: clamp to [0,1] if needed
- valid_*_mc are binary {0,1}

Notes:
- MC residual channels remove expected parallax under camera motion and concentrate on inconsistency.
- Use Depth Pro inverse-depth for gρ channels at train and inference (avoid GT feature leakage).
- Use precomputed g_invdepth for gρ channels (avoid recomputing gradients in the dataloader).
- Treat gρ_t, gρ_{t-1}, gρ_{t+1} as explicit depth-edge cues for the covisibility head.
- Update stem conv input channels to C_in = 14.

## Pose source policy for MC features

Training on TartanAir v2 (perfect poses):
- Build MC features using GT relative poses T_{t-1->t}, T_{t+1->t} from poses.npy.
- Optional hardening: add small SE(3) noise during MC precompute to mimic pose error.

Inference on in-the-wild video (no external poses):
- Run MambaPose to get T_hat_{t-1->t}.
- Build the same MC feature maps using T_hat (instead of GT pose).
- Then run ConfidenceNet with the MC feature stack.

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
- Head depth: 1ch sigmoid -> ĉ_depth
- Head covis prev: 1ch sigmoid -> ĉ_covis_prev
- Head covis next: 1ch sigmoid -> ĉ_covis_next
- Head boundary: 1ch sigmoid -> b̂_covis  (occlusion boundary)
- Head error: 1ch linear -> log(ê_u + ε) (train in log-space)

Post-processing (not a learned head):
- c_covis_sharp_prev = clamp( ĉ_covis_prev - β * b̂_covis, 0, 1 )
- c_covis_sharp_next = clamp( ĉ_covis_next - β * b̂_covis, 0, 1 )
- c_covis_sharp_bi = max(c_covis_sharp_prev, c_covis_sharp_next)
  - Suggested β = 0.5 (tune); small runtime cost, improves edge behavior.

---

## Phase 6b — Downstream SSM input pack (low-res, 10ch total; ConfidenceNet provides 9/10)

ConfidenceNet provides 9 channels:
- ρ_pro, ĉ_depth, c_covis_sharp_bi, ê_u, r_temporal, Y, gY, f_flicker, q_pose

The refiner/SSM pipeline adds 1 derived channel:
- m_dyn (dynamic probability; computed in refiner precompute from r_temporal + confidence cues)

Compute per frame t at the SSM's low resolution:
1) ρ_pro_low(t)  (raw geometry estimate the SSM will refine)
2) ĉ_depth_low(t)  (how accurate Depth Pro is at this pixel; use Average Pooling, not Nearest, to preserve uncertainty)
3) ĉ_covis_low(t) or c_covis_sharp_bi_low(t)  (is temporal warping valid from either side)
4) ê_u_low(t)  (expected reprojection error -> reliability weight, normalize/clamp to [0,1])
5) r_temporal_low(t) (direction-specific + inf-masking):
      - if poses+intrinsics are available:
        Prev direction:
        rho_prev_to_t_low(x,t) = warp_invdepth_to_target(ρ_pro_low(t-1), T_{t-1->t}; K_low) at x
        valid_prev_to_t_low(x,t) = warp validity at x (filled + in-bounds + z>0)
        r_prev_low_raw(x,t) = abs(ρ_pro_low(x,t) - rho_prev_to_t_low(x,t))
        r_prev_low(x,t) = valid_prev_to_t_low(x,t) * c_covis_sharp_prev_low(x,t) * r_prev_low_raw(x,t)
        Next direction:
        rho_next_to_t_low(x,t) = warp_invdepth_to_target(ρ_pro_low(t+1), T_{t+1->t}; K_low) at x
        valid_next_to_t_low(x,t) = warp validity at x
        r_next_low_raw(x,t) = abs(ρ_pro_low(x,t) - rho_next_to_t_low(x,t))
        r_next_low(x,t) = valid_next_to_t_low(x,t) * c_covis_sharp_next_low(x,t) * r_next_low_raw(x,t)
        Bidirectional combine:
        r_prev_eff(x,t) = where(valid_prev_to_t_low==1, r_prev_low, +inf)
        r_next_eff(x,t) = where(valid_next_to_t_low==1, r_next_low, +inf)
        r_temporal_low(x,t) = min(r_prev_eff(x,t), r_next_eff(x,t))
        valid_bi_low(x,t) = 1[r_temporal_low(x,t) < +inf]
        r_temporal_low(x,t) = where(valid_bi_low==1, r_temporal_low(x,t), 0)
      - if poses are unavailable:
        - predict T̂_{t-1->t} with MambaPose
        - compute r_temporal_low(t) = r_warp_hat_low(t) (keep q_pose as a separate reliability channel)
6) Y_low(t)  (appearance context for texture/lighting shifts)
7) gY_low(t) (luminance gradient magnitude -> boundary cue)
8) f_flicker_low(t) = c_covis_sharp_bi_low(t) * min(1, |rho_resid_prev_mc_low| / rhoresid_scale)
      - (flicker proxy from depth changes, gated by covisibility)
9) q_pose_low(t)  (pose reliability side-channel; from MambaPose, or set to 1 when trusted external poses are used)

Notes:
- r_warp uses poses + intrinsics; compute at low-res for speed when geometry is available.
- r_warp must ignore pixels that violate the t-1 -> t frustum/in-bounds check even if the z-buffer passes.
- Keep an unweighted r_warp_raw for debugging and for supervising MambaPose-derived r_warp_hat.
- Runtime SSM should consume a unified channel name (`r_temporal`) even if the source differs (`r_warp` vs `r_warp_hat`).
- Normalize e_u by a percentile or fixed scale, then clamp to [0,1].
- Lock u_scale at train time (e.g., 95th percentile of E_u) and reuse at inference.
- Set rhoresid_scale from a training percentile of |rho_resid_prev_mc_low|.
- f_flicker_low is derived for SSM from temporal depth differences and covisibility gating; it is not a ConfidenceNet head output.
- Confidence precompute artifact contract for SSM (`confidence/pred/`):
  - `<prefix>_c_depth_<frame>.npy`
  - `<prefix>_c_covis_prev_<frame>.npy`
  - `<prefix>_c_covis_next_<frame>.npy`
  - `<prefix>_c_covis_bi_<frame>.npy`
  - `<prefix>_b_covis_<frame>.npy`
  - `<prefix>_c_covis_sharp_prev_<frame>.npy`
  - `<prefix>_c_covis_sharp_next_<frame>.npy`
  - `<prefix>_c_covis_sharp_bi_<frame>.npy`
  - `<prefix>_e_u_<frame>.npy`
  - `<prefix>_pose_rel_<frame>.npy`  (6-DoF relative pose estimate, e.g., se(3) vector)
  - `<prefix>_q_pose_<frame>.npy`
  - `<prefix>_r_warp_hat_<frame>.npy`
- Any confidence/e_u calibration must be applied before writing these artifacts; SSM runtime does not recalibrate them.
- MC feature precompute artifact contract for ConfidenceNet input (`confidence/mc/`):
  - `<prefix>_rho_resid_prev_<frame>.npy`
  - `<prefix>_rho_resid_next_<frame>.npy`
  - `<prefix>_valid_prev_<frame>.npy`
  - `<prefix>_valid_next_<frame>.npy`
- `Y/gY/Y_resid_*` are computed online in the dataloader after photometric augmentation.

---

## Phase 6c — Mamba Pose Estimator (geometry-grounded temporal disagreement)

Goal:
- replace the blind temporal disagreement proxy with explicit relative-pose estimation and reprojection.

Architecture (MambaPose):
- input per pair: concat[RGB_{t-1}, RGB_t, ρ_pro_{t-1}, ρ_pro_t]
- spatial encoder: lightweight shared conv encoder (siamese-compatible)
- temporal logic: Mamba block over frame-pair features with carried hidden state h_pose
- pose head: regress 6-DoF relative motion ξ̂_{t-1->t} (translation + rotation parameterization)
- pose-quality head: regress q̂_pose in [0,1] (scalar reliability)

Outputs:
- T̂_{t-1->t} (relative pose estimate)
- q̂_pose(t) in [0,1]
- r_warp_hat(x,t) = |ρ_pro(x,t) - W_{t-1->t}(ρ_pro(x,t-1); T̂_{t-1->t})|

Supervision:
- pose supervision (when GT poses are available):
  `L_pose = Huber(ξ̂_{t-1->t} - ξ_{t-1->t}^{gt})`
- reprojection consistency supervision:
  `L_warp_hat = Huber(log(r_warp_hat + eps) - log(r_warp_teacher + eps))`
- pose-quality supervision:
  - `q_pose_star = exp(-median(E_u_pose(x)) / q_scale)` on static/high-confidence pixels
  - `L_q_pose = BCE(q̂_pose, q_pose_star)` (or SmoothL1)
- optional cycle consistency (if both directions are predicted):
  - `L_cycle = norm(logSE3(T_hat_{t-1->t} * T_hat_{t->t-1}))`
- apply valid temporal support masking (`m_covis_prev` / `vflag`) to avoid supervising invalid warps.

In-the-wild workflow:
1) ingest RGB_{t-1}, RGB_t and Depth Pro inverse depth ρ_pro_{t-1}, ρ_pro_t
2) predict T̂_{t-1->t} and q̂_pose with MambaPose
3) warp ρ_pro_{t-1} into frame t with T̂_{t-1->t}
4) compute raw temporal disagreement and keep reliability separate:
   r_temporal = r_warp_hat
   q_pose = q̂_pose

Runtime policy:
- if poses+K are available: use true `r_warp`.
- otherwise: provide fallback pair from predicted T̂_{t-1->t}:
  - `r_temporal = r_warp_hat`
  - `q_pose = q̂_pose`
- keep `r_temporal` as the unified disagreement channel and pass `q_pose` as a separate reliability side-channel.

---

## Phase 7 — Training losses

Purpose: define how each head is supervised and how regularizers encourage stable,
edge-respecting confidence maps. Each loss directly teaches a specific behavior.

Use the explicit masks below; do not assume m_gt-only masking for all terms.

Masking policy (important):
- m_base = m_gt
- m_eu = 1[E_u_bi < +inf] (at least one valid temporal support direction)
- L_depth must use mask (m_base * m_eu).
- L_eu must use mask (m_base * m_eu).
- Temporal consistency masks:
  - L_conf_temp_depth uses (m_base * M_prev.vflag)
  - L_conf_temp_bnd uses (m_base * M_prev.vflag)
  - L_conf_temp_eu uses (m_base * M_prev.vflag)

Depth confidence:
L_depth = mean( (m_base * m_eu) * BCE( ĉ_depth, c*_depth ) )  (calibrates ĉ_depth to probabilistic accuracy)
or
L_depth = mean( (m_base * m_eu) * Huber( ĉ_depth - c*_depth ) )  (robust regression baseline)
Notes:
- c*_depth is probability-like; BCE improves calibration near 0/1 compared to L1.
- L1 encourages median fitting; keep it only as a baseline if needed.
- c*_depth is a warp-safety target. Under tiny parallax, E_u can be near-zero even for wrong metric depth; see optional dual-head upgrade below for stronger per-frame anchoring.

Optional robustness upgrade (recommended for low-parallax segments):
- Split depth confidence into two heads:
  - ĉ_depth_warp: supervised by E_u_bi (warp-safety / temporal reliability)
  - ĉ_depth_metric: supervised by E_ρ (or relative depth error) for per-frame metric accuracy
- Use:
  - temporal warp gating: ĉ_depth_warp * c_covis_sharp_bi
  - per-frame anchor weighting: ĉ_depth_metric

Covisibility:
Define weights:
- m_occ_prev = 1 - M_prev.vflag
- m_occ_next = 1 - M_next.vflag_next
- w_class_prev = 1 + (w_pos - 1) * m_occ_prev, with w_pos = 3.0
- w_class_next = 1 + (w_pos - 1) * m_occ_next, with w_pos = 3.0
- w_bnd = 1 + λ * exp( -d_covis / σ ), with λ = 2.0, σ = max(1, covis_band_px / 2)

Weighted loss:
L_covis_prev = mean( m_gt * w_class_prev * w_bnd * BCE( ĉ_covis_prev, c*_covis_prev ) )
L_covis_next = mean( m_gt * w_class_next * w_bnd * BCE( ĉ_covis_next, c*_covis_next ) )
L_covis = 0.5 * (L_covis_prev + L_covis_next)
(teaches visibility with emphasis on occlusions and edge cases)

Boundary head:
L_boundary = BCE( b̂_covis, b*_covis )  (localizes occlusion edges for sharper covis)

Aux reprojection error:
L_eu = mean( (m_base * m_eu) * Huber( log(ê_u + ε) - log(E_u + ε) ) )  (regresses error magnitude in a stable scale)

Edge-aware smoothness (confidence maps):
L_smooth = mean( |∇ĉ_depth| * exp(-α gY_t) )
         + 0.5 * mean( |∇ĉ_covis_prev| * exp(-α gY_t) )
         + 0.5 * mean( |∇ĉ_covis_next| * exp(-α gY_t) )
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

Motion-compensated temporal consistency (apply to per-frame heads only):
- Depth confidence temporal consistency (recommended):
  c_prev_to_t(x,t) = sample(ĉ_depth(t-1), u_prev(x,t), v_prev(x,t))
  valid_prev = m_base * M_prev.vflag(x,t)
  L_conf_temp_depth = mean(valid_prev * abs(ĉ_depth(x,t) - c_prev_to_t(x,t)))
- Optional boundary temporal stability:
  b_prev_to_t(x,t) = sample(b̂_covis(t-1), u_prev(x,t), v_prev(x,t))
  L_conf_temp_bnd = mean(valid_prev * abs(b̂_covis(x,t) - b_prev_to_t(x,t)))
- Optional reprojection-error temporal stability:
  eu_prev_to_t(x,t) = sample(ê_u(t-1), u_prev(x,t), v_prev(x,t))
  L_conf_temp_eu = mean(valid_prev * abs(ê_u(x,t) - eu_prev_to_t(x,t)))
- Do NOT apply this loss directly to ĉ_covis_prev/ĉ_covis_next (pair semantics change across timesteps).
- implementation note: compute adjacent center-frame forwards (center=t and center=t-1), then warp t-1 predictions into t.

Total:
L_total = L_depth
        + λ_covis L_covis
        + λ_boundary L_boundary
        + λ_eu L_eu
        + λ_conf_temp_depth L_conf_temp_depth
        + λ_conf_temp_bnd L_conf_temp_bnd
        + λ_conf_temp_eu L_conf_temp_eu
        + λ_smooth L_smooth
        + λ_prior L_prior

Suggested start:
- λ_covis=1.0, λ_boundary=0.25, λ_eu=0.75, λ_conf_temp_depth=0.1, λ_conf_temp_bnd=0.0, λ_conf_temp_eu=0.0, λ_smooth=0.05, λ_prior=0.05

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
- Keep depth-based MC channels (`rho_resid_*`, `valid_*`) from offline precompute.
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
- accuracy vs c*_covis_prev and c*_covis_next
- focus: disocclusions, thin structures, boundaries
- boundary head: F1 / precision / recall vs b*_covis

Downstream VR proxy:
- c_final = ĉ_depth * c_covis_sharp_bi to gate warping vs no-warp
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
- covis head logits -> calibrated ĉ_covis_prev and ĉ_covis_next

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
- c: covisibility loss (combined prev/next heads vs targets), weighted BCE with boundary emphasis.
- b: occlusion boundary loss (b_covis vs target), BCE.
- eu: reprojection error regression loss on log(E_u + eps), Huber.
- ct_depth: motion-compensated temporal consistency loss for ĉ_depth.
- ct_bnd: optional motion-compensated temporal consistency loss for b̂_covis.
- ct_eu: optional motion-compensated temporal consistency loss for ê_u.
- sm: edge-aware smoothness regularizer on c_depth and covis heads.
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
  - Objective: c_covis_prev/c_covis_next should match covisibility targets (valid temporal warp).
- b (boundary BCE)
  - Theoretical range: [0, +inf)
  - Typical scale: ~0.05-0.8 (often lower because boundary pixels are sparse)
  - Objective: predict occlusion boundary map b_covis.
- eu (Huber on log reprojection error)
  - Theoretical range: [0, +inf)
  - Typical scale: ~0.5-3.0 in log-space (can be larger early)
  - Objective: predict log(E_u + eps) where E_u is reprojection error in pixels.
- ct_depth / ct_bnd / ct_eu (temporal consistency)
  - Theoretical range: [0, +inf)
  - Typical scale: ~0.01-0.5
  - Objective: reduce flicker of per-frame heads under motion-compensated warping.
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
         + lambda_conf_temp_depth * ct_depth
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
- [ ] Precompute motion-compensated residual features (rho_resid_*, valid_*) from GT poses
- [ ] Compute Y/gY/Y_resid_* online after photometric augmentation (dataloader path)
- [x] Enforce strict frustum/in-bounds checks in covisibility + r_warp

Labels
- [x] Replace virtual-baseline E_u proxy with true pose-conditioned E_u labels
- [ ] Generate c*_depth from pixel-space E_u with δu_tol
- [ ] Generate bidirectional covis targets c*_covis_prev/c*_covis_next
- [x] Generate b*_covis boundary targets + d_covis distance maps

Model
- [ ] Add position priors (u_norm, v_norm) and bump C_in to 14
- [x] Replace unwarped temporal diff channels with mandatory MC residual channels
- [x] Implement ConfidenceNet (+ ê_u)
- [ ] Split covisibility into prev/next heads with bidirectional runtime fusion
- [x] Add occlusion boundary head (b̂_covis) + inference sharpening
- [ ] MambaPose estimator head (predict T̂_{t-1->t}) + q_pose reliability head

Train/Eval
- [x] Train with augmentations
- [x] Temporal-consistent augmentations across 3-frame context
- [x] Boundary-weighted covisibility loss (class + edge weighting)
- [ ] Add motion-compensated temporal consistency loss for confidence maps
- [x] Evaluate AUSE + calibration + downstream VR proxy
- [x] Reliability + sparsification plots (matplotlib)
- [x] Temperature scaling calibration
- [ ] Integrate upgraded runtime gating: c_final = ĉ_depth * c_covis_sharp_bi
- [x] Track grad_norm of ĉ_depth and tune α/λ_smooth to avoid texture-copy artifacts
- [ ] Supervise MambaPose + q_pose + r_warp_hat (+ optional cycle consistency) with geometry teacher signals
