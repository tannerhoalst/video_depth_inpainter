# confidence_todo.md — Temporal ConfidenceNet (Depth Accuracy + Warp Reliability + Covisibility, Calibrated)

A lightweight temporal CNN that ingests Depth Pro outputs across 3 frames (t−1, t, t+1) plus cheap appearance/difference features, and predicts confidence signals used for VR stereo warping + inpainting gating.

Outputs (recommended):
- ĉ_depth(x,t) ∈ [0,1] : is Depth Pro accurate here
- ĉ_covis(x,t) ∈ [0,1] : is this pixel covisible / warpable (not occluded / not out-of-FOV)
- ĉ_stereo(x,t) ∈ [0,1] : is stereo/warp measurement reliable (texture + disparity regime)
- ê_u(x,t) ≥ 0 : expected reprojection error in pixels (aux regression, improves calibration)

Runtime usage (recommended):
- c_warp(x,t) = ĉ_covis(x,t) · ĉ_stereo(x,t)
- c_final(x,t) = ĉ_depth(x,t) · c_warp(x,t)

Notes:
- Do not force confidence = 1.0 on textureless regions (avoids confident but wrong warps).
- Calibrate depth confidence using an acceptable pixel reprojection tolerance δu_tol (not a guessed σ).

---

## 0. Notation

For pixel x at time t:

Depth Pro:
- D_pro(x,t) : depth in meters
- ρ_pro(x,t) = 1 / (D_pro(x,t) + ε)

Ground truth (TartanAir):
- D_gt(x,t) : GT depth in meters
- ρ_gt(x,t) = 1 / (D_gt(x,t) + ε)

Images:
- RGB_t(x) : input
- Y_t(x) : luminance in [0,1]

Errors:
- E_ρ(x,t) = |ρ_pro(x,t) − ρ_gt(x,t)|
- E_u(x,t) ≈ f · B · E_ρ(x,t)   (pixel reprojection error proxy)

Camera:
- f : focal length in pixels
- B : stereo baseline in meters
- δu_tol : acceptable pixel error (e.g., 1.0 px or 0.5 px)

Masks:
- m_gt(x,t) : valid GT depth mask
- m_covis(x,t) : covisibility / not-occluded mask (GT geometry based)

Targets:
- c*_depth(x,t) : depth accuracy confidence target
- c*_stereo(x,t) : stereo reliability target (texture + disparity regime)
- c*_covis(x,t) : covisibility target (binary/soft)

---

## Phase 1 — Data setup (multi-dataset)

Primary goal: balance higher-quality visuals (e.g., Hypersim) with real stereo geometry (e.g., TartanAir V2).

Use multiple environments to reduce overfitting:
- Train: multiple envs per dataset (e.g., TartanAir Office + Neighborhood; Hypersim scene splits)
- Test: held-out environments

Recommended folders per dataset:
- image_left/
- image_right/ (optional for geometry tooling; net does not require right view)
- depth_left/ (GT depth)
- intrinsics K (per env)
- baseline B (per env; 0.25 m for TartanAir V2; virtual B if missing)
- camera poses (GT extrinsics, for covisibility masks)

---

## Phase 2 — Precompute Depth Pro predictions

Script: scripts/confidence/precompute_dataset_depthpro.py

For each frame t (per dataset/env):
- Run Depth Pro on RGB_left_t.
- Save:
  - data/{dataset}/depthpro/{env}/left_depth_t.npy
  - optionally .../left_invdepth_t.npy
- Build and save m_gt_t for valid GT pixels.

---

## Phase 3 — Precompute geometry masks (covisibility)

Script: scripts/confidence/precompute_dataset_geometry.py

Goal: compute m_covis_t(x) = whether pixel x in frame t is warpable/covisible relative to a paired view.

Useful version:
- compute m_covis_{t-1→t} using GT depth + relative pose + intrinsics
- mark pixels that are:
  - in-bounds after projection
  - visible under z-buffer test (not occluded)

Store:
- masks/m_covis_prev_t.npy  (for t-1→t)
Optionally also:
- masks/m_covis_next_t.npy  (for t→t+1)

Poses are required to compute m_covis (no fallback).

---

## Phase 4 — Label generation (depth, stereo, covisibility, reprojection error)

Script: scripts/confidence/precompute_dataset_confidence_labels.py

### 4.1 Depth accuracy target c*_depth(x,t) (calibrated to pixels)

Compute:
E_ρ(x,t) = |ρ_pro − ρ_gt|

Calibrate σ_ρ from δu_tol:
- δu ≈ f · B · δρ
- choose δu_tol (default 1.0 px; try 0.5 px for stricter warp)
- σ_ρ = δu_tol / (f · B)

Then:
c*_depth(x,t) = exp( − E_ρ(x,t)^2 / (2 σ_ρ^2) )

Mask:
- apply only where m_gt=1

Save:
- labels/c_depth_t.npy
- meta/sigma_rho.npy (optional debug)

### 4.2 Stereo reliability target c*_stereo(x,t) (texture + disparity regime)

Texture weight:
- gY = |∇Y_t|
- w_text = clamp((gY − τ_low)/(τ_high − τ_low), 0, 1)

Disparity regime weight (GT-based):
- disp_gt(x,t) = f · B · ρ_gt(x,t)  (pixels)
- w_disp = clamp((disp_gt − d_low)/(d_high − d_low), 0, 1)

Define:
c*_stereo(x,t) = w_text(x,t) · w_disp(x,t)

Do not multiply by covisibility here; supervise covisibility in its own head.

Save:
- labels/c_stereo_t.npy
- labels/w_text_t.npy
- labels/w_disp_t.npy

Recommended start:
- τ_low=0.02, τ_high=0.10 (depends on luminance scaling)
- d_low=0.25 px, d_high=2.0 px

### 4.3 Covisibility target c*_covis(x,t)

Use GT geometry mask:
- c*_covis(x,t) = m_covis(x,t)  (binary, or optionally blurred to soften edges)

Save:
- labels/c_covis_t.npy

### 4.4 Auxiliary reprojection error regression target E_u(x,t)

Compute pixel error proxy:
E_u(x,t) = f · B · E_ρ(x,t)

Save:
- labels/e_u_t.npy

---

## Phase 5 — Input feature construction

File naming convention (labels + masks):
- <prefix>_<name>_<frame>.npy
- example: left_c_depth_000123.npy

We avoid optical flow at inference. Use 3 frames (t−1, t, t+1).

Recommended features (C_in = 10):
1) ρ_norm_t
2) gρ_t = |∇ρ_t|
3) ρ_diff_prev = ρ_t − ρ_{t−1}
4) ρ_diff_next = ρ_{t+1} − ρ_t
5) Y_t
6) gY_t = |∇Y_t|
7) Y_diff_prev = |Y'_t − Y'_{t−1}|
8) Y_diff_next = |Y'_{t+1} − Y'_t|
9) gρ_{t−1}
10) gρ_{t+1}

Normalization:
- ρ_norm_t = clamp(ρ_t / ρ_scale, 0, 1), tune ρ_scale from depth range
- For Y diffs use local contrast normalization:
  Y' = (Y − μ_local) / (σ_local + ε)


---

## Phase 6 — ConfidenceNet architecture (shared trunk + multi-head)

Shared trunk:
- Stem: Conv(C_in → 32)
- Context: small dilated/residual stack (d=1,2,4)
- Encoder-decoder: 3-level U-Net (lightweight)

Heads:
- Head depth: 1ch sigmoid → ĉ_depth
- Head stereo: 1ch sigmoid → ĉ_stereo
- Head covis: 1ch sigmoid → ĉ_covis
- Head error: 1ch softplus/relu → ê_u (recommended)

---

## Phase 7 — Training losses

Let all losses be masked by m_gt unless otherwise noted.

Depth confidence:
L_depth = mean( m_gt · |ĉ_depth − c*_depth| )

Stereo reliability:
L_stereo = mean( m_gt · |ĉ_stereo − c*_stereo| )

Covisibility:
L_covis = BCE( ĉ_covis, c*_covis )  (optionally masked by m_gt)

Aux reprojection error:
L_eu = Huber( ê_u − E_u )  (masked by m_gt)

Edge-aware smoothness (confidence maps):
L_smooth = mean( |∇ĉ_depth| · exp(−α gY_t) )
         + mean( |∇ĉ_stereo| · exp(−α gY_t) )
         + mean( |∇ĉ_covis| · exp(−α gY_t) )
Suggested α: 10 (tune)

Conservative prior regularization (small, optional):
p0_depth = 0.5
p0_stereo = 0.2
L_prior = mean( m_gt · (1−w_text) · (|ĉ_depth−p0_depth| + |ĉ_stereo−p0_stereo|) )

Total:
L_total = L_depth
        + λ_stereo L_stereo
        + λ_covis L_covis
        + λ_eu L_eu
        + λ_smooth L_smooth
        + λ_prior L_prior

Suggested start:
- λ_stereo=1.0, λ_covis=1.0, λ_eu=0.5, λ_smooth=0.05, λ_prior=0.1

---

## Phase 8 — Domain gap reduction (important)

Augment RGB before computing Y/gY/Y_diffs:
- compression artifacts (JPEG/H.264-like blockiness)
- exposure flicker / gain shifts
- blur, noise
- mild sharpening halos
Use temporally consistent augments across (t-1, t, t+1), with small per-frame exposure jitter.
Script: scripts/train_confidence_net.py (enable --augment, optional --augment-config)

---

## Phase 8b — Training strategy (multi-dataset)

Two-stage plan to balance visual quality (Hypersim) and real stereo geometry (TartanAir):

- **Stage 1 (Hypersim pretrain)**
  - Train shared trunk + ĉ_depth + ĉ_covis on Hypersim only; set λ_stereo=0.
  - Use a virtual baseline (e.g., 0.065 m) to keep σ_ρ / E_u numeric; not used at runtime.
  - Goal: learn strong appearance/depth features from higher-quality visuals.

- **Stage 2 (TartanAir fine-tune)**
  - Keep trunk trainable but lower LR; do not freeze (ĉ_stereo needs adaptation).
  - Train ĉ_stereo on TartanAir only; keep λ_stereo>0 only for TartanAir batches.
  - Keep ĉ_depth/ĉ_covis losses on TartanAir to recalibrate to real baseline geometry; down-weight them vs Stage 1 if stereo calibration is the focus.
  - Optional: mix a small % of Hypersim batches for regularization, but zero λ_stereo on those.

- **Sampling**
  - Use a multi-sequence sampler to interleave environments uniformly (e.g., uniform over env, uniform over frames) to avoid overfitting to a single scene.
  - Balance per-dataset sampling (e.g., 80/20 TartanAir/Hypersim in Stage 2) so smaller envs aren’t drowned by larger ones.

## Phase 9 — Evaluation

Depth head:
- AUSE/sparsification on E_ρ and E_u
- calibration: reliability diagram / ECE-style metric

Stereo/covis heads:
- accuracy vs c*_stereo and c*_covis
- focus: disocclusions, thin structures, boundaries

Downstream VR proxy:
- c_final = ĉ_depth · ĉ_stereo · ĉ_covis to gate warping vs fallback
- measure hole/occlusion area and visible artifact proxy
- visualize overlays and per-frame histograms
Script: scripts/confidence/eval_confidence_net.py
Use `--plot-dir` for reliability diagrams + sparsification curves (requires matplotlib).

---

## Phase 10 — Post-hoc calibration (free win)

Temperature scaling on a validation set:
- depth head logits → calibrated ĉ_depth
- stereo head logits → calibrated ĉ_stereo
- covis head logits → calibrated ĉ_covis

Optionally calibrate ê_u with a simple scale/bias fit.
Script: scripts/confidence/calibrate_confidence_net.py

---

## TODO checklist

Data
- [ ] TartanAir loader: RGB, GT depth, intrinsics/baseline, poses if available
- [ ] Precompute Depth Pro depth/inv-depth
- [ ] Build valid GT masks m_gt
- [ ] Precompute covisibility masks m_covis

Labels
- [ ] Calibrate σ_ρ from δu_tol, f, B
- [ ] Generate c*_depth, c*_stereo, c*_covis, E_u targets

Model
- [ ] Implement feature stack (C_in=10)
- [ ] Implement multi-head ConfidenceNet (+ ê_u)

Train/Eval
- [x] Train with augmentations
- [x] Temporal-consistent augmentations across 3-frame context
- [x] Evaluate AUSE + calibration + downstream VR proxy
- [x] Reliability + sparsification plots (matplotlib)
- [x] Temperature scaling calibration
- [x] Integrate runtime gating: c_final = ĉ_depth · ĉ_stereo · ĉ_covis
