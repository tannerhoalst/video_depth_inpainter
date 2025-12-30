# confidence_todo.md — Temporal ConfidenceNet (Depth Accuracy + Covisibility + Reprojection Error, Calibrated)

A lightweight temporal CNN that ingests Depth Pro outputs across 3 frames (t-1, t, t+1) plus cheap appearance/difference features, and predicts confidence signals used for temporal refinement and warp gating.

Outputs (recommended):
- ĉ_depth(x,t) in [0,1]: is Depth Pro accurate here
- ĉ_covis(x,t) in [0,1]: is this pixel covisible / warpable over time (not occluded / not out-of-FOV)
- ê_u(x,t) >= 0: expected reprojection error in pixels (aux regression, improves calibration)

Runtime usage (recommended):
- c_final(x,t) = ĉ_depth(x,t) * ĉ_covis(x,t)

Notes:
- Calibrate depth confidence using an acceptable pixel reprojection tolerance δu_tol (not a guessed sigma).
- Covisibility is temporal (t-1 -> t), not left-right stereo visibility.
  - If you want higher confidence mass, increase δu_tol (less strict) and/or increase covis_band_px.
- Auxiliary reprojection regression (ê_u) is the primary geometry-violation severity signal for SSM gating.
- Tie sigma_rho to pixel density (δu_tol and focal length) so confidence tracks the display and sensor scale.

Future extension (optional):
- ĉ_stereo(x,t) in [0,1]: is stereo/warp measurement reliable (texture + disparity regime)
- If added back: c_final = ĉ_depth * ĉ_covis * ĉ_stereo

---

## 0. Notation

For pixel x at time t:

Depth Pro:
- D_pro(x,t): depth in meters
- ρ_pro(x,t) = 1 / (D_pro(x,t) + ε)

Ground truth (Hypersim, TartanAir v2, or other GT):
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
- B: baseline in meters (virtual constant is fine for single-view datasets)
- δu_tol: acceptable pixel error (e.g., 1.0 px or 0.5 px)

Masks:
- m_gt(x,t): valid GT depth mask
- m_covis_prev(x,t): covisible mask for t-1 -> t (GT geometry based)

Targets:
- c*_depth(x,t): depth accuracy confidence target
- c*_covis(x,t): covisibility target (soft, boundary-aware)
- E_u(x,t): reprojection error regression target

---

## Phase 1 — Data setup (Hypersim + TartanAir v2)

Primary goal: high-quality visuals with reliable GT depth and poses. Stereo data is not required.
Use Hypersim for clean indoor GT and TartanAir v2 for longer sequences and domain gap coverage.

Use multiple scenes to reduce overfitting:
- Train: many Hypersim scenes + TartanAir v2 trajectories
- Test: held-out scenes/envs per dataset

Required folders per sequence (prepared):
- image/ (RGB frames)
- depth/ (GT depth)
- K.npy (3x3 intrinsics)
- poses.npy (T_wc per frame; required for covisibility masks)
- baseline B (virtual constant ok for monocular; used only for sigma_rho / E_u scaling)

Optional (future stereo head only):
- image_right/
- real baseline if known (e.g., left-right in TartanAir v2)

---

## Phase 2 — Precompute Depth Pro predictions

Script: scripts/confidence/precompute_dataset_depthpro.py

For each frame t:
- Run Depth Pro on RGB_t (from image_<prefix>/).
- Save:
  - depthpro/<prefix>_depth_t.npy
  - depthpro/<prefix>_invdepth_t.npy
- Build and save m_gt_t for valid GT pixels.

---

## Phase 3 — Precompute geometry masks (covisibility)

Script: scripts/confidence/precompute_dataset_geometry.py

Goal: compute m_covis_prev(x,t) = whether pixel x in frame t is warpable from t-1.

Compute using GT depth + relative pose + intrinsics:
- in-bounds after projection
- visible under z-buffer test (not occluded)
- strict frustum check for t-1 -> t: if the source leaves frame t-1 or the target projects out of frame t, it is not covisible (avoid edge "flying pixels")

Store:
- geometry/masks/<prefix>_m_covis_prev_t.npy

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

Use GT geometry mask:
- c*_covis(x,t) = m_covis_prev(x,t)  (base binary mask)
Softening near boundaries (thin-structure aware):
- Build a boundary band from z-buffer visibility and/or depth discontinuities.
- Set c*_covis in [0,1] via distance transform from the occlusion boundary.
Use boundary band = 2 low-res pixels. If labels are full-res with downsample factor s,
set covis_band_px = 2 * s (e.g., s=4 -> covis_band_px=8).
  - Larger covis_band_px = softer labels = higher confidence mass.

Save:
- labels/c_covis_t.npy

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

We avoid optical flow at inference. Use 3 frames (t-1, t, t+1).

Recommended features (C_in = 10 base):
1) ρ_norm_t
2) gρ_t = |∇ρ_t|
3) ρ_diff_prev = |ρ_t - ρ_{t-1}| / (|ρ_t| + ε)
4) ρ_diff_next = |ρ_{t+1} - ρ_t| / (|ρ_t| + ε)
5) Y_t
6) gY_t = |∇Y_t|
7) Y_diff_prev = |Y'_t - Y'_{t-1}|
8) Y_diff_next = |Y'_{t+1} - Y'_t|
9) gρ_{t-1}
10) gρ_{t+1}
Optional global context (add for radial bias / FOV effects):
11) x_norm (pixel x coordinate normalized to [-1, 1], x_norm = 2 * (x / (W - 1)) - 1)
12) y_norm (pixel y coordinate normalized to [-1, 1], y_norm = 2 * (y / (H - 1)) - 1)
13) r_norm = sqrt(x_norm^2 + y_norm^2) / sqrt(2)
If you add CoordConv channels, update C_in accordingly (12 or 13).

Normalization:
- ρ_norm_t = clamp(ρ_t / ρ_scale, 0, 1), tune ρ_scale from depth range
- For Y diffs use local contrast normalization:
  Y' = (Y - μ_local) / (σ_local + ε)
Notes:
- Depth diffs are normalized by |ρ_t| + ε for scale robustness.
- CoordConv channels are static per resolution; generate once per size to avoid per-frame overhead.

---

## Phase 6 — ConfidenceNet architecture (shared trunk + multi-head)

Shared trunk:
- Stem: Conv(C_in -> 32)
- Context: small dilated/residual stack (d=1,2,4)
- Encoder-decoder: 3-level U-Net (lightweight)

Heads:
- Head depth: 1ch sigmoid -> ĉ_depth
- Head covis: 1ch sigmoid -> ĉ_covis
- Head error: 1ch linear -> log(ê_u + ε) (train in log-space)

---

## Phase 6b — Downstream SSM input pack (low-res, 8ch)

Compute per frame t at the SSM's low resolution:
1) ρ_pro_low(t)
2) ĉ_depth_low(t)
3) ĉ_covis_low(t)
4) ê_u_low(t) (normalize/clamp to [0,1])
5) r_warp_low(t) = ĉ_covis_low(t-1) * |ρ_pro_low(t) - warp(ρ_pro_low(t-1) -> t)|
6) Y_low(t)
7) gY_low(t) (luminance gradient magnitude)
8) f_flicker_low(t) = ĉ_covis_low(t) * min(1, |ρ_diff_prev_low| / ρdiff_scale)

Notes:
- r_warp uses poses + intrinsics; compute at low-res for speed.
- r_warp must ignore pixels that violate the t-1 -> t frustum/in-bounds check even if the z-buffer passes.
- Keep an unweighted r_warp_raw for debugging if needed.
- For no-pose evaluation (Stage 3 real-video), zero r_warp_low or mask it out to avoid inference-time crashes.
- Normalize e_u by a percentile or fixed scale, then clamp to [0,1].
- Lock u_scale at train time (e.g., 95th percentile of E_u) and reuse at inference.
- Set ρdiff_scale from a training percentile of |ρ_diff_prev_low|.

---

## Phase 7 — Training losses

Let all losses be masked by m_gt unless otherwise noted.

Depth confidence:
L_depth = BCE( ĉ_depth, c*_depth )  (soft target, masked by m_gt)
or
L_depth = Huber( ĉ_depth - c*_depth )  (masked by m_gt)
Notes:
- c*_depth is probability-like; BCE improves calibration near 0/1 compared to L1.
- L1 encourages median fitting; keep it only as a baseline if needed.

Covisibility:
L_covis = BCE( ĉ_covis, c*_covis )  (masked by m_gt)

Aux reprojection error:
L_eu = Huber( log(ê_u + ε) - log(E_u + ε) )  (masked by m_gt)

Edge-aware smoothness (confidence maps):
L_smooth = mean( |∇ĉ_depth| * exp(-α gY_t) )
         + mean( |∇ĉ_covis| * exp(-α gY_t) )
Suggested α: 10 (tune)
Notes:
- If α is too high, confidence can copy image texture edges (mask-like behavior on flat but textured regions).
- Monitor grad_norm of ĉ_depth during training; if it spikes with image texture, lower α or reduce λ_smooth.

Conservative prior regularization:
p0_depth = 0.5
L_prior = mean( m_gt * |ĉ_depth - p0_depth| )
Notes:
- To avoid over-flattening or suppressing legitimate high-confidence regions, anneal λ_prior -> 0 or apply only in early epochs.
  - If c_final mass is too low, reduce λ_prior/λ_smooth or loosen label strictness (δu_tol, covis_band_px).

Total:
L_total = L_depth
        + λ_covis L_covis
        + λ_eu L_eu
        + λ_smooth L_smooth
        + λ_prior L_prior

Suggested start:
- λ_covis=1.0, λ_eu=0.75, λ_smooth=0.05, λ_prior=0.05

---

## Phase 8 — Domain gap reduction (important)

Augment RGB before computing Y/gY/Y_diffs:
- compression artifacts (JPEG/H.264-like blockiness)
- exposure flicker / gain shifts
- blur, noise
- mild sharpening halos
Use temporally consistent augments across (t-1, t, t+1), with small per-frame exposure jitter.
Script: scripts/train_confidence_net.py (enable --augment)

---

## Phase 8b — Training strategy (Hypersim + TartanAir v2)

- Pretrain on Hypersim for clean indoor supervision, then mix/fine-tune with TartanAir v2 for domain gap reduction.
- Use a virtual baseline (e.g., 0.065 m) to keep sigma_rho / E_u numeric for monocular data.
- Keep dataset-specific splits (no scene/env leakage).
- Log grad_norm for confidence heads; watch for texture-copied confidence maps when tuning α and λ_smooth.

Optional future extension (stereo head):
- Add ĉ_stereo with texture + disparity regime targets.
- Train on a stereo dataset (TartanAir v2 left/right) with real baseline if available.
- Use per-dataset loss gating so stereo loss only applies where labels exist.

---

## Phase 9 — Evaluation

Depth + error:
- AUSE/sparsification on E_ρ and E_u
- calibration: reliability diagram / ECE-style metric for ĉ_depth

Covisibility head:
- accuracy vs c*_covis
- focus: disocclusions, thin structures, boundaries

Downstream VR proxy:
- c_final = ĉ_depth * ĉ_covis to gate warping vs no-warp
- measure hole/occlusion area and visible artifact proxy
- visualize overlays and per-frame histograms
Script: scripts/confidence/eval_confidence_net.py
Use --plot-dir for reliability diagrams + sparsification curves (requires matplotlib).
  - Use --c-final-sweep (or --c-final-sweep-steps) to pick a threshold by warp_fraction.
  - Optional: --c-final-target-warp selects the closest sweep threshold.
Notes:
- Use a held-out validation split for calibration and a separate test split for evaluation.
- AUSE/curves use a fixed-size reservoir (see --ause-max-pixels); streaming metrics (ECE/Brier/VR/hist) are exact.

---

## Phase 10 — Post-hoc calibration (free win)

Temperature scaling on a validation set:
- depth head logits -> calibrated ĉ_depth
- covis head logits -> calibrated ĉ_covis

Calibrate ê_u with a simple scale/bias fit.
Script: scripts/confidence/calibrate_confidence_net.py
Notes:
- For covisibility overconfidence, use --covis-calibration isotonic (monotonic post-hoc mapping).
- ê_u is calibrated in log space; keep eu_log_eps consistent between training, calibration, and eval.

---

## TODO checklist

Data
- [ ] Hypersim loader: RGB, GT depth, intrinsics, baseline, poses
- [ ] TartanAir v2 loader: RGB, GT depth, intrinsics, poses (baseline optional)
- [ ] Precompute Depth Pro depth/inv-depth
- [ ] Build valid GT masks m_gt
- [ ] Precompute covisibility masks m_covis_prev
- [ ] Enforce strict t-1 -> t frustum/in-bounds checks in covisibility + r_warp

Labels
- [ ] Calibrate sigma_rho from δu_tol, f, B
- [ ] Generate c*_depth, c*_covis, E_u targets

Model
- [ ] Implement feature stack (C_in=10 base)
- [ ] Implement ConfidenceNet (+ ê_u)
- [ ] Add CoordConv channels (x_norm, y_norm, r_norm) to address radial bias

Train/Eval
- [x] Train with augmentations
- [x] Temporal-consistent augmentations across 3-frame context
- [x] Evaluate AUSE + calibration + downstream VR proxy
- [x] Reliability + sparsification plots (matplotlib)
- [x] Temperature scaling calibration
- [x] Integrate runtime gating: c_final = ĉ_depth * ĉ_covis
- [ ] Track grad_norm of ĉ_depth and tune α/λ_smooth to avoid texture-copy artifacts

Future extension
- [ ] Add ĉ_stereo head + labels (requires stereo dataset)
