# pose_ssm.md — MambaPose (RGB-D Visual Odometry for Geometry Grounding)

A lightweight, stateful RGB-D pose estimator that predicts relative camera motion and provides
geometry-grounded temporal disagreement to the depth refinement pipeline.

This is a separate module from ConfidenceNet and the SSM Refiner:
- ConfidenceNet: per-pixel reliability and error prediction
- MambaPose: global camera trajectory estimation
- SSM Refiner: dense residual depth correction

It is not a different refiner type; it is the geometry engine that conditions the same refiner.

---

## 0. Goals and constraints

Goals:
1) Predict relative 6-DoF camera pose `T̂_{t-1→t}` for each frame pair.
2) Remove scale ambiguity by using Depth Pro inverse depth together with RGB.
3) Improve temporal stability by carrying state through a Mamba temporal core.
4) Provide robust fallback geometry (`r_warp_hat`) when external poses are unavailable.
5) Predict a pose reliability scalar `q̂_pose` to suppress damage from bad pose estimates.
6) Keep runtime efficient for streaming VR pipelines.
7) Learn a robust "soft PnP" solver that remains stable when depth/features are noisy or partially missing.

Constraints:
- Must run in streaming mode with low latency.
- Inputs are RGB + Depth Pro inverse depth + normalized coordinate channels.
- Outputs must align with the repository geometry contracts (`r_temporal`, `valid_temporal`, `r_warp_raw`, `r_warp`).
- No GT leakage at inference time.

---

## 1. Notation

Per frame:
- `RGB_t`: RGB image at time `t`
- `D_pro_t`: Depth Pro depth (meters)
- `ρ_pro_t = 1 / (D_pro_t + ε)`: inverse depth

Pose:
- `T_{wc,t}`: world-from-camera pose at frame `t`
- `T_{t-1→t} = inv(T_{wc,t}) @ T_{wc,t-1}`: relative transform
- `ξ = [tx, ty, tz, rx, ry, rz]`: translation + axis-angle rotation vector
- `q̂_pose(t) in [0,1]`: predicted reliability of `T̂_{t-1→t}`
- `q_pose_star(t) in [0,1]`: teacher reliability target from reprojection quality

Warp disagreement:
- `ρ̂_{t-1→t} = W(ρ_{t-1}; T̂_{t-1→t}, K)`
- `ρ̂_{t+1→t} = W(ρ_{t+1}; T̂_{t+1→t}, K)` (when `t+1` is available)
- `r_warp_hat_prev = |ρ_t - ρ̂_{t-1→t}|` with visibility/frustum masking
- `r_warp_hat_next = |ρ_t - ρ̂_{t+1→t}|` with visibility/frustum masking
- `r_prev_eff = where(valid_prev==1, r_warp_hat_prev, +inf)`
- `r_next_eff = where(valid_next==1, r_warp_hat_next, +inf)`
- `r_temporal = min(r_prev_eff, r_next_eff)` (occlusion-robust; falls back to available side)
- `r_temporal_max = max(r_prev_eff, r_next_eff)` (dynamic-sensitive; falls back to available side)
- `valid_temporal = 1[r_temporal < +inf]`
- `r_temporal = where(valid_temporal==1, r_temporal, 0)` (numeric fill; consume with `valid_temporal`)
- `q_pose = q̂_pose` (separate reliability channel; used for heuristics/masks, not a direct Refiner SSM input channel)

---

## 2. Architecture (RGB-D Mamba Pose)

Input tuple (required):
- `RGB_{t-1}`: 3 channels
- `ρ_pro_{t-1}`: 1 channel (normalized)
- `RGB_t`: 3 channels
- `ρ_pro_t`: 1 channel (normalized)
- `Coords`: 2 channels (normalized pixel coordinates `u, v` in `[-1,1]`)

Total inputs: 10 channels.

Why coordinates are required:
- Standard ConvNets are translation invariant.
- To distinguish camera rotation (near-uniform image shift) from camera translation (parallax-dependent shift), the model must know pixel position relative to the principal point.

Core design:
1) Spatial encoder: strided conv stack to compact global motion cues.
2) Temporal core: Mamba block over per-step features (stateful in streaming).
3) Pose head: linear projection to 6-DoF vector `ξ̂_{t-1→t}`.
4) Pose-quality head: scalar sigmoid output `q̂_pose`.

Design rationale (VR-focused):
- Treat pose as a learned regression task supervised by geometric consistency losses, i.e., a "soft PnP" engine.
- A hard PnP solver optimizes each frame pair independently and is often jitter-prone under noisy depth/feature matches.
- The Mamba state smooths estimates over time while preserving responsiveness, which is usually better for head-motion comfort.

Recommended output parameterization:
- translation in meters
- rotation as axis-angle (`R^3`) or continuous 6D rotation representation.

---

## 3. Data strategy (TartanAir v2)

Supervision source:
- TartanAir v2 `poses.npy` and `K.npy`
- Depth Pro inverse depth from precompute pipeline

Precompute and training setup:
- derive relative pose targets from consecutive absolute poses
- train on short-to-medium clips first, then longer clips for state stabilization
- keep RGB and depth augmentations temporally consistent across the clip

Augmentation guidance:
- RGB: blur/noise/exposure/compression shifts
- Feature encoder hardening (required for sim-to-real):
  - apply aggressive photometric degradation to the RGB stream feeding the MambaPose spatial encoder (`EncBlock1+`):
    - random Gaussian blur (focus/motion softness proxy)
    - ISO-like sensor noise
    - JPEG compression artifacts
  - keep this degradation independent from geometric supervision wiring; the goal is to force the encoder to track structure under degraded appearance, not perfect simulator texture.
- inverse depth: mild noise/scale jitter to simulate Depth Pro instability
- crop/resize requires intrinsics update for geometric losses

---

## 4. Losses

Total:
`L_pose_total = λ_trans L_trans + λ_rot L_rot + λ_warp L_warp + λ_feat L_feat_warp + λ_q L_q (+ λ_cycle L_cycle optional) (+ λ_photo L_photo optional)`

### 4.1 Translation regression
- `L_trans = SmoothL1(t̂, t_gt)`

### 4.2 Rotation regression
- axis-angle mode: `L_rot = SmoothL1(r̂, r_gt)`
- matrix/geodesic mode (optional): angle distance between `R̂` and `R_gt`

### 4.3 Warp consistency (required)
- compute `r_warp_hat_prev` (and `r_warp_hat_next` when future context exists) from predicted pose(s) and Depth Pro inverse depth
- supervise against geometry teacher `r_warp_teacher` in log/robust space
- apply covisibility/validity masks during supervision
- static support mask for pose warping losses:
  - `m_parallax = 1[ρ_pro_t > ρ_min]`, with recommended `ρ_min = 1 / 100 m^-1` (exclude near-infinite depth / sky)
  - standard (confidence available):
    - `m_static_base`: static/high-confidence mask from geometry-confidence cues (depth quality, covisibility, low dynamic likelihood, etc.)
    - `m_static_high_conf = m_static_base · m_parallax`
  - bootstrap (confidence unavailable; required to break pose-confidence loop):
    - build a confidence-free mask, for example
      `m_static_bootstrap = m_parallax · 1[|Δρ_pro| < τ_boot_rho] · 1[|ΔY| < τ_boot_luma]`
    - use `m_static_high_conf = m_static_bootstrap` for the first inference pass
    - after ConfidenceNet is available, switch back to the standard mask
  - rationale: points near infinity carry rotation signal but almost no translation parallax; excluding them prevents translation hallucination from sky texture/noise.
- warp direction requirement: use backward warping (inverse compositional), not forward splatting.
- target-driven lookup (for each target pixel `p_t`):
  - `D_t_sg = stopgrad(D_pro_t)` (PyTorch: `D_t_sg = D_pro_t.detach()`)
  - `X_t = Π^{-1}(p_t, D_t_sg, K)`
  - `p_{t-1} = Π(T̂_{t-1→t}^{-1} X_t, K)`
  - sample from frame `t-1` using differentiable bilinear `grid_sample` at `p_{t-1}`
- objective form (depth space, backward warp):
  - `ρ̂_{t-1→t}^{bw}(p_t) = grid_sample(ρ_pro_{t-1}, p_{t-1})`
  - residual: `e_ρ(x) = |ρ_pro_t(x) - ρ̂_{t-1→t}^{bw}(x)|`
- add feature-metric pose supervision (first spatial encoder block, stride 4; backward warp):
  - `F_{t-1}, F_t = EncBlock1([RGB, ρ])`
  - `F̂_{t-1→t}^{bw}(p_t) = grid_sample(F_{t-1}, p_{t-1})`
  - residual: `e_F(x) = mean_c(|F_t(x,c) - F̂_{t-1→t}^{bw}(x,c)|)`
- dynamic-outlier robustness requirement (critical for moving actors):
  - use a redescending robust kernel on warp residuals so high-error dynamic pixels stop driving global pose.
  - required robustification: Tukey biweight with robust residual normalization.
  - per batch (or per sequence chunk), compute robust scale:
    - `sigma_ρ = median(|e_ρ - median(e_ρ)|) / 0.6745 + eps` (MAD scale)
    - `sigma_F = median(|e_F - median(e_F)|) / 0.6745 + eps`
    - normalized residuals: `u_ρ = e_ρ / sigma_ρ`, `u_F = e_F / sigma_F`
  - Tukey loss (redescending):
    - `rho_tukey(u;c) = (c^2/6) * (1 - (1 - (u/c)^2)^3)` if `|u| <= c`, else `c^2/6`
    - gradient is exactly zero when `|u| > c` (dynamic outliers stop pulling).
  - robust losses:
    - `L_warp = mean( m_static_high_conf * rho_tukey(u_ρ; c_ρ) )`
    - `L_feat_warp = mean( m_static_high_conf * rho_tukey(u_F; c_F) )`
  - defaults:
    - `c_ρ = c_F = 4.685` for high statistical efficiency on near-Gaussian inliers
    - optional aggressive mode for dynamic-heavy scenes: `c = 3.0`
  - effect: prevents MambaPose from "chasing" local dynamic motion by incorrectly changing global camera pose.
- optimization hygiene requirement:
  - explicitly stop gradients through `D_pro_t` before warp-coordinate construction for both `L_warp` and `L_feat_warp`.
  - goal: force optimization pressure onto pose prediction (`T̂`) rather than adapting depth pathways to satisfy pose residuals.
- use both depth-space and feature-space warp terms during self-supervised phases (no GT poses):
  - depth anchors metric geometry
  - feature warping locks texture motion and reduces surface sliding artifacts

### 4.4 Photometric reprojection (optional)
- SSIM/L1 blend between `I_t` and warped `I_{t-1}`
- use as auxiliary consistency signal, not the only supervisory term

### 4.5 Pose-quality supervision (required for robust fallback)
- build teacher pose reprojection error on static/high-confidence pixels:
  - `E_u_pose(x)`: pixel reprojection error from predicted pose vs GT pose
- define scalar teacher target:
  - `q_pose_star = exp(-median(E_u_pose(x)) / q_scale)`
- supervise:
  - `L_q = BCE(q̂_pose, q_pose_star)` (or SmoothL1)

### 4.6 Optional cycle consistency
If both directions are predicted:
- `T_hat_{t-1→t}` and `T_hat_{t→t-1}`
- enforce near-identity composition:
  - `L_cycle = norm(logSE3(T_hat_{t-1→t} * T_hat_{t→t-1}))`

---

## 5. Inference and integration contracts

At runtime per center frame `t`:
1) run MambaPose bootstrap for adjacent pairs (prev direction always; next direction when available) using `m_static_bootstrap` (no confidence dependency).
2) convert `ξ̂` to raw transforms `T̂_raw_{t-1→t}` and optional `T̂_raw_{t+1→t}`.
3) run translation-scale alignment against Depth Pro geometry (see `refiner_ssm.md` Section 4.1b) to get `T̂_aligned`.
4) compute `r_warp_hat_prev` and optional `r_warp_hat_next` from inverse-depth warps with `T̂_aligned` and emit their per-direction validity masks (`valid_prev`, `valid_next`).
5) combine with validity +inf masking to produce the Min/Max set:
   - `r_temporal = min(r_prev_eff, r_next_eff)`
   - `r_temporal_max = max(r_prev_eff, r_next_eff)`
   - boundary fallback: if only one side exists, min and max both reduce to that side.
   - emit `valid_temporal` explicitly.
6) emit reliability `q_pose = q̂_pose`.
7) emit artifacts (standardized naming):
   - `<prefix>_pose_rel_<frame>.npy` (the aligned transform)
   - `<prefix>_q_pose_<frame>.npy`
   - `<prefix>_r_warp_hat_prev_<frame>.npy`
   - `<prefix>_r_warp_hat_next_<frame>.npy`
   - `<prefix>_r_temporal_<frame>.npy` (min channel)
   - `<prefix>_r_temporal_max_<frame>.npy` (max channel)
   - `<prefix>_valid_prev_<frame>.npy`
   - `<prefix>_valid_next_<frame>.npy`
   - `<prefix>_valid_temporal_<frame>.npy`
8) optional refinement pass: once ConfidenceNet predictions are available, rerun steps 1-7 with confidence-based static masks.

SSM integration:
- if external poses are available: use geometry-derived `r_temporal` (min) and `r_temporal_max` (max).
- else: use fallback pair from MambaPose:
  - `r_temporal` (min) and `r_temporal_max` (max) computed from `r_warp_hat_{prev,next}` with validity-aware +inf masking
  - `valid_prev` and `valid_next` as the direction-validity channels required by the Refiner
  - `valid_temporal` as an explicit convenience channel (optional, derivable as `valid_prev OR valid_next`)
  - `q_pose = q̂_pose` (optional; use for heuristics/masks, not direct SSM input)
- keep the SSM interface stable: always provide `{r_temporal, r_temporal_max, valid_prev, valid_next}` to the Refiner (see `confidence.md` Phase 6b and `refiner_ssm.md` Section 4.1).

ConfidenceNet MC-feature integration:
- In addition to producing `r_warp_hat` for the SSM refiner, `T̂_{t-1→t}` can be used to build
  motion-compensated residual feature maps for ConfidenceNet when external poses are unavailable.
- required ordering for loop break: `MambaPose bootstrap -> scale alignment -> MC feature generation -> ConfidenceNet`.

---

## 6. Implementation notes

- Input normalization (critical):
  - RGB: `[0,1]`
  - Coords: `[-1,1]`
  - Inverse depth `ρ`: must be normalized; raw `ρ` can span very wide ranges (e.g., `0.1` to `100+`).
  - Valid forms:
    - `ρ_norm = tanh(ρ_pro / scale)`
    - `ρ_norm = ρ_pro / max_expected`
  - Recommended input form:
    - `ρ_norm = clamp(ρ_pro, 0, 10.0) / 10.0`
- Pose output scaling:
  - Translation targets are often small (e.g., `0.05 m`), while networks optimize more stably around `O(1)` targets.
  - Scale translation targets during training (e.g., `×10` or `×100`), then descale at inference.
- Keep pose branch independent from per-pixel confidence heads.
- Maintain strict artifact schema in `confidence/pred/` for SSM ingestion.

---

## 7. Evaluation

Pose metrics:
- translation MAE / RMSE
- rotation MAE / geodesic error

Geometry metrics:
- agreement between `r_warp_hat` and `r_warp_teacher`
- temporal stability impact in downstream SSM metrics

Behavior checks:
- jitter over long trajectories
- robustness to thin structures, occlusions, motion blur, exposure flicker

Evaluation checklist:
- [x] Verify `r_warp_hat` (predicted) correlates with `r_warp` (true) on static scenes.
- [ ] Verify `r_warp_hat` spikes on dynamic objects. (The Refiner relies on high `r_warp_hat` on moving people/objects to trigger `m_dyn`; if MambaPose hallucinates motion that minimizes error on dynamic actors, the Refiner will fail to mask them.)

---

## TODO checklist

Data
- [x] Add/validate `poses.npy` + `K.npy` requirements in pose-training manifests
- [x] Precompute/verify Depth Pro inverse depth coverage for pose branch
- [x] Add relative-pose target utility in dataset path

Model
- [x] Implement `MambaRGBDPose` (RGB + inverse depth + required normalized coordinates)
- [x] Split pose ownership into standalone `src/pose_ssm` module
- [ ] Add explicit streaming state API for long-run pose inference if needed

Losses
- [x] Add supervised translation + rotation losses in PoseSSM training
- [x] Add explicit warp-consistency loss term in PoseSSM training loop
- [x] Add optional photometric reprojection auxiliary term
- [ ] Add pose-quality head + supervision (`q̂_pose`, `L_q`)
- [ ] Add optional cycle-consistency loss (`L_cycle`)

Pipeline
- [x] Add dedicated PoseSSM manifest builder + schema
- [x] Emit `pose_rel` and `r_warp_hat` in pose_ssm precompute outputs
- [ ] Emit `q_pose` artifact in pose_ssm precompute outputs
- [x] Migrate SSM fallback contract from `r_warp_proxy` to `r_warp_hat`
- [ ] Update fallback contract to emit `r_temporal` (min), `r_temporal_max` (max), `valid_temporal`, and `q_pose`
- [x] Add strict checks for missing `pose_rel`/`r_warp_hat` artifacts in precompute validation

Evaluation
- [x] Add pose-specific evaluation script/report
- [x] Add long-sequence jitter benchmark for pose branch
- [x] Add regression tests for pose artifact schema and shape contracts
