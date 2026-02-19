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
1) Predict relative 6-DoF camera pose $\hat{T}_{t-1\to t}$ for each frame pair.
2) Remove scale ambiguity by using Depth Pro inverse depth together with RGB.
3) Improve temporal stability by carrying state through a Mamba temporal core.
4) Provide robust fallback geometry ($\hat{r}_{\mathrm{warp}}$) when external poses are unavailable.
5) Predict a pose reliability scalar $\hat{q}_{\mathrm{pose}}$ to suppress damage from bad pose estimates.
6) Keep runtime efficient for streaming VR pipelines.
7) Learn a robust "soft PnP" solver that remains stable when depth/features are noisy or partially missing.

Constraints:
- Must run in streaming mode with low latency.
- Inputs are RGB + Depth Pro inverse depth + normalized coordinate channels.
- Outputs must align with the repository geometry contracts ($r_{\mathrm{temporal}}$, $\mathrm{valid}_{\mathrm{temporal}}$, $r_{\mathrm{warp,raw}}$, $r_{\mathrm{warp}}$).
- No GT leakage at inference time.

---

## 1. Notation

Per frame:
- $\mathrm{RGB}_t$: RGB image at time $t$
- $D_{\mathrm{pro},t}$: Depth Pro depth (meters)
- $\rho_{\mathrm{pro},t} = \dfrac{1}{D_{\mathrm{pro},t} + \varepsilon}$: inverse depth

Pose:
- $T_{wc,t}$: world-from-camera pose at frame $t$
- $T_{t-1\to t} = T_{wc,t}^{-1}T_{wc,t-1}$: relative transform
- $\xi = [t_x, t_y, t_z, r_x, r_y, r_z]$: translation + axis-angle rotation vector
- $\hat{q}_{\mathrm{pose}}(t) \in [0,1]$: predicted reliability of $\hat{T}_{t-1\to t}$
- $q^*_{\mathrm{pose}}(t) \in [0,1]$: teacher reliability target from reprojection quality

Warp disagreement:
- $\hat{\rho}_{t-1\to t} = \mathcal{W}(\rho_{t-1}; \hat{T}_{t-1\to t}, K)$
- $\hat{\rho}_{t+1\to t} = \mathcal{W}(\rho_{t+1}; \hat{T}_{t+1\to t}, K)$ (when $t+1$ is available)
- $\hat{r}_{\mathrm{warp,prev}} = \left|\rho_t - \hat{\rho}_{t-1\to t}\right|$ with visibility/frustum masking
- $\hat{r}_{\mathrm{warp,next}} = \left|\rho_t - \hat{\rho}_{t+1\to t}\right|$ with visibility/frustum masking
- $r_{\mathrm{prev,eff}} = \operatorname{where}(\mathrm{valid}_{\mathrm{prev}}=1,\hat{r}_{\mathrm{warp,prev}},r_{\mathrm{cap}})$
- $r_{\mathrm{next,eff}} = \operatorname{where}(\mathrm{valid}_{\mathrm{next}}=1,\hat{r}_{\mathrm{warp,next}},r_{\mathrm{cap}})$
- $r_{\mathrm{prev,maxeff}} = \operatorname{where}(\mathrm{valid}_{\mathrm{prev}}=1,\hat{r}_{\mathrm{warp,prev}},-r_{\mathrm{cap}})$
- $r_{\mathrm{next,maxeff}} = \operatorname{where}(\mathrm{valid}_{\mathrm{next}}=1,\hat{r}_{\mathrm{warp,next}},-r_{\mathrm{cap}})$
- $r_{\mathrm{temporal}} = \min(r_{\mathrm{prev,eff}},r_{\mathrm{next,eff}})$ (occlusion-robust; falls back to available side)
- $r_{\mathrm{temporal,max}} = \max(r_{\mathrm{prev,maxeff}},r_{\mathrm{next,maxeff}})$ (dynamic-sensitive; falls back to available side)
- $\mathrm{valid}_{\mathrm{temporal}} = \mathrm{valid}_{\mathrm{prev}} \lor \mathrm{valid}_{\mathrm{next}}$
- $r_{\mathrm{temporal}} = \operatorname{where}(\mathrm{valid}_{\mathrm{temporal}}=1,r_{\mathrm{temporal}},0)$ (numeric fill; consume with $\mathrm{valid}_{\mathrm{temporal}}$)
- $r_{\mathrm{temporal,max}} = \operatorname{where}(\mathrm{valid}_{\mathrm{temporal}}=1,r_{\mathrm{temporal,max}},0)$ (numeric fill; consume with $\mathrm{valid}_{\mathrm{temporal}}$)
- $q_{\mathrm{pose}} = \hat{q}_{\mathrm{pose}}$ (separate reliability channel; used for heuristics/masks, not a direct Refiner SSM input channel)
- $r_{\mathrm{cap}}$: finite disagreement cap used for invalid-direction sentinels (default $1.0$ in normalized residual units)

---

## 2. Architecture (RGB-D Mamba Pose)

Input tuple (required):
- $\mathrm{RGB}_{t-1}$: 3 channels
- $\rho_{\mathrm{pro},t-1}$: 1 channel (normalized)
- $\mathrm{RGB}_t$: 3 channels
- $\rho_{\mathrm{pro},t}$: 1 channel (normalized)
- $\mathrm{Coords}$: 2 channels (normalized pixel coordinates $u, v \in [-1,1]$)

Total inputs: 10 channels.

Why coordinates are required:
- Standard ConvNets are translation invariant.
- To distinguish camera rotation (near-uniform image shift) from camera translation (parallax-dependent shift), the model must know pixel position relative to the principal point.

Core design:
1) Spatial encoder: strided conv stack to compact global motion cues.
2) Temporal core: Mamba block over per-step features (stateful in streaming).
3) Pose head: linear projection to 6-DoF vector $\hat{\xi}_{t-1\to t}$.
4) Pose-quality head: scalar sigmoid output $\hat{q}_{\mathrm{pose}}$.

Design rationale (VR-focused):
- Treat pose as a learned regression task supervised by geometric consistency losses, i.e., a "soft PnP" engine.
- A hard PnP solver optimizes each frame pair independently and is often jitter-prone under noisy depth/feature matches.
- The Mamba state smooths estimates over time while preserving responsiveness, which is usually better for head-motion comfort.

Recommended output parameterization:
- translation in meters
- rotation as axis-angle ($\mathbb{R}^3$) or continuous 6D rotation representation.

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
$$
L_{\mathrm{pose,total}} = \lambda_{\mathrm{trans}}L_{\mathrm{trans}} + \lambda_{\mathrm{rot}}L_{\mathrm{rot}} + \lambda_{\mathrm{warp}}L_{\mathrm{warp}} + \lambda_{\mathrm{feat}}L_{\mathrm{feat,warp}} + \lambda_qL_q\ (+\ \lambda_{\mathrm{cycle}}L_{\mathrm{cycle}}\ \text{optional})\ (+\ \lambda_{\mathrm{photo}}L_{\mathrm{photo}}\ \text{optional})
$$

### 4.1 Translation regression
- $L_{\mathrm{trans}} = \operatorname{SmoothL1}(\hat{t}, t_{\mathrm{gt}})$

### 4.2 Rotation regression
- axis-angle mode: $L_{\mathrm{rot}} = \operatorname{SmoothL1}(\hat{r}, r_{\mathrm{gt}})$
- matrix/geodesic mode (optional): angle distance between $\hat{R}$ and $R_{\mathrm{gt}}$

### 4.3 Warp consistency (required)
- compute $\hat{r}_{\mathrm{warp,prev}}$ (and $\hat{r}_{\mathrm{warp,next}}$ when future context exists) from predicted pose(s) and Depth Pro inverse depth
- supervise against geometry teacher $r_{\mathrm{warp,teacher}}$ in log/robust space
- apply covisibility/validity masks during supervision
- static support mask for pose warping losses:
  - $m_{\mathrm{parallax}} = \mathbf{1}[\rho_{\mathrm{pro},t} > \rho_{\min}]$, with recommended $\rho_{\min} = 1/100\ \mathrm{m}^{-1}$ (exclude near-infinite depth / sky)
  - standard (confidence available):
    - derive geometry reliability from ConfidenceNet uncertainty outputs with the default risk form:
      - $r_u=\exp(-\hat{e}_{u,\mathrm{risk,norm}}/\tau)$
    - $m_{\mathrm{static,base}}$: static/high-confidence mask from geometry-confidence cues (high $r_u$, high covisibility, low dynamic likelihood, etc.)
    - $m_{\mathrm{static,high\_conf}} = m_{\mathrm{static,base}} \cdot m_{\mathrm{parallax}}$
  - bootstrap (confidence unavailable; required to break pose-confidence loop):
    - build a confidence-free mask, for example
      $m_{\mathrm{static,bootstrap}} = m_{\mathrm{parallax}}\cdot \mathbf{1}[|\Delta \rho_{\mathrm{pro}}| < \tau_{\mathrm{boot},\rho}] \cdot \mathbf{1}[|\Delta Y| < \tau_{\mathrm{boot},\mathrm{luma}}]$
    - use $m_{\mathrm{static,high\_conf}} = m_{\mathrm{static,bootstrap}}$ for the first inference pass
    - after ConfidenceNet is available, switch back to the standard mask
  - rationale: points near infinity carry rotation signal but almost no translation parallax; excluding them prevents translation hallucination from sky texture/noise.
- warp direction requirement: use backward warping (inverse compositional), not forward splatting.
- target-driven lookup (for each target pixel $p_t$):
  - $D_{t,\mathrm{sg}} = \operatorname{stopgrad}(D_{\mathrm{pro},t})$ (PyTorch: $D_{t,\mathrm{sg}} = D_{\mathrm{pro},t}.\mathrm{detach}()$)
  - $X_t = \Pi^{-1}(p_t, D_{t,\mathrm{sg}}, K)$
  - $p_{t-1} = \Pi(\hat{T}_{t-1\to t}^{-1}X_t, K)$
  - sample from frame $t-1$ using differentiable bilinear `grid_sample` at $p_{t-1}$
- objective form (depth space, backward warp):
  - $\hat{\rho}^{\mathrm{bw}}_{t-1\to t}(p_t) = \operatorname{grid\_sample}(\rho_{\mathrm{pro},t-1}, p_{t-1})$
  - residual: $e_{\rho}(x) = \left|\rho_{\mathrm{pro},t}(x) - \hat{\rho}^{\mathrm{bw}}_{t-1\to t}(x)\right|$
- add feature-metric pose supervision (first spatial encoder block, stride 4; backward warp):
  - $F_{t-1}, F_t = \operatorname{EncBlock1}([\mathrm{RGB}, \rho])$
  - $\hat{F}^{\mathrm{bw}}_{t-1\to t}(p_t) = \operatorname{grid\_sample}(F_{t-1}, p_{t-1})$
  - residual: $e_F(x) = \operatorname{mean}_c\!\left(\left|F_t(x,c) - \hat{F}^{\mathrm{bw}}_{t-1\to t}(x,c)\right|\right)$
- dynamic-outlier robustness requirement (critical for moving actors):
  - use a redescending robust kernel on warp residuals so high-error dynamic pixels stop driving global pose.
  - required robustification: Tukey biweight with robust residual normalization.
  - per batch (or per sequence chunk), compute robust scale:
    - $\sigma_{\rho} = \operatorname{median}(|e_{\rho} - \operatorname{median}(e_{\rho})|)/0.6745 + \varepsilon$ (MAD scale)
    - $\sigma_F = \operatorname{median}(|e_F - \operatorname{median}(e_F)|)/0.6745 + \varepsilon$
    - normalized residuals: $u_{\rho} = e_{\rho}/\sigma_{\rho}$, $u_F = e_F/\sigma_F$
  - Tukey loss (redescending):
    - $\rho_{\mathrm{tukey}}(u;c)=\frac{c^2}{6}\!\left(1-\left(1-(u/c)^2\right)^3\right)$ if $|u|\le c$, else $c^2/6$
    - gradient is exactly zero when $|u| > c$ (dynamic outliers stop pulling).
  - robust losses:
    - $L_{\mathrm{warp}} = \operatorname{mean}(m_{\mathrm{static,high\_conf}}\cdot \rho_{\mathrm{tukey}}(u_{\rho}; c_{\rho}))$
    - $L_{\mathrm{feat,warp}} = \operatorname{mean}(m_{\mathrm{static,high\_conf}}\cdot \rho_{\mathrm{tukey}}(u_F; c_F))$
  - defaults:
    - $c_{\rho} = c_F = 4.685$ for high statistical efficiency on near-Gaussian inliers
    - optional aggressive mode for dynamic-heavy scenes: $c = 3.0$
  - effect: prevents MambaPose from "chasing" local dynamic motion by incorrectly changing global camera pose.
- optimization hygiene requirement:
  - explicitly stop gradients through $D_{\mathrm{pro},t}$ before warp-coordinate construction for both $L_{\mathrm{warp}}$ and $L_{\mathrm{feat,warp}}$.
  - goal: force optimization pressure onto pose prediction ($\hat{T}$) rather than adapting depth pathways to satisfy pose residuals.
- use both depth-space and feature-space warp terms during self-supervised phases (no GT poses):
  - depth anchors metric geometry
  - feature warping locks texture motion and reduces surface sliding artifacts

### 4.4 Photometric reprojection (optional)
- SSIM/L1 blend between `I_t` and warped `I_{t-1}`
- use as auxiliary consistency signal, not the only supervisory term

### 4.5 Pose-quality supervision (required for robust fallback)
- build teacher pose reprojection error on static/high-confidence pixels:
  - $E_{u,\mathrm{pose}}(x)$: pixel reprojection error from predicted pose vs GT pose
- define scalar teacher target:
  - $q^*_{\mathrm{pose}} = \exp\!\left(-\operatorname{median}(E_{u,\mathrm{pose}}(x))/q_{\mathrm{scale}}\right)$
- supervise:
  - $L_q = \operatorname{BCE}(\hat{q}_{\mathrm{pose}}, q^*_{\mathrm{pose}})$ (or SmoothL1)

### 4.6 Optional cycle consistency
If both directions are predicted:
- $\hat{T}_{t-1\to t}$ and $\hat{T}_{t\to t-1}$
- enforce near-identity composition:
  - $L_{\mathrm{cycle}} = \lVert \log\mathrm{SE3}(\hat{T}_{t-1\to t}\hat{T}_{t\to t-1})\rVert$

---

## 5. Inference and integration contracts

At runtime per center frame $t$:
1) run MambaPose bootstrap for adjacent pairs (prev direction always; next direction when available) using $m_{\mathrm{static,bootstrap}}$ (no confidence dependency).
2) convert $\hat{\xi}$ to raw transforms $\hat{T}_{\mathrm{raw},t-1\to t}$ and optional $\hat{T}_{\mathrm{raw},t+1\to t}$.
3) run translation-scale alignment against Depth Pro geometry (see `refiner_ssm.md` Section 4.1b) to get $\hat{T}_{\mathrm{aligned}}$.
4) compute $\hat{r}_{\mathrm{warp,prev}}$ and optional $\hat{r}_{\mathrm{warp,next}}$ from inverse-depth warps with $\hat{T}_{\mathrm{aligned}}$ and emit their per-direction validity masks ($\mathrm{valid}_{\mathrm{prev}}$, $\mathrm{valid}_{\mathrm{next}}$).
5) combine with finite-cap validity masking to produce the Min/Max set:
   - $r_{\mathrm{temporal}} = \min(r_{\mathrm{prev,eff}}, r_{\mathrm{next,eff}})$
   - $r_{\mathrm{prev,maxeff}} = \operatorname{where}(\mathrm{valid}_{\mathrm{prev}}=1, r_{\mathrm{prev,raw}}, -r_{\mathrm{cap}})$
   - $r_{\mathrm{next,maxeff}} = \operatorname{where}(\mathrm{valid}_{\mathrm{next}}=1, r_{\mathrm{next,raw}}, -r_{\mathrm{cap}})$
   - $r_{\mathrm{temporal,max}} = \max(r_{\mathrm{prev,maxeff}}, r_{\mathrm{next,maxeff}})$
   - $\mathrm{valid}_{\mathrm{temporal}} = \mathrm{valid}_{\mathrm{prev}} \lor \mathrm{valid}_{\mathrm{next}}$
   - finite-tensor contract:
     - $r_{\mathrm{temporal}}=\operatorname{where}(\mathrm{valid}_{\mathrm{temporal}}=1,r_{\mathrm{temporal}},0)$
     - $r_{\mathrm{temporal,max}}=\operatorname{where}(\mathrm{valid}_{\mathrm{temporal}}=1,r_{\mathrm{temporal,max}},0)$
   - emit $\mathrm{valid}_{\mathrm{temporal}}$ explicitly.
6) emit reliability $q_{\mathrm{pose}} = \hat{q}_{\mathrm{pose}}$.
7) emit artifacts (standardized naming):
   - `<prefix>_pose_rel_<frame>.npy` (the aligned transform)
   - `<prefix>_q_pose_<frame>.npy`
   - `<prefix>_r_warp_hat_prev_<frame>.npy`
   - `<prefix>_r_warp_hat_next_<frame>.npy`
   - `<prefix>_r_temporal_<frame>.npy` (min channel)
   - `<prefix>_r_temporal_max_<frame>.npy` (max channel)
   - `<prefix>_warp_valid_prev_<frame>.npy`
   - `<prefix>_warp_valid_next_<frame>.npy`
   - `<prefix>_warp_valid_temporal_<frame>.npy`
8) optional refinement pass: once ConfidenceNet predictions are available, rerun steps 1-7 with risk-based static masks using $\hat{e}_{u,\mathrm{risk,norm}}$.

SSM integration:
- if external poses are available: use geometry-derived $r_{\mathrm{temporal}}$ (min) and $r_{\mathrm{temporal,max}}$ (max).
- else: use fallback pair from MambaPose:
  - $r_{\mathrm{temporal}}$ (min) and $r_{\mathrm{temporal,max}}$ (max) computed from $\hat{r}_{\mathrm{warp},\{\mathrm{prev,next}\}}$ with finite-cap min/max masking ($r_{\mathrm{cap}}$ and $-r_{\mathrm{cap}}$ sentinels)
  - $\mathrm{valid}_{\mathrm{prev}}$ and $\mathrm{valid}_{\mathrm{next}}$ as the direction-validity channels required by the Refiner
  - $\mathrm{valid}_{\mathrm{temporal}}$ as an explicit convenience channel (derivable as $\mathrm{valid}_{\mathrm{prev}} \lor \mathrm{valid}_{\mathrm{next}}$)
  - $q_{\mathrm{pose}} = \hat{q}_{\mathrm{pose}}$ (optional; use for heuristics/masks, not direct SSM input)
- when consuming ConfidenceNet uncertainty for pose/refiner masking, prefer quantile risk $\hat{e}_{u,\mathrm{risk,norm}}$ over mean error; it is conservative under high uncertainty and avoids "uncertain but low-median" failures.
- keep the SSM interface stable: always provide $\{r_{\mathrm{temporal}}, r_{\mathrm{temporal,max}}, \mathrm{valid}_{\mathrm{prev}}, \mathrm{valid}_{\mathrm{next}}\}$ to the Refiner (see `confidence.md` Phase 6b and `refiner_ssm.md` Section 4.1).

ConfidenceNet MC-feature integration:
- In addition to producing $\hat{r}_{\mathrm{warp}}$ for the SSM refiner, $\hat{T}_{t-1\to t}$ can be used to build
  motion-compensated residual feature maps for ConfidenceNet when external poses are unavailable.
- required ordering for loop break: MambaPose bootstrap $\to$ scale alignment $\to$ MC feature generation $\to$ ConfidenceNet.

---

## 6. Implementation notes

- Input normalization (critical):
  - RGB: $[0,1]$
  - Coords: $[-1,1]$
  - Inverse depth $\rho$: must be normalized; raw $\rho$ can span very wide ranges (e.g., $0.1$ to $100+$).
  - Valid forms:
    - $\rho_{\mathrm{norm}} = \tanh(\rho_{\mathrm{pro}}/\mathrm{scale})$
    - $\rho_{\mathrm{norm}} = \rho_{\mathrm{pro}}/\mathrm{max\_expected}$
  - Recommended input form:
    - $\rho_{\mathrm{norm}} = \operatorname{clamp}(\rho_{\mathrm{pro}}, 0, 10.0)/10.0$
- Pose output scaling:
  - Translation targets are often small (e.g., $0.05\ \mathrm{m}$), while networks optimize more stably around $O(1)$ targets.
  - Scale translation targets during training (e.g., $\times 10$ or $\times 100$), then descale at inference.
- Keep pose branch independent from per-pixel confidence heads.
- Maintain strict artifact schema in `confidence/pred/` for SSM ingestion.

---

## 7. Evaluation

Pose metrics:
- translation MAE / RMSE
- rotation MAE / geodesic error

Geometry metrics:
- agreement between $\hat{r}_{\mathrm{warp}}$ and $r_{\mathrm{warp,teacher}}$
- temporal stability impact in downstream SSM metrics

Behavior checks:
- jitter over long trajectories
- robustness to thin structures, occlusions, motion blur, exposure flicker

Evaluation checklist:
- [x] Verify $\hat{r}_{\mathrm{warp}}$ (predicted) correlates with $r_{\mathrm{warp}}$ (true) on static scenes.
- [ ] Verify $\hat{r}_{\mathrm{warp}}$ spikes on dynamic objects. (The Refiner relies on high $\hat{r}_{\mathrm{warp}}$ on moving people/objects to trigger $m_{\mathrm{dyn}}$; if MambaPose hallucinates motion that minimizes error on dynamic actors, the Refiner will fail to mask them.)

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
- [ ] Add pose-quality head + supervision ($\hat{q}_{\mathrm{pose}}$, $L_q$)
- [ ] Add optional cycle-consistency loss ($L_{\mathrm{cycle}}$)

Pipeline
- [x] Add dedicated PoseSSM manifest builder + schema
- [x] Emit `pose_rel` and `r_warp_hat` in pose_ssm precompute outputs
- [ ] Emit `q_pose` artifact in pose_ssm precompute outputs
- [x] Migrate SSM fallback contract from `r_warp_proxy` to `r_warp_hat`
- [ ] Update fallback contract to emit $r_{\mathrm{temporal}}$ (min), $r_{\mathrm{temporal,max}}$ (max), $\mathrm{valid}_{\mathrm{temporal}}$, and $q_{\mathrm{pose}}$
- [x] Add strict checks for missing `pose_rel`/`r_warp_hat` artifacts in precompute validation

Evaluation
- [x] Add pose-specific evaluation script/report
- [x] Add long-sequence jitter benchmark for pose branch
- [x] Add regression tests for pose artifact schema and shape contracts
