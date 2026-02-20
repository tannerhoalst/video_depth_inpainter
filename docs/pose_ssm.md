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
5) Predict calibrated pose uncertainty so downstream can derive a reliability weight with explicit semantics.
6) Keep runtime efficient for streaming VR pipelines.
7) Learn a robust "soft PnP" solver that remains stable when depth/features are noisy or partially missing.

Constraints:
- Must run in streaming mode with low latency.
- Inputs are RGB + Depth Pro inverse depth + normalized coordinate channels.
- Outputs must align with the repository geometry contracts ($r_{\mathrm{temporal}}$, $\mathrm{valid}_{\mathrm{temporal}}$, $r_{\mathrm{warp,raw}}$, $r_{\mathrm{warp}}$, $w_{\mathrm{pose}}$).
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
- $y_{\mathrm{pose}}(t)=\log(E_{\mathrm{pose}}(t)+\varepsilon_{\mathrm{pose}})$: pose-quality target in log-error space
- $\hat{\mu}_{\mathrm{pose}}(t),\hat{v}_{\mathrm{pose}}(t)$: predicted Student-$t$ parameters for $y_{\mathrm{pose}}$, where $v_{\mathrm{pose}}=\log(\sigma_{\mathrm{pose}}^2)$
- $\hat{\sigma}_{\mathrm{pose}}(t)=\exp\!\left(0.5\cdot\operatorname{clamp}\!\big(\hat{v}_{\mathrm{pose}}, v_{\mathrm{pose,min}}, v_{\mathrm{pose,max}}\big)\right)$
- $\hat{e}_{\mathrm{pose,risk}}^{(q)}(t)=\max\!\left(\exp\!\big(\hat{\mu}_{\mathrm{pose}}+t_\nu^{-1}(q)\hat{\sigma}_{\mathrm{pose}}\big)-\varepsilon_{\mathrm{pose}},0\right)$
- $w_{\mathrm{pose}}(t)=\exp(-\hat{e}_{\mathrm{pose,risk}}^{(q)}/\tau_{\mathrm{pose}})$: reliability weight used by ConfidenceNet/Refiner

Warp disagreement:
- $\hat{\rho}_{t-1\to t} = \mathcal{W}(\rho_{t-1}; \hat{T}_{t-1\to t}, K)$
- $\hat{\rho}_{t+1\to t} = \mathcal{W}(\rho_{t+1}; \hat{T}_{t+1\to t}, K)$ (when $t+1$ is available)
- $\hat{r}_{\mathrm{warp,prev}} = \left|\rho_t - \hat{\rho}_{t-1\to t}\right|$ with visibility/frustum masking
- $\hat{r}_{\mathrm{warp,next}} = \left|\rho_t - \hat{\rho}_{t+1\to t}\right|$ with visibility/frustum masking
- $\mathrm{valid}_{\mathrm{prev}},\mathrm{valid}_{\mathrm{next}} \in \{0,1\}$: directional validity masks (in-bounds + positive depth + visibility checks)
- $r_{\mathrm{prev,clip}}=\min(\hat{r}_{\mathrm{warp,prev}},r_{\max})$
- $r_{\mathrm{next,clip}}=\min(\hat{r}_{\mathrm{warp,next}},r_{\max})$
- $r_{\mathrm{temporal}}=\mathrm{masked\_min}(\{r_{\mathrm{prev,clip}},r_{\mathrm{next,clip}}\},\{\mathrm{valid}_{\mathrm{prev}},\mathrm{valid}_{\mathrm{next}}\},\mathrm{fill}=0)$ (occlusion-robust)
- $r_{\mathrm{temporal,max}}=\mathrm{masked\_max}(\{r_{\mathrm{prev,clip}},r_{\mathrm{next,clip}}\},\{\mathrm{valid}_{\mathrm{prev}},\mathrm{valid}_{\mathrm{next}}\},\mathrm{fill}=0)$ (dynamic-sensitive)
- $\mathrm{valid}_{\mathrm{temporal}} = \mathrm{valid}_{\mathrm{prev}} \lor \mathrm{valid}_{\mathrm{next}}$
- $r_{\mathrm{temporal}} = \operatorname{where}(\mathrm{valid}_{\mathrm{temporal}}=1,r_{\mathrm{temporal}},0)$ (numeric fill after masked reduction)
- $r_{\mathrm{temporal,max}} = \operatorname{where}(\mathrm{valid}_{\mathrm{temporal}}=1,r_{\mathrm{temporal,max}},0)$
- $r_{\max}$: finite disagreement clip max before masked reductions (default $1.0$ in normalized residual units)
- masked-reduction consumption contract:
  - `fill=0` is a finite sentinel, not a semantic zero-error observation.
  - any consumer must include validity masks before pooling/mixing reduced residual tensors.
  - when exporting or consuming downsampled residual maps, use validity-weighted pooling:
    $$
    x_{\mathrm{low}}=\frac{\operatorname{avgpool}(m\cdot x)}{\operatorname{avgpool}(m)+\varepsilon_{\mathrm{red}}},\qquad
    m_{\mathrm{low}}=\mathbf{1}[\operatorname{maxpool}(m)>0]
    $$
    where $m$ is the paired validity mask. Never average-pool masked-reduction outputs directly.
  - mandatory channels: $r_{\mathrm{temporal}}$, $r_{\mathrm{temporal,max}}$, and any clipped disagreement/error map later thresholded for dynamic/static masks.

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
4) Pose-uncertainty head: scalar $\hat{\mu}_{\mathrm{pose}}$ and $\hat{v}_{\mathrm{pose}}=\log(\sigma_{\mathrm{pose}}^2)$ with
   $\hat{\sigma}_{\mathrm{pose}}=\exp\!\left(0.5\cdot\operatorname{clamp}(\hat{v}_{\mathrm{pose}},v_{\mathrm{pose,min}},v_{\mathrm{pose,max}})\right)$.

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
L_{\mathrm{pose,total}} = \lambda_{\mathrm{trans}}L_{\mathrm{trans}} + \lambda_{\mathrm{rot}}L_{\mathrm{rot}} + \lambda_{\mathrm{warp}}L_{\mathrm{warp}} + \lambda_{\mathrm{feat}}L_{\mathrm{feat,warp}} + \lambda_{\mathrm{pose,nll}}L_{\mathrm{pose,nll}}\ (+\ \lambda_{\mathrm{cycle}}L_{\mathrm{cycle}}\ \text{optional})\ (+\ \lambda_{\mathrm{photo}}L_{\mathrm{photo}}\ \text{optional})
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
    - build a confidence-free but epipolar-aware mask:
      - $u_{\mathrm{flow,raw}}$: reprojection flow magnitude induced by $T_{\mathrm{raw}}$ at each pixel
      - $\mathrm{valid}_{\mathrm{flow,raw}}$: in-bounds + positive-depth validity for the same reprojection
      - $d_{\mathrm{epi}}$: distance from pixel to the epipole / focus-of-expansion of $T_{\mathrm{raw}}$
      - $m_{\mathrm{flow,epi}} = \mathbf{1}[\mathrm{valid}_{\mathrm{flow,raw}}=1]\cdot \mathbf{1}[u_{\mathrm{flow,raw}} > \tau_{\mathrm{flow,min}}]\cdot \mathbf{1}[u_{\mathrm{flow,raw}} < \tau_{\mathrm{flow,max}}]\cdot \mathbf{1}[d_{\mathrm{epi}} > \tau_{\mathrm{epi,min}}]$
      - $m_{\mathrm{static,bootstrap}} = m_{\mathrm{parallax}}\cdot m_{\mathrm{flow,epi}}\cdot \mathbf{1}[|\Delta \rho_{\mathrm{pro}}| < \tau_{\mathrm{boot},\rho}] \cdot \mathbf{1}[|\Delta Y| < \tau_{\mathrm{boot},\mathrm{luma}}]$
    - use $m_{\mathrm{static,high\_conf}} = m_{\mathrm{static,bootstrap}}$ for the first inference pass
    - after ConfidenceNet is available, switch back to the standard mask
    - if epipole is outside the image, treat $d_{\mathrm{epi}}$ as satisfied and keep the explicit flow-magnitude gate.
  - rationale: points near infinity carry rotation signal but almost no translation parallax; excluding them prevents translation hallucination from sky texture/noise.
  - recommended bootstrap gates (low-res domain):
    - $\tau_{\mathrm{flow,min}} \approx 0.25$ px
    - $\tau_{\mathrm{flow,max}} \approx 25$ px
    - $\tau_{\mathrm{epi,min}} \approx 8$ px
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

### 4.5 Pose-uncertainty supervision (required for robust fallback)
- build teacher pose reprojection error on static/high-confidence pixels:
  - $E_{\mathrm{pose}}=\operatorname{median}_x(E_{u,\mathrm{pose}}(x))$
  - $y_{\mathrm{pose}}=\log(E_{\mathrm{pose}}+\varepsilon_{\mathrm{pose}})$
- supervise with Student-$t$ NLL:
  - $$
    v_{\mathrm{pose}}=\operatorname{clamp}(\hat{v}_{\mathrm{pose}}, v_{\mathrm{pose,min}}, v_{\mathrm{pose,max}}),\qquad
    \hat{\sigma}_{\mathrm{pose}}=\exp(0.5\,v_{\mathrm{pose}})
    $$
  - $$
    L_{\mathrm{pose,nll}}=
    0.5\,v_{\mathrm{pose}}
    +\frac{\nu+1}{2}\log\!\left(1+\frac{(y_{\mathrm{pose}}-\hat{\mu}_{\mathrm{pose}})^2}{\nu\,\exp(v_{\mathrm{pose}})}\right)
    $$
- derive runtime reliability from calibrated risk (not BCE proxy):
  - $\hat{e}_{\mathrm{pose,risk}}^{(q)}=\max\!\left(\exp\!\big(\hat{\mu}_{\mathrm{pose}}+t_\nu^{-1}(q)\hat{\sigma}_{\mathrm{pose}}\big)-\varepsilon_{\mathrm{pose}},0\right)$
  - $w_{\mathrm{pose}}=\exp(-\hat{e}_{\mathrm{pose,risk}}^{(q)}/\tau_{\mathrm{pose}})$
- starting defaults: $\varepsilon_{\mathrm{pose}}=10^{-2}$ px, $\tau_{\mathrm{pose}}=0.25$, $q=0.90$, $\nu=3$.
- stability contract:
  - optimize uncertainty in log-variance space (`v_pose`) and clamp `v_pose` directly.
  - avoid $\sigma=\operatorname{softplus}(s)+\sigma_{\min}$ for this head; floor pinning under large residual mismatch can destabilize gradients.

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
5) combine via clipped masked reductions:
   - $r_{\mathrm{prev,clip}}=\min(r_{\mathrm{prev,raw}}, r_{\max})$
   - $r_{\mathrm{next,clip}}=\min(r_{\mathrm{next,raw}}, r_{\max})$
   - $\mathrm{valid}_{\mathrm{temporal}} = \mathrm{valid}_{\mathrm{prev}} \lor \mathrm{valid}_{\mathrm{next}}$
   - $r_{\mathrm{temporal}}=\mathrm{masked\_min}(\{r_{\mathrm{prev,clip}},r_{\mathrm{next,clip}}\},\{\mathrm{valid}_{\mathrm{prev}},\mathrm{valid}_{\mathrm{next}}\},\mathrm{fill}=0)$
   - $r_{\mathrm{temporal,max}}=\mathrm{masked\_max}(\{r_{\mathrm{prev,clip}},r_{\mathrm{next,clip}}\},\{\mathrm{valid}_{\mathrm{prev}},\mathrm{valid}_{\mathrm{next}}\},\mathrm{fill}=0)$
   - never consume reduced residual channels without accompanying validity masks.
   - emit $\mathrm{valid}_{\mathrm{temporal}}$ explicitly.
6) emit pose uncertainty outputs and derived reliability:
   - $\hat{\mu}_{\mathrm{pose}},\hat{\sigma}_{\mathrm{pose}},\hat{e}_{\mathrm{pose,risk}}^{(q)},w_{\mathrm{pose}}$
7) emit artifacts (standardized naming):
   - `<prefix>_pose_rel_<frame>.npy` (the aligned transform)
   - `<prefix>_pose_mu_<frame>.npy`
   - `<prefix>_pose_logvar_<frame>.npy`
   - `<prefix>_w_pose_<frame>.npy`
   - `<prefix>_r_warp_hat_prev_<frame>.npy`
   - `<prefix>_r_warp_hat_next_<frame>.npy`
   - `<prefix>_r_temporal_<frame>.npy` (min channel)
   - `<prefix>_r_temporal_max_<frame>.npy` (max channel)
   - `<prefix>_warp_valid_prev_<frame>.npy`
   - `<prefix>_warp_valid_next_<frame>.npy`
   - `<prefix>_warp_valid_temporal_<frame>.npy`
   - compatibility alias (optional): emit `<prefix>_pose_logsigma_<frame>.npy = 0.5 * pose_logvar` for legacy consumers.
8) optional refinement pass: once ConfidenceNet predictions are available, rerun steps 1-7 with risk-based static masks using $\hat{e}_{u,\mathrm{risk,norm}}$.
   - must pass closed-loop non-regression checks before enabling by default.

SSM integration:
- if external poses are available: use geometry-derived $r_{\mathrm{temporal}}$ (min) and $r_{\mathrm{temporal,max}}$ (max).
- else: use fallback pair from MambaPose:
  - $r_{\mathrm{temporal}}$ (min) and $r_{\mathrm{temporal,max}}$ (max) computed from $\hat{r}_{\mathrm{warp},\{\mathrm{prev,next}\}}$ using clipped masked reductions
  - $\mathrm{valid}_{\mathrm{prev}}$ and $\mathrm{valid}_{\mathrm{next}}$ as the direction-validity channels required by the Refiner
  - $\mathrm{valid}_{\mathrm{temporal}}$ as an explicit convenience channel (derivable as $\mathrm{valid}_{\mathrm{prev}} \lor \mathrm{valid}_{\mathrm{next}}$)
  - $w_{\mathrm{pose}}$ (derived from calibrated pose uncertainty) as the pose-reliability scalar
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
- [ ] Closed-loop optional-refinement non-regression: bootstrap pass vs one confidence-informed refinement pass must not increase static-mask median $\hat{r}_{\mathrm{warp}}$, must not degrade $\hat{p}_{\mathrm{safe}}$ coverage, and must not worsen downstream VR artifact proxy.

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
- [ ] Add pose-uncertainty head + supervision ($\hat{\mu}_{\mathrm{pose}},\hat{v}_{\mathrm{pose}}$, $L_{\mathrm{pose,nll}}$)
- [ ] Add optional cycle-consistency loss ($L_{\mathrm{cycle}}$)

Pipeline
- [x] Add dedicated PoseSSM manifest builder + schema
- [x] Emit `pose_rel` and `r_warp_hat` in pose_ssm precompute outputs
- [ ] Emit `pose_mu`, `pose_logvar`, and `w_pose` artifacts in pose_ssm precompute outputs
- [x] Migrate SSM fallback contract from `r_warp_proxy` to `r_warp_hat`
- [ ] Update fallback contract to emit $r_{\mathrm{temporal}}$ (min), $r_{\mathrm{temporal,max}}$ (max), $\mathrm{valid}_{\mathrm{temporal}}$, and $w_{\mathrm{pose}}$
- [x] Add strict checks for missing `pose_rel`/`r_warp_hat` artifacts in precompute validation

Evaluation
- [x] Add pose-specific evaluation script/report
- [x] Add long-sequence jitter benchmark for pose branch
- [x] Add regression tests for pose artifact schema and shape contracts
