# confidence.md — Temporal ConfidenceNet (Metric Uncertainty + Covisibility + Heteroscedastic Reprojection Uncertainty)

A lightweight offline temporal CNN that ingests Depth Pro outputs across 3 frames ($t\!-\!1, t, t\!+\!1$) plus cheap appearance/difference features, and predicts confidence/uncertainty signals used for temporal refinement and warp gating. Relative camera motion is produced by the standalone MambaPose module (`pose_ssm.md`) or external poses; ConfidenceNet consumes those artifacts and does not own pose outputs.

Outputs:
- $\hat{\mu}_u(x,t)$: predicted mean of $y_u(x,t)=\log(E_u(x,t)+\varepsilon_u)$
- $\hat{v}_u(x,t)$: predicted log-variance parameter for reprojection uncertainty, $v_u=\log(\sigma_u^2)$
- $\hat{\sigma}_u(x,t)=\exp\!\left(0.5\cdot\operatorname{clamp}\!\big(\hat{v}_u(x,t),\ v_{u,\min},\ v_{u,\max}\big)\right)$
- $\hat{e}_{u,\mathrm{med}}(x,t) = \max\!\left(\exp(\hat{\mu}_u(x,t))-\varepsilon_u,\ 0\right)$: median reprojection error estimate in pixels
- $\hat{e}_{u,\mathrm{risk}}^{(q)}(x,t) = \max\!\left(\exp\!\big(\hat{\mu}_u(x,t) + t_{\nu}^{-1}(q)\,\hat{\sigma}_u(x,t)\big)-\varepsilon_u,\ 0\right)$: risk quantile reprojection error in pixels
- $\hat{p}_{\mathrm{safe}}(x,t;\delta u_{\mathrm{tol}}) = P(E_u < \delta u_{\mathrm{tol}})$: derived warp-safe probability under a runtime tolerance
- $\hat{\mu}_m(x,t)$: predicted mean of $y_m(x,t)=\log(E_{\mathrm{rel}}(x,t)+\varepsilon_m)$
- $\hat{v}_m(x,t)$: predicted log-variance parameter for metric-error uncertainty, $v_m=\log(\sigma_m^2)$
- $\hat{\sigma}_m(x,t)=\exp\!\left(0.5\cdot\operatorname{clamp}\!\big(\hat{v}_m(x,t),\ v_{m,\min},\ v_{m,\max}\big)\right)$
- $\hat{e}_{m,\mathrm{med}}(x,t)=\max\!\left(\exp(\hat{\mu}_m(x,t))-\varepsilon_m,\ 0\right)$: median metric-error estimate
- $\hat{e}_{m,\mathrm{risk}}^{(q)}(x,t)=\max\!\left(\exp\!\big(\hat{\mu}_m(x,t)+t_{\nu}^{-1}(q)\hat{\sigma}_m(x,t)\big)-\varepsilon_m,\ 0\right)$: risk quantile metric error
- $\hat{p}_{\mathrm{metric,safe}}(x,t;\delta_{\mathrm{rel,tol}})=P(E_{\mathrm{rel}}<\delta_{\mathrm{rel,tol}})$: derived metric-safe probability under runtime tolerance
- $\hat{c}_{\mathrm{covis,sharp,prev}}(x,t) \in [0,1]$: direction-aware boundary-sharpened covisibility probability for the prev query ($t \rightarrow t-1$)
- $\hat{c}_{\mathrm{covis,sharp,next}}(x,t) \in [0,1]$: direction-aware boundary-sharpened covisibility probability for the next query ($t \rightarrow t+1$)
- $c_{\mathrm{covis,sharp,bi}}(x,t) = \max\!\big(\hat{c}_{\mathrm{covis,sharp,prev}}, \hat{c}_{\mathrm{covis,sharp,next}}\big)$: official bidirectional covisibility support map used in gating/weights
- $\hat{b}_{\mathrm{covis}}(x,t) \in [0,1]$: per-pixel occlusion-boundary probability map (used to sharpen covis heads)
- $\hat{r}_{\mathrm{temporal}}(x,t) \ge 0$: occlusion-robust disagreement map $\min(\mathrm{prev}, \mathrm{next})$ with strict masked reduction over valid directions
- $\hat{r}_{\mathrm{temporal,max}}(x,t) \ge 0$: dynamic-sensitive disagreement map (max-over-valid directions)
- $\mathrm{valid}_{\mathrm{prev}}(x,t),\ \mathrm{valid}_{\mathrm{next}}(x,t) \in \{0,1\}$: per-pixel directional temporal validity masks
- $\mathrm{support}(x,t) \in [0,1]$: canonical temporal trust scalar used by downstream modules

Output contract (important):
- Pixel domain: $x=(u,v)$ indexes a pixel in the center frame $t$.
- Map outputs (all terms above with $(x,t)$) are dense per-pixel arrays for that frame (typically float32, shape $H_t \times W_t$ per frame; batched forms add batch/time axes).
- Pose ownership:
  - ConfidenceNet does not predict $\hat{T}$, $\hat{\mu}_{\mathrm{pose}}$, $\hat{\sigma}_{\mathrm{pose}}$, or $w_{\mathrm{pose}}$.
  - These are produced by `pose_ssm.md` (MambaPose) or external pose sources and consumed as inputs/artifacts.
- Warp-safety confidence is no longer a predicted sigmoid head; it is derived from $(\hat{\mu}_u,\hat{\sigma}_u)$ as either $\hat{e}_{u,\mathrm{risk}}^{(q)}$ or $\hat{p}_{\mathrm{safe}}$.
- Metric confidence is no longer a predicted sigmoid head; it is derived from $(\hat{\mu}_m,\hat{\sigma}_m)$ as either $\hat{e}_{m,\mathrm{risk}}^{(q)}$ or $\hat{p}_{\mathrm{metric,safe}}$.
- "Disagreement" means residual after motion compensation, not a frame-level scalar:
  - compute directional residual maps $r_{\mathrm{prev,raw}}(x,t)$ and $r_{\mathrm{next,raw}}(x,t)$ from warped neighbor-to-center comparisons.
  - clip raw magnitudes first to fixed maxima:
    - $r_{\mathrm{prev,clip}}=\min(r_{\mathrm{prev,raw}}, r_{\max})$
    - $r_{\mathrm{next,clip}}=\min(r_{\mathrm{next,raw}}, r_{\max})$
  - then use true masked reductions (no invalid-direction winner effect):
    - $\mathrm{valid}_{\mathrm{temporal}}=\mathrm{valid}_{\mathrm{prev}}\lor\mathrm{valid}_{\mathrm{next}}$
    - $\hat{r}_{\mathrm{temporal}}=\mathrm{masked\_min}(\{r_{\mathrm{prev,clip}},r_{\mathrm{next,clip}}\},\{\mathrm{valid}_{\mathrm{prev}},\mathrm{valid}_{\mathrm{next}}\},\mathrm{fill}=0)$
    - $\hat{r}_{\mathrm{temporal,max}}=\mathrm{masked\_max}(\{r_{\mathrm{prev,clip}},r_{\mathrm{next,clip}}\},\{\mathrm{valid}_{\mathrm{prev}},\mathrm{valid}_{\mathrm{next}}\},\mathrm{fill}=0)$
- finite-tensor contract:
  - if $\mathrm{valid}_{\mathrm{temporal}}=0$, set $\hat{r}_{\mathrm{temporal}}=0$ and $\hat{r}_{\mathrm{temporal,max}}=0$.
  - never pass $\pm\infty$ into arithmetic, products, or reductions.
- masked-reduction consumption contract:
  - `fill=0` is a storage sentinel only, not a semantic "perfect alignment" value.
  - any consumer of $\hat{r}_{\mathrm{temporal}}$ / $\hat{r}_{\mathrm{temporal,max}}$ must also consume the matching validity mask ($\mathrm{valid}_{\mathrm{temporal}}$ or directional masks).
  - forbidden: pooling, normalization, or channel mixing on reduced residuals before validity gating is reapplied.
  - canonical downsampling for any reduced residual/error channel with `fill=0`:
    $$
    x_{\mathrm{low}}=\frac{\operatorname{avgpool}(m\cdot x)}{\operatorname{avgpool}(m)+\varepsilon_{\mathrm{red}}},\qquad
    m_{\mathrm{low}}=\mathbf{1}[\operatorname{maxpool}(m)>0]
    $$
    where $m$ is the corresponding validity mask. Never use naive average pooling on $x$ alone.

Runtime usage:
- Canonical temporal trust scalar (production contract):
  $$
  \mathrm{support}(x,t)=\mathrm{valid}_{\mathrm{temporal}}(x,t)\cdot c_{\mathrm{covis,sharp,bi}}(x,t)\cdot \hat{p}_{\mathrm{safe}}(x,t;\delta u_{\mathrm{tol}})\cdot w_{\mathrm{pose}}(t)
  $$
  where $w_{\mathrm{pose}}(t)$ is provided by MambaPose (`pose_ssm.md`) from calibrated pose-risk outputs.
- Reprojection risk scalars:
  $$
  \hat{e}_{u,\mathrm{risk}}^{(q)} = \max\!\left(\exp\!\left(\hat{\mu}_u + t_{\nu}^{-1}(q)\,\hat{\sigma}_u\right)-\varepsilon_u,\ 0\right)
  $$
  $$
  z_{u,\mathrm{risk}}=\frac{\log(\hat{e}_{u,\mathrm{risk}}^{(q)}+\varepsilon_u)-\mu_{u,\log\mathrm{risk,train}}}{\sigma_{u,\log\mathrm{risk,train}}}
  $$
- Derived probability form (computed by default for monitoring and thresholding):
  $$
  \hat{p}_{\mathrm{safe}} = F_{t,\nu}\!\left(\frac{\log(\delta u_{\mathrm{tol}}+\varepsilon_u)-\hat{\mu}_u}{\hat{\sigma}_u}\right),
  $$
  where $F_{t,\nu}$ is the Student-$t$ CDF in log-error space.
- No-temporal-support hard default (required):
  - if $\mathrm{valid}_{\mathrm{temporal}}=0$, force $\hat{p}_{\mathrm{safe}}=0$, $\mathrm{support}=0$, and expose a pessimistic risk feature (`z_{u,\mathrm{risk}}` clamped to its configured max bin or equivalent $\hat{e}_{u,\mathrm{risk,norm}}=1$ compatibility export).
- Downstream weighting contract:
  - temporal weighting / multi-view weighting:
    $$
    w_{\mathrm{temporal}} \approx \operatorname{stopgrad}\!\left(\mathrm{support}\right)
    $$
  - per-frame do-no-harm anchor (default, Robust V3 Option A):
    $$
    \hat{e}_{m,\mathrm{risk}}^{(q)}=\max\!\left(\exp\!\left(\hat{\mu}_m+t_{\nu}^{-1}(q)\hat{\sigma}_m\right)-\varepsilon_m,\ 0\right),\qquad
    \hat{e}_{m,\mathrm{risk,norm}}=\operatorname{clamp}\!\left(\frac{\hat{e}_{m,\mathrm{risk}}^{(q)}}{m_{\mathrm{scale}}},0,1\right),\qquad
    \tilde{w}_{\mathrm{anchor,frame}}=\exp\!\left(-\frac{\hat{e}_{m,\mathrm{risk,norm}}}{\tau_m}\right),\qquad
    w_{\mathrm{anchor,frame}}=\operatorname{stopgrad}\!\left(\max(w_{\min},\tilde{w}_{\mathrm{anchor,frame}})\right)
    $$
  - optional alternative (Option B):
    $$
    w_{\mathrm{anchor,frame}}=\operatorname{stopgrad}\!\left(\max(w_{\min},\hat{p}_{\mathrm{metric,safe}}(\delta_{\mathrm{rel,tol}}))\right)
    $$

Recommended starting defaults (mandatory V3 baseline at $640\times640$):
- $\varepsilon_u = 10^{-2}$ px (log-space stabilization)
- $\varepsilon_m = 10^{-3}$ (metric log-error stabilization)
- $\varepsilon_d = 10^{-6}$ (depth log stabilization in $E_{\mathrm{rel}}$)
- Student-$t$ degrees of freedom: $\nu = 3$
- $\sigma_{\min}=0.05$, $\sigma_{\max}=2.0$ (log-error units)
- $\sigma_{m,\min}=0.05$, $\sigma_{m,\max}=2.0$ (log-error units)
- $v_{u,\min}=2\log(\sigma_{\min})$, $v_{u,\max}=2\log(\sigma_{\max})$
- $v_{m,\min}=2\log(\sigma_{m,\min})$, $v_{m,\max}=2\log(\sigma_{m,\max})$
- $E_{u,\max} = 35$ px (clip max for masked reductions)
- risk quantile: $q=0.90$ (default), use $q=0.95$ for stricter gating
- $u_{\mathrm{scale}}=\mathrm{P95}(E_u)$ on train split (lock for inference)
- $m_{\mathrm{scale}}=\mathrm{P95}(E_{\mathrm{rel}})$ on train split (lock for inference)
- $\delta_{\mathrm{rel,tol}}$: production metric-error tolerance for $\hat{p}_{\mathrm{metric,safe}}$
- metric-anchor temperature: $\tau_m=0.25$
- anchor floor: $w_{\min}=0.05$
- temporal risk gate temperature: $\tau=0.25$
- disagreement clip max: $r_{\max}=1.0$ in normalized residual units (or dataset P99 of residual magnitude)
- support threshold default for binary masks: $\tau_{\mathrm{support}}=0.2$
- masked-reduction epsilon: $\varepsilon_{\mathrm{red}}=10^{-6}$

Notes:
- Confidence semantics are split by design (not optional):
  - $(\hat{\mu}_u,\hat{\sigma}_u)$ model temporal reprojection reliability as a calibrated distribution over error.
  - $(\hat{\mu}_m,\hat{\sigma}_m)$ model per-frame metric-error reliability as a calibrated distribution over $E_{\mathrm{rel}}$.
- Covisibility is temporal (prev/next time neighbors), not left-right stereo visibility.
  - Direction convention: both covis heads are defined on pixels in frame $t$; they differ only by which neighbor frame is queried ($t-1$ vs $t+1$).
- $\delta u_{\mathrm{tol}}$ remains a runtime tolerance for derived probability/gating, not a direct training label parameter.
- Pipeline mode is offline-only: this model uses future context ($t+1$) and is intended for precompute before SSM.
- When runtime poses are unavailable (in-the-wild video), estimate $\hat{T}_{t-1 \to t}$ with MambaPose and compute $\hat{r}_{\mathrm{warp}}$ via explicit reprojection.

---

## 0. Notation

For pixel $x$ at time $t$:

Depth Pro:
- $D_{\mathrm{pro}}(x,t)$: depth in meters
- $\rho_{\mathrm{pro}}(x,t) = \dfrac{1}{D_{\mathrm{pro}}(x,t) + \varepsilon}$

Ground truth (TartanAir v2):
- $D_{\mathrm{gt}}(x,t)$: GT depth in meters
- $\rho_{\mathrm{gt}}(x,t) = \dfrac{1}{D_{\mathrm{gt}}(x,t) + \varepsilon}$

Images:
- $\mathrm{RGB}_t(x)$: input
- $Y_t(x)$: luminance in $[0,1]$

Errors:
- $E_{\rho}(x,t) = \left|\rho_{\mathrm{pro}}(x,t) - \rho_{\mathrm{gt}}(x,t)\right|$
- $E_{\mathrm{rel}}(x,t) = \left|\log(D_{\mathrm{pro}}(x,t)+\varepsilon_d)-\log(D_{\mathrm{gt}}(x,t)+\varepsilon_d)\right|$
- $E_{u,\mathrm{prev,raw}}(x,t)$: pixel reprojection error into frame $t-1$ (DepthPro vs GT)
- $E_{u,\mathrm{next,raw}}(x,t)$: pixel reprojection error into frame $t+1$ (DepthPro vs GT)
- $\mathrm{valid}_{\mathrm{prev}}(x,t)$: GT covisible + in-bounds checks (see Phase 4.1)
- $\mathrm{valid}_{\mathrm{next}}(x,t)$: GT covisible + in-bounds checks (see Phase 4.1)
- $E_{u,\mathrm{prev,clip}}(x,t)=\min(E_{u,\mathrm{prev,raw}}(x,t), E_{u,\max})$
- $E_{u,\mathrm{next,clip}}(x,t)=\min(E_{u,\mathrm{next,raw}}(x,t), E_{u,\max})$
- $E_{u,\mathrm{bi}}(x,t)=\mathrm{masked\_min}(\{E_{u,\mathrm{prev,clip}},E_{u,\mathrm{next,clip}}\},\{\mathrm{valid}_{\mathrm{prev}},\mathrm{valid}_{\mathrm{next}}\},\mathrm{fill}=0)$
- $\mathrm{valid}_{\mathrm{temporal}}(x,t) = \mathrm{valid}_{\mathrm{prev}}(x,t)\lor\mathrm{valid}_{\mathrm{next}}(x,t)$
- $m_{eu}(x,t) = \mathrm{valid}_{\mathrm{temporal}}(x,t)$
- $\mathrm{support}(x,t)=\mathrm{valid}_{\mathrm{temporal}}(x,t)\cdot c_{\mathrm{covis,sharp,bi}}(x,t)\cdot \hat{p}_{\mathrm{safe}}(x,t;\delta u_{\mathrm{tol}})\cdot w_{\mathrm{pose}}(t)$

Camera:
- $\delta u_{\mathrm{tol}}$: runtime acceptable pixel-error tolerance used to derive $\hat{p}_{\mathrm{safe}}$
- $\delta_{\mathrm{rel,tol}}$: runtime acceptable metric-error tolerance used to derive $\hat{p}_{\mathrm{metric,safe}}$
- $E_{u,\max}$: finite clip maximum for reprojection error before masked reductions (default $35$ px)
- $T_{t-1 \to t}$: relative camera transform from frame $t-1$ to $t$
- $T_{t \to t-1}$: relative camera transform from frame $t$ to $t-1$
- $T_{t \to t+1}$: relative camera transform from frame $t$ to $t+1$
- $w_{\mathrm{pose}}(t)$: MambaPose reliability weight derived from calibrated pose uncertainty (`pose_ssm.md`)
- $\mathcal{W}_{t-1 \to t}(\cdot; T)$: warp operator parameterized by relative pose $T$

Warp operator contracts (canonical):
- $\operatorname{warp\_depth\_to\_target}(D_{\mathrm{src}}, T_{\mathrm{src}\to t}, K)$:
  - Uses forward splat + z-buffer in depth units (meters).
  - Returns $D_t$ (depth in camera-$t$ coordinates), $\mathrm{valid}_t$ ($0/1$, filled + in-bounds + $z>0$).
- $\operatorname{warp\_invdepth\_to\_target}(\rho_{\mathrm{src}}, T_{\mathrm{src}\to t}, K)$:
  - $D_{\mathrm{src}} = \dfrac{1}{\rho_{\mathrm{src}} + \varepsilon}$
  - $D_t,\ \mathrm{valid}_t = \operatorname{warp\_depth\_to\_target}(D_{\mathrm{src}}, T_{\mathrm{src}\to t}, K)$
  - $\rho_t = \dfrac{1}{D_t + \varepsilon}$
  - Returns $\rho_t,\ \mathrm{valid}_t$.

Masks:
- $m_{\mathrm{gt}}(x,t)$: valid GT depth mask
- $m_{\mathrm{covis,prev}}(x,t)$: GT binary target for "pixel $x$ in frame $t$ is visible in frame $t-1$"
- $m_{\mathrm{covis,next}}(x,t)$: GT binary target for "pixel $x$ in frame $t$ is visible in frame $t+1$"
- $M_{\mathrm{prev}}(x,t) = (u_{\mathrm{prev}}, v_{\mathrm{prev}}, v_{\mathrm{flag}})$: dense prev-frame correspondence map, $v_{\mathrm{flag}} \in \{0,1\}$
- $M_{\mathrm{next}}(x,t) = (u_{\mathrm{next}}, v_{\mathrm{next}}, v_{\mathrm{flag,next}})$: dense next-frame correspondence map, $v_{\mathrm{flag,next}} \in \{0,1\}$

Targets:
- $c^*_{\mathrm{covis,prev}}(x,t)$: covisibility target for the prev query ($t$ pixel visible in $t-1$)
- $c^*_{\mathrm{covis,next}}(x,t)$: covisibility target for the next query ($t$ pixel visible in $t+1$)
- $b^*_{\mathrm{covis}}(x,t)$: occlusion boundary target (binary or thin band)
- $d_{\mathrm{covis}}(x,t)$: distance-to-boundary map (for loss weighting)
- $E_{\mathrm{rel}}(x,t)$: metric relative error label
- $y_m(x,t)=\log(E_{\mathrm{rel}}(x,t)+\varepsilon_m)$: stabilized metric log-error label
- $\mu_m(x,t)$: model mean prediction for $y_m$
- $v_m(x,t)$: model log-variance prediction for $y_m$, $v_m=\log(\sigma_m^2)$
- $E_u(x,t)$: reprojection error label (usually $E_{u,\mathrm{bi}}$)
- $y_u(x,t) = \log(E_u(x,t)+\varepsilon_u)$: stabilized log-error label
- $\mu_u(x,t)$: model mean prediction for $y_u$
- $v_u(x,t)$: model log-variance prediction for $y_u$, $v_u=\log(\sigma_u^2)$

### Inference (in-the-wild) — focal lock + zoom-aware piecewise focal

Depth Pro provides a per-frame focal estimate $f_{\mathrm{pred}}(t)$ (or FOV-derived focal); use robust
log-median locking as the default, and switch to piecewise-constant lock when zoom is detected.

Base (zoom-rare content):
- $f_{\mathrm{clip}} = \exp\!\left(\operatorname{median}_t\!\left(\log(f_{\mathrm{pred}}(t))\right)\right)$ over frames where $f_{\mathrm{pred}}(t) > 0$
- optional clamp: $f_{\mathrm{clip}} \in [0.5W,\ 2.0W]$, then round to int pixels

Then enforce consistent metric scaling across frames by rescaling Depth Pro depth:
- $D_{\mathrm{pro,scaled}}(x,t) = D_{\mathrm{pro}}(x,t)\cdot\dfrac{f_{\mathrm{clip}}}{f_{\mathrm{pred}}(t)+\varepsilon}$
- $\rho_{\mathrm{pro,scaled}}(x,t) = \dfrac{1}{D_{\mathrm{pro,scaled}}(x,t)+\varepsilon}$

Zoom/change-point handling (required when focal drift is persistent):
- $\ell_t = \log(\max(f_{\mathrm{pred}}(t), \varepsilon))$
- compute robust local baseline $\ell_{\mathrm{med,win}}(t)$ in a centered window
- mark candidate zoom frames where $\left|\ell_t - \ell_{\mathrm{med,win}}(t)\right| > \tau_{\mathrm{zoom}}$
- keep only persistent runs (minimum duration $N_{\mathrm{persist}}$) to reject one-frame spikes
- split clip into segments at persistent change points
- lock one focal per segment:
  - $f_{\mathrm{seg}}(k) = \exp\!\left(\operatorname{median}_{t \in \text{segment }k}(\ell_t)\right)$
- use segment-specific intrinsics and depth scaling for all warps/MC features inside each segment

Contract:
- For in-the-wild inference, any warps / MC residual features / reprojection disagreement should use:
  - $\rho_{\mathrm{pro,scaled}}$ (not raw $\rho_{\mathrm{pro}}$)
  - $K_{\mathrm{clip}}=\begin{bmatrix}f_{\mathrm{clip}}&0&W/2\\0&f_{\mathrm{clip}}&H/2\\0&0&1\end{bmatrix}$ in no-zoom mode
  - $K_{\mathrm{seg}}=\begin{bmatrix}f_{\mathrm{seg}}(k)&0&W/2\\0&f_{\mathrm{seg}}(k)&H/2\\0&0&1\end{bmatrix}$ in segmented zoom mode

---

## Phase 1 — Data setup (TartanAir v2)

Primary goal: high-quality visuals with reliable GT depth and poses.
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
  - $K=\begin{bmatrix}320&0&320\\0&320&320\\0&0&1\end{bmatrix}$ at $640\times640$, zero distortion.
- Save:
  - depthpro/<prefix>_depth_t.npy
  - depthpro/<prefix>_invdepth_t.npy
- Precompute inverse-depth gradients from Depth Pro (faster training/IO)
  - depthpro/<prefix>_g_invdepth_t.npy  ($\lVert\nabla \rho_{\mathrm{pro}}\rVert$)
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
4) Mark $v_{\mathrm{flag,prev}}/v_{\mathrm{flag,next}} = 1$ if all of the following hold, else $0$:
   - strict frustum check: (u_prev, v_prev) inside [0..W-1, 0..H-1] before rounding
   - depth test (occlusion): projected depth from $t$ is $\le D_{\mathrm{gt}}$ at $(u_{\mathrm{prev}}, v_{\mathrm{prev}})$ in $t-1$
     (use bilinear sampling for $D_{\mathrm{gt}}$ at subpixel coords)
   - apply the same rules for (u_next, v_next) against frame t+1

This simultaneously handles:
- off-screen history from camera motion (translation/rotation),
- occlusions due to foreground/background geometry,
- thin-structure visibility in a principled way.

Store:
- geometry/maps/<prefix>_M_prev_t.npy  (H x W x 3, float32)
  - channel 0: u_prev (float)
  - channel 1: v_prev (float)
  - channel 2: vflag_prev in $\{0,1\}$
- geometry/maps/<prefix>_M_next_t.npy  (H x W x 3, float32)
  - channel 0: u_next (float)
  - channel 1: v_next (float)
  - channel 2: vflag_next in $\{0,1\}$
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

Inputs per frame $t$ (offline precompute path):
- Depth Pro depth $D_{\mathrm{pro},t}$, $D_{\mathrm{pro},t-1}$, $D_{\mathrm{pro},t+1}$
- Intrinsics $K$
- GT poses $\to$ relative transforms $T_{t-1\to t}$, $T_{t+1\to t}$

Inputs per frame $t$ (online dataloader path for photometric MC channels):
- $\mathrm{RGB}_t$, $\mathrm{RGB}_{t-1}$, $\mathrm{RGB}_{t+1}$
- $Y_t$, $Y_{t-1}$, $Y_{t+1}$ (luminance in $[0,1]$, after augmentation)
- $Y^\prime_t$, $Y^\prime_{t-1}$, $Y^\prime_{t+1}$ (local-contrast normalized luminance, after augmentation)
- Intrinsics $K$
- same relative transforms $T_{t-1\to t}$, $T_{t+1\to t}$

Outputs per frame $t$ (mandatory canonical storage at full resolution):
- `mc/rho_resid_prev_filled_t.npy`  (depth MC residual with explicit invalid fill, $H\times W$)
- `mc/rho_resid_next_filled_t.npy`  (depth MC residual with explicit invalid fill, $H\times W$)
- `mc/mc_valid_prev_t.npy`  (valid mask for prev warp, $H\times W$)
- `mc/mc_valid_next_t.npy`  (valid mask for next warp, $H\times W$)

Resolution and intrinsics contract (mandatory, Option A):
- All geometry/confidence artifacts are generated and stored at full frame resolution ($640\times640$ for TartanAir v2).
- Warps for label generation and MC residual generation are computed at full resolution with full-resolution intrinsics $K$.
- Low-resolution inputs (for example stride-4 SSM packs at $160\times160$) are derived from full-resolution artifacts via one canonical downsampler:
  - probabilities/confidences: area/average pooling
  - residual magnitudes/errors with semantic dense values: area/average pooling
  - masked-reduction outputs or clipped error channels paired with validity masks (`fill=0` sentinel present): validity-weighted pooling
    $$
    x_{\mathrm{low}}=\frac{\operatorname{avgpool}(m\cdot x)}{\operatorname{avgpool}(m)+\varepsilon_{\mathrm{red}}},\qquad
    m_{\mathrm{low}}=\mathbf{1}[\operatorname{maxpool}(m)>0]
    $$
    apply this to at least $r_{\mathrm{temporal}}$, $r_{\mathrm{temporal,max}}$, and any thresholded error magnitude later used for $m_{\mathrm{dyn}}$.
  - binary validity masks: max-pooling then cast to $\{0,1\}$
- If a non-default low-resolution warp is ever used for ablation, intrinsics must be scaled consistently:
  - $f_x,f_y,c_x,c_y$ are scaled by the same spatial factor.

Definitions:

Let:
- $\rho_t(x) = \dfrac{1}{D_{\mathrm{pro},t}(x) + \varepsilon}$

(1) Depth warp (forward warp with z-buffer, using Depth Pro depth at source frame)
- forward-warp points from frame $(t-1)$ into frame $t$ using:
  - $D_{\mathrm{pro},t-1}$
  - $T_{t-1 \to t}$
  - $K$
- splat into target depth map $D_{t-1 \to t}$ with z-buffer (keep nearest depth)
- $\rho_{t-1 \to t}(x) = \dfrac{1}{D_{t-1 \to t}(x) + \varepsilon}$
- $\mathrm{valid}_{\mathrm{prev,depth}}(x) = 1$ if $D_{t-1 \to t}(x)$ is filled else $0$

Then:
- $\rho_{\mathrm{resid,prev,raw}}(x,t) = \left|\rho_t(x) - \rho_{t-1 \to t}(x)\right|$
- $\rho_{\mathrm{resid,prev,filled}}(x,t) = \operatorname{where}\!\left(\mathrm{valid}_{\mathrm{prev,depth}}(x)=1,\ \rho_{\mathrm{resid,prev,raw}}(x,t),\ \rho_{\mathrm{invalid,fill}}\right)$
  where $\rho_{\mathrm{invalid,fill}}$ is a high clipped value in normalized space (recommended: $1.0$)

Similarly for next:
- $\rho_{t+1 \to t},\ \mathrm{valid}_{\mathrm{next,depth}},\ \rho_{\mathrm{resid,next,raw}},\ \rho_{\mathrm{resid,next,filled}}$

(2) Image warp (backward/pull warp, using Depth Pro depth at target frame)
Compute $Y^\prime_{t-1 \to t}(x)$ as:
- for each target pixel $x$ in frame $t$:
  - backproject using $D_{\mathrm{pro},t}(x)$
  - transform with $T_{t \to t-1} = T_{t-1 \to t}^{-1}$
  - project into frame $(t-1)$ to get $(u_{\mathrm{prev}}, v_{\mathrm{prev}})$
  - sample $Y^\prime_{t-1}$ at $(u_{\mathrm{prev}}, v_{\mathrm{prev}})$

Validity:
- $\mathrm{valid}_{\mathrm{prev,img}}(x) = 1$ if $(u_{\mathrm{prev}}, v_{\mathrm{prev}})$ is in bounds and projected depth $> 0$

Then:
- $Y_{\mathrm{resid,prev,raw}}(x,t) = \left|Y^\prime_t(x) - Y^\prime_{t-1 \to t}(x)\right|$
- $Y_{\mathrm{resid,prev,filled}}(x,t) = \operatorname{where}\!\left(\mathrm{valid}_{\mathrm{prev,img}}(x)=1,\ Y_{\mathrm{resid,prev,raw}}(x,t),\ Y_{\mathrm{invalid,fill}}\right)$
  where $Y_{\mathrm{invalid,fill}}$ is a high clipped value in normalized space (recommended: $1.0$)

Similarly for next:
- $Y^\prime_{t+1 \to t},\ \mathrm{valid}_{\mathrm{next,img}},\ Y_{\mathrm{resid,next,raw}},\ Y_{\mathrm{resid,next,filled}}$

(3) Final validity masks to store:
- $\mathrm{valid}_{\mathrm{prev}}(x) = \mathrm{valid}_{\mathrm{prev,depth}}(x)\cdot \mathrm{valid}_{\mathrm{prev,img}}(x)$
- $\mathrm{valid}_{\mathrm{next}}(x) = \mathrm{valid}_{\mathrm{next,depth}}(x)\cdot \mathrm{valid}_{\mathrm{next,img}}(x)$

Notes:
- These MC features use GT pose but Depth Pro depth, so residuals still spike when Depth Pro is wrong.
- This is not optical flow; it is rigid reprojection from pose + depth.
- Invalid warp itself is informative; do not silently encode invalid as zero residual.
- Recommended sim-to-real hardening: add small SE(3) noise during MC feature precompute:
  - $T_{\mathrm{noisy}} = \exp(\xi_{\mathrm{SE(3)}})\,T_{\mathrm{gt}}$

MC feature compute policy (updated for augmentation consistency):
- Precompute offline (always valid):
  - $\rho_{\mathrm{resid,prev,filled,mc}},\ \rho_{\mathrm{resid,next,filled,mc}}$
  - $\mathrm{valid}_{\mathrm{prev,mc}},\ \mathrm{valid}_{\mathrm{next,mc}}$
- Compute online in the dataloader after temporally-consistent RGB augmentation:
  - $Y_t,\ gY_t$
  - $Y^\prime_t,\ Y^\prime_{t-1},\ Y^\prime_{t+1}$
  - $Y_{\mathrm{resid,prev,filled,mc}},\ Y_{\mathrm{resid,next,filled,mc}}$ (same pose+depth warp logic)
- Rationale:
  - Photometric augmentation changes $Y/Y^\prime$, so precomputed $Y_{\mathrm{resid},*}$ would become inconsistent with augmented inputs.

---

## Phase 4 — Label generation (depth, covisibility, reprojection error)

Script: scripts/confidence/precompute_dataset_confidence_labels.py

### 4.1 Heteroscedastic reprojection-error labels (Robust V2, no $c^*_{\mathrm{warp}}$ target)

Core change:
- Do not build a sigmoid warp-safety target.
- Supervise a heteroscedastic distribution over reprojection error via $y_u=\log(E_u+\varepsilon_u)$.

Directional GT visibility drives validity (critical policy):
$$
\mathrm{valid}_{\mathrm{prev,gt}}(x,t)=\mathbf{1}\!\left[M_{\mathrm{prev}}.v_{\mathrm{flag}}=1\right]\cdot \mathbf{1}\!\left[\operatorname{in\_bounds}(u_{\mathrm{gt,prev}},v_{\mathrm{gt,prev}})\right]
$$
$$
\mathrm{valid}_{\mathrm{next,gt}}(x,t)=\mathbf{1}\!\left[M_{\mathrm{next}}.v_{\mathrm{flag,next}}=1\right]\cdot \mathbf{1}\!\left[\operatorname{in\_bounds}(u_{\mathrm{gt,next}},v_{\mathrm{gt,next}})\right].
$$

For each direction, compute the usual DepthPro-vs-GT reprojection error, then clip to a fixed finite maximum before reduction:
$$
E_{u,\mathrm{prev}}=
\sqrt{(u_{\mathrm{pro,prev}}-u_{\mathrm{gt,prev}})^2+(v_{\mathrm{pro,prev}}-v_{\mathrm{gt,prev}})^2},
\qquad
E_{u,\mathrm{prev,clip}}=\min(E_{u,\mathrm{prev}},E_{u,\max})
$$
with the same rule for $E_{u,\mathrm{next,clip}}$.

Recommended clip max:
- $E_{u,\max}\in[25,50]$ px at $640\times640$.

Apply GT-visibility masked reduction:
$$
\mathrm{valid}_{\mathrm{temporal}}=\mathrm{valid}_{\mathrm{prev,gt}}\lor\mathrm{valid}_{\mathrm{next,gt}}
$$
$$
E_{u,\mathrm{bi}}=\mathrm{masked\_min}\!\left(
\{E_{u,\mathrm{prev,clip}},E_{u,\mathrm{next,clip}}\},
\{\mathrm{valid}_{\mathrm{prev,gt}},\mathrm{valid}_{\mathrm{next,gt}}\},
\mathrm{fill}=0
\right),\qquad
m_{eu}=\mathrm{valid}_{\mathrm{temporal}}.
$$

Label to model:
$$
y_u=\operatorname{where}\!\left(m_{eu}=1,\ \log(E_{u,\mathrm{bi}}+\varepsilon_u),\ 0\right).
$$

Texture handling (updated):
- Do not hard-gate geometry supervision with $m_{\mathrm{tex}}$ by default.
- If texture awareness is desired, use a soft weight only:
  $$
  w_{\mathrm{tex}}\in[0,1],\qquad
  w_{\mathrm{eu}} = m_{\mathrm{gt}}m_{eu}\,(a+b\,w_{\mathrm{tex}})
  $$
  with small $a>0$ so flat regions still contribute.

Notes:
- This policy preserves true one-sided valid errors (the invalid direction can never "win" the min).
- Catastrophic projection failures are still exposed as large finite errors via $E_{u,\max}$ clipping.
- $\delta u_{\mathrm{tol}}$ is no longer a label-shaping hyperparameter; it is used at runtime for derived $\hat{p}_{\mathrm{safe}}$ or thresholding.
- NaN-safety contract: invalid pixels are kept finite before any arithmetic; never rely on $0\times\infty$ masking.

Save:
- `labels/e_u_t.npy` (stores $E_{u,\mathrm{bi}}$ in pixels)
- `labels/y_u_t.npy` (stores $y_u=\log(E_{u,\mathrm{bi}}+\varepsilon_u)$; mandatory for default V2 training)
- `meta/e_u_cap.npy`
- `meta/delta_u_tol.npy`

### 4.1b Metric-error distribution labels (Robust V3, no $c^*_{\mathrm{metric}}$ target)

Build a per-frame metric-error distribution label that does not depend on temporal reprojection validity.

Definitions:
$$
E_{\mathrm{rel}}(x,t)=\left|\log(D_{\mathrm{pro}}(x,t)+\varepsilon_d)-\log(D_{\mathrm{gt}}(x,t)+\varepsilon_d)\right|
$$
$$
y_m(x,t)=\log(E_{\mathrm{rel}}(x,t)+\varepsilon_m)
$$

Training mask:
- $m_{\mathrm{metric}} = m_{\mathrm{gt}}$ (metric supervision is per-frame only; no temporal validity/covisibility dependency).

Runtime-derived metric uncertainty scalars:
$$
\hat{e}_{m,\mathrm{med}}=\max\!\left(\exp(\hat{\mu}_m)-\varepsilon_m,\ 0\right),\qquad
\hat{e}_{m,\mathrm{risk}}^{(q)}=\max\!\left(\exp\!\big(\hat{\mu}_m+t_{\nu}^{-1}(q)\hat{\sigma}_m\big)-\varepsilon_m,\ 0\right)
$$
$$
\hat{p}_{\mathrm{metric,safe}}(\delta_{\mathrm{rel,tol}})
=
F_{t,\nu}\!\left(
\frac{\log(\delta_{\mathrm{rel,tol}}+\varepsilon_m)-\hat{\mu}_m}{\hat{\sigma}_m}
\right)
$$

Save:
- `labels/e_rel_t.npy`
- `labels/y_m_t.npy`
- `meta/m_scale.npy` where $m_{\mathrm{scale}}=\mathrm{P95}(E_{\mathrm{rel}})$ on train split
- `meta/delta_rel_tol.npy`

### 4.2 Covisibility target(s) $c^*_{\mathrm{covis,prev}}(x,t)$, $c^*_{\mathrm{covis,next}}(x,t)$

Use dense neighboring-frame correspondence maps:
- Prev-query target (is frame-$t$ pixel visible in $t-1$):
  Base binary mask is $v_{\mathrm{flag}}$ from $M_{\mathrm{prev}}(x,t)$:
  $c^*_{\mathrm{covis,prev}}(x,t) = M_{\mathrm{prev}}(x,t).v_{\mathrm{flag}}$
- Next-query target (is frame-$t$ pixel visible in $t+1$):
  Base binary mask is $v_{\mathrm{flag,next}}$ from $M_{\mathrm{next}}(x,t)$:
  $c^*_{\mathrm{covis,next}}(x,t) = M_{\mathrm{next}}(x,t).v_{\mathrm{flag,next}}$

Softening near boundaries (thin-structure aware):
- Build a boundary band from occlusion edges and/or depth discontinuities in $D_{\mathrm{gt}}$.
- Use inverse-depth gradients with a quantile threshold to detect depth edges.
- Set $b^*_{\mathrm{covis}}$ as a thin band around the occlusion boundary (binary or soft).
- Set $c^*_{\mathrm{covis,prev}}$ and $c^*_{\mathrm{covis,next}}$ in $[0,1]$ via distance transform from the occlusion boundary.
  - $d_{\mathrm{covis}}$ is the distance map used for boundary-weighted loss.
Use boundary band $=2$ low-res pixels. For full-res labels with downsample factor $s$,
set $\mathrm{covis\_band\_px} = 2s$ (e.g., $s=4 \Rightarrow \mathrm{covis\_band\_px}=8$).
  - Larger $\mathrm{covis\_band\_px}$ $=$ softer labels $=$ higher confidence mass.

Save:
- labels/c_covis_prev_t.npy
- labels/c_covis_next_t.npy
- labels/covis_boundary_t.npy  ($b^*_{\mathrm{covis}}$)
- labels/covis_dist_t.npy  ($d_{\mathrm{covis}}$, distance-to-boundary in pixels)

### 4.3 Reprojection-error distribution targets

Distribution target:
- $E_u(x,t)=E_{u,\mathrm{bi}}(x,t)$
- $y_u(x,t)=\log(E_u(x,t)+\varepsilon_u)$

Derived runtime scalars:
- median estimate: $\hat{e}_{u,\mathrm{med}}=\max(\exp(\hat{\mu}_u)-\varepsilon_u,0)$
- risk estimate: $\hat{e}_{u,\mathrm{risk}}^{(q)}=\max\!\left(\exp\!\big(\hat{\mu}_u+t_{\nu}^{-1}(q)\hat{\sigma}_u\big)-\varepsilon_u,0\right)$
- compatibility normalized risk:
  $$
  \hat{e}_{u,\mathrm{risk,norm}}=\operatorname{clamp}\!\left(\frac{\hat{e}_{u,\mathrm{risk}}^{(q)}}{u_{\mathrm{scale}}},0,1\right)
  $$

Save:
- `labels/e_u_t.npy`
- `labels/y_u_t.npy`
- `meta/u_scale.npy` where $u_{\mathrm{scale}}$ is a robust scale (default: P95 of $E_u$ on train split)

---

## Phase 5 — ConfidenceNet input feature construction

File naming convention (labels + masks):
- <prefix>_<name>_<frame>.npy
- example: view_e_u_000123.npy

All features are per-pixel channels computed at the target resolution for each frame.
Motion-compensated residual features are mandatory in this pipeline.

Recommended features (base $C_{\mathrm{in}} = 12$):
1) $\rho_{\mathrm{norm},t}$ (normalized inverse depth at $t$; gives the model the current geometric scale)
2) $g\rho_t = \lVert\nabla \rho_t\rVert$ (depth gradients at $t$; strong occlusion/boundary cues)
3) rho_resid_prev_filled_mc  (filled depth MC residual from Phase 3.5)
4) rho_resid_next_filled_mc  (filled depth MC residual from Phase 3.5)
5) $Y_t$ (current luminance; texture/flatness context)
6) $gY_t = \lVert\nabla Y_t\rVert$ (image gradients; boundary alignment cues)
7) Y_resid_prev_filled_mc  (online after augmentation, with explicit invalid fill)
8) Y_resid_next_filled_mc  (online after augmentation, with explicit invalid fill)
9) valid_prev_mc  (valid mask for prev MC warp)
10) valid_next_mc  (valid mask for next MC warp)
11) $u_{\mathrm{norm}} = 2\left(\dfrac{u}{W-1}\right) - 1$
12) $v_{\mathrm{norm}} = 2\left(\dfrac{v}{H-1}\right) - 1$
Optional 13) $\mathrm{textureness}_t = w_{\mathrm{tex}}$ (or $m_{\mathrm{tex}}$) from Phase 4.1 for explicit low-texture awareness ($C_{\mathrm{in}} = 13$ if enabled)

Normalization:
- $\rho_{\mathrm{norm},t} = \operatorname{clamp}(\rho_t / \rho_{\mathrm{scale}}, 0, 1)$, tune $\rho_{\mathrm{scale}}$ from depth range
- For Y residuals use local contrast normalization (stabilize exposure shifts):
  - $Y^\prime = \dfrac{Y - \mu_{\mathrm{local}}}{\sigma_{\mathrm{local}} + \varepsilon}$
- $\rho_{\mathrm{resid},*,\mathrm{filled,mc}}$: normalize by robust training scale (for example P95), then clamp to $[0,1]$
- $Y_{\mathrm{resid},*,\mathrm{filled,mc}}$: clamp to $[0,1]$ if needed
- valid_*_mc are binary $\{0,1\}$

Notes:
- MC residual channels remove expected parallax under camera motion and concentrate on inconsistency.
- Keep residual magnitude and validity channels separate; invalid warps should remain explicit evidence.
- Use Depth Pro inverse-depth for $g\rho$ channels at train and inference (avoid GT feature leakage).
- Use precomputed g_invdepth for $g\rho$ channels (avoid recomputing gradients in the dataloader).
- Keep only $g\rho_t$ in the base stack; neighbor depth-edge channels were removed to reduce redundancy and temporal leakage quirks.
- Optional textureness channel is recommended when reprojection supervision includes photometric or mixed cues in weak-texture footage.
- Update stem conv input channels to match the configured feature count ($C_{\mathrm{in}} = 12$ base, $13$ with textureness).

## Pose source policy for MC features

Training on TartanAir v2 (perfect poses):
- Build MC features from a required source mixture:
  - GT relative poses $T_{t-1 \to t}$, $T_{t+1 \to t}$ from poses.npy
  - GT poses with realistic perturbations (small noise + occasional outliers)
  - frozen MambaPose predictions (cached precompute)
- Train with this mixture so uncertainty heads see pose-induced residual failures, not only GT-pose residuals.

Inference on in-the-wild video (no external poses):
- Stage 1 (pose bootstrap): run MambaPose using bootstrap static masks that do not depend on ConfidenceNet outputs
  (must include epipolar-aware flow gating: valid-flow mask + non-zero flow lower bound + epipole-distance rejection; see `pose_ssm.md` and `refiner_ssm.md` Section 4.1b).
- Stage 2 (scale alignment): align bootstrap poses to Depth Pro geometry using the Scale Alignment Logic
  in `refiner_ssm.md` Section 4.1b to obtain $\hat{T}_{\mathrm{aligned}}$.
- Stage 3 (confidence): build MC features from $\hat{T}_{\mathrm{aligned}}$ and run ConfidenceNet.
- Optional Stage 4 (one refinement pass): rebuild static masks from predicted confidence and rerun MambaPose + alignment once.
  This pass is optional and should not be required for baseline inference.

Inference with external poses:
- Use external poses to build MC features (preferred).

---

## Phase 6 — ConfidenceNet architecture (shared trunk + multi-head)

Purpose: define a lightweight shared backbone that predicts depth accuracy, covisibility,
occlusion boundaries, and reprojection error from the per-pixel feature stack.

Shared trunk:
- Stem: $\operatorname{Conv}(C_{\mathrm{in}} \to 32)$
- Context: small dilated/residual stack ($d=1,2,4$)
- Encoder-decoder: 3-level U-Net (lightweight)

Heads:
- Head metric mean: $1$ch linear $\to \hat{\mu}_m$ (mean of $\log(E_{\mathrm{rel}}+\varepsilon_m)$)
- Head metric logvar: $1$ch linear $\to \hat{v}_m$ with mandatory bounded variance
  $$
  \hat{\sigma}_m=\exp\!\left(0.5\cdot\operatorname{clamp}\!\big(\hat{v}_m,\ v_{m,\min},\ v_{m,\max}\big)\right)
  $$
- Boundary feature branch: lightweight conv head producing boundary-aware features for covis heads
- Head covis prev: $1$ch sigmoid $\to c_{\mathrm{covis,sharp,prev}}$ (direction-aware, boundary-aware)
- Head covis next: $1$ch sigmoid $\to c_{\mathrm{covis,sharp,next}}$ (direction-aware, boundary-aware)
- Head boundary (aux): $1$ch sigmoid $\to \hat{b}_{\mathrm{covis}}$ (occlusion boundary regularizer + refiner cue)
- Head eu_mean: $1$ch linear $\to \hat{\mu}_u$ (mean of $\log(E_u+\varepsilon_u)$)
- Head eu_logvar: $1$ch linear $\to \hat{v}_u$ with mandatory bounded variance
  $$
  \hat{\sigma}_u=\exp\!\left(0.5\cdot\operatorname{clamp}\!\big(\hat{v}_u,\ v_{u,\min},\ v_{u,\max}\big)\right)
  $$

Optional simplification path (non-default):
- If boundary supervision cost dominates and the head is only used as an upsampling edge prior, replace $\hat{b}_{\mathrm{covis}}$ with a deterministic proxy:
  - $b_{\mathrm{proxy}}=\mathrm{normalize}(g\rho_t)$ or $\mathrm{normalize}(gY_t)$
- Keep learned boundary head only when explicit occlusion-boundary semantics are required.

Compatibility exports:
- $\hat{e}_{u,\mathrm{med}}=\max(\exp(\hat{\mu}_u)-\varepsilon_u,0)$ (mandatory default export)
- $\hat{e}_{m,\mathrm{med}}=\max(\exp(\hat{\mu}_m)-\varepsilon_m,0)$ (mandatory default export)
- legacy compatibility export only: $\hat{e}_{u,\mathrm{risk,norm}}=\operatorname{clamp}(\hat{e}_{u,\mathrm{risk}}^{(q)}/u_{\mathrm{scale}},0,1)$

Post-processing:
- no fixed posthoc subtraction ($\hat{c}_{\mathrm{covis}} - \beta \hat{b}_{\mathrm{covis}}$) in the upgraded recipe
- covis sharpness is learned inside directional covis heads with boundary-weighted supervision
- $c_{\mathrm{covis,sharp,bi}} = \max\!\big(c_{\mathrm{covis,sharp,prev}}, c_{\mathrm{covis,sharp,next}}\big)$

---

## Phase 6b — Downstream SSM input pack (low-res, 11ch total; optimized)

Compute per frame $t$ at SSM low resolution. This pack condenses reliability, geometry, and dynamics into the most orthogonal signals possible to save VRAM and improve training convergence.

Input Features (11 channels):

1) $\rho_{\mathrm{in,low}}(t)$: normalized inverse depth (raw geometry).
   - preprocessing: $\dfrac{\log(\rho_{\mathrm{pro,low}} + \varepsilon) - \mu}{\sigma}$

2) $z_{u,\mathrm{risk,low}}(t)$: standardized log-risk reprojection feature (Safety Signal).
   - production definition:
     $$
     \hat{e}_{u,\mathrm{risk}}^{(q)}=\max\!\left(\exp\!\big(\hat{\mu}_u+t_{\nu}^{-1}(q)\hat{\sigma}_u\big)-\varepsilon_u,\ 0\right)
     $$
     $$
     z_{u,\mathrm{risk}}=\frac{\log(\hat{e}_{u,\mathrm{risk}}^{(q)}+\varepsilon_u)-\mu_{u,\log\mathrm{risk,train}}}{\sigma_{u,\log\mathrm{risk,train}}}
     $$
   - use $z_{u,\mathrm{risk}}$ as the actual SSM feature (unclamped standardized log-space risk).
   - keep $\hat{e}_{u,\mathrm{risk,norm}}$ only for backward-compatible exports/diagnostics.

3) $\mathrm{support}_{\mathrm{low}}(t)$: canonical temporal trust scalar.
   - definition:
     $$
     \mathrm{support}=\mathrm{valid}_{\mathrm{temporal}}\cdot c_{\mathrm{covis,sharp,bi}}\cdot \hat{p}_{\mathrm{safe}}\cdot w_{\mathrm{pose}}
     $$
   - if $\mathrm{valid}_{\mathrm{temporal}}=0$, force $\mathrm{support}=0$.

4) $r_{\mathrm{temporal,low}}(t)$: occlusion-robust disagreement (strict min-over-valid directions).
   - why: primary signal for "does the geometry align?".

5) $r_{\mathrm{temporal,max,low}}(t)$: dynamic-sensitive disagreement (max-over-valid directions).
   - why: replaces raw directional $r_{\mathrm{prev}}/r_{\mathrm{next}}$ in the Refiner SSM input. If max is high but min is low, it is likely occlusion. If min is also high (or max is huge), it is likely a dynamic object.

6) $\mathrm{valid}_{\mathrm{prev,low}}(t)$: validity mask ($0/1$).

7) $\mathrm{valid}_{\mathrm{next,low}}(t)$: validity mask ($0/1$).

8) $m_{\mathrm{dyn,low}}(t)$: dynamic probability mask (heuristic precompute).

9) $Y_{\mathrm{low}}(t)$: appearance context (luminance).

10) $gY_{\mathrm{low}}(t)$: texture gradients (edges).

11) $f_{\mathrm{flicker,low}}(t)$: symmetric flicker proxy.

Outputs passed to downstream losses (but NOT concatenated into the Refiner SSM input):
- $\hat{e}_{m,\mathrm{risk,norm}}(t)$: used for $w_{\mathrm{anchor,frame}}$ (do-no-harm weighting, default Robust V3 Option A).
- $\hat{p}_{\mathrm{metric,safe}}(t)$: optional alternative for $w_{\mathrm{anchor,frame}}$ (Option B).
- $\hat{b}_{\mathrm{covis}}(t)$: used for convex upsampling guidance and $L_{\mathrm{edge,align}}$.

Directional disagreement construction (precompute logic):
1) compute $r_{\mathrm{prev,raw}}$ and $r_{\mathrm{next,raw}}$ using aligned poses (GT/external poses, or MambaPose + scale alignment).
2) clip raw disagreement:
   - $r_{\mathrm{prev,clip}}=\min(r_{\mathrm{prev,raw}}, r_{\max})$
   - $r_{\mathrm{next,clip}}=\min(r_{\mathrm{next,raw}}, r_{\max})$
3) condense via masked reductions:
   - $\mathrm{valid}_{\mathrm{temporal,low}} = \mathrm{valid}_{\mathrm{prev}} \lor \mathrm{valid}_{\mathrm{next}}$
   - $r_{\mathrm{temporal,low}} = \mathrm{masked\_min}(\{r_{\mathrm{prev,clip}},r_{\mathrm{next,clip}}\},\{\mathrm{valid}_{\mathrm{prev}},\mathrm{valid}_{\mathrm{next}}\},\mathrm{fill}=0)$
   - $r_{\mathrm{temporal,max,low}} = \mathrm{masked\_max}(\{r_{\mathrm{prev,clip}},r_{\mathrm{next,clip}}\},\{\mathrm{valid}_{\mathrm{prev}},\mathrm{valid}_{\mathrm{next}}\},\mathrm{fill}=0)$
   - downsampling rule (required for these reduced channels): use validity-weighted pooling, not naive averaging:
     $$
     r_{\mathrm{low}}=\frac{\operatorname{avgpool}(m\cdot r)}{\operatorname{avgpool}(m)+\varepsilon_{\mathrm{red}}},\qquad
     m_{\mathrm{low}}=\mathbf{1}[\operatorname{maxpool}(m)>0]
     $$
     with $(r,m)\in\{(r_{\mathrm{temporal}},\mathrm{valid}_{\mathrm{temporal}}),(r_{\mathrm{temporal,max}},\mathrm{valid}_{\mathrm{temporal}})\}$.
   - required downstream handling: always concatenate or multiply by validity channels before any pooling/convolution using reduced residuals.
4) hard defaults for unsupervised/unsupported pixels:
   - if $\mathrm{valid}_{\mathrm{temporal,low}}=0$, force $\hat{p}_{\mathrm{safe}}=0$, $\hat{e}_{u,\mathrm{risk,norm}}=1$, $z_{u,\mathrm{risk}}=z_{u,\mathrm{risk,max}}$, and $\mathrm{support}_{\mathrm{low}}=0$.
   - NaN-safety rule: any loss/statistic on these tensors must use masked finite reductions.

Why this looks better:
- Ortho-normalization: avoids correlated duplicates from separate warp-safety sigmoid and reprojection magnitude heads.
- Explicit directionality: uses best-case ($r_{\min}$) and worst-case ($r_{\max}$) error plus validity flags, instead of forcing the SSM to infer directionality from redundant raw channels.
- VRAM savings: removes dense correlated channels across time, reducing memory bandwidth and improving effective batch/window scaling.

Symmetric flicker proxy (bidirectional, validity-aware):
- $\rho_{\mathrm{resid,prev,abs}} = \left|\rho_{\mathrm{resid,prev,filled,mc,low}}\right|$
- $\rho_{\mathrm{resid,next,abs}} = \left|\rho_{\mathrm{resid,next,filled,mc,low}}\right|$
- $\rho_{\mathrm{resid,bi}} = \operatorname{where}\!\left(\mathrm{valid}_{\mathrm{prev,low}}\cdot\mathrm{valid}_{\mathrm{next,low}}=1,\ 0.5\left(\rho_{\mathrm{resid,prev,abs}}+\rho_{\mathrm{resid,next,abs}}\right),\ \operatorname{where}\!\left(\mathrm{valid}_{\mathrm{prev,low}}=1,\ \rho_{\mathrm{resid,prev,abs}},\ \operatorname{where}(\mathrm{valid}_{\mathrm{next,low}}=1,\ \rho_{\mathrm{resid,next,abs}},\ 0)\right)\right)$
- $f_{\mathrm{flicker,low}} = c_{\mathrm{covis,sharp,bi,low}}\cdot \min\!\left(1,\ \rho_{\mathrm{resid,bi}} / \rho_{\mathrm{resid,scale}}\right)$

Artifact contract notes:
- Confidence precompute artifacts for downstream SSM/losses (`confidence/pred/`) still include the full ConfidenceNet outputs (including auxiliary heads); the Refiner SSM input pack is a subset constructed from them:
  - `<prefix>_eu_mu_<frame>.npy`
  - `<prefix>_eu_logvar_<frame>.npy`
  - `<prefix>_e_u_med_<frame>.npy`
  - `<prefix>_e_u_risk_q95_<frame>.npy`
  - `<prefix>_z_u_risk_<frame>.npy`
  - `<prefix>_p_safe_<frame>.npy`
  - `<prefix>_support_<frame>.npy`
  - `<prefix>_m_mu_<frame>.npy`
  - `<prefix>_m_logvar_<frame>.npy`
  - `<prefix>_e_m_med_<frame>.npy`
  - `<prefix>_e_m_risk_q90_<frame>.npy` (or `_q95_` for strict mode)
  - `<prefix>_p_metric_safe_<frame>.npy`
  - `<prefix>_b_covis_<frame>.npy`
  - `<prefix>_c_covis_sharp_bi_<frame>.npy`
  - `<prefix>_r_temporal_<frame>.npy`
  - `<prefix>_r_temporal_max_<frame>.npy`
  - `<prefix>_warp_valid_prev_<frame>.npy`
  - `<prefix>_warp_valid_next_<frame>.npy`
  - optional pass-through geometry artifacts produced by MambaPose/external pose precompute:
    - `<prefix>_pose_rel_<frame>.npy`  (6-DoF relative pose estimate, e.g., se(3) vector)
    - `<prefix>_pose_mu_<frame>.npy`
    - `<prefix>_pose_logvar_<frame>.npy`
    - `<prefix>_w_pose_<frame>.npy`
    - `<prefix>_r_warp_hat_prev_<frame>.npy`
    - `<prefix>_r_warp_hat_next_<frame>.npy`
- Backward-compatibility note:
  - if legacy consumers require `*_logsigma_*`, export `0.5 * logvar` as an alias only; canonical contract is `logvar`.
- Any confidence/e_u calibration must be applied before writing these artifacts; the Refiner SSM does not recalibrate them.
- Any metric uncertainty calibration ($(a,b,c)$ on $\mu_m,\sigma_m$) must be applied before writing metric artifacts.
- MC feature precompute artifact contract for ConfidenceNet input (`confidence/mc/`):
  - `<prefix>_rho_resid_prev_filled_<frame>.npy`
  - `<prefix>_rho_resid_next_filled_<frame>.npy`
  - `<prefix>_mc_valid_prev_<frame>.npy`
  - `<prefix>_mc_valid_next_<frame>.npy`
- $Y/gY/Y_{\mathrm{resid},*}$ are computed online in the dataloader after photometric augmentation.

---

## Phase 6c — Mamba Pose Integration (SSM Geometry Fallback)

Goal:
- Provide explicit relative-pose estimation ($\hat{T}_{t-1 \to t}$) to drive MC features and SSM warping when external poses are unavailable.

Architecture:
- Refer to `pose_ssm.md` for the full MambaPose specification, losses, and training details.
- This module is trained/precomputed separately but acts as a critical dependency for the ConfidenceNet inference path on in-the-wild video.

In-the-wild workflow (ConfidenceNet + MambaPose):
1) Ingest $\mathrm{RGB}_{t-1}$, $\mathrm{RGB}_t$ and Depth Pro inverse depth $\rho_{\mathrm{pro},t-1}$, $\rho_{\mathrm{pro},t}$
2) Pose bootstrap: run MambaPose with confidence-free but epipolar-aware flow-gated masks (no confidence dependency) to get $\hat{T}_{\mathrm{raw}}$.
3) Run translation-scale alignment (`refiner_ssm.md`, Section 4.1b) on $\hat{T}_{\mathrm{raw}}$ to produce $\hat{T}_{\mathrm{aligned}}$.
4) Online feature generation: use $\hat{T}_{\mathrm{aligned}}$ to compute the MC feature stack ($\rho_{\mathrm{resid,filled,mc}}$, $\mathrm{valid}_{\mathrm{mc}}$) required by ConfidenceNet (Phase 5).
5) SSM input generation: use $\hat{T}_{\mathrm{aligned}}$ to compute directional temporal disagreement for the Refiner
   ($\hat{r}_{\mathrm{warp,prev}}$, $\hat{r}_{\mathrm{warp,next}}$, $r_{\mathrm{temporal}}$, $r_{\mathrm{temporal,max}}$, $\mathrm{valid}_{\mathrm{prev}}$, $\mathrm{valid}_{\mathrm{next}}$; saved as `warp_valid_*` artifacts).
6) Optional refinement pass: after ConfidenceNet predicts static/high-confidence masks, rerun steps 2-5 once for tighter geometry.
   - Safety gate: this pass is enabled only if validation shows non-increasing static-mask warp residual and non-degrading $\hat{p}_{\mathrm{safe}}$ coverage (see Proof Obligations).

Runtime contract:
- If poses+K are available: use them.
- If unavailable: use MambaPose $\hat{T}$.
- Always output the directional temporal set ($\mathrm{prev}/\mathrm{next}/\min/\max$ + validity) to the Refiner (abstracting away the source).

---

## Phase 7 — Training losses

Purpose: define how each head is supervised and how regularizers encourage stable,
edge-respecting confidence maps. Each loss directly teaches a specific behavior.

Use the explicit masks below; do not assume m_gt-only masking for all terms.

Masking policy (important):
- $m_{\mathrm{base}} = m_{\mathrm{gt}}$
- $m_{eu} = \mathrm{valid}_{\mathrm{temporal}}$ (at least one GT-visible temporal support direction)
- $m_{eu,\mathrm{invalid}} = m_{\mathrm{base}}\cdot(1-m_{eu})$
- $m_{\mathrm{metric}} = m_{\mathrm{gt}}$
- $L_{\mathrm{metric,nll}}$ and $L_{\sigma_m}$ must use mask $m_{\mathrm{metric}}$ only (no temporal/covisibility dependency).
- $L_{eu,\mathrm{nll}}$ must use mask $m_{\mathrm{base}}\cdot m_{eu}$ with mandatory soft texture weighting (no hard texture gate).
- Required contract for $m_{eu,\mathrm{invalid}}$ pixels: runtime defaults must force $\hat{p}_{\mathrm{safe}}=0$ and pessimistic risk exports.
- Temporal consistency masks:
  - $L_{\mathrm{conf,temp,m}}$ uses $m_{\mathrm{base}}\cdot M_{\mathrm{prev}}.v_{\mathrm{flag}}$
  - $L_{\mathrm{conf,temp,bnd}}$ uses $m_{\mathrm{base}}\cdot M_{\mathrm{prev}}.v_{\mathrm{flag}}$
  - $L_{\mathrm{conf,temp,eu}}$ uses $m_{\mathrm{base}}\cdot M_{\mathrm{prev}}.v_{\mathrm{flag}}$

Depth confidence supervision (default):
- Metric heteroscedastic NLL head (Student-$t$ in log-error space; mandatory default):
  $$
  y_m=\log(E_{\mathrm{rel}}+\varepsilon_m),\qquad
  v_m=\operatorname{clamp}(\hat{v}_m,\ v_{m,\min},\ v_{m,\max}),\qquad
  \sigma_m=\exp(0.5\,v_m)
  $$
  $$
  L_{\mathrm{metric,nll}} =
  \operatorname{mean}\!\left(
  m_{\mathrm{metric}}
  \left[
  0.5\,v_m +
  \frac{\nu+1}{2}\log\!\left(1+\frac{(y_m-\mu_m)^2}{\nu\,\exp(v_m)}\right)
  \right]
  \right)
  $$
  $$
  L_{\sigma_m}=\operatorname{mean}\!\left(m_{\mathrm{metric}}\cdot \exp(v_m)\right)
  $$
  with small $\lambda_{\sigma_m}$.
  Stability requirement:
  - optimize in $v=\log(\sigma^2)$ space (this contract) and clamp only $v$, not residuals.
  - this avoids hard floor pinning from $\sigma=\operatorname{softplus}(s)+\sigma_{\min}$ that can produce unstable gradients under large $(y-\mu)$ mismatch.
Notes:
- Temporal reliability comes from the reprojection-error distribution $(\hat{\mu}_u,\hat{\sigma}_u)$, not a separate sigmoid head.
- Per-frame anchoring / do-no-harm behavior must use the derived metric-risk weight from $(\hat{\mu}_m,\hat{\sigma}_m)$.

Covisibility:
Define weights:
- $m_{\mathrm{occ,prev}} = 1 - M_{\mathrm{prev}}.v_{\mathrm{flag}}$
- $m_{\mathrm{occ,next}} = 1 - M_{\mathrm{next}}.v_{\mathrm{flag,next}}$
- $w_{\mathrm{class,prev}} = 1 + (w_{\mathrm{pos}} - 1)\,m_{\mathrm{occ,prev}}$, with $w_{\mathrm{pos}} = 3.0$
- $w_{\mathrm{class,next}} = 1 + (w_{\mathrm{pos}} - 1)\,m_{\mathrm{occ,next}}$, with $w_{\mathrm{pos}} = 3.0$
- $w_{\mathrm{bnd}} = 1 + \lambda \exp(-d_{\mathrm{covis}}/\sigma)$, with $\lambda = 2.0,\ \sigma = \max(1, \mathrm{covis\_band\_px}/2)$

Weighted loss:
$$
L_{\mathrm{covis,prev}} = \operatorname{mean}\!\left(m_{\mathrm{gt}}\,w_{\mathrm{class,prev}}\,w_{\mathrm{bnd}}\,\operatorname{BCE}(c_{\mathrm{covis,sharp,prev}}, c^*_{\mathrm{covis,prev}})\right)
$$
$$
L_{\mathrm{covis,next}} = \operatorname{mean}\!\left(m_{\mathrm{gt}}\,w_{\mathrm{class,next}}\,w_{\mathrm{bnd}}\,\operatorname{BCE}(c_{\mathrm{covis,sharp,next}}, c^*_{\mathrm{covis,next}})\right)
$$
$$
L_{\mathrm{covis}} = 0.5\,(L_{\mathrm{covis,prev}} + L_{\mathrm{covis,next}})
$$
(teaches visibility with emphasis on occlusions and edge cases)

Directional-boundary upgrade:
- feed boundary features into both covis heads (direction-specific), rather than subtracting a shared boundary map posthoc.
- keep boundary-weighted covis loss ($w_{\mathrm{bnd}}$) as the primary sharpening mechanism.

Boundary head (auxiliary):
$$
L_{\mathrm{boundary}} = \operatorname{BCE}(\hat{b}_{\mathrm{covis}}, b^*_{\mathrm{covis}})
$$
(regularizes boundary features and provides downstream edge prior)

Heteroscedastic reprojection uncertainty (Student-t in log-error space; mandatory default):
$$
y_u = \log(E_u+\varepsilon_u),\qquad
v_u=\operatorname{clamp}(\hat{v}_u,\ v_{u,\min},\ v_{u,\max}),\qquad
\sigma_u=\exp(0.5\,v_u)
$$
Define per-pixel NLL term:
$$
\ell_{eu}=
w_{eu}\left[
0.5\,v_u + \frac{\nu+1}{2}\log\!\left(1+\frac{(y_u-\mu_u)^2}{\nu\,\exp(v_u)}\right)
\right]
$$
Use masked finite reduction (required):
$$
L_{eu,\mathrm{nll}}=
\frac{\sum \ell_{eu}}{\sum w_{eu}+\varepsilon_{\mathrm{red}}},
\quad
w_{eu}=m_{\mathrm{base}}m_{eu}(a+b\,w_{\mathrm{tex}})
$$
where $w_{\mathrm{tex}}\in[0,1]$ is used by default and $a>0$ keeps low-texture supervision active.

Uncertainty anti-cheating regularization:
$$
L_{\sigma}=\frac{\sum(m_{\mathrm{base}}m_{eu}\cdot \exp(v_u))}{\sum(m_{\mathrm{base}}m_{eu})+\varepsilon_{\mathrm{red}}}
$$
with small weight $\lambda_{\sigma}\in[10^{-4},10^{-3}]$.
Stability requirement:
- initialize $v_u$ and $v_m$ near $\log(0.25^2)$ and keep $v$ bounds active from step 0.
- if early training is unstable, apply a short warmup on $\lambda_{eu}$ / $\lambda_{\mathrm{metric,nll}}$ before full NLL weight.

Weak invalid-pixel default supervision (required):
$$
\mu_{u,\mathrm{default}}=\log(E_{u,\max}+\varepsilon_u),\qquad
L_{eu,\mathrm{invalid}}=
\frac{\sum\!\left(m_{eu,\mathrm{invalid}}\cdot |\mu_u-\mu_{u,\mathrm{default}}|\right)}
{\sum m_{eu,\mathrm{invalid}}+\varepsilon_{\mathrm{red}}}
$$
Use low weight $\lambda_{eu,\mathrm{invalid}}\ll\lambda_{eu}$ so valid-temporal supervision remains dominant.

Normal-logspace NLL is a legacy ablation path only and is not part of the default pipeline contract.

Edge-aware smoothness (confidence maps):
$$
L_{\mathrm{smooth}} = \operatorname{mean}\!\left(\lVert\nabla \mu_u\rVert e^{-\alpha gY_t}\right)
+ 0.5\,\operatorname{mean}\!\left(\lVert\nabla \mu_m\rVert e^{-\alpha gY_t}\right)
+ 0.5\,\operatorname{mean}\!\left(\lVert\nabla \hat{c}_{\mathrm{covis,sharp,prev}}\rVert e^{-\alpha gY_t}\right)
+ 0.5\,\operatorname{mean}\!\left(\lVert\nabla \hat{c}_{\mathrm{covis,sharp,next}}\rVert e^{-\alpha gY_t}\right)
+ 0.1\,\operatorname{mean}\!\left(\lVert\nabla v_u\rVert e^{-\alpha gY_t}\right)
+ 0.1\,\operatorname{mean}\!\left(\lVert\nabla v_m\rVert e^{-\alpha gY_t}\right)
$$
(suppresses speckle while preserving edges)
Suggested $\alpha$: $10$ (tune)
Notes:
- If $\alpha$ is too high, confidence can copy image texture edges (mask-like behavior on flat but textured regions).
- Monitor gradient norms of $\mu_u$ and $\mu_m$ during training; if they spike with image texture, lower $\alpha$ or reduce $\lambda_{\mathrm{smooth}}$.

Motion-compensated temporal consistency (apply to per-frame heads only):
- Metric mean temporal consistency (optional):
  - $\mu_{m,\mathrm{prev}\to t}(x,t) = \operatorname{sample}(\hat{\mu}_m(t-1), u_{\mathrm{prev}}(x,t), v_{\mathrm{prev}}(x,t))$
  - $\mathrm{valid}_{\mathrm{prev}} = m_{\mathrm{base}}\cdot M_{\mathrm{prev}}.v_{\mathrm{flag}}(x,t)$
  - $L_{\mathrm{conf,temp,m}} = \operatorname{mean}\!\left(\mathrm{valid}_{\mathrm{prev}}\cdot \left|\hat{\mu}_m(x,t) - \mu_{m,\mathrm{prev}\to t}(x,t)\right|\right)$
- Optional boundary temporal stability:
  - $b_{\mathrm{prev}\to t}(x,t) = \operatorname{sample}(\hat{b}_{\mathrm{covis}}(t-1), u_{\mathrm{prev}}(x,t), v_{\mathrm{prev}}(x,t))$
  - $L_{\mathrm{conf,temp,bnd}} = \operatorname{mean}\!\left(\mathrm{valid}_{\mathrm{prev}}\cdot \left|\hat{b}_{\mathrm{covis}}(x,t) - b_{\mathrm{prev}\to t}(x,t)\right|\right)$
- Optional reprojection-error temporal stability:
  - $\mu_{u,\mathrm{prev}\to t}(x,t) = \operatorname{sample}(\hat{\mu}_u(t-1), u_{\mathrm{prev}}(x,t), v_{\mathrm{prev}}(x,t))$
  - $L_{\mathrm{conf,temp,eu}} = \operatorname{mean}\!\left(\mathrm{valid}_{\mathrm{prev}}\cdot \left|\hat{\mu}_u(x,t) - \mu_{u,\mathrm{prev}\to t}(x,t)\right|\right)$
- Do NOT apply this loss directly to $\hat{c}_{\mathrm{covis,sharp,prev}}/\hat{c}_{\mathrm{covis,sharp,next}}$ (pair semantics change across timesteps).
- implementation note: compute adjacent center-frame forwards (center $=t$ and center $=t-1$), then warp $t-1$ predictions into $t$.

Total:
$$
L_{\mathrm{total}} =
\lambda_{\mathrm{metric}}L_{\mathrm{metric,nll}}
+ \lambda_{\mathrm{covis}}L_{\mathrm{covis}}
+ \lambda_{\mathrm{boundary}}L_{\mathrm{boundary}}
+ \lambda_{eu}L_{eu,\mathrm{nll}}
+ \lambda_{eu,\mathrm{invalid}}L_{eu,\mathrm{invalid}}
+ \lambda_{\sigma}L_{\sigma}
+ \lambda_{\sigma_m}L_{\sigma_m}
+ \lambda_{\mathrm{conf,temp,m}}L_{\mathrm{conf,temp,m}}
+ \lambda_{\mathrm{conf,temp,bnd}}L_{\mathrm{conf,temp,bnd}}
+ \lambda_{\mathrm{conf,temp,eu}}L_{\mathrm{conf,temp,eu}}
+ \lambda_{\mathrm{smooth}}L_{\mathrm{smooth}}
$$

Suggested start:
- $\lambda_{\mathrm{metric}}=1.0$, $\lambda_{\sigma_m}=10^{-4}$, $\lambda_{\mathrm{covis}}=1.0$, $\lambda_{\mathrm{boundary}}=0.25$, $\lambda_{eu}=0.75$, $\lambda_{eu,\mathrm{invalid}}=0.05$, $\lambda_{\sigma}=10^{-4}$, $\lambda_{\mathrm{conf,temp,m}}=0.0$, $\lambda_{\mathrm{conf,temp,bnd}}=0.0$, $\lambda_{\mathrm{conf,temp,eu}}=0.0$, $\lambda_{\mathrm{smooth}}=0.05$

---

## Phase 8 — Training strategy (TartanAir v2)

- Use diverse TartanAir v2 trajectories (indoor/outdoor, varying motion) to reduce overfitting.
- Compute $E_u$ labels from GT-pose-conditioned reprojection; do not rely on virtual-baseline scaling.
- Keep strict scene/env splits within TartanAir v2 (no leakage).
- Augment RGB before computing Y/gY and Y_resid_* channels:
  - compression artifacts (JPEG/H.264-like blockiness)
  - exposure flicker / gain shifts
  - blur, noise
  - mild sharpening halos
- Keep depth-based MC channels ($\rho_{\mathrm{resid},*,\mathrm{filled}}$, $\mathrm{valid}_*$) from offline precompute.
- Use temporally consistent augments across (t-1, t, t+1), with small per-frame exposure jitter.
- Script: scripts/confidence/train_confidence_net.py (enable --augment)
- Log grad_norm for confidence heads; watch for texture-copied confidence maps when tuning $\alpha$ and $\lambda_{\mathrm{smooth}}$.

---

## Phase 9 — Evaluation

Purpose: measure calibration, ranking quality, and downstream warp safety before deployment.

Depth + error:
- AUSE/sparsification on $E_{\rho}$ and $E_u$
- uncertainty quality for reprojection head:
  - NLL on $y_u=\log(E_u+\varepsilon_u)$
  - quantile coverage for $\hat{e}_{u,\mathrm{risk}}^{(q)}$ (for example $q=0.90,0.95$)
  - calibration curves for $\hat{p}_{\mathrm{safe}}(\delta u_{\mathrm{tol}})$
- uncertainty quality for metric head:
  - NLL on $y_m=\log(E_{\mathrm{rel}}+\varepsilon_m)$
  - quantile coverage for $\hat{e}_{m,\mathrm{risk}}^{(q)}$ (for example $q=0.90,0.95$)
  - calibration curves for $\hat{p}_{\mathrm{metric,safe}}(\delta_{\mathrm{rel,tol}})$

Covisibility head:
- accuracy vs $c^*_{\mathrm{covis,prev}}$ and $c^*_{\mathrm{covis,next}}$
- focus: disocclusions, thin structures, boundaries
- boundary head: F1 / precision / recall vs $b^*_{\mathrm{covis}}$

Downstream VR proxy:
- $c_{\mathrm{final}}$ from fusion of $c_{\mathrm{covis,sharp,bi}}$ and $\hat{p}_{\mathrm{safe}}$ in logit space to gate warping vs no-warp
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

Purpose: align predicted confidences/uncertainties with true error rates without retraining.

Distribution calibration on a validation set:
$$
\mu_{\mathrm{cal}} = a\mu_u + b,\qquad
\sigma_{\mathrm{cal}} = c\sigma_u
$$
with $(a,b,c)$ optimized by validation NLL.

Also calibrate:
- metric uncertainty head on $y_m$:
  $$
  \mu_{m,\mathrm{cal}} = a_m\mu_m + b_m,\qquad
  \sigma_{m,\mathrm{cal}} = c_m\sigma_m
  $$
  with $(a_m,b_m,c_m)$ optimized by validation NLL on $y_m$.
- covis head logits $\to$ calibrated $\hat{c}_{\mathrm{covis,sharp,prev}}$ and $\hat{c}_{\mathrm{covis,sharp,next}}$
- Production truth contract: derived probabilities and quantiles must come from calibrated $(\mu,\sigma)$ only.
- Do not apply isotonic remapping to $\hat{p}_{\mathrm{safe}}$ / $\hat{p}_{\mathrm{metric,safe}}$ in production when calibrated quantiles are also consumed downstream.
- Isotonic for $\hat{p}_{\mathrm{safe}}$ / $\hat{p}_{\mathrm{metric,safe}}$ is diagnostic-only to detect parametric misfit at fixed operating points.

Script: scripts/confidence/calibrate_confidence_net.py
Notes:
- For covisibility overconfidence, use --covis-calibration isotonic (monotonic post-hoc mapping).
- Keep $(\varepsilon_u,\varepsilon_m,\varepsilon_d)$ and log-space conventions consistent between training, calibration, and eval.

---

## Phase 11 — Proof obligations (must pass in CI)

### 11.1 Masked min/max correctness test (unit + property-based)
Construct synthetic tensors covering:
- one valid direction with raw value $>$ clip/sentinel max
- both invalid
- mixed validities across spatial neighborhoods

Required invariants:
- if exactly one direction is valid, `masked_min`/`masked_max` must equal that valid clipped raw value
- if neither is valid, outputs must remain finite and `valid_temporal=0`
- $r_{\mathrm{temporal}}$ and $r_{\mathrm{temporal,max}}$ must never contain NaN/Inf

### 11.2 Pose-Confidence closed-loop stability test
No external pose mode:
1) pass-1: MambaPose bootstrap $\rightarrow$ alignment $\rightarrow$ ConfidenceNet
2) pass-2: one optional confidence-informed refinement pass
3) assert pass-2 does not regress pass-1 on:
   - static-mask median $r_{\mathrm{warp,hat}}$
   - $\hat{p}_{\mathrm{safe}}$ coverage on held-out domain
   - downstream VR artifact proxy (hole area / artifact score)

### 11.3 Refiner do-no-harm under adversarial confidence corruption
Red-team confidence inputs:
- force $\hat{e}_{m,\mathrm{risk,norm}} \to 1$
- force $c_{\mathrm{covis,sharp,bi}} \to 1$
- force $w_{\mathrm{pose}} \to 1$ while perturbing poses

Required outcomes:
- drift metric remains bounded
- anchored-region mean $|\Delta\rho|$ stays below configured safety bound
- dynamic regions do not show systematic ghosting blow-up

---

## Training log fields (train_confidence_net.py)

The tqdm postfix during training reports per-batch loss terms (not epoch averages). All losses are
dimensionless and are averaged over valid pixels unless otherwise noted. Only `total` is used for
backprop; `gn` is a diagnostic.

Log fields:
- total: weighted sum of the losses used for backprop.
- m_nll: metric heteroscedastic NLL on $y_m=\log(E_{\mathrm{rel}}+\varepsilon_m)$.
- c: covisibility loss (combined prev/next heads vs targets), weighted BCE with boundary emphasis.
- b: occlusion boundary loss ($b_{\mathrm{covis}}$ vs target), BCE.
- eu_nll: heteroscedastic reprojection NLL on $y_u=\log(E_u+\varepsilon_u)$ (Student-t default).
- sreg: uncertainty regularizer on $\sigma_u$ (anti-inflation term).
- m_sreg: uncertainty regularizer on $\sigma_m$ (anti-inflation term).
- ct_m: optional motion-compensated temporal consistency loss for $\hat{\mu}_m$.
- ct_bnd: optional motion-compensated temporal consistency loss for $\hat{b}_{\mathrm{covis}}$.
- ct_eu: optional motion-compensated temporal consistency loss for $\hat{\mu}_u$.
- sm: edge-aware smoothness regularizer on $\mu_u$, $\mu_m$, and covis heads.
- gn_mu, gn_m: diagnostic only; mean spatial gradient magnitude of $\mu_u/\mu_m$ (not part of total).

Theoretical ranges and typical scales (very rough, per-batch):
- m_nll (metric heteroscedastic uncertainty on log metric error)
  - Theoretical range: $[0,+\infty)$
  - Typical scale: $\sim 0.2$-$2.0$ depending on $\nu$, clipping, and label spread
  - Objective: predict calibrated $(\mu_m,\sigma_m)$ for $y_m=\log(E_{\mathrm{rel}}+\varepsilon_m)$.
- c (covis weighted BCE)
  - Theoretical range: $[0,+\infty)$
  - Typical scale: $\sim 0.1$-$1.5$, can be higher due to boundary/occlusion weighting
  - Objective: c_covis_prev/c_covis_next should match covisibility targets (valid temporal warp).
- b (boundary BCE)
  - Theoretical range: $[0,+\infty)$
  - Typical scale: $\sim 0.05$-$0.8$ (often lower because boundary pixels are sparse)
  - Objective: predict occlusion boundary map b_covis.
- eu_nll (heteroscedastic uncertainty on log reprojection error)
  - Theoretical range: $[0,+\infty)$
  - Typical scale: $\sim 0.2$-$2.0$ depending on $\nu$, clipping, and label spread
  - Objective: predict calibrated $(\mu_u,\sigma_u)$ for $y_u=\log(E_u+\varepsilon_u)$.
- sreg (sigma regularizer)
  - Theoretical range: $[0,+\infty)$
  - Typical scale: small (weighted by $\lambda_{\sigma}$)
  - Objective: prevent trivial large-$\sigma_u$ solutions.
- m_sreg (metric sigma regularizer)
  - Theoretical range: $[0,+\infty)$
  - Typical scale: small (weighted by $\lambda_{\sigma_m}$)
  - Objective: prevent trivial large-$\sigma_m$ solutions.
- ct_m / ct_bnd / ct_eu (temporal consistency)
  - Theoretical range: $[0,+\infty)$
  - Typical scale: $\sim 0.01$-$0.5$
  - Objective: reduce flicker of per-frame heads under motion-compensated warping.
- sm (edge-aware smoothness)
  - Theoretical range: $[0,+\infty)$
  - Typical scale: $\sim 0.001$-$0.1$ (depends on image gradients)
  - Objective: keep uncertainty/confidence maps spatially smooth except at image edges.
- gn_mu / gn_m (grad norm diagnostic)
  - Theoretical range: non-negative
  - Typical scale: small and model-dependent
  - Objective: not optimized, just a metric.

Weighted objective (from training config):
$$
\mathrm{total} = \lambda_{\mathrm{metric}}m_{\mathrm{nll}} + \lambda_{\sigma_m}m_{\mathrm{sreg}} + \lambda_{\mathrm{covis}}c + \lambda_{\mathrm{boundary}}b + \lambda_{eu}eu_{\mathrm{nll}} + \lambda_{\sigma}sreg
+ \lambda_{\mathrm{conf,temp,m}}ct_{m}
+ \lambda_{\mathrm{conf,temp,bnd}}ct_{\mathrm{bnd}}
+ \lambda_{\mathrm{conf,temp,eu}}ct_{eu}
+ \lambda_{\mathrm{smooth}}sm
$$

---

## TODO checklist

Data
- [x] TartanAir v2 loader: RGB, GT depth, intrinsics, poses
- [x] Precompute Depth Pro depth/inv-depth
- [x] Build valid GT masks $m_{\mathrm{gt}}$
- [x] Precompute $M_{\mathrm{prev}}$ maps + $m_{\mathrm{covis,prev}}$ masks
- [ ] Precompute $M_{\mathrm{next}}$ maps + $m_{\mathrm{covis,next}}$ masks
- [ ] Precompute motion-compensated residual features ($\rho_{\mathrm{resid},*,\mathrm{filled}}$, $\mathrm{valid}_*$) from GT poses
- [ ] Compute $Y/gY/Y_{\mathrm{resid},*}$ online after photometric augmentation (dataloader path)
- [x] Enforce strict frustum/in-bounds checks in covisibility + $\hat{r}_{\mathrm{warp}}$

Labels
- [x] Replace virtual-baseline $E_u$ proxy with true pose-conditioned $E_u$ labels
- [ ] Generate heteroscedastic reprojection labels $(E_u,\ y_u)$ with GT-visibility-driven validity and clipped masked reduction ($E_{u,\max}$)
- [ ] Generate heteroscedastic metric labels $(E_{\mathrm{rel}},\ y_m)$ with mask $m_{\mathrm{metric}}=m_{\mathrm{gt}}$
- [ ] Generate bidirectional covis targets $c^*_{\mathrm{covis,prev}}/c^*_{\mathrm{covis,next}}$
- [x] Generate $b^*_{\mathrm{covis}}$ boundary targets + $d_{\mathrm{covis}}$ distance maps

Model
- [ ] Add position priors ($u_{\mathrm{norm}}, v_{\mathrm{norm}}$); use $C_{\mathrm{in}}=12$ base (or $13$ with textureness channel)
- [x] Replace unwarped temporal diff channels with mandatory MC residual channels
- [ ] Replace warp sigmoid head with $(\mu_u,\log\sigma_u)$ heteroscedastic heads
- [ ] Split covisibility into prev/next heads with bidirectional runtime fusion
- [x] Add occlusion boundary head ($\hat{b}_{\mathrm{covis}}$) + boundary-aware directional covis heads
- [ ] Integrate MambaPose artifacts (`pose_rel`, `pose_mu`, `pose_logvar`, `w_pose`) as external inputs (no joint pose head in ConfidenceNet)

Train/Eval
- [x] Train with augmentations
- [x] Temporal-consistent augmentations across 3-frame context
- [x] Boundary-weighted covisibility loss (class + edge weighting)
- [ ] Add motion-compensated temporal consistency loss for confidence maps
- [x] Evaluate AUSE + calibration + downstream VR proxy
- [x] Reliability + sparsification plots (matplotlib)
- [ ] Add distribution calibration for $(\mu_u,\sigma_u)$ on validation NLL
- [ ] Add distribution calibration for $(\mu_m,\sigma_m)$ on validation NLL
- [ ] Integrate upgraded runtime gating: canonical $\mathrm{support}=\mathrm{valid}_{\mathrm{temporal}}\cdot c_{\mathrm{covis,sharp,bi}}\cdot\hat{p}_{\mathrm{safe}}\cdot w_{\mathrm{pose}}$
- [ ] Track grad_norm of $\mu_u/\mu_m$ and tune $\alpha/\lambda_{\mathrm{smooth}}$ to avoid texture-copy artifacts
- [ ] Validate MambaPose external-artifact schema and stopgrad contracts in ConfidenceNet precompute/inference
