# confidence.md — Temporal ConfidenceNet (Dual Depth Confidence + Covisibility + Reprojection Error)

A lightweight offline temporal CNN that ingests Depth Pro outputs across 3 frames (t-1, t, t+1) plus cheap appearance/difference features, and predicts confidence signals used for temporal refinement and warp gating. A geometry-grounded Mamba pose branch predicts relative camera motion when external poses are unavailable.

Outputs:
- $\hat{c}_{\mathrm{warp}}(x,t) \in [0,1]$: per-pixel warp-safety confidence map (temporal reprojection reliability under camera motion)
- $\hat{c}_{\mathrm{metric}}(x,t) \in [0,1]$: per-pixel metric confidence map (Depth Pro metric accuracy at frame $t$)
- $\hat{c}_{\mathrm{covis,prev}}(x,t) \in [0,1]$: per-pixel probability that the 3D point at pixel $x$ in frame $t$ is visible when queried in frame $t-1$
- $\hat{c}_{\mathrm{covis,next}}(x,t) \in [0,1]$: per-pixel probability that the 3D point at pixel $x$ in frame $t$ is visible when queried in frame $t+1$
- $c_{\mathrm{covis,sharp,prev}}(x,t),\ c_{\mathrm{covis,sharp,next}}(x,t)$: direction-aware boundary-sharpened covisibility maps
- $c_{\mathrm{covis,sharp,bi}}(x,t) = \max\!\big(c_{\mathrm{covis,sharp,prev}}, c_{\mathrm{covis,sharp,next}}\big)$: bidirectional covisibility support map
- $\hat{b}_{\mathrm{covis}}(x,t) \in [0,1]$: per-pixel occlusion-boundary probability map (used to sharpen covis heads)
- $\hat{e}_u(x,t) \ge 0$: per-pixel expected reprojection error map in pixels (aux regression, improves calibration)
- $\hat{T}_{t-1 \to t} = (\hat{R}, \hat{t})$: estimated relative camera pose from MambaPose (one SE(3) transform for frame pair $t-1 \to t$)
- $\hat{q}_{\mathrm{pose}}(t) \in [0,1]$: scalar reliability of the predicted pose (often broadcast to an $H\times W$ map when saved alongside per-pixel artifacts)
- $\hat{r}_{\mathrm{warp,prev}}(x,t) \ge 0$: directional per-pixel disagreement map between frame $t$ and frame $t-1$ after warping with predicted pose
- $\hat{r}_{\mathrm{warp,next}}(x,t) \ge 0$: directional per-pixel disagreement map between frame $t$ and frame $t+1$ after warping with predicted pose
- $\hat{r}_{\mathrm{temporal}}(x,t) \ge 0$: occlusion-robust disagreement map $\min(\mathrm{prev}, \mathrm{next})$ with validity-aware masking
- $\hat{r}_{\mathrm{temporal,max}}(x,t) \ge 0$: dynamic-sensitive disagreement map $\max(\mathrm{prev}, \mathrm{next})$ with validity-aware masking
- $\mathrm{valid}_{\mathrm{prev}}(x,t),\ \mathrm{valid}_{\mathrm{next}}(x,t) \in \{0,1\}$: per-pixel directional temporal validity masks

Output contract (important):
- Pixel domain: $x=(u,v)$ indexes a pixel in the center frame $t$.
- Map outputs (all terms above with $(x,t)$) are dense per-pixel arrays for that frame (typically float32, shape $H_t \times W_t$ per frame; batched forms add batch/time axes).
- Pose outputs:
  - $\hat{T}_{t-1 \to t}$ is a single relative transform for the frame pair (not per pixel).
  - $\hat{q}_{\mathrm{pose}}(t)$ is a scalar per frame (not a per-pixel disagreement score).
- "Disagreement" means residual after motion compensation, not a frame-level scalar:
  - compute directional residual maps $r_{\mathrm{prev,raw}}(x,t)$ and $r_{\mathrm{next,raw}}(x,t)$ from warped neighbor-to-center comparisons.
  - apply validity gating:
    - $r_{\mathrm{prev,eff}} = \operatorname{where}(\mathrm{valid}_{\mathrm{prev}}=1,\ r_{\mathrm{prev,raw}},\ +\infty)$
    - $r_{\mathrm{next,eff}} = \operatorname{where}(\mathrm{valid}_{\mathrm{next}}=1,\ r_{\mathrm{next,raw}},\ +\infty)$
  - condense to two channels:
    - $\hat{r}_{\mathrm{temporal}} = \min(r_{\mathrm{prev,eff}}, r_{\mathrm{next,eff}})$
    - $\hat{r}_{\mathrm{temporal,max}} = \max(r_{\mathrm{prev,eff}}, r_{\mathrm{next,eff}})$
- Practical note: if an implementation needs finite tensors only, fill non-finite entries after masking (for example with $0$) while keeping validity masks explicit.

Runtime usage:
- Default gating uses logit-space fusion (not raw product):
  - $z_{\mathrm{final}} = w_d \cdot \ln\!\left(\dfrac{\hat{c}_{\mathrm{warp}}}{1-\hat{c}_{\mathrm{warp}}}\right) + w_c \cdot \ln\!\left(\dfrac{c_{\mathrm{covis,sharp,bi}}}{1-c_{\mathrm{covis,sharp,bi}}}\right) - w_u \cdot \hat{e}_{u,\mathrm{norm}} + b$
  - $c_{\mathrm{final}} = \sigma(z_{\mathrm{final}})$
  - equivalent shorthand: $\operatorname{logit}(p) = \ln\!\left(\dfrac{p}{1-p}\right)$
  - defaults: $w_d = w_c = w_u = 1,\ b = 0$ (or learn via $1 \times 1$ fusion head)
- Downstream weighting contract:
  - temporal weighting / multi-view weighting: $w_{\mathrm{temporal}} \approx \operatorname{stopgrad}\!\big(\hat{c}_{\mathrm{warp}} \cdot c_{\mathrm{covis,bi}}\big)$
  - per-frame do-no-harm anchor: $w_{\mathrm{anchor,frame}} \approx \operatorname{stopgrad}\!\big(\hat{c}_{\mathrm{metric}}\big)$

Notes:
- Confidence semantics are split by design (not optional):
  - $\hat{c}_{\mathrm{warp}}$: temporal warp reliability, supervised from reprojection error ($E_{u,\mathrm{bi}}$)
  - $\hat{c}_{\mathrm{metric}}$: per-frame metric correctness, supervised from metric depth error ($E_{\rho}$ or scale-normalized relative error)
- Calibrate warp confidence using an acceptable pixel reprojection tolerance $\delta u_{\mathrm{tol}}$ (not a guessed sigma).
- Covisibility is temporal (prev/next time neighbors), not left-right stereo visibility.
  - Direction convention: both covis heads are defined on pixels in frame $t$; they differ only by which neighbor frame is queried ($t-1$ vs $t+1$).
  - If you want higher confidence mass, increase $\delta u_{\mathrm{tol}}$ (less strict) and/or increase $\mathrm{covis\_band\_px}$.
- Auxiliary reprojection regression ($\hat{e}_u$) is the primary geometry-violation severity signal for SSM gating.
- $\hat{c}_{\mathrm{warp}}$ labels should be generated directly from true pixel reprojection error under GT pose, not from a virtual-baseline proxy.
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
- $E_{u,\mathrm{prev,raw}}(x,t)$: pixel reprojection error into frame $t-1$ (DepthPro vs GT)
- $E_{u,\mathrm{next,raw}}(x,t)$: pixel reprojection error into frame $t+1$ (DepthPro vs GT)
- $\mathrm{valid}_{\mathrm{prev}}(x,t)$: GT covisible + in-bounds checks (see Phase 4.1)
- $\mathrm{valid}_{\mathrm{next}}(x,t)$: GT covisible + in-bounds checks (see Phase 4.1)
- $E_{u,\mathrm{prev,eff}}(x,t) = \operatorname{where}(\mathrm{valid}_{\mathrm{prev}}(x,t), E_{u,\mathrm{prev,raw}}(x,t), +\infty)$
- $E_{u,\mathrm{next,eff}}(x,t) = \operatorname{where}(\mathrm{valid}_{\mathrm{next}}(x,t), E_{u,\mathrm{next,raw}}(x,t), +\infty)$
- $E_{u,\mathrm{bi}}(x,t) = \min\!\big(E_{u,\mathrm{prev,eff}}(x,t), E_{u,\mathrm{next,eff}}(x,t)\big)$
- $m_{eu}(x,t) = \mathbf{1}\!\left[E_{u,\mathrm{bi}}(x,t) < +\infty\right]$

Camera:
- $\delta u_{\mathrm{tol}}$: acceptable pixel error (e.g., $1.0$ px or $0.5$ px)
- $T_{t-1 \to t}$: relative camera transform from frame $t-1$ to $t$
- $T_{t \to t-1}$: relative camera transform from frame $t$ to $t-1$
- $T_{t \to t+1}$: relative camera transform from frame $t$ to $t+1$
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
- $c^*_{\mathrm{warp}}(x,t)$: warp-safety confidence target
- $c^*_{\mathrm{metric}}(x,t)$: per-frame metric confidence target
- $c^*_{\mathrm{covis,prev}}(x,t)$: covisibility target for the prev query ($t$ pixel visible in $t-1$)
- $c^*_{\mathrm{covis,next}}(x,t)$: covisibility target for the next query ($t$ pixel visible in $t+1$)
- $b^*_{\mathrm{covis}}(x,t)$: occlusion boundary target (binary or thin band)
- $d_{\mathrm{covis}}(x,t)$: distance-to-boundary map (for loss weighting)
- $E_u(x,t)$: reprojection error regression target (usually $E_{u,\mathrm{bi}}$)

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

Outputs per frame t (at feature resolution, for example 160x160):
- mc/rho_resid_prev_filled_t.npy  (depth MC residual with explicit invalid fill)
- mc/rho_resid_next_filled_t.npy  (depth MC residual with explicit invalid fill)
- mc/valid_prev_t.npy         (valid mask for prev warp)
- mc/valid_next_t.npy         (valid mask for next warp)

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

### 4.1 Warp-safety target $c^*_{\mathrm{warp}}(x,t)$ from true pose-conditioned reprojection (validity-gated)

For each pixel $x$ at frame $t$, compute GT- and DepthPro-implied correspondences under GT poses:
- $(u_{\mathrm{gt,prev}}, v_{\mathrm{gt,prev}}) = \operatorname{project}\!\left(T_{t \to t-1}\operatorname{backproject}(x, D_{\mathrm{gt}}(x,t), K), K\right)$
- $(u_{\mathrm{pro,prev}}, v_{\mathrm{pro,prev}}) = \operatorname{project}\!\left(T_{t \to t-1}\operatorname{backproject}(x, D_{\mathrm{pro}}(x,t), K), K\right)$

Define raw pixel reprojection error:
- $E_{u,\mathrm{prev,raw}}(x,t) = \sqrt{(u_{\mathrm{pro,prev}} - u_{\mathrm{gt,prev}})^2 + (v_{\mathrm{pro,prev}} - v_{\mathrm{gt,prev}})^2}$

Validity gates ($E_{u,\mathrm{prev}}$ is meaningful only when all are true):
- $\mathrm{valid}_{\mathrm{prev}}(x,t) = \big(M_{\mathrm{prev}}.v_{\mathrm{flag}} = 1\big)\ \land\ \operatorname{in\_bounds}(u_{\mathrm{gt,prev}}, v_{\mathrm{gt,prev}})\ \land\ \operatorname{in\_bounds}(u_{\mathrm{pro,prev}}, v_{\mathrm{pro,prev}})$

Then:
- $E_{u,\mathrm{prev,eff}}(x,t) = \operatorname{where}(\mathrm{valid}_{\mathrm{prev}}(x,t), E_{u,\mathrm{prev,raw}}(x,t), +\infty)$

Similarly for next:
- $E_{u,\mathrm{next,raw}}(x,t)$ is computed from:
  - $(u_{\mathrm{gt,next}}, v_{\mathrm{gt,next}}) = \operatorname{project}\!\left(T_{t \to t+1}\operatorname{backproject}(x, D_{\mathrm{gt}}(x,t), K), K\right)$
  - $(u_{\mathrm{pro,next}}, v_{\mathrm{pro,next}}) = \operatorname{project}\!\left(T_{t \to t+1}\operatorname{backproject}(x, D_{\mathrm{pro}}(x,t), K), K\right)$
  - $E_{u,\mathrm{next,raw}}(x,t) = \sqrt{(u_{\mathrm{pro,next}} - u_{\mathrm{gt,next}})^2 + (v_{\mathrm{pro,next}} - v_{\mathrm{gt,next}})^2}$
- $\mathrm{valid}_{\mathrm{next}}(x,t) = \big(M_{\mathrm{next}}.v_{\mathrm{flag,next}} = 1\big)\ \land\ \operatorname{in\_bounds}(u_{\mathrm{gt,next}}, v_{\mathrm{gt,next}})\ \land\ \operatorname{in\_bounds}(u_{\mathrm{pro,next}}, v_{\mathrm{pro,next}})$
- $E_{u,\mathrm{next,eff}}(x,t) = \operatorname{where}(\mathrm{valid}_{\mathrm{next}}(x,t), E_{u,\mathrm{next,raw}}(x,t), +\infty)$

Bidirectional label:
- $E_{u,\mathrm{bi}}(x,t) = \min\!\big(E_{u,\mathrm{prev,eff}}(x,t), E_{u,\mathrm{next,eff}}(x,t)\big)$
- $m_{eu}(x,t) = \mathbf{1}\!\left[E_{u,\mathrm{bi}}(x,t) < +\infty\right]$

Texture-disambiguation gate for depth-confidence supervision (required):
- $gY_t(x) = \lVert\nabla Y_t(x)\rVert$ (compute from luminance with Sobel/Scharr)
- choose texture noise floor $\tau_{\mathrm{tex}}$ from training statistics (recommended: robust low-percentile + margin)
- $m_{\mathrm{tex}}(x,t) = \mathbf{1}\!\left[gY_t(x) \ge \tau_{\mathrm{tex}}\right]$
- optional soft variant for smoother weighting:
  - $w_{\mathrm{tex}}(x,t) = \operatorname{clamp}\!\left(\dfrac{gY_t(x) - \tau_{\mathrm{tex}}}{\tau_{\mathrm{tex,hi}} - \tau_{\mathrm{tex}} + \varepsilon}, 0, 1\right)$

Warp-safety confidence target directly in pixel space:
- $c^*_{\mathrm{warp}}(x,t) = \exp\!\left(-\dfrac{E_{u,\mathrm{bi}}(x,t)^2}{2\,\delta u_{\mathrm{tol}}^2}\right)$

Training mask:
- hard-gated default: use $m_{\mathrm{gt}}\cdot m_{eu}\cdot m_{\mathrm{tex}}$ for supervising $c^*_{\mathrm{warp}}$
- optional soft weighting: use $m_{\mathrm{gt}}\cdot m_{eu}\cdot w_{\mathrm{tex}}$

Notes:
- this prevents out-of-FOV pixels from receiving incorrect high depth-confidence labels.
- this avoids aperture-problem supervision on textureless regions where reprojection-like cues are ambiguous.
- if $c^*_{\mathrm{warp}}$ must be defined everywhere, add a fallback label policy for pixels with $m_{eu}=0$ or $m_{\mathrm{tex}}=0$.
- preferred training implementation: write ignore-index (or mask $=0$) where $m_{\mathrm{tex}}=0$ so these pixels are "unknown", not forced high-confidence.

Save:
- labels/c_warp_t.npy
- meta/delta_u_tol.npy

### 4.1b Metric target $c^*_{\mathrm{metric}}(x,t)$ from per-frame depth error

Build a per-frame metric accuracy target that does not depend on temporal reprojection validity.

Recommended target definitions (choose one and keep fixed across train/eval):
- inverse-depth error form:
  - $E_{\rho}(x,t) = \left|\rho_{\mathrm{pro}}(x,t) - \rho_{\mathrm{gt}}(x,t)\right|$
  - $c^*_{\mathrm{metric}}(x,t) = \exp\!\left(-\dfrac{E_{\rho}(x,t)^2}{2\,\delta \rho_{\mathrm{tol}}^2}\right)$
- scale-normalized relative-depth form:
  - $E_{\mathrm{rel}}(x,t) = \left|\log(D_{\mathrm{pro}}(x,t)+\varepsilon) - \log(D_{\mathrm{gt}}(x,t)+\varepsilon)\right|$
  - $c^*_{\mathrm{metric}}(x,t) = \exp\!\left(-\dfrac{E_{\mathrm{rel}}(x,t)^2}{2\,\delta_{\mathrm{rel,tol}}^2}\right)$

Training mask:
- $m_{\mathrm{metric}} = m_{\mathrm{gt}}$ (metric head is per-frame; do not require temporal validity)

Save:
- labels/c_metric_t.npy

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

### 4.3 Auxiliary reprojection error regression target $E_u(x,t)$

Aux head target:
- $e_{u,\mathrm{target}}(x,t) = E_u(x,t)$ (or $\log(E_u + \varepsilon)$ for stability)
- default upgraded label: $E_u = E_{u,\mathrm{bi}}$

Save:
- labels/e_u_t.npy
- compute $u_{\mathrm{scale}}$ (95th percentile of $E_u$ over training) and save meta/u_scale.npy

---

## Phase 5 — ConfidenceNet input feature construction

File naming convention (labels + masks):
- <prefix>_<name>_<frame>.npy
- example: view_c_warp_000123.npy

All features are per-pixel channels computed at the target resolution for each frame.
Motion-compensated residual features are mandatory in this pipeline.

Recommended features (base $C_{\mathrm{in}} = 14$):
1) $\rho_{\mathrm{norm},t}$ (normalized inverse depth at $t$; gives the model the current geometric scale)
2) $g\rho_t = \lVert\nabla \rho_t\rVert$ (depth gradients at $t$; strong occlusion/boundary cues)
3) rho_resid_prev_filled_mc  (filled depth MC residual from Phase 3.5)
4) rho_resid_next_filled_mc  (filled depth MC residual from Phase 3.5)
5) $Y_t$ (current luminance; texture/flatness context)
6) $gY_t = \lVert\nabla Y_t\rVert$ (image gradients; boundary alignment cues)
7) Y_resid_prev_filled_mc  (online after augmentation, with explicit invalid fill)
8) Y_resid_next_filled_mc  (online after augmentation, with explicit invalid fill)
9) $g\rho_{t-1}$ (depth edges at $t-1$; prior boundary context)
10) $g\rho_{t+1}$ (depth edges at $t+1$; future boundary context)
11) valid_prev_mc  (valid mask for prev MC warp)
12) valid_next_mc  (valid mask for next MC warp)
13) $u_{\mathrm{norm}} = 2\left(\dfrac{u}{W-1}\right) - 1$
14) $v_{\mathrm{norm}} = 2\left(\dfrac{v}{H-1}\right) - 1$
Optional 15) $\mathrm{textureness}_t = w_{\mathrm{tex}}$ (or $m_{\mathrm{tex}}$) from Phase 4.1 for explicit low-texture awareness ($C_{\mathrm{in}} = 15$ if enabled)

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
- Treat $g\rho_t$, $g\rho_{t-1}$, $g\rho_{t+1}$ as explicit depth-edge cues for the covisibility head.
- Optional textureness channel is recommended when reprojection supervision includes photometric or mixed cues in weak-texture footage.
- Update stem conv input channels to match the configured feature count ($C_{\mathrm{in}} = 14$ base, $15$ with textureness).

## Pose source policy for MC features

Training on TartanAir v2 (perfect poses):
- Build MC features using GT relative poses $T_{t-1 \to t}$, $T_{t+1 \to t}$ from poses.npy.
- Optional hardening: add small SE(3) noise during MC precompute to mimic pose error.

Inference on in-the-wild video (no external poses):
- Stage 1 (pose bootstrap): run MambaPose using bootstrap static masks that do not depend on ConfidenceNet outputs
  (for example parallax-only $m_{\mathrm{parallax}}$ and/or a lightweight blind dynamic heuristic).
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
- Head warp confidence: $1$ch sigmoid $\to \hat{c}_{\mathrm{warp}}$
- Head metric confidence: $1$ch sigmoid $\to \hat{c}_{\mathrm{metric}}$
- Boundary feature branch: lightweight conv head producing boundary-aware features for covis heads
- Head covis prev: $1$ch sigmoid $\to c_{\mathrm{covis,sharp,prev}}$ (direction-aware, boundary-aware)
- Head covis next: $1$ch sigmoid $\to c_{\mathrm{covis,sharp,next}}$ (direction-aware, boundary-aware)
- Head boundary (aux): $1$ch sigmoid $\to \hat{b}_{\mathrm{covis}}$ (occlusion boundary regularizer + refiner cue)
- Head error: $1$ch linear $\to \log(\hat{e}_u + \varepsilon)$ (train in log-space)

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

2) $\hat{e}_{u,\mathrm{norm,low}}(t)$: expected reprojection error (Safety Signal).
   - why: replaces $\hat{c}_{\mathrm{warp}}$ in the Refiner SSM input. A regression target ($\hat{e}_u$) provides a more linear signal than sigmoid-saturated confidence; the SSM can learn any squashing internally if it needs it.
   - normalization: percentile-normalized to $[0,1]$ (lock $u_{\mathrm{scale}}$ at train time and reuse at inference).

3) $c_{\mathrm{covis,sharp,bi,low}}(t)$: bidirectional temporal support (Visibility Signal).
   - pooling: average pooling (preserves partial visibility).

4) $r_{\mathrm{temporal,low}}(t)$: occlusion-robust disagreement ($\min(\mathrm{prev}, \mathrm{next})$ with validity-aware $+\infty$ masking).
   - why: primary signal for "does the geometry align?".

5) $r_{\mathrm{temporal,max,low}}(t)$: dynamic-sensitive disagreement ($\max(\mathrm{prev}, \mathrm{next})$ with validity-aware $+\infty$ masking).
   - why: replaces raw directional $r_{\mathrm{prev}}/r_{\mathrm{next}}$ in the Refiner SSM input. If max is high but min is low, it is likely occlusion. If min is also high (or max is huge), it is likely a dynamic object.

6) $\mathrm{valid}_{\mathrm{prev,low}}(t)$: validity mask ($0/1$).

7) $\mathrm{valid}_{\mathrm{next,low}}(t)$: validity mask ($0/1$).

8) $m_{\mathrm{dyn,low}}(t)$: dynamic probability mask (heuristic precompute).

9) $Y_{\mathrm{low}}(t)$: appearance context (luminance).

10) $gY_{\mathrm{low}}(t)$: texture gradients (edges).

11) $f_{\mathrm{flicker,low}}(t)$: symmetric flicker proxy.

Outputs passed to downstream losses (but NOT concatenated into the Refiner SSM input):
- $\hat{c}_{\mathrm{metric}}(t)$: used for $w_{\mathrm{anchor,frame}}$ (do-no-harm weighting).
- $\hat{b}_{\mathrm{covis}}(t)$: used for convex upsampling guidance and $L_{\mathrm{edge,align}}$.

Directional disagreement construction (precompute logic):
1) compute $r_{\mathrm{prev,raw}}$ and $r_{\mathrm{next,raw}}$ using aligned poses (GT/external poses, or MambaPose + scale alignment).
2) apply validity gates:
   - $r_{\mathrm{prev,eff}} = \operatorname{where}(\mathrm{valid}_{\mathrm{prev}}=1,\ r_{\mathrm{prev,raw}},\ +\infty)$
   - $r_{\mathrm{next,eff}} = \operatorname{where}(\mathrm{valid}_{\mathrm{next}}=1,\ r_{\mathrm{next,raw}},\ +\infty)$
3) condense to min/max channels:
   - $r_{\mathrm{temporal,low}} = \min(r_{\mathrm{prev,eff}}, r_{\mathrm{next,eff}})$
   - $r_{\mathrm{temporal,max,low}} = \max(r_{\mathrm{prev,eff}}, r_{\mathrm{next,eff}})$
4) numeric fills for the SSM input tensor:
   - $r_{\mathrm{temporal,low}} = \operatorname{where}(\operatorname{isfinite}(r_{\mathrm{temporal,low}}), r_{\mathrm{temporal,low}}, 0)$
   - $r_{\mathrm{temporal,max,low}} = \operatorname{where}(\operatorname{isfinite}(r_{\mathrm{temporal,max,low}}), r_{\mathrm{temporal,max,low}}, 0)$

Why this looks better:
- Ortho-normalization: avoids correlated duplicates ($\hat{c}_{\mathrm{warp}}$ vs $\hat{e}_u$).
- Explicit directionality: uses best-case ($r_{\min}$) and worst-case ($r_{\max}$) error plus validity flags, instead of forcing the SSM to infer directionality from redundant raw channels.
- VRAM savings: removes dense correlated channels across time, reducing memory bandwidth and improving effective batch/window scaling.

Symmetric flicker proxy (bidirectional, validity-aware):
- $\rho_{\mathrm{resid,prev,abs}} = \left|\rho_{\mathrm{resid,prev,filled,mc,low}}\right|$
- $\rho_{\mathrm{resid,next,abs}} = \left|\rho_{\mathrm{resid,next,filled,mc,low}}\right|$
- $\rho_{\mathrm{resid,bi}} = \operatorname{where}\!\left(\mathrm{valid}_{\mathrm{prev,low}}\cdot\mathrm{valid}_{\mathrm{next,low}}=1,\ 0.5\left(\rho_{\mathrm{resid,prev,abs}}+\rho_{\mathrm{resid,next,abs}}\right),\ \operatorname{where}\!\left(\mathrm{valid}_{\mathrm{prev,low}}=1,\ \rho_{\mathrm{resid,prev,abs}},\ \operatorname{where}(\mathrm{valid}_{\mathrm{next,low}}=1,\ \rho_{\mathrm{resid,next,abs}},\ 0)\right)\right)$
- $f_{\mathrm{flicker,low}} = c_{\mathrm{covis,sharp,bi,low}}\cdot \min\!\left(1,\ \rho_{\mathrm{resid,bi}} / \rho_{\mathrm{resid,scale}}\right)$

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
2) Pose bootstrap: run MambaPose with heuristic masks only (no confidence dependency) to get $\hat{T}_{\mathrm{raw}}$.
3) Run translation-scale alignment (`refiner_ssm.md`, Section 4.1b) on $\hat{T}_{\mathrm{raw}}$ to produce $\hat{T}_{\mathrm{aligned}}$.
4) Online feature generation: use $\hat{T}_{\mathrm{aligned}}$ to compute the MC feature stack ($\rho_{\mathrm{resid,filled,mc}}$, $\mathrm{valid}_{\mathrm{mc}}$) required by ConfidenceNet (Phase 5).
5) SSM input generation: use $\hat{T}_{\mathrm{aligned}}$ to compute directional temporal disagreement for the Refiner
   ($\hat{r}_{\mathrm{warp,prev}}$, $\hat{r}_{\mathrm{warp,next}}$, $r_{\mathrm{temporal}}$, $r_{\mathrm{temporal,max}}$, $\mathrm{valid}_{\mathrm{prev}}$, $\mathrm{valid}_{\mathrm{next}}$).
6) Optional refinement pass: after ConfidenceNet predicts static/high-confidence masks, rerun steps 2-5 once for tighter geometry.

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
- $m_{eu} = \mathbf{1}[E_{u,\mathrm{bi}} < +\infty]$ (at least one valid temporal support direction)
- $m_{\mathrm{tex}} = \mathbf{1}[gY_t \ge \tau_{\mathrm{tex}}]$ (from Phase 4.1)
- $m_{\mathrm{metric}} = m_{\mathrm{gt}}$
- $L_{\mathrm{warp}}$ must use mask $m_{\mathrm{base}}\cdot m_{eu}\cdot m_{\mathrm{tex}}$.
- $L_{\mathrm{metric}}$ must use mask $m_{\mathrm{metric}}$.
- $L_{eu}$ must use mask $m_{\mathrm{base}}\cdot m_{eu}$.
- Temporal consistency masks:
  - $L_{\mathrm{conf,temp,metric}}$ uses $m_{\mathrm{base}}\cdot M_{\mathrm{prev}}.v_{\mathrm{flag}}$
  - $L_{\mathrm{conf,temp,bnd}}$ uses $m_{\mathrm{base}}\cdot M_{\mathrm{prev}}.v_{\mathrm{flag}}$
  - $L_{\mathrm{conf,temp,eu}}$ uses $m_{\mathrm{base}}\cdot M_{\mathrm{prev}}.v_{\mathrm{flag}}$

Dual depth-confidence supervision (default):
- Warp-safety head:
  - $L_{\mathrm{warp}} = \operatorname{mean}\!\left((m_{\mathrm{base}} m_{eu} m_{\mathrm{tex}})\cdot \operatorname{BCE}(\hat{c}_{\mathrm{warp}}, c^*_{\mathrm{warp}})\right)$
  - robust regression alternative: $\operatorname{Huber}(\hat{c}_{\mathrm{warp}} - c^*_{\mathrm{warp}})$
- Metric head:
  - $L_{\mathrm{metric}} = \operatorname{mean}\!\left(m_{\mathrm{metric}}\cdot \operatorname{BCE}(\hat{c}_{\mathrm{metric}}, c^*_{\mathrm{metric}})\right)$
  - robust regression alternative: $\operatorname{Huber}(\hat{c}_{\mathrm{metric}} - c^*_{\mathrm{metric}})$
Notes:
- $\hat{c}_{\mathrm{warp}}$ is the temporal reliability signal; it is not the same quantity as per-frame metric accuracy.
- $\hat{c}_{\mathrm{metric}}$ should be used for per-frame anchoring / do-no-harm behavior.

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

Aux reprojection error:
$$
L_{eu} = \operatorname{mean}\!\left((m_{\mathrm{base}}m_{eu})\cdot \operatorname{Huber}\!\left(\log(\hat{e}_u+\varepsilon)-\log(E_u+\varepsilon)\right)\right)
$$
(regresses error magnitude in a stable scale)

Edge-aware smoothness (confidence maps):
$$
L_{\mathrm{smooth}} = 0.5\,\operatorname{mean}\!\left(\lVert\nabla \hat{c}_{\mathrm{warp}}\rVert e^{-\alpha gY_t}\right)
+ 0.5\,\operatorname{mean}\!\left(\lVert\nabla \hat{c}_{\mathrm{metric}}\rVert e^{-\alpha gY_t}\right)
+ 0.5\,\operatorname{mean}\!\left(\lVert\nabla \hat{c}_{\mathrm{covis,prev}}\rVert e^{-\alpha gY_t}\right)
+ 0.5\,\operatorname{mean}\!\left(\lVert\nabla \hat{c}_{\mathrm{covis,next}}\rVert e^{-\alpha gY_t}\right)
$$
(suppresses speckle while preserving edges)
Suggested $\alpha$: $10$ (tune)
Notes:
- If $\alpha$ is too high, confidence can copy image texture edges (mask-like behavior on flat but textured regions).
- Monitor grad_norm of $\hat{c}_{\mathrm{warp}}$ and $\hat{c}_{\mathrm{metric}}$ during training; if they spike with image texture, lower $\alpha$ or reduce $\lambda_{\mathrm{smooth}}$.

Conservative prior regularization:
- $p_{0,\mathrm{depth}} = 0.5$
$$
L_{\mathrm{prior}} = 0.5\,\operatorname{mean}\!\left(m_{\mathrm{gt}}\left|\hat{c}_{\mathrm{warp}} - p_{0,\mathrm{depth}}\right|\right)
+ 0.5\,\operatorname{mean}\!\left(m_{\mathrm{gt}}\left|\hat{c}_{\mathrm{metric}} - p_{0,\mathrm{depth}}\right|\right)
$$
(keeps confidence from saturating too early)
Notes:
- To avoid over-flattening or suppressing legitimate high-confidence regions, anneal $\lambda_{\mathrm{prior}} \to 0$ or apply only in early epochs.
  - If $c_{\mathrm{final}}$ mass is too low, reduce $\lambda_{\mathrm{prior}}/\lambda_{\mathrm{smooth}}$ or loosen label strictness ($\delta u_{\mathrm{tol}}$, $\mathrm{covis\_band\_px}$).

Motion-compensated temporal consistency (apply to per-frame heads only):
- Metric confidence temporal consistency (recommended):
  - $c_{\mathrm{prev}\to t}(x,t) = \operatorname{sample}(\hat{c}_{\mathrm{metric}}(t-1), u_{\mathrm{prev}}(x,t), v_{\mathrm{prev}}(x,t))$
  - $\mathrm{valid}_{\mathrm{prev}} = m_{\mathrm{base}}\cdot M_{\mathrm{prev}}.v_{\mathrm{flag}}(x,t)$
  - $L_{\mathrm{conf,temp,metric}} = \operatorname{mean}\!\left(\mathrm{valid}_{\mathrm{prev}}\cdot \left|\hat{c}_{\mathrm{metric}}(x,t) - c_{\mathrm{prev}\to t}(x,t)\right|\right)$
- Optional boundary temporal stability:
  - $b_{\mathrm{prev}\to t}(x,t) = \operatorname{sample}(\hat{b}_{\mathrm{covis}}(t-1), u_{\mathrm{prev}}(x,t), v_{\mathrm{prev}}(x,t))$
  - $L_{\mathrm{conf,temp,bnd}} = \operatorname{mean}\!\left(\mathrm{valid}_{\mathrm{prev}}\cdot \left|\hat{b}_{\mathrm{covis}}(x,t) - b_{\mathrm{prev}\to t}(x,t)\right|\right)$
- Optional reprojection-error temporal stability:
  - $e_{u,\mathrm{prev}\to t}(x,t) = \operatorname{sample}(\hat{e}_u(t-1), u_{\mathrm{prev}}(x,t), v_{\mathrm{prev}}(x,t))$
  - $L_{\mathrm{conf,temp,eu}} = \operatorname{mean}\!\left(\mathrm{valid}_{\mathrm{prev}}\cdot \left|\hat{e}_u(x,t) - e_{u,\mathrm{prev}\to t}(x,t)\right|\right)$
- Do NOT apply this loss directly to $\hat{c}_{\mathrm{covis,prev}}/\hat{c}_{\mathrm{covis,next}}$ (pair semantics change across timesteps).
- implementation note: compute adjacent center-frame forwards (center $=t$ and center $=t-1$), then warp $t-1$ predictions into $t$.

Total:
$$
L_{\mathrm{total}} = L_{\mathrm{warp}}
+ \lambda_{\mathrm{metric}}L_{\mathrm{metric}}
+ \lambda_{\mathrm{covis}}L_{\mathrm{covis}}
+ \lambda_{\mathrm{boundary}}L_{\mathrm{boundary}}
+ \lambda_{eu}L_{eu}
+ \lambda_{\mathrm{conf,temp,metric}}L_{\mathrm{conf,temp,metric}}
+ \lambda_{\mathrm{conf,temp,bnd}}L_{\mathrm{conf,temp,bnd}}
+ \lambda_{\mathrm{conf,temp,eu}}L_{\mathrm{conf,temp,eu}}
+ \lambda_{\mathrm{smooth}}L_{\mathrm{smooth}}
+ \lambda_{\mathrm{prior}}L_{\mathrm{prior}}
$$

Suggested start:
- $\lambda_{\mathrm{metric}}=1.0$, $\lambda_{\mathrm{covis}}=1.0$, $\lambda_{\mathrm{boundary}}=0.25$, $\lambda_{eu}=0.75$, $\lambda_{\mathrm{conf,temp,metric}}=0.1$, $\lambda_{\mathrm{conf,temp,bnd}}=0.0$, $\lambda_{\mathrm{conf,temp,eu}}=0.0$, $\lambda_{\mathrm{smooth}}=0.05$, $\lambda_{\mathrm{prior}}=0.05$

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
- calibration: reliability diagram / ECE-style metrics for $\hat{c}_{\mathrm{warp}}$ and $\hat{c}_{\mathrm{metric}}$

Covisibility head:
- accuracy vs $c^*_{\mathrm{covis,prev}}$ and $c^*_{\mathrm{covis,next}}$
- focus: disocclusions, thin structures, boundaries
- boundary head: F1 / precision / recall vs $b^*_{\mathrm{covis}}$

Downstream VR proxy:
- $c_{\mathrm{final}}$ from logit-space fusion of $\hat{c}_{\mathrm{warp}}$, $c_{\mathrm{covis,sharp,bi}}$, and $\hat{e}_u$ to gate warping vs no-warp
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
- warp head logits $\to$ calibrated $\hat{c}_{\mathrm{warp}}$
- metric head logits $\to$ calibrated $\hat{c}_{\mathrm{metric}}$
- covis head logits $\to$ calibrated $\hat{c}_{\mathrm{covis,prev}}$ and $\hat{c}_{\mathrm{covis,next}}$

Calibrate $\hat{e}_u$ with a simple scale/bias fit.
Script: scripts/confidence/calibrate_confidence_net.py
Notes:
- For covisibility overconfidence, use --covis-calibration isotonic (monotonic post-hoc mapping).
- For warp/metric confidence calibration drift, use depth-calibration isotonic per head.
- $\hat{e}_u$ is calibrated in log space; keep eu_log_eps consistent between training, calibration, and eval.

---

## Training log fields (train_confidence_net.py)

The tqdm postfix during training reports per-batch loss terms (not epoch averages). All losses are
dimensionless and are averaged over valid pixels unless otherwise noted. Only `total` is used for
backprop; `gn` is a diagnostic.

Log fields:
- total: weighted sum of the losses used for backprop.
- d_warp: warp-confidence loss ($c_{\mathrm{warp}}$ vs target).
- d_metric: metric-confidence loss ($c_{\mathrm{metric}}$ vs target).
- c: covisibility loss (combined prev/next heads vs targets), weighted BCE with boundary emphasis.
- b: occlusion boundary loss ($b_{\mathrm{covis}}$ vs target), BCE.
- eu: reprojection error regression loss on $\log(E_u + \varepsilon)$, Huber.
- ct_metric: motion-compensated temporal consistency loss for $\hat{c}_{\mathrm{metric}}$.
- ct_bnd: optional motion-compensated temporal consistency loss for $\hat{b}_{\mathrm{covis}}$.
- ct_eu: optional motion-compensated temporal consistency loss for $\hat{e}_u$.
- sm: edge-aware smoothness regularizer on warp/metric/covis heads.
- pr: prior regularizer pulling warp/metric confidences toward p0_depth (annealed over prior_anneal_epochs).
- gn_warp, gn_metric: diagnostic only; mean spatial gradient magnitude of warp/metric heads (not part of total).

Theoretical ranges and typical scales (very rough, per-batch):
- d_warp / d_metric (confidence BCE / Huber / L1)
  - Theoretical range: $[0, +\infty)$
  - Typical scale: ~0.1-1.5 for BCE on probabilistic targets
  - Objective: fit $c_{\mathrm{warp}}$ to $c^*_{\mathrm{warp}}$ and $c_{\mathrm{metric}}$ to $c^*_{\mathrm{metric}}$.
- c (covis weighted BCE)
  - Theoretical range: $[0, +\infty)$
  - Typical scale: ~0.1-1.5, can be higher due to boundary/occlusion weighting
  - Objective: c_covis_prev/c_covis_next should match covisibility targets (valid temporal warp).
- b (boundary BCE)
  - Theoretical range: $[0, +\infty)$
  - Typical scale: ~0.05-0.8 (often lower because boundary pixels are sparse)
  - Objective: predict occlusion boundary map b_covis.
- eu (Huber on log reprojection error)
  - Theoretical range: $[0, +\infty)$
  - Typical scale: ~0.5-3.0 in log-space (can be larger early)
  - Objective: predict $\log(E_u + \varepsilon)$ where $E_u$ is reprojection error in pixels.
- ct_metric / ct_bnd / ct_eu (temporal consistency)
  - Theoretical range: $[0, +\infty)$
  - Typical scale: ~0.01-0.5
  - Objective: reduce flicker of per-frame heads under motion-compensated warping.
- sm (edge-aware smoothness)
  - Theoretical range: $[0, +\infty)$
  - Typical scale: ~0.001-0.1 (depends on image gradients)
  - Objective: keep confidence maps spatially smooth except at image edges.
- pr (prior L1)
  - Theoretical range: [0, 1] if $c_{\mathrm{warp}}/c_{\mathrm{metric}} \in [0, 1]$
  - Typical scale: ~0.1-0.6 early, decays as confidence matches prior
  - Objective: nudge warp/metric heads toward $p_{0,\mathrm{depth}}$ ($0.5$ by default), annealed.
- gn_warp / gn_metric (grad norm diagnostic)
  - Theoretical range: [0, ~1.5] if $c_{\mathrm{warp}}/c_{\mathrm{metric}} \in [0, 1]$
  - Typical scale: ~0.0005-0.05 in typical runs
  - Objective: not optimized, just a metric.

Weighted objective (from training config):
$$
\mathrm{total} = d_{\mathrm{warp}} + \lambda_{\mathrm{metric}}d_{\mathrm{metric}} + \lambda_{\mathrm{covis}}c + \lambda_{\mathrm{boundary}}b + \lambda_{eu}eu
+ \lambda_{\mathrm{conf,temp,metric}}ct_{\mathrm{metric}}
+ \lambda_{\mathrm{conf,temp,bnd}}ct_{\mathrm{bnd}}
+ \lambda_{\mathrm{conf,temp,eu}}ct_{eu}
+ \lambda_{\mathrm{smooth}}sm + \lambda_{\mathrm{prior}}pr\cdot \mathrm{prior\_weight}
$$
- where $\mathrm{prior\_weight}$ decays to $0$ over prior_anneal_epochs.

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
- [ ] Generate $c^*_{\mathrm{warp}}$ from pixel-space $E_u$ with $\delta u_{\mathrm{tol}}$
- [ ] Generate $c^*_{\mathrm{metric}}$ from per-frame metric depth error
- [ ] Generate bidirectional covis targets $c^*_{\mathrm{covis,prev}}/c^*_{\mathrm{covis,next}}$
- [x] Generate $b^*_{\mathrm{covis}}$ boundary targets + $d_{\mathrm{covis}}$ distance maps

Model
- [ ] Add position priors ($u_{\mathrm{norm}}, v_{\mathrm{norm}}$); use $C_{\mathrm{in}}=14$ base (or $15$ with textureness channel)
- [x] Replace unwarped temporal diff channels with mandatory MC residual channels
- [x] Implement ConfidenceNet (+ $\hat{e}_u$)
- [ ] Split covisibility into prev/next heads with bidirectional runtime fusion
- [x] Add occlusion boundary head ($\hat{b}_{\mathrm{covis}}$) + boundary-aware directional covis heads
- [ ] MambaPose estimator head (predict $\hat{T}_{t-1\to t}$) + $\hat{q}_{\mathrm{pose}}$ reliability head

Train/Eval
- [x] Train with augmentations
- [x] Temporal-consistent augmentations across 3-frame context
- [x] Boundary-weighted covisibility loss (class + edge weighting)
- [ ] Add motion-compensated temporal consistency loss for confidence maps
- [x] Evaluate AUSE + calibration + downstream VR proxy
- [x] Reliability + sparsification plots (matplotlib)
- [x] Temperature scaling calibration
- [ ] Integrate upgraded runtime gating: logit-fusion $c_{\mathrm{final}}(\hat{c}_{\mathrm{warp}}, c_{\mathrm{covis,sharp,bi}}, \hat{e}_u)$
- [x] Track grad_norm of $\hat{c}_{\mathrm{warp}}/\hat{c}_{\mathrm{metric}}$ and tune $\alpha/\lambda_{\mathrm{smooth}}$ to avoid texture-copy artifacts
- [ ] Supervise MambaPose + q_pose + r_warp_hat (+ optional cycle consistency) with geometry teacher signals
