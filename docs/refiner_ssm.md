# refiner_ssm.md — Depth Pro → Video Metric Depth (Bidirectional VideoMamba Refiner, Supervised Simulated)

A residual, motion-aware, metric-preserving temporal refiner for VR video depth.

Core approach:
- Depth Pro provides strong per-frame metric depth.
- We refine temporally to reduce flicker and correct errors, while keeping a do-no-harm posture via confidence-weighted soft anchoring in the loss.
- Supervised training uses TartanAir v2 GT depth with motion-compensated temporal losses.
- Long-video consistency uses high-fidelity offline restoration with overlapping sliding windows, bidirectional temporal context, and seam-aware blending.

We use bidirectional VideoMamba (Bi-Mamba) as the temporal SSM backbone: one forward SSM (0→T) and one backward SSM (T→0), fused per frame.

---

## 0. Goals and constraints

Goals:
1) Reduce flicker without ghosting.
2) Correct errors where temporal evidence supports it.
3) Preserve metric scale and avoid low-frequency drift (breathing).
4) High-fidelity offline restoration on long videos with overlapping windows and bidirectional context; prioritize quality and seam-free temporal behavior over live latency.
5) Improve VR warping quality downstream (fewer artifacts, less edge boiling).

Constraints:
- Depth Pro is frozen.
- Refinement is residual on inverse depth $\rho$.
- Confidence maps weight anchoring and reliability terms; they do not hard-gate forward residuals.
- Only the residual is learned-upsampled, never the full depth.

---

## 1. Notation

Per pixel $x$ and time $t$:
- $D_{\mathrm{pro}}(x,t)$: Depth Pro depth (m)
- $\rho_{\mathrm{pro}}(x,t) = \frac{1}{D_{\mathrm{pro}}(x,t) + \varepsilon}$

- $\rho_{\mathrm{gt}}(x,t)$: GT inverse depth

- $\mathrm{RGB}_t(x) \in [0,1]^3$: RGB color at pixel $x$ in frame $t$
- $Y_t(x) \in [0,1]$: luminance derived from $\mathrm{RGB}_t(x)$, $Y_t = 0.2126\,R_t + 0.7152\,G_t + 0.0722\,B_t$
- $gY_t = \lVert \nabla Y_t \rVert$ (image edge magnitude)
- $g\rho_{\mathrm{final},t} = \lVert \nabla \rho_{\mathrm{final},t} \rVert$ (depth edge magnitude)

Confidence (from `docs/confidence.md`):
- $\hat{\mu}_u(x,t)$: predicted mean of $y_u=\log(E_u+\varepsilon_u)$
- $\hat{v}_u(x,t)$: predicted log-variance of $y_u$, $v_u=\log(\sigma_u^2)$
- $\hat{\sigma}_u(x,t)=\exp\!\left(0.5\cdot\operatorname{clamp}(\hat{v}_u,v_{u,\min},v_{u,\max})\right)$
- $\hat{e}_{u,\mathrm{risk}}^{(q)}(x,t) = \max\!\left(\exp\!\big(\hat{\mu}_u + t_{\nu}^{-1}(q)\hat{\sigma}_u\big)-\varepsilon_u,\ 0\right)$: risk-quantile reprojection error
- $z_{u,\mathrm{risk}}(x,t)=\dfrac{\log(\hat{e}_{u,\mathrm{risk}}^{(q)}+\varepsilon_u)-\mu_{u,\log\mathrm{risk,train}}}{\sigma_{u,\log\mathrm{risk,train}}}$: standardized log-risk feature
- $\hat{e}_{u,\mathrm{risk,norm}}(x,t)=\operatorname{clamp}\!\left(\hat{e}_{u,\mathrm{risk}}^{(q)}/u_{\mathrm{scale}},0,1\right)$: compatibility scalar only
- $\hat{p}_{\mathrm{safe}}(x,t;\delta u_{\mathrm{tol}})=P(E_u<\delta u_{\mathrm{tol}})$: derived warp-safe probability
- $\hat{\mu}_m(x,t)$: predicted mean of $y_m=\log(E_{\mathrm{rel}}+\varepsilon_m)$
- $\hat{v}_m(x,t)$: predicted log-variance of $y_m$, $v_m=\log(\sigma_m^2)$
- $\hat{\sigma}_m(x,t)=\exp\!\left(0.5\cdot\operatorname{clamp}(\hat{v}_m,v_{m,\min},v_{m,\max})\right)$
- $\hat{e}_{m,\mathrm{risk}}^{(q)}(x,t)=\max\!\left(\exp\!\big(\hat{\mu}_m+t_{\nu}^{-1}(q)\hat{\sigma}_m\big)-\varepsilon_m,\ 0\right)$
- $\hat{e}_{m,\mathrm{risk,norm}}(x,t)=\operatorname{clamp}\!\left(\hat{e}_{m,\mathrm{risk}}^{(q)}/m_{\mathrm{scale}},0,1\right)$
- $\hat{p}_{\mathrm{metric,safe}}(x,t;\delta_{\mathrm{rel,tol}})=P(E_{\mathrm{rel}}<\delta_{\mathrm{rel,tol}})$
- $\hat{\mu}_{\mathrm{pose}}(t),\hat{\sigma}_{\mathrm{pose}}(t)$: MambaPose uncertainty over log pose reprojection error
- $w_{\mathrm{pose}}(t)$: pose reliability weight derived from pose risk distribution (see `pose_ssm.md`)
- $\hat{c}_{\mathrm{covis,sharp,prev}}(x,t)$: boundary-aware covisibility for the prev query
- $\hat{c}_{\mathrm{covis,sharp,next}}(x,t)$: boundary-aware covisibility for the next query
- $c_{\mathrm{covis,sharp,bi}}(x,t)=\max(\hat{c}_{\mathrm{covis,sharp,prev}},\hat{c}_{\mathrm{covis,sharp,next}})$: official bidirectional temporal support
- $\mathrm{valid}_{\mathrm{temporal}}(x,t)=\mathrm{valid}_{\mathrm{prev}}(x,t)\lor\mathrm{valid}_{\mathrm{next}}(x,t)$
- $\mathrm{support}(x,t)=\mathrm{valid}_{\mathrm{temporal}}(x,t)\cdot c_{\mathrm{covis,sharp,bi}}(x,t)\cdot \hat{p}_{\mathrm{safe}}(x,t;\delta u_{\mathrm{tol}})\cdot w_{\mathrm{pose}}(t)$
- $\hat{b}_{\mathrm{covis}}(x,t)$: occlusion boundary probability (geometric edge prior)
- $T_{\mathrm{raw},t-1\to t}$: pose source used before scale alignment (external pose or $\hat{T}$)
- $T_{\mathrm{raw},t+1\to t}$: next-direction pose source used before scale alignment (external pose or $\hat{T}$)
- $T_{\mathrm{aligned},t-1\to t}$: pose after translation-scale alignment to Depth Pro geometry
- $T_{\mathrm{aligned},t+1\to t}$: next-direction pose after translation-scale alignment to Depth Pro geometry
- $r_{\mathrm{warp,prev}}(x,t)$: reprojection disagreement from warping frame $t-1$ into $t$ (aligned pose)
- $r_{\mathrm{warp,next}}(x,t)$: reprojection disagreement from warping frame $t+1$ into $t$ (aligned pose)
- $\hat{r}_{\mathrm{warp,prev}}(x,t)$: predicted-pose disagreement from warping frame $t-1$ into $t$
- $\hat{r}_{\mathrm{warp,next}}(x,t)$: predicted-pose disagreement from warping frame $t+1$ into $t$
- $\mathrm{valid}_{\mathrm{prev}}(x,t)$: validity for prev-direction disagreement
- $\mathrm{valid}_{\mathrm{next}}(x,t)$: validity for next-direction disagreement
- $r_{\mathrm{temporal}}(x,t)$: occlusion-robust disagreement channel (strict min-over-valid directions)
- $r_{\mathrm{temporal,max}}(x,t)$: dynamic-sensitive disagreement channel (max-over-valid directions)
- $f_{\mathrm{flicker}}(x,t)$: flicker likelihood proxy from Depth Pro temporal diffs
- $c_{\mathrm{covis,sharp,bi}}(x,t)$: boundary-aware bidirectional covisibility support
- $\mathrm{support}(x,t)$ is the only production temporal-trust scalar for gating/weights; avoid parallel fused variants.
- $r_{\mathrm{geo}}(x,t)$: robust geometric disagreement used for temporal weighting (camera-motion reliability term)
- $m_{\mathrm{dyn}}(x,t)$: dynamic-object probability mask (high disagreement across one/both directions + high geometry reliability from low $\hat{e}_{u,\mathrm{risk,norm}}$)
- $r_{\max}$: finite disagreement clip max before masked reductions (default $1.0$ in normalized residual units)
- $e_{\max}$: finite residual clip max before masked reductions for loss terms (default $1.0$ in normalized residual units)
- $w_{\min}$: per-frame anchor floor (default $0.05$)
- $\varepsilon_{\mathrm{red}}$: masked-reduction denominator epsilon (default $10^{-6}$)
- masked-reduction contract:
  - any `masked_min`/`masked_max` output using `fill=0` is valid only when consumed with its paired validity mask.
  - do not treat filled zeros as true residual evidence during pooling, normalization, or token mixing.
  - canonical downsampling for any such channel:
    $$
    x_{\mathrm{low}}=\frac{\operatorname{avgpool}(m\cdot x)}{\operatorname{avgpool}(m)+\varepsilon_{\mathrm{red}}},\qquad
    m_{\mathrm{low}}=\mathbf{1}[\operatorname{maxpool}(m)>0]
    $$
    where $m$ is the corresponding validity mask. Naive average pooling of $x$ is forbidden.

Masks:
- $m_{\mathrm{gt}}(x,t)$: valid GT depth mask (1 if GT depth is valid)
- $m_{\mathrm{covis,prev}}(x,t)$: covisible mask for $t\to t-1$ consistency
- $m_{\mathrm{covis,next}}(x,t)$: covisible mask for $t\to t+1$ consistency
- $M_{\mathrm{prev}}(x,t) = (u_{\mathrm{prev}}, v_{\mathrm{prev}}, v_{\mathrm{flag,prev}})$: dense correspondence map from frame $t$ to frame $t-1$
- $M_{\mathrm{next}}(x,t) = (u_{\mathrm{next}}, v_{\mathrm{next}}, v_{\mathrm{flag,next}})$: dense correspondence map from frame $t$ to frame $t+1$
- $m_{\mathrm{static,high\_conf}}(x,t)$: high-confidence static support mask for pose-scale alignment

Refiner output:
- $d_{\log \rho,\mathrm{low}}(x,t)$: low-res log-residual
- $d_{\log \rho,\mathrm{up}}(x,t)$: learned-upsampled log-residual (full-res)
- $\rho_{\mathrm{final}} = \rho_{\mathrm{pro}} \cdot \exp(d_{\log \rho,\mathrm{up}})$ (multiplicative correction, strictly positive)

Warp operator contracts (canonical):
- $\operatorname{warp\_invdepth\_pull\_train}(\rho_{\mathrm{src}}, D_{\mathrm{ref},t}, T_{t\to \mathrm{src}}, K)$:
  - Differentiable backward warp for training losses (bilinear `grid_sample`).
  - For each target pixel in frame $t$:
    - backproject with $D_{\mathrm{ref},t}$ (default $\operatorname{stopgrad}(D_{\mathrm{pro},t})$; optional refined depth $D_{\mathrm{ref},t}=1/(\rho_{\mathrm{final},t}+\varepsilon)$ for full coupling),
    - transform with $T_{t\to \mathrm{src}}$,
    - project into source frame and bilinear-sample $\rho_{\mathrm{src}}$.
  - Returns $\rho_{\mathrm{src}\to t,\mathrm{pull}},\ \mathrm{valid}_{\mathrm{pull}}$.
  - Used by $L_{\mathrm{temp}}$ (default). $L_{\mathrm{flicker,mc}}$ and $L_{\mathrm{edge,static}}$ use GT correspondence-map sampling by default.

Offline anchor target:
- $\rho_{\mathrm{target,mv}}(x,t)$: motion-compensated multi-view anchor target from warped neighboring frames

---

## 2. Data and precomputation

### 2.1 Supervised dataset: TartanAir v2
Decision:
- Use one offline canonical pipeline for train/eval/runtime-precompute artifacts.
Why:
- Keeps contracts identical across modes and avoids train/runtime drift.
Tradeoff:
- More up-front precompute and storage, but deterministic high-quality refinement.

#### Inputs per frame
- `RGB_t` (image/)
- `D_gt_t` (depth/)
- intrinsics `K`
- poses (required for geometry and covisibility artifacts)

#### Canonical precompute flow
1) Intrinsics mode
- Training on TartanAir v2: fixed dataset intrinsics (`fx=fy=320`, `cx=cy=320`, `640x640`).
- Inference/in-the-wild: focal-lock intrinsics + depth rescale (`docs/confidence.md` contract).

2) Base artifacts
- Depth Pro inverse depth: $\rho_{\mathrm{pro},t}$.
- Confidence predictions: $\hat{\mu}_u,\hat{v}_u,\hat{\mu}_m,\hat{v}_m,\hat{c}_{\mathrm{covis,sharp,prev}},\hat{c}_{\mathrm{covis,sharp,next}},\hat{b}_{\mathrm{covis}},z_{u,\mathrm{risk}},\hat{p}_{\mathrm{safe}},\hat{e}_{m,\mathrm{risk,norm}},\hat{p}_{\mathrm{metric,safe}},c_{\mathrm{covis,sharp,bi}},\mathrm{support}$.
- Geometry masks/maps: $m_{\mathrm{gt}}$, $m_{\mathrm{covis,prev/next}}$, $M_{\mathrm{prev/next}}$.

Resolution contract (mandatory, Option A):
- Store canonical artifacts at full resolution only (dataset-native $H\times W$, $640\times640$ on TartanAir v2).
- Build all warps and disagreement labels at full resolution with full-resolution intrinsics $K$.
- Derive low-resolution SSM packs from full-resolution artifacts with one canonical downsampler:
  - probabilities/confidences: area/average pooling
  - residual magnitudes/errors with semantic dense values: area/average pooling
  - masked-reduction outputs or clipped error channels with `fill=0` sentinel + validity mask: validity-weighted pooling
    $$
    x_{\mathrm{low}}=\frac{\operatorname{avgpool}(m\cdot x)}{\operatorname{avgpool}(m)+\varepsilon_{\mathrm{red}}},\qquad
    m_{\mathrm{low}}=\mathbf{1}[\operatorname{maxpool}(m)>0]
    $$
    mandatory for $r_{\mathrm{temporal}}$, $r_{\mathrm{temporal,max}}$, and any thresholded disagreement/error magnitude used to derive $m_{\mathrm{dyn}}$.
  - binary validity masks: max-pooling then cast to $\{0,1\}$

3) Derived Refiner channels
- Build temporal disagreement from aligned poses ($T_{\mathrm{raw}}\rightarrow T_{\mathrm{aligned}}$ via Section 4.1b):
  - $r_{\mathrm{prev,clip}}=\min(r_{\mathrm{prev,raw}},r_{\max})$
  - $r_{\mathrm{next,clip}}=\min(r_{\mathrm{next,raw}},r_{\max})$
  - $r_{\mathrm{temporal}}=\mathrm{masked\_min}(\{r_{\mathrm{prev,clip}},r_{\mathrm{next,clip}}\},\{\mathrm{valid}_{\mathrm{prev}},\mathrm{valid}_{\mathrm{next}}\},\mathrm{fill}=0)$
  - $r_{\mathrm{temporal,max}}=\mathrm{masked\_max}(\{r_{\mathrm{prev,clip}},r_{\mathrm{next,clip}}\},\{\mathrm{valid}_{\mathrm{prev}},\mathrm{valid}_{\mathrm{next}}\},\mathrm{fill}=0)$
  - $\mathrm{valid}_{\mathrm{temporal}}=\mathrm{valid}_{\mathrm{prev}}\lor\mathrm{valid}_{\mathrm{next}}$
  - $\mathrm{valid}_{\mathrm{prev/next}}$ as explicit direction-validity channels
- Build auxiliary channels: $f_{\mathrm{flicker}}$, $\mathrm{support}$, $m_{\mathrm{dyn}}$.

4) Multi-view anchor target
- Build $\rho_{\mathrm{target,mv}}$ from warped neighbors (median or weighted median).

5) Training/inference warp contract
- Forward-splat warps are precompute-only.
- Training losses use:
  - GT map sampling for $L_{\mathrm{flicker,mc}}$ and $L_{\mathrm{edge,static}}$
  - differentiable pull warp ($\operatorname{warp\_invdepth\_pull\_train}$) for $L_{\mathrm{temp}}$

#### Inference loop-break (no external poses)
Decision:
- Resolve Pose $\leftrightarrow$ Confidence dependency with a fixed ordering.
Why:
- Prevents circular failure when both modules depend on each other.
Tradeoff:
- Adds one bootstrap pass.

1) Bootstrap MambaPose $\rightarrow T_{\mathrm{raw}}$
2) Run scale alignment (Section 4.1b) $\rightarrow T_{\mathrm{aligned}}$
3) Build MC/disagreement from aligned poses, then run ConfidenceNet
4) Optional one-pass rerun with confidence-informed masks

#### Scripts and order
- `scripts/confidence/precompute_dataset_depthpro.py`
- `scripts/confidence/precompute_dataset_geometry.py`
- `scripts/confidence/precompute_dataset_confidence_labels.py`
- `scripts/confidence/precompute_confidence_predictions_splits.py`
- `scripts/refiner_ssm/precompute_ssm_corpus.py`

Recommended order:
1) `scripts/confidence/build_confidence_manifest.py`
2) `scripts/confidence/precompute_confidence_predictions_splits.py`
3) `scripts/refiner_ssm/build_joint_ssm_manifest.py`
4) `scripts/refiner_ssm/precompute_ssm_corpus.py`

---

## 3. Data loader design (overlapping offline windows)

High-fidelity offline windowing (required):
- iterate trajectories in order; never mix state across unrelated sequences
- trajectory assembly contract (required):
  - if one logical video is stored as multiple clip files/shards, treat all shards as one continuous trajectory
  - maintain one global frame index across shards before windowing (file boundaries are not sequence boundaries)
  - only start a new trajectory on true discontinuities (scene cut, camera/source change, or missing-time gap beyond tolerance)
- process with overlapping sliding windows, e.g. `[0:100], [80:180], [160:260]`
- choose overlap so each frame used for metrics/output has both past and future context (center-valid strategy)
- process windows with asymmetric state policy (required default for overlap mode):
  - forward stream state is carried across sequential windows using cached global forward state at the window start index (`h_fwd[s_w-1]`)
  - backward stream state is reset at each window end (no backward carry across windows)
  - detach carried forward state at window boundaries during training to control memory growth
- use overlap as warm-up context; export/evaluate center-valid frames only
- blend predictions in overlap regions (linear or raised-cosine weights) to eliminate seams
- load M_prev and m_covis_prev for every frame; these are required for L_flicker_mc and L_edge_static
- load M_next for every frame (except last), required for future-aware L_flicker_mc and bidirectional L_edge_static
- use r_warp_low_t for flicker/edge weighting in training
- pose-noise injection (training-only sim-to-real hardening):
  - apply small random SE(3) perturbations to GT poses before computing `r_warp` and `M_prev/M_next`
  - tune jitter to approximate COLMAP residual reprojection error (~0.5-1.0 px)
  - run as online augmentation (preferred) or sample from a precomputed jittered-geometry bank
- implementation target: extend `SSMStreamingDataset` + `scripts/refiner_ssm/train_ssm_refiner_streaming.py` with overlap + bidirectional mode
- auto window sizing: probe GPU memory and pick largest `window_size` that fits, then derive overlap as a fraction (for example 20-30%)

Key requirements:
- never evaluate/export raw boundary frames without overlap blending
- in overlap mode, carry forward state across windows and reset backward state per window; this removes seam breathing from forward-state mismatch.

---

## 4. Model architecture (residual inverse depth + bidirectional VideoMamba)

High-level:
- build low-res per-frame input $X_{\mathrm{low},t}$
- spatial encoder $\to$ features $F_t$
- bidirectional VideoMamba core integrates over time with forward + backward state streams
- residual head predicts $d_{\log \rho,\mathrm{low},t}$
- learned convex upsampling produces $d_{\log \rho,\mathrm{up},t}$
- output $\rho_{\mathrm{final},t} = \rho_{\mathrm{pro},t}\exp(d_{\log \rho,\mathrm{up},t})$

### 4.1 Low-res input pack (optimized 11ch) & Stride Strategy

Decision:
- Use one active temporal-core interface: an 11-channel low-res pack.
Why:
- Removes correlated signals and keeps geometry cues explicit.
Tradeoff:
- Requires derived-channel precompute but gives cleaner optimization.

Active SSM input pack (11ch):
$$
X_{\mathrm{low},t} = \operatorname{concat}\!\left[
\rho_{\mathrm{in,low},t},
z_{u,\mathrm{risk,low},t},
\mathrm{support}_{\mathrm{low},t},
r_{\mathrm{temporal,low},t},
r_{\mathrm{temporal,max,low},t},
\mathrm{valid}_{\mathrm{prev,low},t},
\mathrm{valid}_{\mathrm{next,low},t},
m_{\mathrm{dyn,low},t},
Y_{\mathrm{low},t},
gY_{\mathrm{low},t},
f_{\mathrm{flicker,low},t}
\right] \in \mathbb{R}^{B\times 11\times H_{\mathrm{low}}\times W_{\mathrm{low}}}
$$

Stride decision:
- Default: stride 4 (`640x640 -> 160x160`).
- Why: better thin-structure retention.
- Tradeoff: higher memory than stride 8 fallback.

Auxiliary (not concatenated into $X_{\mathrm{low},t}$):
- $\hat{e}_{m,\mathrm{risk,norm}}$ for anchor losses (default Robust V3 Option A).
- $\hat{p}_{\mathrm{metric,safe}}$ for anchor losses (optional Option B).
- $\hat{b}_{\mathrm{covis,full}}$ for convex-upsample guidance.

Definitions (active path):
- $\rho_{\mathrm{in,low},t}$: normalized model input derived from $\rho_{\mathrm{pro,low},t}$ (feature scaling only)
  - $\rho_{\mathrm{in,low},t} = (\log(\rho_{\mathrm{pro,low},t} + \varepsilon) - \mu_{\mathrm{train}})/\sigma_{\mathrm{train}}$
  - keep losses/warps/drift in raw metric $\rho$-space.
- $z_{u,\mathrm{risk,low},t}$: standardized log-risk reprojection feature.
  - $\hat{e}_{u,\mathrm{risk}}^{(q)}=\max\!\left(\exp\!\big(\hat{\mu}_u+t_{\nu}^{-1}(q)\hat{\sigma}_u\big)-\varepsilon_u,\ 0\right)$ with $q=0.90$ or $0.95$.
  - $z_{u,\mathrm{risk}}=(\log(\hat{e}_{u,\mathrm{risk}}^{(q)}+\varepsilon_u)-\mu_{u,\log\mathrm{risk,train}})/\sigma_{u,\log\mathrm{risk,train}}$.
- $\mathrm{support}_{\mathrm{low},t}$: canonical temporal trust scalar.
  - $\mathrm{support}=\mathrm{valid}_{\mathrm{temporal}}\cdot c_{\mathrm{covis,sharp,bi}}\cdot \hat{p}_{\mathrm{safe}}\cdot w_{\mathrm{pose}}$.
  - if $\mathrm{valid}_{\mathrm{temporal}}=0$, force $\mathrm{support}=0$.
- disagreement channels are computed from aligned bidirectional warps (Section 4.1b) and kept as raw magnitudes plus explicit validity maps.
- $m_{\mathrm{dyn,low},t}$ and $f_{\mathrm{flicker,low},t}$ are normalized to $[0,1]$.

Legacy non-default interface variants were intentionally removed from the main flow; see Section 12 (Appendix) if needed.

### 4.1b Scale Alignment Logic (fixes pose-depth scale disconnect)
Goal: prevent low-frequency scale breathing caused by translation-scale mismatch between Depth Pro depth and pose translation.
Design note: this is the metric constraint that anchors camera translation to scene scale using Depth Pro geometry.

Given raw pose:
- $T_{\mathrm{raw},t-1\to t} = [R_{\mathrm{raw}}, t_{\mathrm{raw}}]$

Build a robust static support mask (low-res):
- first compute raw-direction disagreement from unscaled raw poses (before alignment):
  - $r_{\mathrm{prev,raw,low}}$, $r_{\mathrm{next,raw,low}}$, $\mathrm{valid}_{\mathrm{prev,raw,low}}$, $\mathrm{valid}_{\mathrm{next,raw,low}}$ from $T_{\mathrm{raw}}$
  - $r_{\mathrm{prev,raw,clip}}=\min(r_{\mathrm{prev,raw,low}},r_{\max})$
  - $r_{\mathrm{next,raw,clip}}=\min(r_{\mathrm{next,raw,low}},r_{\max})$
  - $\mathrm{valid}_{\mathrm{temporal,raw,low}}=\mathrm{valid}_{\mathrm{prev,raw,low}}\lor\mathrm{valid}_{\mathrm{next,raw,low}}$
  - $r_{\mathrm{temporal,raw,low}}=\mathrm{masked\_min}(\{r_{\mathrm{prev,raw,clip}},r_{\mathrm{next,raw,clip}}\},\{\mathrm{valid}_{\mathrm{prev,raw,low}},\mathrm{valid}_{\mathrm{next,raw,low}}\},\mathrm{fill}=0)$
  - important: do not zero-fill or threshold raw disagreement before checking the corresponding validity predicate.
- standard mode (confidence available):
  - support-driven form:
    $$
    m_{\mathrm{static,high\_conf}} =
    \mathbf{1}[\mathrm{valid}_{\mathrm{temporal,raw,low}}=1]\cdot
    \mathbf{1}[\mathrm{support}_{\mathrm{low}} > \tau_{\mathrm{support}}]\cdot
    \mathbf{1}[m_{\mathrm{dyn,low}} < \tau_{\mathrm{dyn}}]\cdot
    \mathbf{1}[r_{\mathrm{temporal,raw,low}} < \tau_r]\cdot
    \mathbf{1}[\mathrm{valid}_{\mathrm{flow,raw,low}}=1]\cdot
    \mathbf{1}[\lVert u_{\mathrm{flow,raw,low}}\rVert > \tau_{\mathrm{flow,min}}]\cdot
    \mathbf{1}[\lVert u_{\mathrm{flow,raw,low}}\rVert < \tau_{\mathrm{flow,max}}]\cdot
    \mathbf{1}[d_{\mathrm{epi,raw,low}} > \tau_{\mathrm{epi,min}}]
    $$
- bootstrap mode (confidence unavailable; required loop break):
  - $m_{\mathrm{parallax}} = \mathbf{1}[\rho_{\mathrm{pro,low}} > \rho_{\min}]$
  - $m_{\mathrm{blind,dyn}} = \mathbf{1}[|\Delta \rho_{\mathrm{pro,low}}| < \tau_{\mathrm{boot},\rho}] \cdot \mathbf{1}[|\Delta Y_{\mathrm{low}}| < \tau_{\mathrm{boot},\mathrm{luma}}]$ (confidence-free heuristic)
  - $m_{\mathrm{flow,epi}} = \mathbf{1}[\mathrm{valid}_{\mathrm{flow,raw,low}}=1]\cdot \mathbf{1}[\lVert u_{\mathrm{flow,raw,low}}\rVert > \tau_{\mathrm{flow,min}}]\cdot \mathbf{1}[\lVert u_{\mathrm{flow,raw,low}}\rVert < \tau_{\mathrm{flow,max}}]\cdot \mathbf{1}[d_{\mathrm{epi,raw,low}} > \tau_{\mathrm{epi,min}}]$
  - $m_{\mathrm{static,bootstrap}} = m_{\mathrm{parallax}} \cdot m_{\mathrm{blind,dyn}} \cdot m_{\mathrm{flow,epi}}$
  - use $m_{\mathrm{static,high\_conf}} = m_{\mathrm{static,bootstrap}}$ for the first pose-alignment pass.
- $u_{\mathrm{flow,raw,low}}$ is the reprojection flow magnitude implied by $T_{\mathrm{raw}}$ (or GT/external pose when available).
- $d_{\mathrm{epi,raw,low}}$ is per-pixel distance to the epipole / focus-of-expansion implied by $T_{\mathrm{raw}}$.
- $\mathrm{valid}_{\mathrm{flow,raw,low}}$ must be tracked explicitly; any flow-threshold gate must AND with it.
- if epipole lies outside the frame, evaluate only the valid-flow + flow-magnitude bounds and treat the epipole-distance gate as satisfied.
- flow/epipolar gates are mandatory for scale solving; if they cannot be computed, skip scale fitting and fallback to $S_{\mathrm{global}}[t]=1$.
- once ConfidenceNet is available, switch to the standard mask and (optionally) rerun alignment once.
- bootstrap/standard gate defaults (low-res domain):
  - $\tau_{\mathrm{flow,min}} \approx 0.25$ px
  - $\tau_{\mathrm{flow,max}} \approx 25$ px
  - $\tau_{\mathrm{epi,min}} \approx 8$ px

Scale factor estimation:
1) Initialization from depth-vs-translation triangulation scale:
   - $s_0 = \operatorname{median}(|D_{\mathrm{pro}}|\ \text{on}\ m_{\mathrm{static,high\_conf}})\ /\ \operatorname{median}(\operatorname{Triangulated}(t_{\mathrm{raw}})\ \text{on}\ m_{\mathrm{static,high\_conf}})$
2) Pairwise robust objective (local term):
   - $s^*_{\mathrm{pair}} = \arg\min_s\ \operatorname{median}\!\left(r_{\mathrm{warp}}(\rho_{\mathrm{pro},t-1}, \rho_{\mathrm{pro},t}; [R_{\mathrm{raw}}, s\cdot t_{\mathrm{raw}}])\ \text{on}\ m_{\mathrm{static,high\_conf}}\right)$
   - This is equivalent to normalizing $|t|$ so median reprojection disagreement is minimized on static/high-confidence pixels.
3) Window-global raw candidate collection (parallelizable):
   - do not apply scales yet; first collect a noisy per-frame sequence:
   - $s_{\mathrm{raw}}[t] = \arg\min_s\ \operatorname{median}\!\left(r_{\mathrm{warp}}(\rho_{\mathrm{pro},t-1}, \rho_{\mathrm{pro},t}; [R_{\mathrm{raw},t}, s\cdot t_{\mathrm{raw},t}])\ \text{on}\ m_{\mathrm{static,high\_conf},t}\right)$
   - expected behavior: $s_{\mathrm{raw}}$ is jittery and may contain spikes from dynamics / pose outliers.
4) Global anchor fit (required default):
   - fit a stiff, temporally smooth trajectory $S_{\mathrm{global}}[t]$ over the full window from $s_{\mathrm{raw}}[t]$:
     - outlier rejection stage: rolling/median filter on $s_{\mathrm{raw}}$ (for spike suppression)
     - smooth fit stage: Savitzky-Golay (large odd window, low poly order) or robust B-spline
   - default recommendation:
     - median kernel: $k_med = 7$
     - smooth window: $w_{\mathrm{smooth}} \approx 1\text{-}2$ seconds of frames (odd length, clipped to window length)
     - polynomial order: $poly_order = 1$ (very stiff)
   - rationale: suppresses frame-local hallucinations and enforces slow scale evolution to prevent breathing.
5) Apply global scale to aligned poses:
   - for each pair ending at frame $t$:
     - $T_{\mathrm{aligned},t-1\to t} = [R_{\mathrm{raw},t}, S_{\mathrm{global}}[t]\cdot t_{\mathrm{raw},t}]$
     - $T_{\mathrm{aligned},t+1\to t} = [R_{\mathrm{raw},t+1\to t}, S_{\mathrm{global}}[t]\cdot t_{\mathrm{raw},t+1\to t}]$
   - if a pair-centric parameterization is used, evaluate at pair midpoint $S_{\mathrm{global}}[t_{\mathrm{mid}}]$.
6) Safety clamp and fallback:
   - clamp trajectory values: $S_{\mathrm{global}}[t] = \operatorname{clamp}(S_{\mathrm{global}}[t], s_{\min}, s_{\max})$ (example: $[0.25, 4.0]$)
   - if static support is insufficient or window is too short for stable smoothing, fallback to:
     - previous valid $S_{\mathrm{global}}$ segment, else
     - constant $S_{\mathrm{window}}$ estimated from robust window median, else
     - identity scale ($1.0$) as last resort.

Reference pseudocode (contract-level):
```python
import numpy as np
from scipy.signal import medfilt, savgol_filter

def compute_global_scale_trajectory(
    s_raw: np.ndarray,
    *,
    k_med: int = 7,
    w_smooth: int = 51,
    poly_order: int = 1,
    s_min: float = 0.25,
    s_max: float = 4.0,
) -> np.ndarray:
    # 1) Outlier rejection for dynamic/pose spikes.
    s_filt = medfilt(s_raw, kernel_size=k_med)

    # 2) Very smooth global trajectory (large window, low order).
    w = min(w_smooth, len(s_filt) if len(s_filt) % 2 == 1 else len(s_filt) - 1)
    w = max(w, poly_order + 2 + ((poly_order + 2) % 2 == 0))
    if w < 3:
        s_global = np.full_like(s_filt, np.median(s_filt))
    else:
        s_global = savgol_filter(s_filt, window_length=w, polyorder=poly_order)

    return np.clip(s_global, s_min, s_max)
```

Optional VR upgrade: lightweight static-mask pose refinement before scale lock
- Motivation:
  - scale-only alignment assumes `R_raw` is correct; small rotation drift can leak into scale compensation and cause wobble.
- Procedure (test-time optimization, cheap; IRLS with redescending robust weights):
  1) initialize $T^{(0)} = T_{\mathrm{raw}}$
  2) for $k = 0\ldots 4$ (5 steps), run IRLS update on static-support pixels:
     - residuals: $r_i^{(k)} = |\rho_{\mathrm{pro},t}(i) - \operatorname{warp}(\rho_{\mathrm{pro},t-1}, T^{(k)})(i)|$
     - robust scale (MAD): $\sigma_k = \operatorname{median}(|r^{(k)} - \operatorname{median}(r^{(k)})|) / 0.6745 + \varepsilon$
     - normalized residuals: $u_i = r_i^{(k)} / \sigma_k$
     - Tukey weights:
       - $w_i = (1 - (u_i/c)^2)^2$ if $|u_i| \le c$, else $0$
     - weighted objective:
       - $E_k(T) = \sum_i m_{\mathrm{static,high\_conf}}(i)\,w_i\,r_i(T)^2$
     - gradient step:
       - $g_k = \nabla_T E_k(T^{(k)})$
       - $T^{(k+1)} = \operatorname{boxplus}(T^{(k)}, -lr\cdot \operatorname{clip}(g_k, g_{\max}))$
     - recommended cutoff: $c = 4.685$ (or $c = 3.0$ for aggressive dynamic suppression)
     - lookahead implementation check (planar-scene ambiguity):
       - in near-planar views, translation magnitude and global scale can be weakly identifiable ($t_z$/scale tradeoff).
       - coding hygiene: during this IRLS loop, do not introduce a free translation-scale parameter; optimize SE(3) pose only.
       - practical safeguard: damp translation updates slightly more than rotation (or partially freeze translation norm) if instability appears.
  3) set $T_{\mathrm{refined}} = T^{(5)} = [R_{\mathrm{refined}}, t_{\mathrm{refined}}]$
  4) run the same raw-candidate + smooth-trajectory pipeline on refined poses (replace $R_{\mathrm{raw}},t_{\mathrm{raw}}$ with $R_{\mathrm{refined}},t_{\mathrm{refined}}$):
     - collect $s_{\mathrm{raw,refined}}[t]$ with the pairwise objective on refined poses
     - fit $S_{\mathrm{global,refined}}[t]$ with the same robust smoother
  5) final aligned pose:
     - $T_{\mathrm{aligned}} = [R_{\mathrm{refined}}, S_{\mathrm{global,refined}}[t]\cdot t_{\mathrm{refined}}]$ (or midpoint indexing for pair-centric mode)
- Fallback behavior:
  - if static support is insufficient in a window ($\sum \operatorname{sum}(m_{\mathrm{static,high\_conf}}) < N_{\min,\mathrm{window}}$), reuse previous valid $S_{\mathrm{global}}$ segment or default to $S_{\mathrm{global}}[t]=1$.
- Scope:
  - enable this in predicted-pose fallback mode by default; keep it disabled for trusted external metric poses unless running calibration experiments.
  - rationale: dynamic actors produce large residuals and get near-zero Tukey weights, so optimization locks to static background instead of rotating/translating to follow moving objects.
  - note: any small translation-scale drift introduced during IRLS is corrected by the subsequent window-global scale re-fit ($S_{\mathrm{global,refined}}$).

Aligned poses:
- standard window-global mode: $T_{\mathrm{aligned},t-1\to t} = [R_{\mathrm{raw}}, S_{\mathrm{global}}[t]\cdot t_{\mathrm{raw}}]$ (or $S_{\mathrm{global}}[t_{\mathrm{mid}}]$)
- optional VR-refine mode: $T_{\mathrm{aligned},t-1\to t} = [R_{\mathrm{refined}}, S_{\mathrm{global,refined}}[t]\cdot t_{\mathrm{refined}}]$ (or midpoint indexing)
- $T_{\mathrm{aligned},t+1\to t}$ is computed with the same alignment logic for the next-direction warp

Contract:
- $r_{\mathrm{temporal}}$ must be computed from aligned bidirectional poses ($T_{\mathrm{aligned},t-1\to t}$, $T_{\mathrm{aligned},t+1\to t}$) before entering the SSM.
- directional validities ($\mathrm{valid}_{\mathrm{prev}}$, $\mathrm{valid}_{\mathrm{next}}$) must accompany temporal disagreement channels.
- if $\mathrm{valid}_{\mathrm{temporal}}$ is used, define it as $\mathrm{valid}_{\mathrm{prev}} \lor \mathrm{valid}_{\mathrm{next}}$ (no ambiguity between invalid and low disagreement).
- Geometry-conditioning tokens/channels in Section 4.6 should also consume aligned poses (not $T_{\mathrm{raw}}$).
- in offline overlap-window mode, do not use independent per-pair scales as the default path; use the smooth window-global trajectory $S_{\mathrm{global}}[t]$.
- For trusted external metric poses, this alignment step is still run as a no-op ($S_{\mathrm{global}}[t]=1$) unless explicitly enabled for calibration experiments.
- For TartanAir-v2 supervised training (fixed known intrinsics + trusted dataset poses), default to this no-op path ($S_{\mathrm{global}}[t]=1$), except when explicitly enabling pose-noise/domain-randomization experiments.

### 4.2 Spatial encoder
- small conv stack producing F_t (B, C_feat, H_low, W_low)
- C_feat ~ 64

### 4.3 Temporal core: Bidirectional VideoMamba (Bi-Mamba) over time
Recommendation: patchify spatially, then apply two temporal Mamba passes along T per patch token (forward and backward).
Note: state size scales with N_patches × C, so prefer larger patches (e.g., 16×16 or 32×32) to keep memory bounded.

Pipeline:
1) Patchify F_t into tokens:
   tokens_t: (B, N_patches, C_feat)
2) Stack over time:
   tokens: (B, T, N_patches, C_feat)
3) Reshape:
   (B*N_patches, T, C_feat)
4) Forward pass (0→T):
   - init $state_fwd = h_{\mathrm{fwd,cache}}[s_w-1]$ from the previous sequential window (or zeros for the first window in a trajectory)
   - $(y_fwd, state_fwd_out) = VideoMamba(tokens, state=state_fwd, return_state=True)$
   - cache the updated forward state for downstream windows; detach at window boundaries in training mode
5) Backward pass (T→0):
   - reverse tokens along time: $tokens_rev = reverse_t(tokens)$
   - init $state_bwd = zeros$ (or learned query) at each window end (overlap mode default)
   - $(y_bwd_rev, state_bwd_out) = VideoMamba(tokens_rev, state=state_bwd, return_state=True)$
   - unreverse: $y_bwd = reverse_t(y_bwd_rev)$
   - do not carry backward state across windows
6) Gated fusion (smart stitch):
   - predict soft reliability gate $G = sigmoid(GateHead(concat[y_fwd, y_bwd]))$, with `G in [0,1]`
   - interpret `y_fwd` as past-supported features and `y_bwd` as future-supported features
   - $y_fused = G * y_fwd + (1 - G) * y_bwd$
   - optional residual merge for extra capacity:
     - $y_bi = y_fused + MergeMLP(concat[y_fwd, y_bwd])$
   - if merge branch is disabled, use $y_bi = y_fused$
7) Reshape back to per-frame feature maps and feed residual head.

Mathematical view (contract-level, token SSM):
- Let $X_t \in \mathbb{R}^{B \times C_{\mathrm{in}} \times H_{\mathrm{low}} \times W_{\mathrm{low}}}$ be the low-res input pack at frame $t$.
- Spatial encoding:
  - $F_t = E_{\theta}(X_t),\qquad F_t \in \mathbb{R}^{B \times C_{\mathrm{feat}} \times H_{\mathrm{low}} \times W_{\mathrm{low}}}$
- Patch tokenization ($P = H_p W_p$ tokens per frame):
  - $Z_t = \mathrm{Patchify}(F_t),\qquad Z_t \in \mathbb{R}^{B \times P \times C_{\mathrm{tok}}}$
  - For each batch+patch stream index $i \in \{1,\dots,BP\}$, define sequence $u_i[1{:}T]$.

Per-direction selective SSM recurrence (per layer, simplified form):
- $h_k = A_k h_{k-1} + B_k u_k$
- $y_k = C_k h_k + D u_k$
- $A_k, B_k, C_k$ are input-conditioned (selective) and discretized from continuous SSM parameters.
- In practice this is the VideoMamba scan operator; equations above are the contract-level interpretation.

Forward and backward streams:
- Forward stream over time $k = 1,\dots,T$:
  - $y_{\mathrm{fwd}}[1{:}T],\ h_{\mathrm{fwd}}[T] = \mathrm{SSM}_{\mathrm{fwd}}(u[1{:}T], h_{\mathrm{fwd}}[0])$
- Backward stream over reversed time:
  - $u_{\mathrm{rev}}[k] = u[T-k+1]$
  - $y_{\mathrm{bwd,rev}}[1{:}T],\ h_{\mathrm{bwd}}[T] = \mathrm{SSM}_{\mathrm{bwd}}(u_{\mathrm{rev}}[1{:}T], h_{\mathrm{bwd}}[0])$
  - $y_{\mathrm{bwd}}[k] = y_{\mathrm{bwd,rev}}[T-k+1]$

Bidirectional fusion:
- $g_k = \sigma\!\left(W_g [y_{\mathrm{fwd}}[k]; y_{\mathrm{bwd}}[k]] + b_g\right)$
- $y_{\mathrm{fused}}[k] = g_k \odot y_{\mathrm{fwd}}[k] + (1-g_k)\odot y_{\mathrm{bwd}}[k]$
- Optional merge residual:
  - $y_{\mathrm{bi}}[k] = y_{\mathrm{fused}}[k] + \mathrm{MLP}([y_{\mathrm{fwd}}[k]; y_{\mathrm{bwd}}[k]])$
  - if merge disabled: $y_{\mathrm{bi}}[k] = y_{\mathrm{fused}}[k]$

Map back to images and predict residual depth:
- $F_{\mathrm{temporal},t} = \mathrm{Unpatchify}(y_{\mathrm{bi}}[t])$
- $d_{\log \rho,\mathrm{low},t} = \mathrm{Head}(F_{\mathrm{temporal},t})$
- $d_{\log \rho,\mathrm{up},t} = \mathrm{Upsample}(d_{\log \rho,\mathrm{low},t};\ \mathrm{guidance})$
- $d_{\log \rho,\mathrm{up},t} \leftarrow s\,\tanh\!\left(\frac{d_{\log \rho,\mathrm{up},t}}{s}\right)$ (safety clamp)
- $\rho_{\mathrm{final},t} = \rho_{\mathrm{pro},t}\,\exp\!\left(d_{\log \rho,\mathrm{up},t}\right)$
- $D_{\mathrm{final},t} = \frac{1}{\rho_{\mathrm{final},t} + \varepsilon}$

Overlap-window state semantics (default offline mode):
- For window `w` with span `[s_w, e_w]`:
  - forward init: $h_{\mathrm{fwd}}^{(w)}[s_w-1] = h_{\mathrm{fwd,global}}[s_w-1]$
  - backward init (on reversed stream): $h_{\mathrm{bwd}}^{(w)}[e_w+1] = 0$
- Asymmetric carry policy:
  - forward carry required: $h_{\mathrm{fwd}}^{(w+1)}[s_{w+1}-1] = h_{\mathrm{fwd,global}}[s_{w+1}-1]$ from the sequential scan of preceding frames
  - backward reset required: $h_{\mathrm{bwd}}^{(w+1)}[e_{w+1}+1]$ is reinitialized independently
- Final per-frame output is weighted overlap blending:
  - $\rho_{\mathrm{out}}[t] = \frac{\sum_w \alpha_w[t]\rho_w[t]}{\sum_w \alpha_w[t] + \varepsilon}$

Why Bi-Mamba:
- disocclusions get future evidence from the backward stream
- backward stream stabilizes jittery forward estimates under rapid camera motion.
- gated fusion can suppress the wrong directional branch locally (for example, past-occluded pixels at disocclusions).

### 4.4 Residual head and safety clamp (multiplicative log parameterization)
Per frame:
- $d_{\log \rho,\mathrm{low},t} = \mathrm{Head}(F_{\mathrm{temporal},t}) \in \mathbb{R}^{B \times 1 \times H_{\mathrm{low}} \times W_{\mathrm{low}}}$

Upsample and clamp in log space:
- $d_{\log \rho,\mathrm{up},t} = \mathrm{Upsample}(d_{\log \rho,\mathrm{low},t})$
- $d_{\log \rho,\mathrm{up},t} = \tanh\!\left(\frac{d_{\log \rho,\mathrm{up},t}}{s}\right)s$
Choose s as the max allowed log correction magnitude.

Final inverse depth:
- $\rho_{\mathrm{final},t} = \rho_{\mathrm{pro},t}\exp\!\left(d_{\log \rho,\mathrm{up},t}\right)$

Why this parameterization:
- naturally bounds relative correction size across depth ranges
- guarantees $\rho_{\mathrm{final},t} > 0$ without post-hoc clipping

### 4.5 Learned convex upsampling (RAFT-style)
Goal: recover full-res $d_{\log \rho,\mathrm{up}}$ without texture-copy artifacts from fixed guided filters.

Inputs:
- F_temporal_t (low-res features, H_low x W_low)
- HighRes_Features_t (full-res, pixel-aligned high-frequency guidance)
- b̂_covis_full (full-res boundary map) as geometric edge guidance

High-frequency guidance construction (required for thin-structure recovery):
- Default lightweight extractor:
  - $HighRes_Features_t = concat[ |Sobel_x(Y_t)|, |Sobel_y(Y_t)|, |∇Y_t| ]$
- Alternative (if learned guidance is preferred):
  - shallow stride-1 CNN stem on `RGB_t` with small kernels only (no early striding), preserving pixel alignment.
- Guidance alignment requirement:
  - avoid heavy full-resolution fusion in the mask-logit path.
  - encode full-res guidance to stride-4 with an anti-aliased guidance encoder (strided conv stack), then fuse at low resolution.
  - this preserves useful edge cues while keeping mask prediction memory linear in low-res map size.
  - prohibited pattern: concatenating 64ch temporal features at full resolution and running 3x3 mask convs before `PixelUnshuffle`.
  - risk: this recreates the main VRAM bottleneck that stride-4 temporal processing was meant to avoid.

Mask predictor head:
- Input change (critical):
  - before: `F_temporal_t` ($C=64$)
  - now: low-res RAFT-style mask prediction with encoded guidance
    - low-res temporal branch: $F_{\mathrm{low}} = Conv_{\mathrm{low}}(F_{\mathrm{temporal},t})$ at `(H_low, W_low)`
    - guidance encoder: $G_{\mathrm{low}} = Enc_{\times 4}(concat[HighRes\_Features_t, \hat{b}_{\mathrm{covis,full}}])$ at `(H_low, W_low)`
    - low-res fusion: $F_{\mathrm{fuse,low}} = concat[F_{\mathrm{low}}, G_{\mathrm{low}}]$
    - low-res mask logits: $upsample\_mask_t = Conv1x1(Conv3x3(F_{\mathrm{fuse,low}}))$ with channels `(s*s*9, H_low, W_low)`
- Output 1: $d_{\log \rho,\mathrm{low},t}$ ($1 \times H_{\mathrm{low}} \times W_{\mathrm{low}}$) — coarse log-residual
- Output 2: $\mathrm{upsample\_mask}_t$ ($s \cdot s \cdot 9 \times H_{\mathrm{low}} \times W_{\mathrm{low}}$), where $s = 4$ (for Stride 4)
  - Each low-res cell predicts an $s \times s$ grid of $3 \times 3$ mixing weights (16 high-res pixels per low-res cell)
  - Channel count is $16 \cdot 9 = 144$
  - Ensure the mask head includes a hidden layer (e.g., 256ch) before projecting to the mask space
  - edge priors influence logits through `G_low` (edge-aware encoded guidance), not through full-res temporal-feature fusion.

Convex combination (differentiable op):
- Softmax the 9 weights for each high-res pixel so they sum to 1
- Unfold $d_{\log \rho,\mathrm{low},t}$ into $3\times3$ neighborhoods
- For each high-res pixel p, take the weighted sum of its 3x3 low-res neighbors
- $d_{\log \rho,\mathrm{up},t}[p] = \sum_i (\mathrm{weights}_i \cdot \mathrm{neighbor}_i)$

Notes:
- Guarantees local-range outputs (no extreme hallucinations).
- Sharp edges are possible by concentrating weight on a single neighbor.
- Use `unfold` or a small custom CUDA kernel; unfold is fast enough for inference.
- If thin structures (fences/wires) disappear after increasing stride, revert to stride 4 and re-check $d_{\log \rho,\mathrm{up}}$ edge recall.

### 4.6 Geometry correction gate (VGGSfM principle)
Goal: let the refiner correct depth using explicit camera-motion context instead of treating temporal disagreement as texture-only noise.

Inputs:
- inject aligned bidirectional pose context into the VideoMamba refiner:
  - `T_aligned_{t-1→t}` and `T_aligned_{t+1→t}` as global conditioning tokens (or broadcasted low-res channels).
- keep `r_temporal_low_t` (min) and `r_temporal_max_low_t` (max) as local disagreement cues from aligned bidirectional warps.
- always provide `valid_prev_low_t` and `valid_next_low_t` so invalid temporal regions are explicit.

Logic:
- if `r_temporal` is high and aligned bidirectional poses indicate consistent global motion, bias updates toward geometry-consistent correction.
- gate this logic by $\mathrm{valid}_{\mathrm{prev}} \lor \mathrm{valid}_{\mathrm{next}}$ (ignore disagreement where neither temporal direction is valid).
- example intuition: if aligned poses indicate leftward camera motion but local depth implies no expected shift, increase correction magnitude in low-confidence regions.

Implementation notes:
- start with FiLM-style conditioning from a compact bidirectional pose token to avoid destabilizing the temporal core.
- keep conditioning residual (small gain) and clip pose-token magnitude to prevent outlier-driven updates.

---

## 5. Losses (supervised + motion-compensated temporal + soft anchoring)

Train primarily in $\rho$-space.

Total:
$$
L_{\mathrm{total}} = \lambda_{\mathrm{identity}}L_{\mathrm{identity}}
+ \lambda_{\mathrm{gt}}L_{\mathrm{gt}}
+ \lambda_{\mathrm{flicker}}L_{\mathrm{flicker,mc}}
+ \lambda_{\mathrm{temp}}L_{\mathrm{temp}}
+ \lambda_{\mathrm{anchor}}L_{\mathrm{anchor,total}}
+ \lambda_{\mathrm{drift}}L_{\mathrm{drift}}
+ \lambda_{\mathrm{smooth}}L_{\mathrm{smooth}}
+ \lambda_{\mathrm{dyn,spatial}}L_{\mathrm{dyn,spatial}}
+ \lambda_{\mathrm{edge,align}}L_{\mathrm{edge,align}}
+ \lambda_{\mathrm{edge,static}}L_{\mathrm{edge,static}}
$$

Curriculum schedule (loss staging):
- Phase 0 / identity warmup (epoch 0–4): $L_{\mathrm{identity}} +$ strong $L_{\mathrm{anchor,frame}}$ only.
  - Set $\lambda_{\mathrm{gt}} = 0$ and $\lambda_{\mathrm{mv}} = 0$ in this phase.
  - Goal: force near-identity mapping before any GT-driven correction pressure.
- Phase 1 / supervised ramp-in (epoch 5–9): linearly ramp $\lambda_{\mathrm{gt}}$ (and $\lambda_{\mathrm{mv}}$) from 0 to target, and add $L_{\mathrm{flicker,mc}} + L_{\mathrm{temp}}$.
- Phase 2 / refinement (epoch 10+): add $L_{\mathrm{smooth}} + L_{\mathrm{drift}} + L_{\mathrm{dyn,spatial}}$ (gentle regularization + long-run stabilization).

### 5.0 Identity residual warmup
$$
L_{\mathrm{identity}} = \operatorname{mean}\!\left(\left|d_{\log \rho,\mathrm{up}}\right|\right)
$$

### 5.1 Ground truth accuracy
$$
L_{\mathrm{gt}} = \operatorname{mean}\!\left(m_{\mathrm{gt}} \cdot |\rho_{\mathrm{final}} - \rho_{\mathrm{gt}}|\right)
$$

### 5.2 Motion-compensated flicker loss (primary stability, future-aware occlusion handling)
Use both past and future correspondences computed from GT geometry:
- $M_{\mathrm{prev}}(x,t) = (u_{\mathrm{prev}}, v_{\mathrm{prev}}, v_{\mathrm{flag,prev}})$ for $t \to t-1$
- $M_{\mathrm{next}}(x,t) = (u_{\mathrm{next}}, v_{\mathrm{next}}, v_{\mathrm{flag,next}})$ for $t \to t+1$

Training warp contract (required):
- Default path: use GT correspondence maps $M_{\mathrm{prev}}/M_{\mathrm{next}}$ as sampling grids (training only).
- Do NOT use forward splat + z-buffer inside loss graphs.
- For fallback/ablation only: pull warp ($\operatorname{warp\_invdepth\_pull\_train}$) may be used, but its validity mask must still be AND-ed with GT covisibility flags.

Training-only correspondence sampling (occlusion-valid by construction):
- $\rho_{\mathrm{prev}\to t} = \operatorname{grid\_sample}(\rho_{\mathrm{final},t-1}, \mathrm{grid}=(u_{\mathrm{prev}}, v_{\mathrm{prev}}))$
- $\rho_{\mathrm{next}\to t} = \operatorname{grid\_sample}(\rho_{\mathrm{final},t+1}, \mathrm{grid}=(u_{\mathrm{next}}, v_{\mathrm{next}}))$
- $\mathrm{valid}_{\mathrm{prev}\to t} = \operatorname{in\_bounds}(u_{\mathrm{prev}}, v_{\mathrm{prev}})\cdot v_{\mathrm{flag,prev}}$
- $\mathrm{valid}_{\mathrm{next}\to t} = \operatorname{in\_bounds}(u_{\mathrm{next}}, v_{\mathrm{next}})\cdot v_{\mathrm{flag,next}}$

Directional errors:
- $e_{\mathrm{prev,raw}} = |\rho_{\mathrm{final},t} - \rho_{\mathrm{prev}\to t}|$
- $e_{\mathrm{next,raw}} = |\rho_{\mathrm{final},t} - \rho_{\mathrm{next}\to t}|$

Occlusion-robust bidirectional error:
- $e_{\mathrm{prev,clip}}=\min(e_{\mathrm{prev,raw}},e_{\max})$
- $e_{\mathrm{next,clip}}=\min(e_{\mathrm{next,raw}},e_{\max})$
- $v_{\mathrm{bi}} = \mathrm{valid}_{\mathrm{prev}\to t}\lor\mathrm{valid}_{\mathrm{next}\to t}$
- $e_{\mathrm{bi}} = \mathrm{masked\_min}(\{e_{\mathrm{prev,clip}},e_{\mathrm{next,clip}}\},\{\mathrm{valid}_{\mathrm{prev}\to t},\mathrm{valid}_{\mathrm{next}\to t}\},\mathrm{fill}=0)$
- $e_{\mathrm{max}} = \mathrm{masked\_max}(\{e_{\mathrm{prev,clip}},e_{\mathrm{next,clip}}\},\{\mathrm{valid}_{\mathrm{prev}\to t},\mathrm{valid}_{\mathrm{next}\to t}\},\mathrm{fill}=0)$ (dynamic-sensitive companion)

Practical boundary fallback:
- if only one side is valid (window boundary / first-last frame), min/max reduce to that side.
- if neither side is valid, values are set to $0$ and excluded by $v_{\mathrm{bi}} = 0$.

Separate geometric disagreement from dynamic motion:
- $r_{\mathrm{geo,prev}} = \min(r_{\mathrm{warp,prev}}, r_{\max})$
- $r_{\mathrm{geo,next}} = \min(r_{\mathrm{warp,next}}, r_{\max})$
- $r_{\mathrm{geo}} = \mathrm{masked\_min}(\{r_{\mathrm{geo,prev}},r_{\mathrm{geo,next}}\},\{\mathrm{valid}_{\mathrm{prev}\to t},\mathrm{valid}_{\mathrm{next}\to t}\},\mathrm{fill}=0)$
- $r_{\mathrm{geo,max}} = \mathrm{masked\_max}(\{r_{\mathrm{geo,prev}},r_{\mathrm{geo,next}}\},\{\mathrm{valid}_{\mathrm{prev}\to t},\mathrm{valid}_{\mathrm{next}\to t}\},\mathrm{fill}=0)$
- $\mathrm{both}_{\mathrm{valid}} = \mathrm{valid}_{\mathrm{prev}\to t}\cdot \mathrm{valid}_{\mathrm{next}\to t}$
- $\mathrm{both}_{\mathrm{large}} = \mathrm{both}_{\mathrm{valid}}\cdot \mathbf{1}[(r_{\mathrm{geo,prev}} > \tau_{\mathrm{dyn,both}})\land(r_{\mathrm{geo,next}} > \tau_{\mathrm{dyn,both}})]$
- $m_{\mathrm{dyn}} = \operatorname{stopgrad}\!\left(
    clamp(
      (0.6 \cdot \sigma(k_{\mathrm{dyn}}\cdot (r_{\mathrm{geo,max,norm}} - \tau_{\mathrm{dyn,max}})) + 0.4 \cdot \mathrm{both}_{\mathrm{large}})\cdot \mathrm{support},
      0, 1
    )
  \right)$
  where $r_{\mathrm{geo,max,norm}}$ is percentile-normalized from $r_{\mathrm{geo,max}}$ per sequence/window.
- $w_{\mathrm{dyn,gate}} = \operatorname{clamp}(1 - m_{\mathrm{dyn}} + \eta_{\mathrm{dyn}}, \eta_{\mathrm{dyn}}, 1)$

Define visibility-aware weights:
$$
w_{\mathrm{flicker}} = \exp(-r_{\mathrm{geo}}/\tau_{\mathrm{warp}})
\cdot w_{\mathrm{dyn,gate}}
\cdot \operatorname{clamp}(1 - \beta \cdot \hat{b}_{\mathrm{covis}}, 0, 1)
\cdot \operatorname{clamp}(1 - \hat{e}_{u,\mathrm{risk,norm}}, 0, 1)
\cdot \operatorname{clamp}(1 + \gamma \cdot f_{\mathrm{flicker},t}, 1, w_{\max})
$$

Suggested: $\tau_{\mathrm{warp}} \approx 0.02$ in $\rho$-space, $\beta \approx 0.5$, $\gamma \approx 0.5$, $w_{\max} \approx 2$, $\eta_{\mathrm{dyn}} \approx 0.1$,
$\tau_{\mathrm{dyn,max}}$ from a high disagreement percentile (for example P75-P85), $\tau_{\mathrm{dyn,both}}$ slightly lower.
Notes:
- $v_{\mathrm{bi}}$ enforces valid correspondence from either temporal side.
- GT $v_{\mathrm{flag,prev}}/v_{\mathrm{flag,next}}$ are mandatory in $\mathrm{valid}_{\mathrm{prev}\to t}/\mathrm{valid}_{\mathrm{next}\to t}$; in-bounds alone is insufficient.
- $r_{\mathrm{geo}}$ keeps camera-motion weighting robust without letting extreme outliers dominate.
- $m_{\mathrm{dyn}}$ uses dynamic-sensitive disagreement (`max`/both-large), not only `min`, to avoid hiding non-rigid motion.
- $w_{\mathrm{dyn,gate}}$ avoids fully disabling temporal supervision on dynamic pixels.
- $\hat{b}_{\mathrm{covis}}$ guards occlusion boundaries.
- $\hat{e}_{u,\mathrm{risk,norm}}$ is the quantile-risk reprojection error normalized to $[0,1]$ using $u_{\mathrm{scale}}$.
- If a pixel is newly revealed at `t` (occluded at `t-1`), the `t+1` warp can still stabilize it.
- `min(prev,next)` is retained for temporal-safety robustness; dynamic detection should use `max` or both-direction evidence.
- masked min/max must be used for all directional reductions; invalid-direction sentinels are not valid for thresholding contracts.

Flicker loss:
$$
L_{\mathrm{flicker,mc}} =
\frac{\sum\!\left(w_{\mathrm{flicker}}\cdot v_{\mathrm{bi}}\cdot e_{\mathrm{bi}}\right)}
{\sum\!\left(w_{\mathrm{flicker}}\cdot v_{\mathrm{bi}}\right)+\varepsilon_{\mathrm{red}}}
$$

### 5.3 Motion-compensated temporal correctness (GT residual match)
Avoid naive per-pixel temporal diffs; match temporal residuals to GT.

Differentiable pull-warp operators using GT geometry:
- $\rho_{\mathrm{prev,warp}}, \mathrm{valid}_{\mathrm{prev}} = \operatorname{warp\_invdepth\_pull\_train}(\rho_{\mathrm{final},t-1}, D_{\mathrm{ref},t}, T_{t\to t-1}, K)$
- $\rho_{\mathrm{next,warp}}, \mathrm{valid}_{\mathrm{next}} = \operatorname{warp\_invdepth\_pull\_train}(\rho_{\mathrm{final},t+1}, D_{\mathrm{ref},t}, T_{t\to t+1}, K)$
- $\rho_{\mathrm{gt,prev,warp}}, \mathrm{valid}_{\mathrm{prev,gt}} = \operatorname{warp\_invdepth\_pull\_train}(\rho_{\mathrm{gt},t-1}, D_{\mathrm{ref},t}, T_{t\to t-1}, K)$
- $\rho_{\mathrm{gt,next,warp}}, \mathrm{valid}_{\mathrm{next,gt}} = \operatorname{warp\_invdepth\_pull\_train}(\rho_{\mathrm{gt},t+1}, D_{\mathrm{ref},t}, T_{t\to t+1}, K)$

Define weights:
- $w_{\mathrm{temp,prev}} = m_{\mathrm{covis,prev}} \cdot \mathrm{valid}_{\mathrm{prev}} \cdot \mathrm{valid}_{\mathrm{prev,gt}}$
- $w_{\mathrm{temp,next}} = m_{\mathrm{covis,next}} \cdot \mathrm{valid}_{\mathrm{next}} \cdot \mathrm{valid}_{\mathrm{next,gt}}$

Directional residual-matching losses:
- $L_{\mathrm{temp,prev}} = \operatorname{mean}\!\left(w_{\mathrm{temp,prev}} \cdot |(\rho_{\mathrm{final},t} - \rho_{\mathrm{prev,warp}}) - (\rho_{\mathrm{gt},t} - \rho_{\mathrm{gt,prev,warp}})|\right)$
- $L_{\mathrm{temp,next}} = \operatorname{mean}\!\left(w_{\mathrm{temp,next}} \cdot |(\rho_{\mathrm{final},t} - \rho_{\mathrm{next,warp}}) - (\rho_{\mathrm{gt},t} - \rho_{\mathrm{gt,next,warp}})|\right)$
- $L_{\mathrm{temp}} = 0.5 \cdot (L_{\mathrm{temp,prev}} + L_{\mathrm{temp,next}})$

### 5.4 Split anchoring (do-no-harm per-frame + temporal multi-view stability)
Preserve stable Depth Pro structure while still using temporal support when available.

A) Per-frame do-no-harm anchor:
- weight (default Robust V3 Option A):
  $$
  \tilde{w}_{\mathrm{anchor,frame}}=\exp\!\left(-\frac{\hat{e}_{m,\mathrm{risk,norm}}}{\tau_m}\right),\qquad
  w_{\mathrm{anchor,frame}} = \operatorname{stopgrad}\!\left(\max(w_{\min},\tilde{w}_{\mathrm{anchor,frame}})\right)
  $$
- required default: $w_{\min}=0.05$ (anchor floor to prevent full release under confidence failure).
- optional alternative (Option B):
  $$
  w_{\mathrm{anchor,frame}} = \operatorname{stopgrad}\!\left(\max(w_{\min},\hat{p}_{\mathrm{metric,safe}}(\delta_{\mathrm{rel,tol}}))\right)
  $$
- target: $\rho_{\mathrm{pro}}$
- loss:
  $L_{\mathrm{anchor,frame}} = \operatorname{mean}(m_{\mathrm{gt}} \cdot w_{\mathrm{anchor,frame}} \cdot |\rho_{\mathrm{final}} - \rho_{\mathrm{pro}}|)$

B) Temporal multi-view anchor:
- weight (canonical support form):
  $$
  w_{\mathrm{anchor,mv}} =
  \operatorname{stopgrad}\!\left(
  \mathrm{support}
  \right)
  $$
- target: $\rho_{\mathrm{target,mv}}$ from Section 2.1
- loss:
  $L_{\mathrm{anchor,mv}} = \operatorname{mean}(m_{\mathrm{gt}} \cdot w_{\mathrm{anchor,mv}} \cdot |\rho_{\mathrm{final}} - \rho_{\mathrm{target,mv}}|)$

Combined anchor:
- $L_{\mathrm{anchor,total}} = L_{\mathrm{anchor,frame}} + \lambda_{\mathrm{mv}} \cdot L_{\mathrm{anchor,mv}}$

Why split anchoring:
- per-frame anchor stays conservative even when temporal covisibility is low
- multi-view anchor stabilizes predictions when valid temporal support exists
- avoids over-freeing occluded/out-of-FOV pixels from all anchoring pressure

### 5.5 No residual hard-gate in the base recipe
The base recipe intentionally omits residual magnitude gating terms (for example $L_{\mathrm{res,gate}}$) to avoid recreating the hard-gating paradox in optimization form.
If extra conservatism is needed later, add a weak residual prior only after temporal stability is verified.

### 5.6 Drift controller (locks residual scale)
Penalize low-frequency drift introduced by the refiner, not scene-depth-distribution changes.

Trusted mask:
$$
m_{\mathrm{trust}} = \operatorname{stopgrad}(\mathrm{support} > \tau_{\mathrm{support,drift}})\cdot \operatorname{stopgrad}(m_{\mathrm{dyn}} < \tau_{\mathrm{dyn,drift}})\cdot m_{\mathrm{gt}}
$$

Per-frame trusted residual-bias statistic (robust to heavy tails):
$$
\Delta_t = \operatorname{trimmed\_mean}\!\left(\log(\rho_{\mathrm{final}}+\varepsilon)-\log(\rho_{\mathrm{pro}}+\varepsilon)\mid m_{\mathrm{trust}},\ \text{drop top/bottom }5\%\right)
$$

Low-frequency drift loss ($\Delta$ frames apart):
$$
L_{\mathrm{drift}} = |\Delta_t - \Delta_{t-\Delta}|^2
$$
Choose $\Delta$ like 16 or 32.
Suggested trust thresholds: $\tau_{\mathrm{support,drift}}=0.2$, $\tau_{\mathrm{dyn,drift}}=0.3$.

### 5.7 Edge-aware smoothness on residual
Prefer smoothing $\Delta \rho$, not full $\rho$.

$$
L_{\mathrm{smooth}} = \operatorname{mean}\!\left(|\nabla \Delta \rho_{\mathrm{up}}| \cdot \exp(-\alpha gY_{\mathrm{full}})\right)
$$
$\alpha \sim 10$.

### 5.8 Edge alignment / no-new-edges loss (keeps learned upsampling honest)
Penalize residual edges in flat RGB regions (prevents halos and spurious boundaries).

Flat-region mask:
$$
m_{\mathrm{flat}} =
\begin{cases}
1,& \hat{b}_{\mathrm{covis,full}} < \tau_{\mathrm{bnd}}\\
0,& \text{otherwise}
\end{cases}
$$
Suggested start:
- $\tau_{\mathrm{bnd}} = 0.2$ (tune to keep only confident non-boundary regions)

Then:
$$
L_{\mathrm{edge,align}} = \operatorname{mean}\!\left(m_{\mathrm{flat}} \cdot |\nabla \Delta \rho_{\mathrm{up}}|\right)
$$

Suggested start:
- $\tau_{\mathrm{bnd}}$ as above

### 5.9 Dynamic-region spatial fallback (when temporal warp is unreliable)
Prevent dynamic objects from flickering when motion-compensated alignment is weak.

$$
L_{\mathrm{dyn,spatial}} = \operatorname{mean}\!\left(m_{\mathrm{dyn}} \cdot |\nabla \Delta \rho_{\mathrm{up}}| \cdot \exp(-\alpha_{\mathrm{dyn}} gY_{\mathrm{full}})\right)
$$

Suggested start:
- $\alpha_{\mathrm{dyn}} = \alpha$ from $L_{\mathrm{smooth}}$
- $\lambda_{\mathrm{dyn,spatial}} = 0.5 \cdot \lambda_{\mathrm{smooth}}$ (then tune upward if dynamic flicker remains)

Notes:
- This is a targeted spatial regularizer, not a full-frame blur prior.
- It activates where dynamic motion is likely, complementing (not replacing) L_flicker_mc.

---

## 6. Visibility-aware edge stability (edge boiling control)

Goal: stabilize depth edges only where motion-compensated correspondence is valid.

Define edge mask:
$$
m_{\mathrm{edge}} =
\begin{cases}
1,& gY_t > \tau_{\mathrm{edge}}\\
0,& \text{else}
\end{cases}
$$

Sample both neighbors into frame $t$ with GT correspondence maps (training-only), then compute gradients:
- $\rho_{\mathrm{prev}\to t}(x,t) = \operatorname{grid\_sample}(\rho_{\mathrm{final},t-1}, \mathrm{grid}=(u_{\mathrm{prev}}, v_{\mathrm{prev}}))$
- $\rho_{\mathrm{next}\to t}(x,t) = \operatorname{grid\_sample}(\rho_{\mathrm{final},t+1}, \mathrm{grid}=(u_{\mathrm{next}}, v_{\mathrm{next}}))$
- $\mathrm{valid}_{\mathrm{prev}\to t}(x,t) = \operatorname{in\_bounds}(u_{\mathrm{prev}}, v_{\mathrm{prev}})\cdot v_{\mathrm{flag,prev}}$
- $\mathrm{valid}_{\mathrm{next}\to t}(x,t) = \operatorname{in\_bounds}(u_{\mathrm{next}}, v_{\mathrm{next}})\cdot v_{\mathrm{flag,next}}$
- $g\rho_{\mathrm{prev}\to t} = |\nabla \rho_{\mathrm{prev}\to t}|$ (compute gradient after warp)
- $g\rho_{\mathrm{next}\to t} = |\nabla \rho_{\mathrm{next}\to t}|$ (compute gradient after warp)

Directional edge errors:
- $e_{\mathrm{edge,prev}} = |g\rho_{\mathrm{final},t} - g\rho_{\mathrm{prev}\to t}|$
- $e_{\mathrm{edge,next}} = |g\rho_{\mathrm{final},t} - g\rho_{\mathrm{next}\to t}|$
- $e_{\mathrm{edge,prev,clip}} = \min(e_{\mathrm{edge,prev}}, e_{\max})$
- $e_{\mathrm{edge,next,clip}} = \min(e_{\mathrm{edge,next}}, e_{\max})$
- $v_{\mathrm{edge,bi}} = \mathrm{valid}_{\mathrm{prev}\to t}\lor\mathrm{valid}_{\mathrm{next}\to t}$
- $e_{\mathrm{edge,bi}} = \mathrm{masked\_min}(\{e_{\mathrm{edge,prev,clip}},e_{\mathrm{edge,next,clip}}\},\{\mathrm{valid}_{\mathrm{prev}\to t},\mathrm{valid}_{\mathrm{next}\to t}\},\mathrm{fill}=0)$

Edge weight:
$$
w_{\mathrm{edge}} = m_{\mathrm{edge}}
\cdot \exp(-r_{\mathrm{geo}}/\tau_{\mathrm{warp}})
\cdot w_{\mathrm{dyn,gate}}
\cdot \operatorname{clamp}(1 - \beta \cdot \hat{b}_{\mathrm{covis}}, 0, 1)
$$

Edge stability loss:
$$
L_{\mathrm{edge,static}} =
\frac{\sum(w_{\mathrm{edge}} \cdot v_{\mathrm{edge,bi}} \cdot e_{\mathrm{edge,bi}})}
{\sum(w_{\mathrm{edge}} \cdot v_{\mathrm{edge,bi}})+\varepsilon_{\mathrm{red}}}
$$

Suggested start:
- $\tau_{\mathrm{edge}} = 0.05$
- $\tau_{\mathrm{warp}}, \beta$ as in $L_{\mathrm{flicker,mc}}$

---

## 7. Long-video consistency (high-fidelity offline restoration)

### 7.1 Overlapping bidirectional window inference
Process long videos with overlapping windows (not strict causal streaming):
- chunking is part of model semantics, not just throughput
- every exported frame should be center-supported by both past and future context
- blend overlap predictions with deterministic weights (linear or raised-cosine) for zero seams
- if input arrives as multiple clips from one video, stitch to one trajectory timeline first, then run overlap windows over that full timeline
- default runtime posture:
  - $\mathrm{window\_overlap} > 0$ (recommended 20-30% of window size)
  - carry forward Mamba state across sequential windows (cached state at each window start index)
  - reset backward Mamba state per window
  - use overlap frames as warm-up context; do not trust/export raw boundary frames
  - solve a smooth translation-scale trajectory $S_{\mathrm{global}}[t]$ per window/trajectory (Section 4.1b) before computing $r_{\mathrm{temporal}}$
  - in overlap regions, blend depth outputs with consistent $S_{\mathrm{global}}[t]$ support to keep scale continuity
  - optional scene-cut handling remains available for robustness

---

## 8. Training plan (staged)

Decision:
- Use a 3-phase curriculum with fixed phase boundaries.
Why:
- Easier debugging and safer optimization than continuously changing loss schedules.
Tradeoff:
- Less flexible than fully dynamic schedulers.

Canonical data/precompute dependency:
- Always use the Section 2 pipeline artifacts for every stage (no alternate runtime-only path).

Phase plan:
1) Phase 0 (identity warmup, epochs 0-4)
- Optimize: $L_{\mathrm{identity}} +$ strong $L_{\mathrm{anchor,frame}}$
- Set: $\lambda_{\mathrm{gt}}=0$, $\lambda_{\mathrm{mv}}=0$

2) Phase 1 (stability ramp, epochs 5-9)
- Ramp in: $L_{\mathrm{gt}}$, $L_{\mathrm{anchor,mv}}$
- Enable: $L_{\mathrm{flicker,mc}} + L_{\mathrm{temp}}$

3) Phase 2 (long-run refinement, epochs 10+)
- Enable: $L_{\mathrm{smooth}} + L_{\mathrm{drift}} + L_{\mathrm{edge,static}} + L_{\mathrm{dyn,spatial}}$
- Optional stage-2b adaptation: mixed teacher/fallback disagreement branch with frozen pose model

Training loop contract:
- Overlap windows with forward-state carry and backward-state reset.
- Compute/report losses on center-valid frames only.

Quality checkpoints:
- Epoch ~5: near-identity output relative to Depth Pro.
- Epoch ~10: visible flicker reduction.
- Final: stable edges without edge boil.

---

## 9. Runtime inference (high-fidelity offline restoration)

Decision:
- Run offline bidirectional overlap-window inference only.
Why:
- Best quality and deterministic seam handling.
Tradeoff:
- Extra compute from overlap.

Runtime inputs:
- Reuse the same artifact set produced by Section 2.
- Disagreement branch:
  - default teacher/geometry source when external poses exist
  - predicted-pose fallback otherwise

Runtime loop:
1) Process windows of length $W$ with overlap $O$ (stride $S=W-O$)
2) Initialize forward state from cached sequential state at window start; reset backward state per window
3) Predict per-window depth
4) Blend overlapping outputs with deterministic weights

Blending contract:
- $D_{\mathrm{acc}}[t] \mathrel{+}= w_k[t]\cdot D_k[t]$
- $W_{\mathrm{acc}}[t] \mathrel{+}= w_k[t]$
- $D_{\mathrm{out}}[t] = D_{\mathrm{acc}}[t]/(W_{\mathrm{acc}}[t]+\varepsilon)$

Recommended defaults:
- overlap ratio $O/W \approx 0.2\text{-}0.3$
- center-valid evaluation/export policy
- optional scene-cut resets only for discontinuities

---

## 10. VideoMamba state plumbing plan (implementation)

Implementation detail moved to:
- `docs/internal/refiner_ssm_state_plumbing.md`

Validation script:
- `scripts/refiner_ssm/check_ssm_streaming_determinism.py`

---

## 11. Evaluation (VR-first)

Baselines:
- raw Depth Pro
- EMA / temporal median on $\rho_{\mathrm{pro}}$

Metrics:
- MAE in $\rho$-space (masked)
- motion-compensated temporal stability (`temporal_stability_mc`)
- drift metric: variance of $\Delta_t$ over long sequences, where $\Delta_t = \operatorname{trimmed\_mean}(\log(\rho_{\mathrm{final}}+\varepsilon) - \log(\rho_{\mathrm{pro}}+\varepsilon)\mid m_{\mathrm{trust}})$
- edge boiling metric: $\operatorname{mean}(|g\rho_{\mathrm{final},t} - g\rho_{\mathrm{final},t-1}|)$ on stable edges

Qualitative evaluation:
- per-frame error curves (Depth Pro vs refined vs EMA) to visualize stability and corrections over time
- aggregate/plot per-sequence curves + dataset summary for regression tracking

Downstream VR proxy:
- warp artifact proxy: hole area, disocclusion artifacts
- visual checks: thin structures, disocclusions, speculars, screens

Confidence alignment:
- verify high $\mathrm{support}$ regions (or equivalently low calibrated reprojection risk) get small $|\Delta \rho|$
- verify high $\mathrm{support}$ regions stay close to Depth Pro on average, but can move when temporal evidence is strong

Required red-team do-no-harm test:
- Corrupt confidence inputs in three adversarial modes:
  - force $\hat{e}_{m,\mathrm{risk,norm}}\to 1$ everywhere (anchor release stress)
  - force $c_{\mathrm{covis,sharp,bi}}\to 1$ everywhere (over-trust temporal support)
  - force $w_{\mathrm{pose}}\to 1$ while perturbing poses
- Must hold:
  - drift statistic from Section 5.6 remains bounded
  - anchored-region mean $|\Delta\rho|$ stays below configured safety bound
  - dynamic regions do not show systematic ghosting blow-up

## 12. Appendix and concise checklist

### 12.1 Legacy/non-default interface notes
- Legacy temporal-core input variants (reduced channel packs) are not part of the default path.
- Keep them only for ablation/backward-compatibility experiments.
- Default production path is the 11-channel pack from Section 4.1.

### 12.2 Priority checklist
1) Data contracts
- [ ] Produce canonical Section 2 artifacts (`rho_pro`, confidence maps, `M_prev/M_next`, covis masks, `rho_target_mv`).
- [ ] Verify shape/schema compatibility before training.

2) Model path
- [ ] Keep only the Section 4.1 active 11-channel temporal-core interface.
- [ ] Maintain convex upsampling + boundary guidance path.

3) Loss path
- [ ] Enable Stage-based loss schedule from Section 8.
- [ ] Keep motion-compensated losses (`L_temp`, `L_flicker,mc`) and anchors active.

4) Runtime path
- [ ] Use overlap-window bidirectional inference with deterministic blending.
- [ ] Keep forward-state carry + backward-reset policy across overlapping windows.

5) Validation
- [ ] Run one-shot vs overlap center-valid equivalence check (`check_ssm_streaming_determinism.py`).
- [ ] Track MAE, temporal stability, drift, and edge boiling (Section 11).

6) Optional future experiments (non-default)
- [ ] Learned boundary fusion weights.
- [ ] Confidence-adaptive bidirectional merge.
- [ ] Flicker-biased residual boost.
