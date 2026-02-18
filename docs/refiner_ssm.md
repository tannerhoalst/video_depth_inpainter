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

- $D_{\mathrm{gt}}(x,t)$: GT depth (m)
- $\rho_{\mathrm{gt}}(x,t) = \frac{1}{D_{\mathrm{gt}}(x,t) + \varepsilon}$

- $\mathrm{RGB}_t(x) \in [0,1]^3$: RGB color at pixel $x$ in frame $t$
- $Y_t(x) \in [0,1]$: luminance derived from $\mathrm{RGB}_t(x)$, $Y_t = 0.2126\,R_t + 0.7152\,G_t + 0.0722\,B_t$
- $gY_t = \lVert \nabla Y_t \rVert$ (image edge magnitude)
- $g\rho_{\mathrm{final},t} = \lVert \nabla \rho_{\mathrm{final},t} \rVert$ (depth edge magnitude)
- $g\Delta\rho_t = \lVert \nabla \Delta\rho^{\uparrow}_t \rVert,\quad \Delta\rho^{\uparrow}_t = \rho_{\mathrm{final},t} - \rho_{\mathrm{pro},t}$ (residual edge magnitude)

Confidence (from `docs/confidence.md`):
- $\hat{c}_{\mathrm{warp}}(x,t)$: warp-safety confidence at pixel $x,t$ (temporal reprojection reliability)
- $\hat{c}_{\mathrm{metric}}(x,t)$: per-frame metric confidence at pixel $x,t$ (Depth Pro metric correctness)
- $\hat{c}_{\mathrm{covis,prev}}(x,t)$: confidence that the frame-$t$ pixel/point is visible in frame $t-1$ (prev-neighbor query)
- $\hat{c}_{\mathrm{covis,next}}(x,t)$: confidence that the frame-$t$ pixel/point is visible in frame $t+1$ (next-neighbor query)
- $c_{\mathrm{covis,bi}}(x,t)=\max(\hat{c}_{\mathrm{covis,prev}},\hat{c}_{\mathrm{covis,next}})$: bidirectional temporal support
- $\hat{b}_{\mathrm{covis}}(x,t)$: occlusion boundary probability (geometric edge prior)
- $\hat{e}_u(x,t)$: expected reprojection error in pixels (geometry reliability)
- $\hat{e}_{u,\mathrm{norm}}(x,t)$: normalized expected reprojection error in $[0,1]$ (from $u_{\mathrm{scale}}$ contract)
- $\hat{T}_{t-1\to t}$: predicted relative camera pose (MambaPose, used when external poses are unavailable)
- $T_{\mathrm{raw},t-1\to t}$: pose source used before scale alignment (external pose or $\hat{T}$)
- $T_{\mathrm{raw},t+1\to t}$: next-direction pose source used before scale alignment (external pose or $\hat{T}$)
- $T_{\mathrm{aligned},t-1\to t}$: pose after translation-scale alignment to Depth Pro geometry
- $T_{\mathrm{aligned},t+1\to t}$: next-direction pose after translation-scale alignment to Depth Pro geometry
- $r_{\mathrm{warp,prev}}(x,t)$: reprojection disagreement from warping frame $t-1$ into $t$ (aligned pose)
- $r_{\mathrm{warp,next}}(x,t)$: reprojection disagreement from warping frame $t+1$ into $t$ (aligned pose)
- $\hat{r}_{\mathrm{warp,prev}}(x,t)$: predicted-pose disagreement from warping frame $t-1$ into $t$
- $\hat{r}_{\mathrm{warp,next}}(x,t)$: predicted-pose disagreement from warping frame $t+1$ into $t$
- $r_{\mathrm{prev}}(x,t)$: disagreement from prev-direction warp ($t-1\to t$)
- $r_{\mathrm{next}}(x,t)$: disagreement from next-direction warp ($t+1\to t$)
- $\mathrm{valid}_{\mathrm{prev}}(x,t)$: validity for prev-direction disagreement
- $\mathrm{valid}_{\mathrm{next}}(x,t)$: validity for next-direction disagreement
- $r_{\mathrm{temporal}}(x,t)$: occlusion-robust disagreement channel ($r_{\min}=\min(\mathrm{prev},\mathrm{next})$ with $+\infty$ masking)
- $r_{\mathrm{temporal,max}}(x,t)$: dynamic-sensitive disagreement channel ($r_{\max}=\max(\mathrm{prev},\mathrm{next})$ with $+\infty$ masking)
- $\mathrm{valid}_{\mathrm{temporal}}(x,t)$: validity mask for $r_{\mathrm{temporal}}$ (1 if at least one temporal direction is valid)
- $q_{\mathrm{pose}}(x,t)$: optional pose reliability from MambaPose in $[0,1]$ (separate trust signal; does not scale $r_{\mathrm{temporal}}$; not part of the default Refiner SSM input pack)
- $f_{\mathrm{flicker}}(x,t)$: flicker likelihood proxy from Depth Pro temporal diffs
- $c_{\mathrm{covis,sharp,prev}}(x,t)$: direction-aware prev covis confidence (learned with boundary-aware supervision)
- $c_{\mathrm{covis,sharp,next}}(x,t)$: direction-aware next covis confidence (learned with boundary-aware supervision)
- $c_{\mathrm{covis,sharp,bi}}(x,t)=\max(c_{\mathrm{covis,sharp,prev}},c_{\mathrm{covis,sharp,next}})$
- $c_{\mathrm{final}}(x,t)$: fused confidence for temporal-support weighting
  - $z_{\mathrm{final}} = w_d\,\mathrm{logit}(\hat c_{\mathrm{warp}}) + w_c\,\mathrm{logit}(c_{\mathrm{covis\_sharp,bi}}) - w_u\,\hat e_{u,\mathrm{norm}} + b$
  - $c_{\mathrm{final}} = \sigma\!\left(z_{\mathrm{final}}\right)$
  - use fixed defaults ($w_d=w_c=w_u=1,\ b=0$) or learn via a 1x1 fusion head
- $r_{\mathrm{geo}}(x,t)$: robust geometric disagreement used for temporal weighting (camera-motion reliability term)
- $m_{\mathrm{dyn}}(x,t)$: dynamic-object probability mask (high disagreement across one/both directions + high warp-safety confidence)

Masks:
- $m_{\mathrm{gt}}(x,t)$: valid GT depth mask (1 if GT depth is valid)
- $m_{\mathrm{covis,prev}}(x,t)$: covisible mask for $t\to t-1$ consistency
- $m_{\mathrm{covis,next}}(x,t)$: covisible mask for $t\to t+1$ consistency
- $M_{\mathrm{prev}}(x,t) = (u_{\mathrm{prev}}, v_{\mathrm{prev}}, v_{\mathrm{flag,prev}})$: dense correspondence map from frame $t$ to frame $t-1$
- $M_{\mathrm{next}}(x,t) = (u_{\mathrm{next}}, v_{\mathrm{next}}, v_{\mathrm{flag,next}})$: dense correspondence map from frame $t$ to frame $t+1$
- $m_{\mathrm{static,high\_conf}}(x,t)$: high-confidence static support mask for pose-scale alignment
- vflag_prev / vflag_next: validity flags in M_prev / M_next (1 if in-FOV and non-occluded, 0 otherwise)

Refiner output:
- $d_{\log \rho,\mathrm{low}}(x,t)$: low-res log-residual
- $d_{\log \rho,\mathrm{up}}(x,t)$: learned-upsampled log-residual (full-res)
- $\rho_{\mathrm{final}} = \rho_{\mathrm{pro}} \cdot \exp(d_{\log \rho,\mathrm{up}})$ (multiplicative correction, strictly positive)
- $D_{\mathrm{final}} = \frac{1}{\rho_{\mathrm{final}}+\varepsilon}$

Warp operator contracts (canonical):
- $\operatorname{warp\_depth\_to\_target}(D_{\mathrm{src}}, T_{\mathrm{src}\to t}, K)$:
  - Uses forward splat + z-buffer in depth units (meters).
  - Returns $D_t$ (depth in camera-$t$ coordinates), $\mathrm{valid}_t \in \{0,1\}$ (filled + in-bounds + $z>0$).
- $\operatorname{warp\_invdepth\_to\_target}(\rho_{\mathrm{src}}, T_{\mathrm{src}\to t}, K)$:
  - $D_{\mathrm{src}} = \frac{1}{\rho_{\mathrm{src}} + \varepsilon}$
  - $D_t,\ \mathrm{valid}_t = \mathrm{warp\_depth\_to\_target}(D_{\mathrm{src}}, T_{\mathrm{src}\to t}, K)$
  - $\rho_t = \frac{1}{D_t + \varepsilon}$
  - Returns $\rho_t,\ \mathrm{valid}_t$.
- $\operatorname{warp\_invdepth\_pull\_train}(\rho_{\mathrm{src}}, D_{\mathrm{ref},t}, T_{t\to \mathrm{src}}, K)$:
  - Differentiable backward warp for training losses (bilinear `grid_sample`).
  - For each target pixel in frame $t$:
    - backproject with $D_{\mathrm{ref},t}$ (default $\operatorname{stopgrad}(D_{\mathrm{pro},t})$; optional $D_{\mathrm{final},t}$ for full coupling),
    - transform with $T_{t\to \mathrm{src}}$,
    - project into source frame and bilinear-sample $\rho_{\mathrm{src}}$.
  - Returns $\rho_{\mathrm{src}\to t,\mathrm{pull}},\ \mathrm{valid}_{\mathrm{pull}}$.
  - Used by $L_{\mathrm{temp}}$ (default). $L_{\mathrm{flicker,mc}}$ and $L_{\mathrm{edge,static}}$ use GT correspondence-map sampling by default.

Offline anchor target:
- $\rho_{\mathrm{target,mv}}(x,t)$: motion-compensated multi-view anchor target from warped neighboring frames

---

## 2. Data and precomputation

### 2.1 Supervised dataset: TartanAir v2
#### Inputs per frame
- `RGB_t` (image/)
- `D_gt_t` (depth/)
- intrinsics `K`
- poses (required for `m_covis`)

#### Precompute pipeline (clear step order)

Step 0: choose intrinsics mode
- Training on TartanAir v2 (default supervised path):
  - use dataset intrinsics directly (fixed-lens, constant across frames)
  - camera contract:
    - $fx = fy = 320$
    - resolution $640 \times 640$
    - $cx = cy = 320$
    - FoV $90^\circ$
  - set $K_t = K_{\mathrm{dataset}}$ for all $t$ (no focal re-estimation)
  - skip focal-lock rescaling ($D_{\mathrm{fixed}} = D_{\mathrm{raw}}$, $\rho_{\mathrm{fixed}} = \rho_{\mathrm{raw}}$, per-frame scale factor $=1$)
- Inference / in-the-wild clips (variable or unknown intrinsics):
  - apply global intrinsics lock for VR stability
  - collect per-frame focal predictions $f_{\mathrm{pred},t}$ from Depth Pro metadata
  - compute robust clip focal:
    - $f_{\mathrm{global}} = \exp(\mathrm{median}_t(\log(f_{\mathrm{pred},t})))$ (log-median; default)
  - overwrite intrinsics for all frames:
    - $K_t \leftarrow K(f_{\mathrm{global}}, c_x, c_y, \ldots)$
  - rescale raw Depth Pro depth to preserve metric consistency:
    - $D_{\mathrm{fixed},t} = D_{\mathrm{raw},t}\cdot \frac{f_{\mathrm{global}}}{f_{\mathrm{raw},t}}$
    - $\rho_{\mathrm{fixed},t} = \rho_{\mathrm{raw},t}\cdot \frac{f_{\mathrm{raw},t}}{f_{\mathrm{global}}}$
  - persist locked-intrinsics metadata and per-frame scale factors in manifests/artifacts
  - optional zoom/change-point handling when focal drift is persistent:
    - $\ell_t = \log(\max(f_{\mathrm{pred},t}, \varepsilon))$
    - detect persistent deviations from local median baseline $\ell_{\mathrm{med,win}}(t)$ above $\tau_{\mathrm{zoom}}$
    - split clip into focal segments
    - lock one focal per segment: $f_{\mathrm{seg}}(k) = \exp(\mathrm{median}_{t \in \mathrm{seg}\,k}(\ell_t))$
    - use $K_{\mathrm{seg}}(k)$ and segment-specific depth scaling

Step 1: generate base artifacts
- $\rho_{\mathrm{pro},t}$ (Depth Pro)
- confidence predictions $\hat{c}_{\mathrm{warp},t}$, $\hat{c}_{\mathrm{metric},t}$, $\hat{c}_{\mathrm{covis,prev},t}$, $\hat{c}_{\mathrm{covis,next},t}$, $\hat{b}_{\mathrm{covis},t}$, $\hat{e}_{u,t}$, $c_{\mathrm{covis,sharp,bi},t}$ (from ConfidenceNet, typically under `pred/`)
- $m_{\mathrm{gt},t}$ valid GT depth mask (1 where GT depth valid, else 0)
- $m_{\mathrm{covis,prev},t}, m_{\mathrm{covis,next},t}$
- $M_{prev,t} = (u_{prev}, v_{prev}, vflag_{prev})$
- $M_{next,t} = (u_{next}, v_{next}, vflag_{next})$

Step 2: build derived SSM inputs
- Directional temporal disagreement set:
  - always compute both temporal directions when available ($\mathrm{prev}\to t$ and $\mathrm{next}\to t$)
  - always use aligned poses $T_{\mathrm{aligned},t-1\to t}$ and $T_{\mathrm{aligned},t+1\to t}$ (Section 4.1b)
  - training/eval teacher branch: poses+intrinsics $\to T_{\mathrm{raw}} \to$ align $\to T_{\mathrm{aligned}}$
  - inference fallback branch: MambaPose $\to T_{\mathrm{raw}} \to$ align $\to T_{\mathrm{aligned}}$
  - combine rule:
    - $\mathrm{r\_prev\_eff} = \operatorname{where}(\mathrm{valid\_prev}=1,\ \mathrm{r\_prev\_raw},\ +\infty)$
    - $\mathrm{r\_next\_eff} = \operatorname{where}(\mathrm{valid\_next}=1,\ \mathrm{r\_next\_raw},\ +\infty)$
    - $\mathrm{r\_temporal} = \min(\mathrm{r\_prev\_eff},\ \mathrm{r\_next\_eff})$ (occlusion-robust)
    - $\mathrm{r\_temporal\_max} = \max(\mathrm{r\_prev\_eff},\ \mathrm{r\_next\_eff})$ (dynamic-sensitive)
    - $\mathrm{valid\_temporal} = \mathbf{1}[\mathrm{r\_temporal}<+\infty]$
    - numeric fills for Refiner input:
      - $\mathrm{r\_temporal} = \operatorname{where}(\mathrm{valid\_temporal}=1,\ \mathrm{r\_temporal},\ 0)$
      - $\mathrm{r\_temporal\_max} = \operatorname{where}(\mathrm{valid\_temporal}=1,\ \mathrm{r\_temporal\_max},\ 0)$
  - boundary behavior: if only one side is valid, min/max channels reduce to the valid side
  - keep disagreement magnitudes raw (do not multiply by pose-reliability scalars)
  - $r_{\mathrm{prev}}$ and $r_{\mathrm{next}}$ are intermediate signals; keep only for debugging/diagnostics
- Additional derived channels:
  - optional $q_{\mathrm{pose},t}$ (in-the-wild only); prefer using it for derived heuristics (for example $m_{\mathrm{dyn}}$ or alignment masks), not as a direct SSM input channel
  - $f_{\mathrm{flicker},t}$ from symmetric temporal Depth Pro diffs (prev+next, validity-aware) gated by $c_{\mathrm{covis,sharp,bi}}$
  - $c_{\mathrm{final},t}$ from logit-space fusion of $\hat{c}_{\mathrm{warp}}$, $c_{\mathrm{covis,sharp,bi}}$, and $\hat{e}_u$
  - $m_{\mathrm{dyn},t}$ from dynamic-sensitive disagreement ($r_{\mathrm{temporal,max}}$ + both-direction evidence) and confidence cues

Step 3: build motion-compensated anchor target $\rho_{\mathrm{target,mv}}$
- Minimal temporal support uses $t-1$, $t$, $t+1$ (or extend to $[t-k, \ldots, t+k]$)
- For each neighbor $s \ne t$:
  - warp neighbor depth into frame $t$ via forward splat + z-buffer:
    - $D_{s\to t}(x), \mathrm{valid}_{s\to t}(x) = \mathrm{warp\_depth\_to\_target}(D_{\mathrm{pro}}(s), T_{s\to t}, K)$
  - convert to frame-$t$ inverse depth:
    - $\rho_{s\to t}(x) = \frac{1}{D_{s\to t}(x) + \varepsilon}$
- Define anchor:
  - $\rho_{\mathrm{target,mv}}(x,t) = \mathrm{median}\left(\{\rho_{\mathrm{pro}}(x,t)\}\cup\{\rho_{s\to t}(x)\ |\ \mathrm{valid}_{s\to t}(x)=1\}\right)$
- Optional weighted variant:
  - $w_{s\to t}(x) = \hat{c}_{\mathrm{warp},s\to t}(x)\cdot c_{\mathrm{covis\_sharp,bi},s\to t}(x)\cdot \exp(-\hat{e}_{u,s\to t}(x))$
  - use weighted median with these weights

Step 4: enforce training/inference contracts
- Forward-splat warps above are offline precompute only.
- Training losses must not use z-buffer splats:
  - $L_{\mathrm{flicker,mc}}$ and $L_{\mathrm{edge,static}}$: use GT correspondence-map sampling ($M_{\mathrm{prev}}/M_{\mathrm{next}}$ + $v_{\mathrm{flag}}$)
  - $L_{\mathrm{temp}}$: use differentiable pull warp ($\operatorname{warp\_invdepth\_pull\_train}$)

#### Scripts and execution order
Scripts:
- `scripts/confidence/precompute_dataset_depthpro.py` (Depth Pro)
- `scripts/confidence/precompute_dataset_geometry.py` (`M_prev` + `M_next` + `m_covis`)
- `scripts/confidence/precompute_dataset_confidence_labels.py` (confidence training labels under `labels/`)
- `scripts/confidence/precompute_confidence_predictions_splits.py` (ConfidenceNet predictions for SSM under `pred/`)
- `scripts/refiner_ssm/precompute_ssm_corpus.py` (required SSM-derived inputs like `f_flicker`/`r_warp` and motion-compensated $\rho_{\mathrm{target,mv}}$)

Recommended precompute order (must match manifest contracts):
1) `scripts/confidence/build_confidence_manifest.py`
2) `scripts/confidence/precompute_confidence_predictions_splits.py`
3) `scripts/refiner_ssm/build_joint_ssm_manifest.py`
4) `scripts/refiner_ssm/precompute_ssm_corpus.py`

Mode note:
- this pipeline assumes offline precomputed confidence predictions (ConfidenceNet uses $t-1$/$t$/$t+1$ context)
- SSM refinement runs in offline bidirectional windows with overlap and center-weighted blending
- calibration is offline-only: SSM does not apply runtime confidence/$\hat{e}_u$ calibration and consumes `confidence/pred/` artifacts as-is

### 2.2 Inference loop-break contract (required when external poses are unavailable)
Break the Pose $\leftrightarrow$ Confidence dependency explicitly:
1) Pose bootstrap:
   - run MambaPose first with confidence-free heuristic masks (for example $m_{\mathrm{parallax}}$ plus a lightweight blind dynamic heuristic).
   - emit $T_{\mathrm{raw}}$ from this bootstrap pass.
2) Scale alignment:
   - run Section 4.1b alignment immediately on $T_{\mathrm{raw}}$ to obtain $T_{\mathrm{aligned}}$.
   - do this before building any MC residuals for ConfidenceNet/SSM.
3) Confidence:
   - build MC features and temporal disagreement channels from $T_{\mathrm{aligned}}$, then run ConfidenceNet.
4) Optional one-pass refinement:
   - rebuild static masks from predicted confidence and rerun pose + alignment once.
   - keep this optional; baseline inference must succeed without it.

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
- process each overlap window independently (required default for overlap mode):
  - forward stream state reset at each window start
  - backward stream state reset at each window end
  - no forward/backward state carry across overlapping windows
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
- in overlap mode, never carry state across windows; this avoids overlap double-counting artifacts.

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

Interface goal: avoid feeding correlated transforms of the same underlying signal into the temporal core.
- Keep the measured temporal disagreement ($r_{\mathrm{temporal}}$, $r_{\mathrm{temporal,max}}$) as the geometry signal.
- Keep one predicted reliability signal for the SSM ($\hat{e}_{u,\mathrm{norm}}$), not both $\hat{e}_u$ and its squashed derivative ($\hat{c}_{\mathrm{warp}}$).
- Keep the fused, boundary-aware covis gate ($c_{\mathrm{covis,sharp,bi}}$) plus directional validity ($\mathrm{valid}_{\mathrm{prev}}/\mathrm{valid}_{\mathrm{next}}$); do not feed the redundant raw covis heads.

Practical diagnosis (what to prune):
- Error trinity redundancy: $\hat{e}_u$ (predicted error) vs $\hat{c}_{\mathrm{warp}}$ (confidence derived from that error) vs $r_{\mathrm{temporal}}$ (measured runtime disagreement). The SSM only needs $r_{\mathrm{temporal}}$ and one predicted reliability channel ($\hat{e}_{u,\mathrm{norm}}$).
- Covisibility explosion: multiple raw covis heads are useful as ConfidenceNet training regularizers, but the Refiner cares primarily about $c_{\mathrm{covis,sharp,bi}}$ and directional validity flags.

Keep vs Cut (Refiner SSM interface):
- Must keep (inputs to the temporal core): $\rho_{\mathrm{in,low}}$, $\hat{e}_{u,\mathrm{norm}}$, $c_{\mathrm{covis,sharp,bi,low}}$, $r_{\mathrm{temporal,low}}$ (min), $r_{\mathrm{temporal,max,low}}$ (max), $\mathrm{valid}_{\mathrm{prev,low}}$, $\mathrm{valid}_{\mathrm{next,low}}$, $m_{\mathrm{dyn,low}}$, $Y_{\mathrm{low}}$, $gY_{\mathrm{low}}$, $f_{\mathrm{flicker,low}}$.
- Must keep (required elsewhere, but not concatenated into $X_{\mathrm{low},t}$): $\hat{c}_{\mathrm{metric}}$ (anchor loss), $\hat{b}_{\mathrm{covis,full}}$ (convex upsampling guidance).
- Cut / consolidate from X_low_t:
  - drop $\hat{c}_{\mathrm{warp,low}}$ (keep $\hat{e}_{u,\mathrm{norm}}$; the model can learn any squashing internally if needed).
  - drop $r_{\mathrm{prev,low}}$ / $r_{\mathrm{next,low}}$ (they are intermediates; $r_{\mathrm{temporal},\{\min,\max\}} + \mathrm{valid}_{\{\mathrm{prev,next}\}}$ carry the needed information).
  - drop $q_{\mathrm{pose}}$ by default (retain only for in-the-wild video if you have evidence it improves robustness; prefer using it upstream to shape heuristics/masks rather than as a direct channel).
  - keep raw covis heads ($\hat{c}_{\mathrm{covis,prev/next}}$, unsharpened variants) as ConfidenceNet training regularizers/diagnostics, but do not feed them into the Refiner SSM.

Stride Strategy:
- Default: Stride 4 (input 640x640 → feature map 160x160).
- Rationale: stride 4 preserves thin structures and improves edge alignment.
- Fallback: if memory/throughput is constrained, increase stride to 8 (feature map 80x80) and re-check thin-structure recall.
  - If OOM at stride 4, prefer AMP for stored state or gradient checkpointing on the Mamba block before reducing stride.

SSM Input Features (11ch):
$$
X_{\mathrm{low},t} = \operatorname{concat}\!\left[
\rho_{\mathrm{in,low},t},
\hat{e}_{u,\mathrm{norm,low},t},
c_{\mathrm{covis,sharp,bi,low},t},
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

Required Auxiliary Signals (not concatenated into X_low_t):
- $\hat{c}_{\mathrm{metric}}$: used by $L_{\mathrm{anchor,frame}}$ (do-no-harm metric anchor).
- $\hat{b}_{\mathrm{covis,full}}$: used by the convex upsampler mask head as full-res edge guidance (thin-structure preservation).
- $\hat{c}_{\mathrm{warp}} / \hat{c}_{\mathrm{covis,prev}} / \hat{c}_{\mathrm{covis,next}}$: kept as ConfidenceNet outputs for losses/diagnostics/regularization, but omitted from the Refiner SSM input pack.

Definitions:
- $\rho_{\mathrm{in,low},t}$: normalized model input derived from $\rho_{\mathrm{pro,low},t}$ (feature scaling only)
  - $\rho_{\mathrm{in,low},t} = (\log(\rho_{\mathrm{pro,low},t} + \varepsilon) - \mu_{\mathrm{train}})/\sigma_{\mathrm{train}}$
  - $\mu_{\mathrm{train}}, \sigma_{\mathrm{train}}$ are dataset statistics computed on training split only (store in manifest/config for deterministic reuse).
  - Apply in FeatureBuilder/Dataset at runtime; keep stored $\rho_{\mathrm{pro}}$ artifacts in metric units.
  - Keep all losses/warps/drift statistics in raw metric $\rho$-space (do not use $\rho_{\mathrm{in}}$ in supervision).
- $\hat{e}_{u,\mathrm{norm,low},t}$: normalized/clamped expected reprojection error in $[0,1]$
  - compute from $\hat{e}_{u,\mathrm{low},t}$ with a fixed, functionally relevant max (e.g., 10 px) before scaling so outliers do not skew inputs.
  - interpretation: safety / expected warp unreliability; large values bias the SSM toward conservative updates even if covisible.
- directional disagreement channels ($r_{\mathrm{temporal,low},t}$, $r_{\mathrm{temporal,max,low},t}$, $\mathrm{valid}_{\mathrm{prev,low},t}$, $\mathrm{valid}_{\mathrm{next,low},t}$):
  - define pose sources $T_{\mathrm{raw},t-1\to t}$ and $T_{\mathrm{raw},t+1\to t}$:
    - training/eval teacher branch: external poses from poses+intrinsics
    - inference fallback branch: predicted poses from MambaPose
  - run Scale Alignment Logic (Section 4.1b) to produce $T_{\mathrm{aligned},t-1\to t}$ and $T_{\mathrm{aligned},t+1\to t}$
  - compute SSM disagreement from aligned bidirectional warps:
    - $\mathrm{rho\_prev\_to\_t\_low},\ \mathrm{valid\_prev\_to\_t\_low} = \mathrm{warp\_invdepth\_to\_target}(\rho_{pro,low,t-1}, T_{aligned,t-1\to t}, K_{low})$
    - $\mathrm{rho\_next\_to\_t\_low},\ \mathrm{valid\_next\_to\_t\_low} = \mathrm{warp\_invdepth\_to\_target}(\rho_{pro,low,t+1}, T_{aligned,t+1\to t}, K_{low})$
    - $\mathrm{r\_prev\_raw\_low} = |\rho_{pro,low,t} - \mathrm{rho\_prev\_to\_t\_low}|$
    - $\mathrm{r\_next\_raw\_low} = |\rho_{pro,low,t} - \mathrm{rho\_next\_to\_t\_low}|$
    - $\mathrm{r\_prev\_eff\_low} = \operatorname{where}(\mathrm{valid\_prev\_to\_t\_low}=1,\ \mathrm{r\_prev\_raw\_low},\ +\infty)$
    - $\mathrm{r\_next\_eff\_low} = \operatorname{where}(\mathrm{valid\_next\_to\_t\_low}=1,\ \mathrm{r\_next\_raw\_low},\ +\infty)$
    - $\mathrm{r\_temporal\_low\_t} = \min(\mathrm{r\_prev\_eff\_low},\ \mathrm{r\_next\_eff\_low})$  (occlusion-robust)
    - $\mathrm{r\_temporal\_max\_low\_t} = \max(\mathrm{r\_prev\_eff\_low},\ \mathrm{r\_next\_eff\_low})$  (dynamic-sensitive)
    - numeric fills for Refiner SSM input:
      - $\mathrm{r\_temporal\_low\_t} = \operatorname{where}(\operatorname{isfinite}(\mathrm{r\_temporal\_low\_t}),\ \mathrm{r\_temporal\_low\_t},\ 0)$
      - $\mathrm{r\_temporal\_max\_low\_t} = \operatorname{where}(\operatorname{isfinite}(\mathrm{r\_temporal\_max\_low\_t}),\ \mathrm{r\_temporal\_max\_low\_t},\ 0)$
    - $\mathrm{valid\_prev\_low\_t} = \mathrm{valid\_prev\_to\_t\_low}$
    - $\mathrm{valid\_next\_low\_t} = \mathrm{valid\_next\_to\_t\_low}$
  - boundary behavior: if only one side is valid, min/max channels reduce to that side
  - keep reliability separate: do not multiply disagreement channels by pose-reliability scalars (if $q_{\mathrm{pose}}$ exists, use it upstream to shape masks/heuristics, not to distort the raw disagreement channel).
  - keep any unaligned $r_{\mathrm{warp}}/\hat{r}_{\mathrm{warp}}$ artifacts only for diagnostics or teacher-only comparisons; they are not consumed by the Refiner SSM.
- $m_{\mathrm{dyn,low},t}$: low-res dynamic-object probability map from precompute (stop-grad in losses); prefer $r_{\mathrm{temporal,max}}$ or both-direction-large logic
- use both $r_{\mathrm{temporal,low},t}$ (warp-safety) and $r_{\mathrm{temporal,max,low},t}$ (dynamic sensitivity) for weighting/gating
- $f_{\mathrm{flicker,low},t}$: normalize/clamp to $[0,1]$ (flicker likelihood)
- $r_{\mathrm{temporal,low},t}$: low-res occlusion-robust disagreement magnitude
- $r_{\mathrm{temporal,max,low},t}$: low-res dynamic-sensitive disagreement magnitude

### 4.1b Scale Alignment Logic (fixes pose-depth scale disconnect)
Goal: prevent low-frequency scale breathing caused by translation-scale mismatch between Depth Pro depth and pose translation.
Design note: this is the metric constraint that anchors camera translation to scene scale using Depth Pro geometry.

Given raw pose:
- $T_{\mathrm{raw},t-1\to t} = [R_{\mathrm{raw}}, t_{\mathrm{raw}}]$

Build a robust static support mask (low-res):
- standard mode (confidence available):
  - $m_{\mathrm{static,high\_conf}} = \mathbf{1}[\hat{c}_{\mathrm{warp,low}} > \tau_{\mathrm{depth}}]\cdot \mathbf{1}[c_{\mathrm{covis,sharp,bi,low}} > \tau_{\mathrm{covis}}]\cdot \mathbf{1}[m_{\mathrm{dyn,low}} < \tau_{\mathrm{dyn}}]\cdot \mathbf{1}[r_{\mathrm{temporal,raw,low}} < \tau_r]\cdot \mathbf{1}[\lVert u_{\mathrm{flow,raw,low}}\rVert < \tau_{\mathrm{flow}}]$
- bootstrap mode (confidence unavailable; required loop break):
  - $m_{\mathrm{parallax}} = \mathbf{1}[\rho_{\mathrm{pro,low}} > \rho_{\min}]$
  - $m_{\mathrm{blind,dyn}} = \mathbf{1}[|\Delta \rho_{\mathrm{pro,low}}| < \tau_{\mathrm{boot},\rho}] \cdot \mathbf{1}[|\Delta Y_{\mathrm{low}}| < \tau_{\mathrm{boot},\mathrm{luma}}]$ (confidence-free heuristic)
  - $m_{\mathrm{static,bootstrap}} = m_{\mathrm{parallax}} \cdot m_{\mathrm{blind,dyn}}$
  - use $m_{\mathrm{static,high\_conf}} = m_{\mathrm{static,bootstrap}}$ for the first pose-alignment pass.
- $u_{\mathrm{flow,raw,low}}$ is the reprojection flow magnitude implied by $T_{\mathrm{raw}}$ (or GT/external pose when available).
- If explicit flow magnitude is unavailable, keep the same mask but drop the $\lVert u_{\mathrm{flow,raw,low}}\rVert$ term.
- once ConfidenceNet is available, switch to the standard mask and (optionally) rerun alignment once.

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
   - init $state_fwd = zeros$ at each window start (overlap mode default)
   - $(y_fwd, state_fwd_out) = VideoMamba(tokens, state=state_fwd, return_state=True)$
5) Backward pass (T→0):
   - reverse tokens along time: $tokens_rev = reverse_t(tokens)$
   - init $state_bwd = zeros$ (or learned query) at each window end (overlap mode default)
   - $(y_bwd_rev, state_bwd_out) = VideoMamba(tokens_rev, state=state_bwd, return_state=True)$
   - unreverse: $y_bwd = reverse_t(y_bwd_rev)$
   - do not carry `state_fwd_out/state_bwd_out` across overlap windows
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
  - forward init: $h_{\mathrm{fwd}}^{(w)}[s_w-1] = 0$
  - backward init (on reversed stream): $h_{\mathrm{bwd}}^{(w)}[e_w+1] = 0$
- No carry across overlapping windows:
  - $h_{\mathrm{fwd}}^{(w+1)}[s_{w+1}-1]\ \text{is independent of}\ h_{\mathrm{fwd}}^{(w)}[e_w]$
  - $h_{\mathrm{bwd}}^{(w+1)}[e_{w+1}+1]\ \text{is independent of}\ h_{\mathrm{bwd}}^{(w)}[s_w]$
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
  - do not pre-pool `HighRes_Features_t` to low-res before final mask prediction.
  - keep a full-resolution guidance path with stride-1 ops through the mask-logit head.
  - this preserves edge phase/location needed for 1-2px structures (wires/fences).
  - prohibited pattern: $HF_low_t = MaxPool(HighRes_Features_t)$ as direct guidance input to the mask head.
  - risk: max-pooling destroys phase/alignment, which is exactly what convex upsampling needs for subpixel-thin structures.

Mask predictor head:
- Input change (critical):
  - before: `F_temporal_t` ($C=64$)
  - now: two-branch fusion with late full-res merge
    - low-res branch: $F_low = Conv_low(F_temporal_t)$ at `(H_low, W_low)`
    - upsample low-res branch only for fusion: $F_low_up = Upsample(F_low, scale=s)$ to `(H, W)`
    - full-res guidance branch: $G_full = Conv_stride1(concat[HighRes_Features_t, b̂_covis_full])$ at `(H, W)`
    - late fusion at full-res: $F_fuse_full = concat[F_low_up, G_full]$ (no guidance pooling)
    - final stride-1 projection: $mask_logits_full = Conv1x1(Conv3x3(F_fuse_full))$ with channels `(9, H, W)`
    - reindex only at the end: $upsample_mask_t = PixelUnshuffle_s(mask_logits_full)$ with shape `((s*s*9), H_low, W_low)`
- Output 1: $d_{\log \rho,\mathrm{low},t}$ ($1 \times H_{\mathrm{low}} \times W_{\mathrm{low}}$) — coarse log-residual
- Output 2: $\mathrm{upsample\_mask}_t$ ($s \cdot s \cdot 9 \times H_{\mathrm{low}} \times W_{\mathrm{low}}$), where $s = 4$ (for Stride 4)
  - Each low-res cell predicts an $s \times s$ grid of $3 \times 3$ mixing weights (16 high-res pixels per low-res cell)
  - Channel count is $16 \cdot 9 = 144$
  - Ensure the mask head includes a hidden layer (e.g., 256ch) before projecting to the mask space
  - edge priors influence logits through `G_full` at native resolution; no downsampled guidance tensor should be used before logit prediction.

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
- $e_{\mathrm{prev,eff}} = \operatorname{where}(\mathrm{valid}_{\mathrm{prev}\to t}=1, e_{\mathrm{prev,raw}}, +\infty)$
- $e_{\mathrm{next,eff}} = \operatorname{where}(\mathrm{valid}_{\mathrm{next}\to t}=1, e_{\mathrm{next,raw}}, +\infty)$
- $e_{\mathrm{bi}} = \min(e_{\mathrm{prev,eff}}, e_{\mathrm{next,eff}})$
- $e_{\mathrm{max}} = \max(e_{\mathrm{prev,eff}}, e_{\mathrm{next,eff}})$ (dynamic-sensitive companion)
- $v_{\mathrm{bi}} = \mathbf{1}[e_{\mathrm{bi}} < +\infty]$

Practical boundary fallback:
- if only one side is valid (window boundary / first-last frame), use that side
- if neither side is valid, pixel is excluded by $v_{\mathrm{bi}} = 0$.

Separate geometric disagreement from dynamic motion:
- $r_{\mathrm{geo,prev}} = \min(r_{\mathrm{warp,prev}}, r_{\mathrm{cap}})$
- $r_{\mathrm{geo,next}} = \min(r_{\mathrm{warp,next}}, r_{\mathrm{cap}})$
- $r_{\mathrm{geo}} = \min(r_{\mathrm{geo,prev}}, r_{\mathrm{geo,next}})$ on pixels where both are valid; otherwise use available side
- $r_{\mathrm{geo,max}} = \max(r_{\mathrm{geo,prev}}, r_{\mathrm{geo,next}})$ on pixels where both are valid; otherwise use available side
- $\mathrm{both}_{\mathrm{valid}} = \mathrm{valid}_{\mathrm{prev}\to t}\cdot \mathrm{valid}_{\mathrm{next}\to t}$
- $\mathrm{both}_{\mathrm{large}} = \mathrm{both}_{\mathrm{valid}}\cdot \mathbf{1}[(r_{\mathrm{geo,prev}} > \tau_{\mathrm{dyn,both}})\land(r_{\mathrm{geo,next}} > \tau_{\mathrm{dyn,both}})]$
- $m_{\mathrm{dyn}} = \operatorname{stopgrad}\!\left(
    clamp(
      (0.6 \cdot \sigma(k_{\mathrm{dyn}}\cdot (r_{\mathrm{geo,max,norm}} - \tau_{\mathrm{dyn,max}})) + 0.4 \cdot \mathrm{both}_{\mathrm{large}}) \cdot \hat{c}_{\mathrm{warp}} \cdot c_{\mathrm{covis,sharp,bi}},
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
\cdot \operatorname{clamp}(1 - \hat{e}_{u,\mathrm{norm}}, 0, 1)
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
- $\hat{e}_{u,\mathrm{norm}}$ is $\hat{e}_u$ normalized to $[0,1]$ using $u_{\mathrm{scale}}$.
- If a pixel is newly revealed at `t` (occluded at `t-1`), the `t+1` warp can still stabilize it.
- `min(prev,next)` is retained for warp-safety robustness; dynamic detection should use `max` or both-direction evidence.

Flicker loss:
$$
L_{\mathrm{flicker,mc}} = \operatorname{mean}(w_{\mathrm{flicker}}\cdot v_{\mathrm{bi}}\cdot e_{\mathrm{bi}})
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
- weight: $w_{\mathrm{anchor,frame}} = \operatorname{stopgrad}(\hat{c}_{\mathrm{metric}})$
- target: $\rho_{\mathrm{pro}}$
- loss:
  $L_{\mathrm{anchor,frame}} = \operatorname{mean}(m_{\mathrm{gt}} \cdot w_{\mathrm{anchor,frame}} \cdot |\rho_{\mathrm{final}} - \rho_{\mathrm{pro}}|)$

B) Temporal multi-view anchor:
- weight: $w_{\mathrm{anchor,mv}} = \operatorname{stopgrad}(\hat{c}_{\mathrm{warp}} \cdot c_{\mathrm{covis,bi}})$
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
m_{\mathrm{trust}} = \operatorname{stopgrad}(c_{\mathrm{final}} > 0.8)\cdot m_{\mathrm{gt}}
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
- $e_{\mathrm{edge,prev,eff}} = \operatorname{where}(\mathrm{valid}_{\mathrm{prev}\to t}=1, e_{\mathrm{edge,prev}}, +\infty)$
- $e_{\mathrm{edge,next,eff}} = \operatorname{where}(\mathrm{valid}_{\mathrm{next}\to t}=1, e_{\mathrm{edge,next}}, +\infty)$
- $e_{\mathrm{edge,bi}} = \min(e_{\mathrm{edge,prev,eff}}, e_{\mathrm{edge,next,eff}})$
- $v_{\mathrm{edge,bi}} = \mathbf{1}[e_{\mathrm{edge,bi}} < +\infty]$

Edge weight:
$$
w_{\mathrm{edge}} = m_{\mathrm{edge}}
\cdot \exp(-r_{\mathrm{geo}}/\tau_{\mathrm{warp}})
\cdot w_{\mathrm{dyn,gate}}
\cdot \operatorname{clamp}(1 - \beta \cdot \hat{b}_{\mathrm{covis}}, 0, 1)
$$

Edge stability loss:
$$
L_{\mathrm{edge,static}} = \operatorname{mean}(w_{\mathrm{edge}} \cdot v_{\mathrm{edge,bi}} \cdot e_{\mathrm{edge,bi}})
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
  - process overlap windows independently (no cross-window state carry)
  - use overlap frames as warm-up context; do not trust/export raw boundary frames
  - solve one shared translation scale per window ($S_{\mathrm{window}}$) from Section 4.1b objective before computing $r_{\mathrm{temporal}}$
  - in overlap regions, blend both depth outputs and window-scale estimates (or solve $S(t)$ spline globally) for scale continuity
  - optional scene-cut handling remains available for robustness

---

## 8. Training plan (staged)

Curriculum Schedule (Hard-Coded Safety):
- Warmup / Phase 0 (epoch index 0-4; checkpoints 1-5): $L_{\mathrm{identity}} +$ strong $L_{\mathrm{anchor,frame}}$ only ($\lambda_{\mathrm{gt}}=0$, $\lambda_{\mathrm{mv}}=0$).
  Goal: force identity mapping first and prevent early over-correction artifacts.
- Stability / Phase 1 (epoch index 5-9; checkpoints 6-10): ramp in $L_{\mathrm{gt}}$/$L_{\mathrm{anchor,mv}}$ and add $L_{\mathrm{flicker,mc}} + L_{\mathrm{temp}}$.
  Goal: learn hidden-state temporal smoothing with motion-compensated consistency while introducing GT pressure gradually.
- Refinement (epoch index 10+): add $L_{\mathrm{smooth}} + L_{\mathrm{drift}} + L_{\mathrm{edge,static}} + L_{\mathrm{dyn,spatial}}$.
  Goal: polish residual noise, control long-run breathing/drift, and handle dynamic regions.

Debug checkpoints:
- Check checkpoint 5: output should still resemble Depth Pro with low distortion.
- Check checkpoint 10: temporal jitter/flicker should be visibly reduced.
- Check final checkpoint: edges should remain sharp without reintroducing temporal boil.

Why this phased switch is preferred over generic warmup schedulers:
- Standard linear warmup utilities typically target learning rate, not multi-term loss weighting.
- Explicit phase boundaries are easier to debug than continuous lambda ramps because each phase has a clear objective and expected visual behavior.

Stage 1: Supervised bidirectional window training (TBPTT)
Intent: teach high-fidelity offline restoration using overlap-aware bidirectional temporal context.
Dataset assumption: TartanAir v2 only, with valid intrinsics + poses for every sequence (no proxy fallback in training).

The TBPTT Loop:
- Data Loading: load a long trajectory (e.g., 200 frames).
- Initialization:
  - no cross-window carry in overlap mode ($S_{\mathrm{fwd}}=0$, $S_{\mathrm{bwd}}=0$ for every window)
- Chunking: iterate with overlap (for example $T = 96$, $overlap = 24$).
- Forward Pass:
  - $output = model(window_input, state_fwd=zeros, state_bwd=zeros)$
  - compute main loss on center-valid region; treat overlap boundary frames as warm-up
- Backward Pass:
  - loss.backward()
  - optimizer.step()
  - optimizer.zero_grad()

Rationale:
- overlap + carry over overlapping ranges double-counts context and can create seam/state artifacts.
- independent overlap windows preserve a clean, deterministic semantics for blending.

Hyperparameters:
- Keyframe Anchoring: $K = 120$ frames.
- Window-state dropout (optional): randomly perturb/reset per-window init state (p ~ 0.1) to force robust recovery.
- Gradient Clipping: clip gradients on SSM parameters (tighter than convs) to prevent exploding states.

Stage 2: long-sequence stability + in-the-wild adaptation
Intent: learn long-run stability and then harden the model to realistic pose-estimation error.
Dataset: TartanAir v2 long sequences with GT depth, intrinsics, and poses.

Stage 2a (geometry-teacher long clips):
- use much longer sequences (hundreds–thousands of frames)
- true $r_{\mathrm{warp}}$ is computed from poses + intrinsics (teacher source)
- increase $\lambda_{\mathrm{flicker}}/\lambda_{\mathrm{edge,static}}/\lambda_{\mathrm{drift}}$ relative to $\lambda_{\mathrm{gt}}$
- keep motion-compensated $L_{\mathrm{temp}} + L_{\mathrm{flicker,mc}}$ enabled with bidirectional $m_{\mathrm{covis}}$ weighting

Stage 2b (predicted-pose adaptation, frozen MambaPose):
- freeze MambaPose from ConfidenceNet Phase 6c
- replace temporal disagreement source with $\hat{r}_{\mathrm{warp,prev}}/\hat{r}_{\mathrm{warp,next}}$ derived from predicted poses
- feed aligned predicted poses into the Geometry Correction Gate (Section 4.6)
- optionally mix teacher/fallback branches per batch to avoid overfitting to either perfect or noisy geometry

Precompute per frame:
- Depth Pro $\rho_{\mathrm{pro}}$
- confidence predictions $\hat{c}_{\mathrm{warp}}$, $\hat{c}_{\mathrm{metric}}$, $\hat{c}_{\mathrm{covis,prev}}$, $\hat{c}_{\mathrm{covis,next}}$, $\hat{b}_{\mathrm{covis}}$, $\hat{e}_u$, $c_{\mathrm{covis,sharp,bi}}$ (via ConfidenceNet)
- pose predictions $\hat{T}$ (MambaPose, both directions when available)
- SSM-derived inputs:
  - directional disagreement channels ($r_{\mathrm{prev}}$, $r_{\mathrm{next}}$, $r_{\mathrm{temporal}}$, $r_{\mathrm{temporal,max}}$, $\mathrm{valid}_{\mathrm{prev}}$, $\mathrm{valid}_{\mathrm{next}}$)
  - $f_{\mathrm{flicker}}$ (symmetric prev/next construction)
  - $c_{\mathrm{final}}$ (logit-fusion confidence)
  - $m_{\mathrm{dyn}}$ (dynamic-sensitive from max/both-direction evidence + confidence outputs)
- motion-compensated multi-view anchor target $\rho_{\mathrm{target,mv}}$
- temporal disagreement input: true $r_{\mathrm{warp}}$ (teacher) and/or $\hat{r}_{\mathrm{warp}}$ (predicted pose branch)
- $m_{\mathrm{covis,prev}}/m_{\mathrm{covis,next}}$ masks, $M_{\mathrm{prev}}/M_{\mathrm{next}}$ maps, and any warp inputs needed for $r_{\mathrm{warp}}/\hat{r}_{\mathrm{warp}}/L_{\mathrm{temp}}/L_{\mathrm{flicker,mc}}$

$L_{\mathrm{temp}} + L_{\mathrm{flicker,mc}}$ enforce motion-compensated temporal consistency; $L_{\mathrm{dyn,spatial}}$ covers dynamic regions where warp consistency is weak.
$f_{\mathrm{flicker}}$ is a derived soft cue (not a ConfidenceNet head output) and is always combined with soft anchoring and temporal geometry terms.

Stage 3: qualitative evaluation (no training)
Intent: visually verify stability/generalization on held-out simulated sequences.

Stage 2 losses (poses available):
- $L_{\mathrm{gt}} = \operatorname{mean}(m_{\mathrm{gt}} \cdot |\rho_{\mathrm{final}} - \rho_{\mathrm{gt}}|)$
- $L_{\mathrm{flicker,mc}}$ as in Stage 1
- $L_{\mathrm{temp}}$ (motion-compensated) as in Stage 1
- $L_{\mathrm{anchor,frame}} = \operatorname{mean}(m_{\mathrm{gt}} \cdot \operatorname{stopgrad}(\hat{c}_{\mathrm{metric}}) \cdot |\rho_{\mathrm{final}} - \rho_{\mathrm{pro}}|)$
- $L_{\mathrm{anchor,mv}} = \operatorname{mean}(m_{\mathrm{gt}} \cdot \operatorname{stopgrad}(\hat{c}_{\mathrm{warp}} \cdot c_{\mathrm{covis,bi}}) \cdot |\rho_{\mathrm{final}} - \rho_{\mathrm{target,mv}}|)$
- $L_{\mathrm{anchor,total}} = L_{\mathrm{anchor,frame}} + \lambda_{\mathrm{mv}} \cdot L_{\mathrm{anchor,mv}}$
- $L_{\mathrm{edge,static}}$ (visibility-aware edges) as in Section 6
- $L_{\mathrm{drift}}$ (trusted residual-bias stability)
- $L_{\mathrm{dyn,spatial}}$ (dynamic-region spatial fallback) as in Section 5.9

Total Stage 2 loss:
$$
L_{\mathrm{stage2}} = \lambda_{\mathrm{gt}}L_{\mathrm{gt}}
+ \lambda_{\mathrm{flicker}}L_{\mathrm{flicker,mc}}
+ \lambda_{\mathrm{temp}}L_{\mathrm{temp}}
+ \lambda_{\mathrm{anchor}}L_{\mathrm{anchor,total}}
+ \lambda_{\mathrm{edge,static}}L_{\mathrm{edge,static}}
+ \lambda_{\mathrm{drift}}L_{\mathrm{drift}}
+ \lambda_{\mathrm{dyn,spatial}}L_{\mathrm{dyn,spatial}}
$$

Goal:
- stability over minutes with motion-compensated correction (but lower weight on per-frame $L_{\mathrm{gt}}$)
- reduce flicker and edge boil in covisible regions
- limit long-run drift and over-corrections
- maintain robustness when $r_{\mathrm{temporal}}$ is sourced from predicted poses instead of perfect geometry

---

## 9. Runtime inference (high-fidelity offline restoration)

Per frame:
- $\mathrm{RGB}_t$
- Depth Pro output $\rho_{\mathrm{pro},t}$
- confidence predictions $\hat{c}_{\mathrm{warp},t}$, $\hat{c}_{\mathrm{metric},t}$, $\hat{c}_{\mathrm{covis,prev},t}$, $\hat{c}_{\mathrm{covis,next},t}$, $\hat{b}_{\mathrm{covis},t}$, $\hat{e}_{u,t}$, $c_{\mathrm{covis,sharp,bi},t}$
- predicted poses from MambaPose when external poses are unavailable
- derived inputs $f_{\mathrm{flicker},t}$, $c_{\mathrm{final},t}$, $m_{\mathrm{dyn},t}$, and directional temporal channels
- temporal disagreement inputs ($r_{\mathrm{prev},t}$, $r_{\mathrm{next},t}$, $r_{\mathrm{temporal},t}$, $r_{\mathrm{temporal,max},t}$, $\mathrm{valid}_{\mathrm{prev},t}$, $\mathrm{valid}_{\mathrm{next},t}$):
  - compute both directions when available ($\mathrm{prev}\to t$ and $\mathrm{next}\to t$), then combine with validity $+\infty$ min
  - true geometry branch (default): use $r_{\mathrm{warp,prev}}/r_{\mathrm{warp,next}}$ from poses+K
  - fallback branch: use $\hat{r}_{\mathrm{warp,prev}}/\hat{r}_{\mathrm{warp,next}}$ from predicted poses
  - boundary fallback: if only one side is available, min/max channels reduce to that side

Loop:
- process with overlapping windows and bidirectional passes (no per-frame Python loops in hot path)
- fuse overlap outputs with deterministic blending weights

### 9.1 Formal weighted overlap blending (required)
For window length $W$ and overlap $O$, use stride $S = W - O$.

Example schedules:
- aggressive seam suppression: $[0{:}100], [50{:}150], [100{:}200], \ldots$ ($O = 50$)
- production default: $W = 100$, $O = 20-30$ for lower overhead and still smooth seams

Per-window weighted accumulation:
1) Predict depth for each window $k$: $D_k[t]$
2) Compute deterministic blending weight $w_k[t]$:
   - linear ramp at window boundaries (or raised-cosine)
   - center frames have near-1 weight, overlap edges taper to 0
3) Accumulate:
   - $D_{\mathrm{acc}}[t] \mathrel{+}= w_k[t] \cdot D_k[t]$
   - $W_{\mathrm{acc}}[t] \mathrel{+}= w_k[t]$
4) Normalize:
   - $D_{\mathrm{out}}[t] = D_{\mathrm{acc}}[t] / (W_{\mathrm{acc}}[t] + \varepsilon)$

Recommended default linear ramp:
- for global frame index $t$ in window $[s_k, s_k + W)$:
  - $\mathrm{left} = \operatorname{clamp}((t - s_k) / \max(O, 1), 0, 1)$
  - $\mathrm{right} = \operatorname{clamp}((s_k + W - 1 - t) / \max(O, 1), 0, 1)$
  - $w_k[t] = \min(\mathrm{left}, \mathrm{right})$ in overlap zones; $1$ in the center-valid interior

Compute tradeoff:
- overlap introduces extra windows; with $O/W \approx 0.2\text{-}0.3$, overhead is typically about 20-40%
- larger overlaps (for example 50%) further suppress seams but increase compute materially.

State hygiene:
- overlap mode default:
  - reset forward state at every window start
  - reset backward state at every window end
  - no state transfer between overlapping windows

Hard reset policy (enabled only when needed):
- always reset at trajectory boundaries (true discontinuities), not at storage/file shard boundaries of the same video
- allow optional scene-cut/discontinuity resets (mostly relevant for non-overlap or non-default modes)
  - optional runtime scene-cut detectors:
    - $\mathrm{scene\_cut\_rho\_threshold}$: reset when mean $|\Delta \rho_{\mathrm{pro}}|$ between consecutive frames exceeds threshold
    - $\mathrm{scene\_cut\_luma\_threshold}$: reset when mean $|\Delta Y|$ exceeds threshold

---

## 10. VideoMamba state plumbing plan (implementation)

Goal:
- enforce overlap-window semantics with independent per-window state (no cross-window carry)
- keep bidirectional inference deterministic and seam-free through center-valid blending

Steps:
0) Class hierarchy (wrapper strategy):
   - do not modify the internal VideoMamba CUDA/SSM implementation
   - create a `BiVideoMambaBlock` wrapper with two `VideoMamba` instances (`mamba_fwd`, `mamba_bwd`)
1) for each overlap window, initialize explicit zero (or learned-query) states for both directions
2) ensure state shape matches token batching:
   - if using (B*N_patches, T, C) tokens, state is per token stream
3) backward branch:
   - reverse tokens over time
   - run backward model with per-window init
   - unreverse outputs before fusion
4) do not persist `state_fwd/state_bwd` across windows in overlap mode
5) consistency test:
   - run a sequence in one shot
   - run same sequence as overlapping windows with blending
   - compare center-valid frames: outputs match within tolerance
   - script: `scripts/refiner_ssm/check_ssm_streaming_determinism.py`
Notes:
- always initialize states explicitly (zeros default) for reproducible behavior.
- center-valid agreement, not boundary agreement, is the acceptance criterion for overlap mode.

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
- verify high $\hat{c}_{\mathrm{warp}} / c_{\mathrm{covis,bi}}$ regions get small $|\Delta \rho|$
- verify high $c_{\mathrm{final}}$ regions stay close to Depth Pro on average, but can move when temporal evidence is strong

## 12. Future extensions (only if needed)
- Learned boundary fusion weights instead of fixed linear/cosine blending
- Bidirectional confidence-adaptive fusion (weight forward/backward streams using $c_{\mathrm{final}} + \hat{b}_{\mathrm{covis}}$)
- Cut/discontinuity detection to trigger automatic state resets
- Flicker-biased residual boost: $d_{\log \rho,\mathrm{low},t} = d_{\log \rho,\mathrm{low},t}\cdot (1 + \kappa \cdot f_{\mathrm{flicker,low},t})$, $\kappa \sim 0.3\text{-}0.5$

---

## TODO checklist

Data
- [ ] Precompute Depth Pro outputs ($\rho_{\mathrm{pro}}$)
- [ ] Precompute motion-compensated anchor target $\rho_{\mathrm{target,mv}}$ (warped multi-view median)
- [ ] Precompute confidence predictions ($\hat{c}_{\mathrm{warp}}$, $\hat{c}_{\mathrm{metric}}$, $\hat{c}_{\mathrm{covis,prev}}$, $\hat{c}_{\mathrm{covis,next}}$, $\hat{b}_{\mathrm{covis}}$, $\hat{e}_u$, $c_{\mathrm{covis,sharp,bi}}$)
- [ ] Compute SSM-derived inputs ($r_{\mathrm{temporal}}$, $r_{\mathrm{temporal,max}}$, $\mathrm{valid}_{\mathrm{prev}}$, $\mathrm{valid}_{\mathrm{next}}$, $f_{\mathrm{flicker}}$, $c_{\mathrm{final}}$, $m_{\mathrm{dyn}}$) from Depth Pro + confidence outputs (keep $r_{\mathrm{prev}}/r_{\mathrm{next}}$ only for debugging)
- [ ] Produce directional temporal disagreement inputs ($r_{\mathrm{prev}}/r_{\mathrm{next}}/r_{\mathrm{temporal}}/r_{\mathrm{temporal,max}}$):
  - [ ] true $r_{\mathrm{warp}}$ branch (geometry; required for training/eval)
  - [ ] MambaPose + $\hat{r}_{\mathrm{warp}}$ branch (inference fallback from predicted $\hat{T}$)
- [ ] Compute $m_{\mathrm{gt}}$ and bidirectional $m_{\mathrm{covis}}$ masks (prev/next)
- [ ] Precompute $M_{\mathrm{prev}}$ maps ($u_{\mathrm{prev}}, v_{\mathrm{prev}}, v_{\mathrm{flag}}$)
- [ ] Precompute $M_{\mathrm{next}}$ maps ($u_{\mathrm{next}}, v_{\mathrm{next}}, v_{\mathrm{flag,next}}$)

Model
- [ ] Feature builder $X_{\mathrm{low},t}$ (11ch pack: $\rho_{\mathrm{in}}$, $\hat{e}_{u,\mathrm{norm}}$, $c_{\mathrm{covis,sharp,bi}}$, $r_{\mathrm{temporal}}$, $r_{\mathrm{temporal,max}}$, $\mathrm{valid}_{\mathrm{prev}}$, $\mathrm{valid}_{\mathrm{next}}$, $m_{\mathrm{dyn}}$, $Y$, $gY$, $f_{\mathrm{flicker}}$)
- [ ] Add log-inverse $\rho$ input normalization ($\rho_{\mathrm{in}} = (\log(\rho_{\mathrm{pro}}+\varepsilon)-\mu_{\mathrm{train}})/\sigma_{\mathrm{train}}$; keep supervision in raw $\rho$)
- [ ] Spatial encoder
- [ ] Patchify + bidirectional VideoMamba core (Bi-Mamba with gated forward/backward fusion)
- [ ] Residual head with multiplicative d_log_rho parameterization and log-space clamp
- [ ] Learned convex upsampling (RAFT-style)
- [x] Geometry correction gate with pose conditioning token (Section 4.6)

Losses
- [ ] $L_{\mathrm{gt}}$ ($\rho$-space)
- [ ] motion-compensated $L_{\mathrm{flicker,mc}}$ (future-aware: min error from $M_{\mathrm{prev}}$ and $M_{\mathrm{next}}$ warps)
- [ ] motion-compensated $L_{\mathrm{temp}}$ (GT warp + covisibility)
- [ ] split anchors: $L_{\mathrm{anchor,frame}}$ (target $\rho_{\mathrm{pro}}$) + $L_{\mathrm{anchor,mv}}$ (target $\rho_{\mathrm{target,mv}}$)
- [ ] low-frequency drift loss $L_{\mathrm{drift}}$
- [ ] edge-aware residual smoothness $L_{\mathrm{smooth}}$
- [ ] dynamic-region fallback smoothness $L_{\mathrm{dyn,spatial}}$
- [ ] no-new-edges loss $L_{\mathrm{edge,align}}$
- [ ] stable-edge loss $L_{\mathrm{edge,static}}$ (long-sequence critical)

Training
- [ ] Stage 1 supervised (overlapping bidirectional windows with independent per-window state)
- [x] Stage 2 long-sequence stability + predicted-pose adaptation (TartanAir v2; mixed teacher/fallback branch with optional frozen pose checkpoint)
- [ ] Add state dropout during training to harden state recovery

Runtime
- [ ] overlapping sliding-window inference + weighted overlap blending (offline restoration path)
- [x] independent per-window state policy in overlap mode (no carry)
- [ ] optional state-carry mode (non-default; overlap disabled or non-overlapping chunks only)

Evaluation
- [x] motion-compensated temporal stability metric + baseline comparisons (Depth Pro, EMA)
- [x] per-frame Depth Pro vs refined quality curves (and EMA)
- [x] curves plotting + dataset summary (regression tracking)
- [ ] qualitative stability review on held-out simulated sequences
- [ ] Resolution & Upsampler Verification: plot $d_{\log \rho,\mathrm{low}}$ alongside $d_{\log \rho,\mathrm{up}}$; $d_{\log \rho,\mathrm{up}}$ should track RGB edges sharply; if blurry, keep stride at 4 and re-check

Engineering
- [ ] VideoMamba Bi-Mamba state plumbing (window-local state init/reset in overlap mode)
- [ ] one-shot vs overlapping-window center-region consistency test
- [ ] train-time pose-noise injection path (SE(3) jitter targeting ~0.5-1.0px reprojection noise)
- [ ] Cap $\hat{e}_u$ input (e.g., 10 px) before scaling to avoid outlier skew
