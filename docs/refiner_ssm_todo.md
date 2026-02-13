# refiner_ssm_todo.md — Depth Pro → Video Metric Depth (Bidirectional VideoMamba Refiner, Supervised Simulated)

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
- Refinement is residual on inverse depth ρ.
- Confidence maps weight anchoring and reliability terms; they do not hard-gate forward residuals.
- Only the residual is learned-upsampled, never the full depth.

---

## 1. Notation

Per pixel x and time t:
- D_pro(x,t): Depth Pro depth (m)
- ρ_pro(x,t) = 1/(D_pro+ε)

- D_gt(x,t): GT depth (m)
- ρ_gt(x,t) = 1/(D_gt+ε)

- RGB_t, Y_t
- gY_t = |∇Y_t| (image edge magnitude)
- gρ_final_t = |∇ρ_final_t| (depth edge magnitude)
- gΔρ_t = |∇Δρ_up_t| (residual edge magnitude), where Δρ_up_t = ρ_final_t - ρ_pro_t

Confidence (from confidence_todo_updated.md):
- ĉ_depth(x,t): Depth Pro accuracy confidence at pixel x,t
- ĉ_covis_prev(x,t): visibility confidence for t-1 -> t
- ĉ_covis_next(x,t): visibility confidence for t+1 -> t
- covis_bi(x,t) = max(ĉ_covis_prev, ĉ_covis_next): bidirectional temporal support
- b̂_covis(x,t): occlusion boundary probability (geometric edge prior)
- ê_u(x,t): expected reprojection error in pixels (geometry reliability)
- T̂_{t-1→t}: predicted relative camera pose (MambaPose, used when external poses are unavailable)
- T_raw_{t-1→t}: pose source used before scale alignment (external pose or T̂)
- T_aligned_{t-1→t}: pose after translation-scale alignment to Depth Pro geometry
- r_warp_prev(x,t): reprojection disagreement from warping frame t-1 into t (aligned pose)
- r_warp_next(x,t): reprojection disagreement from warping frame t+1 into t (aligned pose)
- r_warp_hat(x,t): reprojection disagreement from warping with T̂_{t-1→t}
- r_temporal(x,t): temporal disagreement channel consumed by the refiner (use r_warp when external pose is available, else r_warp_hat)
- q_pose(x,t): pose reliability from MambaPose in [0,1] (separate trust signal; does not scale r_temporal)
- f_flicker(x,t): flicker likelihood proxy from Depth Pro temporal diffs
- c_covis_sharp_prev(x,t) = clamp(ĉ_covis_prev − β · b̂_covis, 0, 1)
- c_covis_sharp_next(x,t) = clamp(ĉ_covis_next − β · b̂_covis, 0, 1)
- c_covis_sharp_bi(x,t) = max(c_covis_sharp_prev, c_covis_sharp_next)
- c_final(x,t) = ĉ_depth · c_covis_sharp_bi: final confidence for temporal-support weighting
- r_geo(x,t): robust geometric disagreement used for temporal weighting (camera-motion reliability term)
- m_dyn(x,t): dynamic-object probability mask (high disagreement + high depth confidence)

Masks:
- m_gt(x,t): valid GT depth mask (1 if GT depth is valid)
- m_covis_{t-1→t}(x): covisible mask for warping/temporal consistency (1 if visible in t-1)
- M_prev(x,t) = (u_prev, v_prev, vflag): dense prev-frame correspondence map
- M_next(x,t) = (u_next, v_next, vflag_next): dense next-frame correspondence map (maps frame t+1 into frame t)
- m_static_high_conf(x,t): high-confidence static support mask for pose-scale alignment
- vflag / vflag_next: validity flags in M_prev / M_next (1 if in-FOV and non-occluded, 0 otherwise)

Refiner output:
- d_log_ρ_low(x,t): low-res log-residual
- d_log_ρ_up(x,t): learned-upsampled log-residual (full-res)
- ρ_final = ρ_pro * exp(d_log_ρ_up)  (multiplicative correction, strictly positive)
- D_final = 1/(ρ_final+ε)

Warp operator contracts (canonical):
- warp_depth_to_target(D_src, T_{src->t}, K):
  - Uses forward splat + z-buffer in depth units (meters).
  - Returns D_t (depth in camera-t coordinates), valid_t (0/1, filled + in-bounds + z>0).
- warp_invdepth_to_target(ρ_src, T_{src->t}, K):
  - D_src = 1/(ρ_src + eps)
  - D_t, valid_t = warp_depth_to_target(D_src, T_{src->t}, K)
  - ρ_t = 1/(D_t + eps)
  - Returns ρ_t, valid_t.

Offline anchor target:
- ρ_target_mv(x,t): motion-compensated multi-view anchor target from warped neighboring frames

---

## 2. Data and precomputation

### 2.1 Supervised dataset: TartanAir v2
Per frame:
- RGB_t (image/)
- D_gt_t (depth/)
- intrinsics K
- poses (required for m_covis)

Precompute:
- ρ_pro_t (Depth Pro)
- ρ_target_mv_t (motion-compensated anchor target; minimal version uses t-1, t, t+1 only)
- confidence predictions ĉ_depth_t, ĉ_covis_prev_t, ĉ_covis_next_t, b̂_covis_t, ê_u_t, c_covis_sharp_bi_t (from ConfidenceNet, typically under `pred/`)
- derived SSM inputs:
  - r_temporal_t:
    - build from aligned pose `T_aligned_{t-1→t}` (Section 4.1b), regardless of pose source
    - training/eval teacher branch: start from poses+intrinsics as `T_raw`, align -> `T_aligned`, then compute `r_temporal`
    - inference fallback: start from MambaPose `T̂_{t-1→t}` as `T_raw`, align -> `T_aligned`, then compute `r_temporal`
    - keep `r_temporal` as raw disagreement magnitude (do not multiply by `q_pose`)
  - q_pose_t from MambaPose (reliability side-channel used to modulate trust in `r_temporal`)
  - f_flicker_t from temporal Depth Pro diffs gated by c_covis_sharp_bi (computed by SSM data/precompute)
  - c_final_t = ĉ_depth_t * c_covis_sharp_bi_t (computed by SSM runtime/model)
  - m_dyn_t from robust disagreement + confidence cues (computed by SSM data/precompute)
- m_gt_t: valid GT depth mask (1 where GT depth is valid, 0 otherwise)
- m_covis_{t-1→t} masks
- M_prev_t maps (u_prev, v_prev, vflag)
- M_next_t maps (u_next, v_next, vflag_next)

Motion-compensated anchor target definition:
- For each neighbor s in [t-k, ..., t+k], s != t:
  - warp neighbor depth into frame t using forward splat + z-buffer:
    - D_{s->t}(x), valid_{s->t}(x) = warp_depth_to_target(D_pro(s), T_{s->t}, K)
  - convert into frame-t inverse depth:
    - ρ_{s->t}(x) = 1 / (D_{s->t}(x) + eps)
- Define:
  - ρ_target_mv(x,t) = median({ρ_pro(x,t)} U {ρ_{s->t}(x) where valid_{s->t}(x)=1})
- Optional weighted variant:
  - weights w_{s->t}(x) = ĉ_depth_{s->t}(x) * c_covis_sharp_bi_{s->t}(x) * exp(-ê_u_{s->t}(x))
  - use weighted_median with those weights

Scripts:
- scripts/confidence/precompute_dataset_depthpro.py (Depth Pro)
- scripts/confidence/precompute_dataset_geometry.py (M_prev + M_next + m_covis)
- scripts/confidence/precompute_dataset_confidence_labels.py (confidence training labels under `labels/`)
- scripts/confidence/precompute_confidence_predictions_splits.py (ConfidenceNet predictions for SSM under `pred/`)
- scripts/refiner_ssm/precompute_ssm_corpus.py (required precompute of SSM-derived inputs like f_flicker/r_warp and motion-compensated `ρ_target_mv`)
Recommended precompute order (must be consistent with manifest contracts):
1) `scripts/confidence/build_confidence_manifest.py`
2) `scripts/confidence/precompute_confidence_predictions_splits.py`
3) `scripts/refiner_ssm/build_joint_ssm_manifest.py`
4) `scripts/refiner_ssm/precompute_ssm_corpus.py`
Mode note:
- this pipeline assumes offline precomputed confidence predictions (ConfidenceNet uses t-1/t/t+1 context)
- SSM refinement runs in offline bidirectional windows with overlap and center-weighted blending
- Calibration is offline-only: SSM does not apply runtime confidence/e_u calibration and consumes `confidence/pred/` artifacts as-is.

---

## 3. Data loader design (overlapping offline windows)

High-fidelity offline windowing (required):
- iterate trajectories in order; never mix state across unrelated sequences
- process with overlapping sliding windows, e.g. `[0:100], [80:180], [160:260]`
- choose overlap so each frame used for metrics/output has both past and future context (center-valid strategy)
- maintain per-trajectory forward state dict:
  `state_fwd[trajectory_id] = (conv_state_fwd, ssm_state_fwd)`
- initialize forward pass for first window with zeros; for later windows, warm-start from carried forward state
- initialize backward pass at each window end with zeros (or learned query state) as a soft reset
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
- keep forward carry per trajectory only; never leak state across trajectories.

---

## 4. Model architecture (residual inverse depth + bidirectional VideoMamba)

High-level:
- build low-res per-frame input X_low_t
- spatial encoder -> features F_t
- bidirectional VideoMamba core integrates over time with forward + backward state streams
- residual head predicts d_log_ρ_low_t
- learned convex upsampling produces d_log_ρ_up_t
- output ρ_final_t = ρ_pro_t * exp(d_log_ρ_up_t)

### 4.1 Low-res input pack (10ch) & Stride Strategy

Stride Strategy:
- Default: Stride 4 (input 640x640 → feature map 160x160).
- Rationale: stride 4 preserves thin structures and improves edge alignment.
- Fallback: if memory/throughput is constrained, increase stride to 8 (feature map 80x80) and re-check thin-structure recall.
  - If OOM at stride 4, prefer AMP for stored state or gradient checkpointing on the Mamba block before reducing stride.

Input Features:
X_low_t = concat[
  ρ_in_low_t,
  ĉ_depth_low_t (avg-pooled),
  c_covis_sharp_bi_low_t (min-pooled),
  ê_u_low_t,
  r_temporal_low_t,
  q_pose_low_t,
  m_dyn_low_t,
  Y_low_t,
  gY_low_t,
  f_flicker_low_t
]  -> (B,10,H_low,W_low)

Definitions:
- ρ_in_low_t: normalized model input derived from ρ_pro_low_t (feature scaling only)
  - ρ_in_low_t = (log(ρ_pro_low_t + ε) - μ_train) / σ_train
  - `μ_train, σ_train` are dataset statistics computed on training split only (store in manifest/config for deterministic reuse).
  - Apply in FeatureBuilder/Dataset at runtime; keep stored ρ_pro artifacts in metric units.
  - Keep all losses/warps/drift statistics in raw metric ρ-space (do not use ρ_in in supervision).
- ê_u_low_t: normalize/clamp to [0,1] using percentile scaling
- Cap ê_u to a functionally relevant max (e.g., 10 px) before scaling so outliers do not skew inputs.
- ê_u represents expected reprojection error severity and should bias the SSM toward conservative updates when large, even if covisible.
- r_temporal_low_t:
  - define a pose source `T_raw_{t-1→t}`:
    - training/eval teacher branch: external pose from poses+intrinsics
    - inference fallback branch: predicted pose `T̂_{t-1→t}`
  - run Scale Alignment Logic (Section 4.1b) to produce `T_aligned_{t-1→t}`
  - compute SSM disagreement only from aligned pose:
    - `ρ_prev_to_t_low, valid_prev_to_t_low = warp_invdepth_to_target(ρ_pro_low_{t-1}, T_aligned_{t-1→t}, K_low)`
    - `r_temporal_low_t = where(valid_prev_to_t_low==1, |ρ_pro_low_t − ρ_prev_to_t_low|, 0)`
  - keep reliability separate: do not multiply `r_temporal_low_t` by `q_pose_low_t`
  - keep any unaligned `r_warp`/`r_warp_hat` artifacts only for diagnostics or teacher-only comparisons; they are not the SSM temporal input channel.
- q_pose_low_t: low-res pose reliability map/scalar channel in [0,1] from MambaPose; used to learn trust in `r_temporal_low_t`.
- m_dyn_low_t: low-res dynamic-object probability map from precompute (stop-grad in losses)
- use r_temporal_low_t for flicker/edge weighting to stay consistent with model inputs
- f_flicker_low_t: normalize/clamp to [0,1] (flicker likelihood)
- r_temporal_low_t: low-res temporal disagreement magnitude

### 4.1b Scale Alignment Logic (fixes pose-depth scale disconnect)
Goal: prevent low-frequency scale breathing caused by translation-scale mismatch between Depth Pro depth and pose translation.

Given raw pose:
- `T_raw_{t-1→t} = [R_raw, t_raw]`

Build a robust static support mask (low-res):
- `m_static_high_conf = 1[ĉ_depth_low > τ_depth]`
                    `· 1[c_covis_sharp_bi_low > τ_covis]`
                    `· 1[m_dyn_low < τ_dyn]`
                    `· 1[r_temporal_raw_low < τ_r]`
                    `· 1[||u_flow_raw_low|| < τ_flow]`
- `u_flow_raw_low` is the reprojection flow magnitude implied by `T_raw` (or GT/external pose when available).
- If explicit flow magnitude is unavailable, keep the same mask but drop the `||u_flow_raw_low||` term.

Scale factor estimation:
1) Initialization from depth-vs-translation triangulation scale:
   - `s0 = median(|D_pro| on m_static_high_conf) / median(Triangulated(t_raw) on m_static_high_conf)`
2) Robust refinement (recommended; 1D scalar search around `s0`):
   - `s* = argmin_s median( r_warp(ρ_pro_{t-1}, ρ_pro_t; [R_raw, s · t_raw]) on m_static_high_conf )`
   - This is equivalent to normalizing `|t|` so median reprojection disagreement is minimized on static/high-confidence pixels.
3) Safety clamp:
   - `s = clamp(s*, s_min, s_max)` (example: `[0.25, 4.0]`) to avoid outlier-driven explosions.

Aligned pose:
- `T_aligned_{t-1→t} = [R_raw, s · t_raw]`

Contract:
- `r_temporal` must always be computed with `T_aligned_{t-1→t}` before entering the SSM.
- Geometry-conditioning tokens/channels in Section 4.6 should also consume `T_aligned_{t-1→t}` (not `T_raw`).
- For trusted external metric poses, this alignment step is still run as a no-op (`s = 1`) unless explicitly enabled for calibration experiments.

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
   - init `state_fwd = carried_state_fwd` (or zeros at trajectory start)
   - `(y_fwd, state_fwd_out) = VideoMamba(tokens, state=state_fwd, return_state=True)`
5) Backward pass (T→0):
   - reverse tokens along time: `tokens_rev = reverse_t(tokens)`
   - init `state_bwd = zeros` (or learned query) at the current window end
   - `(y_bwd_rev, _) = VideoMamba(tokens_rev, state=state_bwd, return_state=True)`
   - unreverse: `y_bwd = reverse_t(y_bwd_rev)`
6) Gated fusion (smart stitch):
   - predict soft reliability gate `G = sigmoid(GateHead(concat[y_fwd, y_bwd]))`, with `G in [0,1]`
   - interpret `y_fwd` as past-supported features and `y_bwd` as future-supported features
   - `y_fused = G * y_fwd + (1 - G) * y_bwd`
   - optional residual merge for extra capacity:
     - `y_bi = y_fused + MergeMLP(concat[y_fwd, y_bwd])`
   - if merge branch is disabled, use `y_bi = y_fused`
7) Reshape back to per-frame feature maps and feed residual head.

Why Bi-Mamba:
- disocclusions get future evidence from the backward stream
- backward stream stabilizes jittery forward estimates under rapid camera motion.
- gated fusion can suppress the wrong directional branch locally (for example, past-occluded pixels at disocclusions).

### 4.4 Residual head and safety clamp (multiplicative log parameterization)
Per frame:
- d_log_ρ_low_t = Head(F_temporal_t) -> (B,1,H_low,W_low)

Upsample and clamp in log space:
- d_log_ρ_up_t = Upsample(d_log_ρ_low_t)
- d_log_ρ_up_t = tanh(d_log_ρ_up_t / s) * s
Choose s as the max allowed log correction magnitude.

Final inverse depth:
- ρ_final_t = ρ_pro_t * exp(d_log_ρ_up_t)

Why this parameterization:
- naturally bounds relative correction size across depth ranges
- guarantees ρ_final_t > 0 without post-hoc clipping

### 4.5 Learned convex upsampling (RAFT-style)
Goal: recover full-res d_log_ρ_up without texture-copy artifacts from fixed guided filters.

Inputs:
- F_temporal_t (low-res features, H_low x W_low)
- HighRes_Features_t (full-res, pixel-aligned high-frequency guidance)
- b̂_covis_full (full-res boundary map) as geometric edge guidance

High-frequency guidance construction (required for thin-structure recovery):
- Default lightweight extractor:
  - `HighRes_Features_t = concat[ |Sobel_x(Y_t)|, |Sobel_y(Y_t)|, |∇Y_t| ]`
- Alternative (if learned guidance is preferred):
  - shallow stride-1 CNN stem on `RGB_t` with small kernels only (no early striding), preserving pixel alignment.
- Downsample to low-res with max pooling only:
  - `HF_low_t = MaxPool_s(HighRes_Features_t)`, `s = 4`
  - `b̂_covis_low_t = MaxPool_s(b̂_covis_full)`
  - Do not use average pooling; it suppresses 1-2px wire/fence activations.

Mask predictor head:
- Input change (critical):
  - before: `F_temporal_t` (`C=64`)
  - now: `F_mask_in_t = concat[ F_temporal_t, HF_low_t ]` (optionally append `b̂_covis_low_t` as an additional geometric prior channel)
- Output 1: d_log_ρ_low_t (1 x H_low x W_low) — coarse log-residual
- Output 2: upsample_mask_t ((s*s*9) x H_low x W_low), where s = 4 (for Stride 4)
  - Each low-res cell predicts an s x s grid of 3x3 mixing weights (16 high-res pixels per low-res cell)
  - Channel count is 16*9 = 144
  - Ensure the mask head includes a hidden layer (e.g., 256ch) before projecting to the mask space
  - Feed `HF_low_t` (and `b̂_covis_low_t` when enabled) into the mask predictor so edge priors influence mask logits
  - Use max pooling for all high-frequency/full-res guidance downsampling paths so thin 1-2px structures survive at 160x160

Convex combination (differentiable op):
- Softmax the 9 weights for each high-res pixel so they sum to 1
- Unfold d_log_ρ_low_t into 3x3 neighborhoods
- For each high-res pixel p, take the weighted sum of its 3x3 low-res neighbors
- d_log_ρ_up_t[p] = sum_i (weights_i * neighbor_i)

Notes:
- Guarantees local-range outputs (no extreme hallucinations).
- Sharp edges are possible by concentrating weight on a single neighbor.
- Use `unfold` or a small custom CUDA kernel; unfold is fast enough for inference.
- If thin structures (fences/wires) disappear after increasing stride, revert to stride 4 and re-check d_log_ρ_up edge recall.

### 4.6 Geometry correction gate (VGGSfM principle)
Goal: let the refiner correct depth using explicit camera-motion context instead of treating temporal disagreement as texture-only noise.

Inputs:
- inject `T_aligned_{t-1→t}` into the VideoMamba refiner as a global conditioning token (or broadcasted conditioning channels at low-res).
- keep `r_temporal_low_t` as the local disagreement map computed from warping with `T_aligned_{t-1→t}`.

Logic:
- if `r_temporal` is high and `T_aligned` indicates consistent global motion, bias updates toward geometry-consistent correction.
- example intuition: if `T_aligned` indicates leftward camera motion but local depth implies no expected shift, increase correction magnitude in low-confidence regions.

Implementation notes:
- start with FiLM-style conditioning from pose token to avoid destabilizing the temporal core.
- keep conditioning residual (small gain) and clip pose-token magnitude to prevent outlier-driven updates.

---

## 5. Losses (supervised + motion-compensated temporal + soft anchoring)

Train primarily in ρ-space.

Total:
L_total = λ_gt L_gt
        + λ_flicker L_flicker_mc
        + λ_temp L_temp
        + λ_anchor L_anchor_total
        + λ_drift L_drift
        + λ_smooth L_smooth
        + λ_dyn_spatial L_dyn_spatial
        + λ_edge_align L_edge_align
        + λ_edge_static L_edge_static

Curriculum schedule (loss staging):
- Epoch 0–4: L_gt + L_anchor_total only (stabilize residual scale without hard gating).
- Epoch 5–9: add L_flicker_mc + L_temp (introduce temporal stability).
- Epoch 10+: add L_smooth + L_drift + L_dyn_spatial (gentle regularization + dynamic fallback).

### 5.1 Ground truth accuracy
L_gt = mean( m_gt · |ρ_final − ρ_gt| )

### 5.2 Motion-compensated flicker loss (primary stability, future-aware occlusion handling)
Use both past and future correspondences computed from GT geometry:
- `M_prev(x,t) = (u_prev, v_prev, vflag_prev)` for `t-1 -> t`
- `M_next(x,t) = (u_next, v_next, vflag_next)` for `t+1 -> t`

Warp both neighbors into frame `t` using the depth warp operator:
- `D_prev_to_t(x,t), valid_prev_to_t(x,t) = warp_depth_to_target(D_final_{t-1}, T_{t-1→t}, K)` (forward splat + z-buffer)
- `D_next_to_t(x,t), valid_next_to_t(x,t) = warp_depth_to_target(D_final_{t+1}, T_{t+1→t}, K)` (forward splat + z-buffer)
- `ρ_prev_to_t(x,t) = 1 / (D_prev_to_t(x,t) + eps)`
- `ρ_next_to_t(x,t) = 1 / (D_next_to_t(x,t) + eps)`

Directional errors:
- `e_prev_raw = |ρ_final_t − ρ_prev_to_t|`
- `e_next_raw = |ρ_final_t − ρ_next_to_t|`

Occlusion-robust bidirectional error:
- `e_prev_eff = where(valid_prev_to_t == 1, e_prev_raw, +inf)`
- `e_next_eff = where(valid_next_to_t == 1, e_next_raw, +inf)`
- `e_bi = min(e_prev_eff, e_next_eff)`
- `v_bi = 1[e_bi < +inf]`

Practical boundary fallback:
- if only one side is valid (window boundary / first-last frame), use that side
- if neither side is valid, pixel is excluded by `v_bi = 0`.

Separate geometric disagreement from dynamic motion:
- `r_geo_prev = min(r_warp_prev, r_cap)`
- `r_geo_next = min(r_warp_next, r_cap)`
- `r_geo = min(r_geo_prev, r_geo_next)` on pixels where both are valid; otherwise use available side
- m_dyn = stopgrad(
    clamp(
      sigmoid(k_dyn · (r_warp_bi_norm − τ_dyn)) · ĉ_depth · c_covis_sharp_bi,
      0, 1
    )
  )
  where `r_warp_bi_norm` is percentile-normalized from `min(r_warp_prev, r_warp_next)` per sequence/window.
- w_dyn_gate = clamp(1 − m_dyn + η_dyn, η_dyn, 1)

Define visibility-aware weights:
w_flicker = exp(−r_geo / τ_warp)
         · w_dyn_gate
         · clamp(1 − β · b̂_covis, 0, 1)
         · clamp(1 − ê_u_norm, 0, 1)
         · clamp(1 + γ · f_flicker_t, 1, w_max)

Suggested: τ_warp ≈ 0.02 in ρ-space, β ≈ 0.5, γ ≈ 0.5, w_max ≈ 2, η_dyn ≈ 0.1.
Notes:
- v_bi enforces valid correspondence from either temporal side.
- r_geo keeps camera-motion weighting robust without letting extreme outliers dominate.
- m_dyn captures moving-object pixels so they are not misinterpreted as pure geometry failure.
- w_dyn_gate avoids fully disabling temporal supervision on dynamic pixels.
- b̂_covis guards occlusion boundaries.
- ê_u_norm is ê_u normalized to [0,1] using u_scale.
- If a pixel is newly revealed at `t` (occluded at `t-1`), the `t+1` warp can still stabilize it.
- A pixel is rarely occluded in both directions except fleeting noise; `min(prev,next)` reduces boundary artifacts.

Flicker loss:
`L_flicker_mc = mean( w_flicker · v_bi · e_bi )`

### 5.3 Motion-compensated temporal correctness (GT residual match)
Avoid naive per-pixel temporal diffs; match temporal residuals to GT.

Warp operator using GT geometry:
- ρ_prev_warp = W_{t-1→t}(ρ_final_{t-1})
- ρ_gt_prev_warp = W_{t-1→t}(ρ_gt_{t-1})

Define weights:
w_temp = m_covis

Temporal loss (match GT temporal behavior; requires poses/intrinsics already used for warps):
L_temp = mean( w_temp · |(ρ_final_t − ρ_prev_warp) − (ρ_gt_t − ρ_gt_prev_warp)| )

### 5.4 Split anchoring (do-no-harm per-frame + temporal multi-view stability)
Preserve stable Depth Pro structure while still using temporal support when available.

A) Per-frame do-no-harm anchor:
- weight: w_anchor_frame = stopgrad(ĉ_depth)
- target: ρ_pro
- loss:
  L_anchor_frame = mean(m_gt * w_anchor_frame * abs(ρ_final - ρ_pro))

B) Temporal multi-view anchor:
- weight: w_anchor_mv = stopgrad(ĉ_depth * covis_bi)
- target: ρ_target_mv from Section 2.1
- loss:
  L_anchor_mv = mean(m_gt * w_anchor_mv * abs(ρ_final - ρ_target_mv))

Combined anchor:
- L_anchor_total = L_anchor_frame + λ_mv * L_anchor_mv

Why split anchoring:
- per-frame anchor stays conservative even when temporal covisibility is low
- multi-view anchor stabilizes predictions when valid temporal support exists
- avoids over-freeing occluded/out-of-FOV pixels from all anchoring pressure

### 5.5 No residual hard-gate in the base recipe
The base recipe intentionally omits residual magnitude gating terms (for example `L_res_gate`) to avoid recreating the hard-gating paradox in optimization form.
If extra conservatism is needed later, add a weak residual prior only after temporal stability is verified.

### 5.6 Drift controller (locks metric scale)
Penalize low-frequency bias on trusted pixels.

Trusted mask:
m_trust = stopgrad(c_final > 0.8) · m_gt

Per-frame trusted statistic (robust to near-camera heavy tails):
μ_t = trimmed_mean(ρ_final | m_trust, drop top/bottom 5%)

Low-frequency drift loss (Δ frames apart):
L_drift = |μ_t − μ_{t-Δ}|^2
Choose Δ like 16 or 32.

### 5.7 Edge-aware smoothness on residual
Prefer smoothing Δρ, not full ρ.

L_smooth = mean( |∇Δρ_up| · exp(−α gY_full) )
α ~ 10.

### 5.8 Edge alignment / no-new-edges loss (keeps learned upsampling honest)
Penalize residual edges in flat RGB regions (prevents halos and spurious boundaries).

Flat-region mask:
m_flat = 1 where b̂_covis_full < τ_bnd else 0
Suggested start:
- τ_bnd = 0.2 (tune to keep only confident non-boundary regions)

Then:
L_edge_align = mean( m_flat · |∇Δρ_up| )

Suggested start:
- τ_bnd as above

### 5.9 Dynamic-region spatial fallback (when temporal warp is unreliable)
Prevent dynamic objects from flickering when motion-compensated alignment is weak.

L_dyn_spatial = mean( m_dyn · |∇Δρ_up| · exp(−α_dyn gY_full) )

Suggested start:
- α_dyn = α from L_smooth
- λ_dyn_spatial = 0.5 * λ_smooth (then tune upward if dynamic flicker remains)

Notes:
- This is a targeted spatial regularizer, not a full-frame blur prior.
- It activates where dynamic motion is likely, complementing (not replacing) L_flicker_mc.

---

## 6. Visibility-aware edge stability (edge boiling control)

Goal: stabilize depth edges only where motion-compensated correspondence is valid.

Define edge mask:
m_edge = 1 where gY_t > τ_edge, else 0

Warp both neighbors into frame t, then compute gradients:
- `D_prev_to_t(x,t), valid_prev_to_t(x,t) = warp_depth_to_target(D_final_{t-1}, T_{t-1→t}, K)`
- `D_next_to_t(x,t), valid_next_to_t(x,t) = warp_depth_to_target(D_final_{t+1}, T_{t+1→t}, K)`
- `ρ_prev_to_t(x,t) = 1 / (D_prev_to_t(x,t) + eps)`
- `ρ_next_to_t(x,t) = 1 / (D_next_to_t(x,t) + eps)`
- `gρ_prev_to_t = |grad(ρ_prev_to_t)|` (compute gradient after warp)
- `gρ_next_to_t = |grad(ρ_next_to_t)|` (compute gradient after warp)

Directional edge errors:
- `e_edge_prev = |gρ_final_t − gρ_prev_to_t|`
- `e_edge_next = |gρ_final_t − gρ_next_to_t|`
- `e_edge_prev_eff = where(valid_prev_to_t==1, e_edge_prev, +inf)`
- `e_edge_next_eff = where(valid_next_to_t==1, e_edge_next, +inf)`
- `e_edge_bi = min(e_edge_prev_eff, e_edge_next_eff)`
- `v_edge_bi = 1[e_edge_bi < +inf]`

Edge weight:
w_edge = m_edge
       · exp(−r_geo / τ_warp)
       · w_dyn_gate
       · clamp(1 − β · b̂_covis, 0, 1)

Edge stability loss:
L_edge_static = mean( w_edge · v_edge_bi · e_edge_bi )

Suggested start:
- τ_edge = 0.05
- τ_warp, β as in L_flicker_mc

---

## 7. Long-video consistency (high-fidelity offline restoration)

### 7.1 Overlapping bidirectional window inference
Process long videos with overlapping windows (not strict causal streaming):
- chunking is part of model semantics, not just throughput
- every exported frame should be center-supported by both past and future context
- blend overlap predictions with deterministic weights (linear or raised-cosine) for zero seams
- default runtime posture:
  - `window_overlap > 0` (recommended 20-30% of window size)
  - forward state carry enabled per trajectory
  - backward state initialized per window end (zeros or learned query)
  - optional soft decay and scene-cut handling remain available for robustness

---

## 8. Training plan (staged)

Curriculum Schedule (Hard-Coded Safety):
- Warmup (epoch index 0-4; checkpoints 1-5): `L_gt + L_anchor_total` only.
  Goal: force the VideoMamba refiner to learn an identity mapping first. It must prove it can reproduce stable input depth before learning aggressive temporal correction.
- Stability (epoch index 5-9; checkpoints 6-10): add `L_flicker_mc + L_temp`.
  Goal: learn hidden-state temporal smoothing with motion-compensated consistency, while reducing direct GT pressure.
- Refinement (epoch index 10+): add `L_smooth + L_drift + L_edge_static + L_dyn_spatial`.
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
  - forward state `S_fwd = 0` (zeros) at trajectory start
  - backward state `S_bwd_init = 0` (or learned query) at each window end
- Chunking: iterate with overlap (for example `T = 96`, `overlap = 24`).
- Forward State Edge Case: detach carried forward state at each new window loop (`S_fwd = S_fwd.detach()`) to bound graph growth.
  - Correct: detach after optimizer.step() / zero_grad() of current window, before next window forward pass.
  - Incorrect: detaching inside the model forward path (breaks gradients within current window).
- Forward Pass:
  - `output, new_state_fwd = model(window_input, state_fwd=S_fwd, state_bwd_init=S_bwd_init)`
  - compute main loss on full window and optionally upweight center-valid region
- Backward Pass:
  - loss.backward()
  - optimizer.step()
  - optimizer.zero_grad()
- State Detachment (CRITICAL):
  - `S_fwd = new_state_fwd.detach()`
  - this preserves long-range forward context without unbounded graph growth.

Hyperparameters:
- State Decay: β = 0.05 every R = 256 frames.
- Keyframe Anchoring: K = 120 frames.
- Dropout: randomly zero state (p = 0.1) to force robust recovery.
- Gradient Clipping: clip gradients on SSM parameters (tighter than convs) to prevent exploding states.

Stage 2: long-sequence stability + in-the-wild adaptation
Intent: learn long-run stability and then harden the model to realistic pose-estimation error.
Dataset: TartanAir v2 long sequences with GT depth, intrinsics, and poses.

Stage 2a (geometry-teacher long clips):
- use much longer sequences (hundreds–thousands of frames)
- true r_warp is computed from poses + intrinsics (teacher source)
- increase λ_flicker/λ_edge_static/λ_drift relative to λ_gt
- keep motion-compensated L_temp + L_flicker_mc enabled with m_covis weighting

Stage 2b (predicted-pose adaptation, frozen MambaPose):
- freeze MambaPose from ConfidenceNet Phase 6c
- replace temporal disagreement source with r_warp_hat derived from predicted T̂_{t-1→t}
- feed T̂_{t-1→t} into the Geometry Correction Gate (Section 4.6)
- optionally mix teacher/fallback branches per batch to avoid overfitting to either perfect or noisy geometry

Precompute per frame:
- Depth Pro ρ_pro
- confidence predictions ĉ_depth, ĉ_covis_prev, ĉ_covis_next, b̂_covis, ê_u, c_covis_sharp_bi (via ConfidenceNet)
- pose prediction T̂_{t-1→t} (MambaPose)
- SSM-derived inputs f_flicker, c_final, and m_dyn (computed from Depth Pro diffs + confidence outputs)
- motion-compensated multi-view anchor target `ρ_target_mv`
- temporal disagreement input: true r_warp (teacher) and/or r_warp_hat (predicted pose branch)
- m_covis_{t-1→t} masks, M_prev/M_next maps, and any warp inputs needed for r_warp/r_warp_hat/L_temp/L_flicker_mc

L_temp + L_flicker_mc enforce motion-compensated temporal consistency; L_dyn_spatial covers dynamic regions where warp consistency is weak.
f_flicker is a derived soft cue (not a ConfidenceNet head output) and is always combined with soft anchoring and temporal geometry terms.

Stage 3: qualitative evaluation (no training)
Intent: visually verify stability/generalization on held-out simulated sequences.

Stage 2 losses (poses available):
- L_gt = mean( m_gt · |ρ_final − ρ_gt| )
- L_flicker_mc as in Stage 1
- L_temp (motion-compensated) as in Stage 1
- L_anchor_frame = mean(m_gt * stopgrad(ĉ_depth) * |ρ_final − ρ_pro|)
- L_anchor_mv = mean(m_gt * stopgrad(ĉ_depth * covis_bi) * |ρ_final − ρ_target_mv|)
- L_anchor_total = L_anchor_frame + λ_mv * L_anchor_mv
- L_edge_static (visibility-aware edges) as in Section 6
- L_drift (trusted mean stability)
- L_dyn_spatial (dynamic-region spatial fallback) as in Section 5.9

Total Stage 2 loss:
L_stage2 = λ_gt L_gt
        + λ_flicker L_flicker_mc
        + λ_temp L_temp
        + λ_anchor L_anchor_total
        + λ_edge_static L_edge_static
        + λ_drift L_drift
        + λ_dyn_spatial L_dyn_spatial

Goal:
- stability over minutes with motion-compensated correction (but lower weight on per-frame L_gt)
- reduce flicker and edge boil in covisible regions
- limit long-run drift and over-corrections
- maintain robustness when r_temporal is sourced from predicted poses instead of perfect geometry

---

## 9. Runtime inference (high-fidelity offline restoration)

Per frame:
- RGB_t
- Depth Pro output ρ_pro_t
- confidence predictions ĉ_depth_t, ĉ_covis_prev_t, ĉ_covis_next_t, b̂_covis_t, ê_u_t, c_covis_sharp_bi_t
- predicted pose T̂_{t-1→t} from MambaPose (only when external poses are unavailable)
- derived inputs f_flicker_t, c_final_t, and m_dyn_t
- temporal disagreement input r_temporal_t:
  - true r_warp_t when poses+K are available (default and preferred)
  - otherwise r_warp_hat_t computed with T̂_{t-1→t}

Loop:
- process with overlapping windows and bidirectional passes (no per-frame Python loops in hot path)
- fuse overlap outputs with deterministic blending weights

### 9.1 Formal weighted overlap blending (required)
For window length `W` and overlap `O`, use stride `S = W - O`.

Example schedules:
- aggressive seam suppression: `[0:100], [50:150], [100:200], ...` (`O = 50`)
- production default: `W = 100`, `O = 20-30` for lower overhead and still smooth seams

Per-window weighted accumulation:
1) Predict depth for each window `k`: `D_k[t]`
2) Compute deterministic blending weight `w_k[t]`:
   - linear ramp at window boundaries (or raised-cosine)
   - center frames have near-1 weight, overlap edges taper to 0
3) Accumulate:
   - `D_acc[t] += w_k[t] * D_k[t]`
   - `W_acc[t] += w_k[t]`
4) Normalize:
   - `D_out[t] = D_acc[t] / (W_acc[t] + eps)`

Recommended default linear ramp:
- for global frame index `t` in window `[s_k, s_k + W)`:
  - `left = clamp((t - s_k) / max(O, 1), 0, 1)`
  - `right = clamp((s_k + W - 1 - t) / max(O, 1), 0, 1)`
  - `w_k[t] = min(left, right)` in overlap zones; `1` in the center-valid interior

Compute tradeoff:
- overlap introduces extra windows; with `O/W ≈ 0.2-0.3`, overhead is typically about `20-40%`
- larger overlaps (for example 50%) further suppress seams but increase compute materially.

State hygiene:
- forward carry (between adjacent windows of same trajectory):
  `ssm_state_fwd ← (1−β)·ssm_state_fwd` (optional soft decay)
  β ~ 0.05, R ~ 256–512
- backward initialization:
  - `ssm_state_bwd_init = 0` (default) or learned query
  - treat each window end as soft reset for backward stream; overlap mitigates boundary effects

Hard reset policy (enabled only when needed):
- always reset at sequence boundaries
- allow forward-carry resets on detected scene cut/discontinuity/manual override
- optional safety reset by interval for unstable deployments
  - optional runtime scene-cut detectors:
    - `scene_cut_rho_threshold`: reset when mean |Δρ_pro| between consecutive frames exceeds threshold
    - `scene_cut_luma_threshold`: reset when mean |ΔY| exceeds threshold

---

## 10. VideoMamba state plumbing plan (implementation)

Goal:
- Bi-Mamba forward path carries conv + SSM state across windows within one trajectory
- Bi-Mamba backward path is initialized per window end (zeros or learned query)
- overlapping-window inference matches full-sequence bidirectional inference in center-valid regions

Steps:
0) Class hierarchy (wrapper strategy):
   - do not modify the internal VideoMamba CUDA/SSM implementation
   - create a new `BiVideoMambaBlock` class that wraps two distinct `VideoMamba` instances (`mamba_fwd`, `mamba_bwd`)
   - wrapper owns time-reversal, per-direction state wiring, and gated fusion; inner VideoMamba blocks own SSM math only
1) pass explicit `state_fwd=(conv_state_fwd, ssm_state_fwd)` through forward wrapper blocks
2) ensure state shape matches token batching:
   - if using (B*N_patches, T, C) tokens, state is per token stream
3) backward branch:
   - reverse tokens over time
   - initialize `state_bwd_init` per window end
   - unreverse outputs before fusion
4) detach forward carry at window boundaries during training; hard reset at trajectory boundaries
5) consistency test:
   - run a sequence in one shot
   - run same sequence as overlapping windows with blending
   - compare center-valid frames: outputs match within tolerance
   - script: `scripts/refiner_ssm/check_ssm_streaming_determinism.py`
Notes:
- Ensure conv_state is cached/restored alongside ssm_state for forward carry; missing conv_state causes boundary glitches.
- On trajectory start, initialize forward state to zeros explicitly; do not pass None.
- On each window end, initialize backward state explicitly (zeros default) for reproducible behavior.

---

## 11. Evaluation (VR-first)

Baselines:
- raw Depth Pro
- EMA / temporal median on ρ_pro

Metrics:
- MAE in ρ-space (masked)
- motion-compensated temporal stability (`temporal_stability_mc`)
- drift metric: variance of μ_t over long sequences
- edge boiling metric: mean(|gρ_final_t − gρ_final_{t-1}|) on stable edges

Qualitative evaluation:
- per-frame error curves (Depth Pro vs refined vs EMA) to visualize stability and corrections over time
- aggregate/plot per-sequence curves + dataset summary for regression tracking

Downstream VR proxy:
- warp artifact proxy: hole area, disocclusion artifacts
- visual checks: thin structures, disocclusions, speculars, screens

Confidence alignment:
- verify high ĉ_depth / covis_bi regions get small |Δρ|
- verify high c_final regions stay close to Depth Pro on average, but can move when temporal evidence is strong

## 12. Future extensions (only if needed)
- Learned boundary fusion weights instead of fixed linear/cosine blending
- Bidirectional confidence-adaptive fusion (weight forward/backward streams using c_final + b̂_covis)
- Cut/discontinuity detection to trigger automatic state resets
- Flicker-biased residual boost: d_log_ρ_low_t = d_log_ρ_low_t · (1 + κ · f_flicker_low_t), κ ~ 0.3-0.5

---

## TODO checklist

Data
- [ ] Precompute Depth Pro outputs (ρ_pro)
- [ ] Precompute motion-compensated anchor target ρ_target_mv (warped multi-view median)
- [ ] Precompute confidence predictions (ĉ_depth, ĉ_covis_prev, ĉ_covis_next, b̂_covis, ê_u, c_covis_sharp_bi)
- [ ] Compute SSM-derived inputs (r_temporal, q_pose, f_flicker, c_final, m_dyn) from Depth Pro + confidence outputs
- [ ] Produce temporal disagreement input (`r_temporal`):
  - [ ] true r_warp branch (geometry; required for training/eval)
  - [ ] MambaPose + r_warp_hat branch (inference fallback from predicted T̂)
- [ ] Compute m_gt and m_covis masks
- [ ] Precompute M_prev maps (u_prev, v_prev, vflag)
- [ ] Precompute M_next maps (u_next, v_next, vflag_next)

Model
- [ ] Feature builder X_low_t (10ch pack, includes q_pose + m_dyn)
- [ ] Add log-inverse ρ input normalization (ρ_in = (log(ρ_pro+ε) - μ_train)/σ_train; keep supervision in raw ρ)
- [ ] Spatial encoder
- [ ] Patchify + bidirectional VideoMamba core (Bi-Mamba with gated forward/backward fusion)
- [ ] Residual head with multiplicative d_log_rho parameterization and log-space clamp
- [ ] Learned convex upsampling (RAFT-style)
- [x] Geometry correction gate with pose conditioning token (Section 4.6)

Losses
- [ ] L_gt (ρ-space)
- [ ] motion-compensated L_flicker_mc (future-aware: min error from M_prev and M_next warps)
- [ ] motion-compensated L_temp (GT warp + covisibility)
- [ ] split anchors: L_anchor_frame (target ρ_pro) + L_anchor_mv (target ρ_target_mv)
- [ ] low-frequency drift loss L_drift
- [ ] edge-aware residual smoothness L_smooth
- [ ] dynamic-region fallback smoothness L_dyn_spatial
- [ ] no-new-edges loss L_edge_align
- [ ] stable-edge loss L_edge_static (long-sequence critical)

Training
- [ ] Stage 1 supervised (overlapping bidirectional windows with forward carry + backward per-window init)
- [x] Stage 2 long-sequence stability + predicted-pose adaptation (TartanAir v2; mixed teacher/fallback branch with optional frozen pose checkpoint)
- [ ] Add state dropout during training to harden state recovery

Runtime
- [ ] overlapping sliding-window inference + weighted overlap blending (offline restoration path)
- [ ] forward carry + backward per-window initialization state policy
- [x] periodic state decay + interval-based resets (forward carry only)

Evaluation
- [x] motion-compensated temporal stability metric + baseline comparisons (Depth Pro, EMA)
- [x] per-frame Depth Pro vs refined quality curves (and EMA)
- [x] curves plotting + dataset summary (regression tracking)
- [ ] qualitative stability review on held-out simulated sequences
- [ ] Resolution & Upsampler Verification: plot d_log_ρ_low alongside d_log_ρ_up; d_log_ρ_up should track RGB edges sharply; if blurry, keep stride at 4 and re-check

Engineering
- [ ] VideoMamba Bi-Mamba state plumbing (forward carry + backward per-window init)
- [ ] one-shot vs overlapping-window center-region consistency test
- [ ] train-time pose-noise injection path (SE(3) jitter targeting ~0.5-1.0px reprojection noise)
- [ ] Cap ê_u input (e.g., 10 px) before scaling to avoid outlier skew
