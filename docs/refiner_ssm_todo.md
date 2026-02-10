# refiner_ssm_todo.md — Depth Pro → Video Metric Depth (Stateful VideoMamba Refiner, Supervised Simulated)

A residual, motion-aware, metric-preserving temporal refiner for VR video depth.

Core approach:
- Depth Pro provides strong per-frame metric depth.
- We refine temporally to reduce flicker and correct errors, while keeping a do-no-harm posture via confidence-weighted soft anchoring in the loss.
- Supervised training uses TartanAir v2 GT depth with motion-compensated temporal losses.
- Long-video consistency uses streaming state carry + scene-cut/state-interval hygiene (decay + optional resets).

We use VideoMamba as the temporal SSM backbone, and modify it to support true streaming by carrying SSM + conv state across frames.

---

## 0. Goals and constraints

Goals:
1) Reduce flicker without ghosting.
2) Correct errors where temporal evidence supports it.
3) Preserve metric scale and avoid low-frequency drift (breathing).
4) Streaming inference on long videos with continuous state carry (frame-by-frame or fixed chunk sizes), no overlap or automatic mid-sequence hard resets in the core path.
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
- gΔρ_t = |∇Δρ_up_t| (residual edge magnitude)

Confidence (from confidence_todo_updated.md):
- ĉ_depth(x,t): Depth Pro accuracy confidence at pixel x,t
- ĉ_covis(x,t): covisibility confidence (warpable, not occluded/out-of-FOV)
- b̂_covis(x,t): occlusion boundary probability (geometric edge prior)
- ê_u(x,t): expected reprojection error in pixels (geometry reliability)
- T̂_{t-1→t}: predicted relative camera pose (MambaPose, used when external poses are unavailable)
- T_raw_{t-1→t}: pose source used before scale alignment (external pose or T̂)
- T_aligned_{t-1→t}: pose after translation-scale alignment to Depth Pro geometry
- r_warp_hat(x,t): reprojection disagreement from warping with T̂_{t-1→t}
- f_flicker(x,t): flicker likelihood proxy from Depth Pro temporal diffs
- c_covis_sharp(x,t) = clamp( ĉ_covis − β · b̂_covis, 0, 1 ): sharpened covisibility mask
- c_final(x,t) = ĉ_depth · c_covis_sharp: final confidence for soft anchoring/reliability weighting
- r_geo(x,t): robust geometric disagreement used for temporal weighting (camera-motion reliability term)
- m_dyn(x,t): dynamic-object probability mask (high disagreement + high depth confidence)

Masks:
- m_gt(x,t): valid GT depth mask (1 if GT depth is valid)
- m_covis_{t-1→t}(x): covisible mask for warping/temporal consistency (1 if visible in t-1)
- M_prev(x,t) = (u_prev, v_prev, vflag): dense prev-frame correspondence map
- m_static_high_conf(x,t): high-confidence static support mask for pose-scale alignment
- vflag: validity flag in M_prev (1 if in-FOV and non-occluded, 0 otherwise)

Refiner output:
- Δρ_low(x,t): low-res residual
- Δρ_up(x,t): learned-upsampled residual (full-res)
- ρ_final = ρ_pro + Δρ_up  (no hard confidence gate in forward pass)
- D_final = 1/(ρ_final+ε)

---

## 2. Data and precomputation

### 2.1 Supervised dataset: TartanAir v2
Per frame:
- RGB_t (image/)
- D_gt_t (depth/)
- intrinsics K, baseline B (fixed virtual constant)
- poses (required for m_covis)

Precompute:
- ρ_pro_t (Depth Pro)
- confidence predictions ĉ_depth_t, ĉ_covis_t, b̂_covis_t, ê_u_t, c_covis_sharp_t (from ConfidenceNet, typically under `pred/`)
- derived SSM inputs:
  - r_temporal_t:
    - build from aligned pose `T_aligned_{t-1→t}` (Section 4.1b), regardless of pose source
    - training/eval teacher branch: start from poses+intrinsics as `T_raw`, align -> `T_aligned`, then compute `r_temporal`
    - inference fallback: start from MambaPose `T̂_{t-1→t}` as `T_raw`, align -> `T_aligned`, then compute `r_temporal`
  - f_flicker_t from temporal Depth Pro diffs gated by c_covis_sharp (computed by SSM data/precompute)
  - c_final_t = ĉ_depth_t * c_covis_sharp_t (computed by SSM runtime/model)
  - m_dyn_t from robust disagreement + confidence cues (computed by SSM data/precompute)
- m_gt_t: valid GT depth mask (1 where GT depth is valid, 0 otherwise)
- m_covis_{t-1→t} masks
- M_prev_t maps (u_prev, v_prev, vflag)

Scripts:
- scripts/confidence/precompute_dataset_depthpro.py (Depth Pro)
- scripts/confidence/precompute_dataset_geometry.py (M_prev + m_covis)
- scripts/confidence/precompute_dataset_confidence_labels.py (confidence training labels under `labels/`)
- scripts/confidence/precompute_confidence_predictions_splits.py (ConfidenceNet predictions for SSM under `pred/`)
- scripts/refiner_ssm/precompute_ssm_corpus.py (required precompute of SSM-derived inputs like f_flicker/r_warp)
Recommended precompute order (must be consistent with manifest contracts):
1) `scripts/confidence/build_confidence_manifest.py`
2) `scripts/confidence/precompute_confidence_predictions_splits.py`
3) `scripts/refiner_ssm/build_joint_ssm_manifest.py`
4) `scripts/refiner_ssm/precompute_ssm_corpus.py`
Mode note:
- this pipeline assumes offline precomputed confidence predictions (ConfidenceNet uses t-1/t/t+1 context)
- SSM refinement itself is streaming with continuous causal state carry once inputs are prepared
- Calibration is offline-only: SSM does not apply runtime confidence/e_u calibration and consumes `confidence/pred/` artifacts as-is.

---

## 3. Data loader design (stream-safe)

True streaming (Stage 1; required)
- iterate trajectories in order (per-sequence streaming)
- process frame-by-frame or in fixed chunk sizes for throughput; carry state across boundaries without overlap or mid-sequence reset
- maintain per-trajectory state dict:
  state[trajectory_id] = ssm_state
- detach state only at trajectory boundaries or TBPTT boundaries (do not hard-reset on chunk boundaries)
- reset state on trajectory boundary
- optional hard reset triggers inside a trajectory: scene cut/discontinuity/manual override (not default)
- load M_prev and m_covis_prev for every frame; these are required for L_flicker_mc and L_edge_static
- use r_warp_low_t for flicker/edge weighting in training
- implementation: `SSMStreamingDataset` + `scripts/refiner_ssm/train_ssm_refiner_streaming.py` (auto-sized windows)
- auto window sizing: probe GPU memory and pick the largest window that fits (caps at sequence length)

Key requirement:
- never mix state across unrelated sequences.

---

## 4. Model architecture (residual inverse depth + temporal VideoMamba)

High-level:
- build low-res per-frame input X_low_t
- spatial encoder -> features F_t
- temporal VideoMamba core integrates over time with streaming state
- residual head predicts Δρ_low_t
- learned convex upsampling produces Δρ_up_t
- output ρ_final_t = ρ_pro_t + Δρ_up_t

### 4.1 Low-res input pack (9ch) & Stride Strategy

Stride Strategy:
- Default: Stride 4 (input 640x640 → feature map 160x160).
- Rationale: stride 4 preserves thin structures and improves edge alignment.
- Fallback: if memory/throughput is constrained, increase stride to 8 (feature map 80x80) and re-check thin-structure recall.
  - If OOM at stride 4, prefer AMP for stored state or gradient checkpointing on the Mamba block before reducing stride.

Input Features:
X_low_t = concat[
  ρ_in_low_t,
  ĉ_depth_low_t (avg-pooled),
  ĉ_covis_low_t (min-pooled),
  ê_u_low_t,
  r_temporal_low_t,
  m_dyn_low_t,
  Y_low_t,
  gY_low_t,
  f_flicker_low_t
]  -> (B,9,H_low,W_low)

Definitions:
- ρ_in_low_t: normalized model input derived from ρ_pro_low_t (feature scaling only)
  - ρ_in_low_t = tanh(ρ_pro_low_t / 2.0)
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
    - `r_temporal_low_t = r_warp_aligned_low_t = |ρ_pro_low_t − W_{t-1→t}(ρ_pro_low_{t-1}; T_aligned_{t-1→t})|`
  - keep any unaligned `r_warp`/`r_warp_hat` artifacts only for diagnostics or teacher-only comparisons; they are not the SSM temporal input channel.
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
                    `· 1[c_covis_sharp_low > τ_covis]`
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

### 4.3 Temporal core: VideoMamba over time
Recommendation: patchify spatially, then apply Mamba along T per patch token.
Note: state size scales with N_patches × C, so prefer larger patches (e.g., 16×16 or 32×32) to keep memory bounded.

Pipeline:
1) Patchify F_t into tokens:
   tokens_t: (B, N_patches, C_feat)
2) Stack over time:
   tokens: (B, T, N_patches, C_feat)
3) Reshape:
   (B*N_patches, T, C_feat)
4) Run temporal Mamba with state carry across frames/chunks:
   (y_tokens, state_out) = VideoMamba(tokens, state=(conv_state, ssm_state), return_state=True)
5) Reshape back to per-frame feature maps.

### 4.4 Residual head and safety clamp
Per frame:
- Δρ_low_t = Head(F_temporal_t) -> (B,1,H_low,W_low)

Clamp to prevent catastrophic corrections:
- Δρ_low_t = tanh(Δρ_low_t / s) * s
Choose s based on expected max correction in ρ-space.

### 4.5 Learned convex upsampling (RAFT-style)
Goal: recover full-res Δρ_up without texture-copy artifacts from fixed guided filters.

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
- Output 1: Δρ_low_t (1 x H_low x W_low) — coarse residual
- Output 2: upsample_mask_t ((s*s*9) x H_low x W_low), where s = 4 (for Stride 4)
  - Each low-res cell predicts an s x s grid of 3x3 mixing weights (16 high-res pixels per low-res cell)
  - Channel count is 16*9 = 144
  - Ensure the mask head includes a hidden layer (e.g., 256ch) before projecting to the mask space
  - Feed `HF_low_t` (and `b̂_covis_low_t` when enabled) into the mask predictor so edge priors influence mask logits
  - Use max pooling for all high-frequency/full-res guidance downsampling paths so thin 1-2px structures survive at 160x160

Convex combination (differentiable op):
- Softmax the 9 weights for each high-res pixel so they sum to 1
- Unfold Δρ_low_t into 3x3 neighborhoods
- For each high-res pixel p, take the weighted sum of its 3x3 low-res neighbors
- Δρ_up_t[p] = sum_i (weights_i * neighbor_i)

Notes:
- Guarantees local-range outputs (no extreme hallucinations).
- Sharp edges are possible by concentrating weight on a single neighbor.
- Use `unfold` or a small custom CUDA kernel; unfold is fast enough for inference.
- If thin structures (fences/wires) disappear after increasing stride, revert to stride 4 and re-check Δρ_up edge recall.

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
        + λ_anchor L_anchor
        + λ_drift L_drift
        + λ_smooth L_smooth
        + λ_dyn_spatial L_dyn_spatial
        + λ_edge_align L_edge_align
        + λ_edge_static L_edge_static

Curriculum schedule (loss staging):
- Epoch 0–4: L_gt + L_anchor only (stabilize residual scale without hard gating).
- Epoch 5–9: add L_flicker_mc + L_temp (introduce temporal stability).
- Epoch 10+: add L_smooth + L_drift + L_dyn_spatial (gentle regularization + dynamic fallback).

### 5.1 Ground truth accuracy
L_gt = mean( m_gt · |ρ_final − ρ_gt| )

### 5.2 Motion-compensated flicker loss (primary stability)
Use dense prev-frame correspondence M_prev(x,t) = (u_prev, v_prev, vflag) computed from GT geometry.
Sample ρ_final_{t-1} at (u_prev, v_prev) with bilinear sampling:
ρ_prev_warp(x,t) = sample(ρ_final_{t-1}, u_prev, v_prev)

Separate geometric disagreement from dynamic motion:
- r_geo = min(r_warp, r_cap), with r_cap as a robust percentile cap (e.g., p95)
- m_dyn = stopgrad(
    clamp(
      sigmoid(k_dyn · (r_warp_norm − τ_dyn)) · ĉ_depth · c_covis_sharp,
      0, 1
    )
  )
  where r_warp_norm is percentile-normalized per sequence/window.
- w_dyn_gate = clamp(1 − m_dyn + η_dyn, η_dyn, 1)

Define visibility-aware weights:
w_flicker = vflag
         · exp(−r_geo / τ_warp)
         · w_dyn_gate
         · clamp(1 − β · b̂_covis, 0, 1)
         · clamp(1 − ê_u_norm, 0, 1)
         · clamp(1 + γ · f_flicker_t, 1, w_max)

Suggested: τ_warp ≈ 0.02 in ρ-space, β ≈ 0.5, γ ≈ 0.5, w_max ≈ 2, η_dyn ≈ 0.1.
Notes:
- vflag enforces in-FOV and non-occluded correspondences.
- r_geo keeps camera-motion weighting robust without letting extreme outliers dominate.
- m_dyn captures moving-object pixels so they are not misinterpreted as pure geometry failure.
- w_dyn_gate avoids fully disabling temporal supervision on dynamic pixels.
- b̂_covis guards occlusion boundaries.
- ê_u_norm is ê_u normalized to [0,1] using u_scale.

Flicker loss:
L_flicker_mc = mean( w_flicker · |ρ_final_t − ρ_prev_warp| )

### 5.3 Motion-compensated temporal correctness (GT residual match)
Avoid naive per-pixel temporal diffs; match temporal residuals to GT.

Warp operator using GT geometry:
- ρ_prev_warp = W_{t-1→t}(ρ_final_{t-1})
- ρ_gt_prev_warp = W_{t-1→t}(ρ_gt_{t-1})

Define weights:
w_temp = m_covis

Temporal loss (match GT temporal behavior; requires poses/intrinsics already used for warps):
L_temp = mean( w_temp · |(ρ_final_t − ρ_prev_warp) − (ρ_gt_t − ρ_gt_prev_warp)| )

### 5.4 Confidence-weighted teacher anchor (do no harm)
Preserve Depth Pro where it is likely correct.

Let w_anchor = stopgrad(c_final_full).

Soft anchor (no forward hard gate):
- L_anchor = mean( m_gt · w_anchor · |ρ_final − ρ_pro| )

Why this fixes high-confidence jitter:
- high c_final still penalizes unnecessary corrections
- but temporal losses can overcome the anchor when frame-to-frame jitter is harmful
- this lets static surfaces smooth over time without being mathematically locked by the forward equation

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

Goal: stabilize depth edges only where the previous-frame correspondence is valid.

Define edge mask:
m_edge = 1 where gY_t > τ_edge, else 0

Sample previous-frame depth edges using M_prev:
gρ_prev_warp(x,t) = sample(gρ_final_{t-1}, u_prev, v_prev)

Edge weight:
w_edge = vflag
       · m_edge
       · exp(−r_geo / τ_warp)
       · w_dyn_gate
       · clamp(1 − β · b̂_covis, 0, 1)

Edge stability loss:
L_edge_static = mean( w_edge · |gρ_final_t − gρ_prev_warp| )

Suggested start:
- τ_edge = 0.05
- τ_warp, β as in L_flicker_mc

---

## 7. Long-video consistency (VDA-like behavior, low scope)

### 7.1 Streaming inference with state carry (inference)
Process long videos by carrying state frame-by-frame or in fixed chunk sizes for throughput:
- state is continuous across the full sequence by default (no overlap or automatic hard reset in the core path)
- chunking is a throughput detail only; it must not change state semantics
- default runtime posture:
  - `state_reset_interval = 0`
  - rely on soft decay + optional scene-cut detection for drift control

---

## 8. Training plan (staged)

Curriculum Schedule (Hard-Coded Safety):
- Warmup (epoch index 0-4; checkpoints 1-5): `L_gt + L_anchor` only.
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

Stage 1: Supervised streaming training (TBPTT)
Intent: teach true streaming behavior on clean GT data using truncated backpropagation through time.
Dataset assumption: TartanAir v2 only, with valid intrinsics + poses for every sequence (no proxy fallback in training).

The TBPTT Loop:
- Data Loading: load a long trajectory (e.g., 200 frames).
- Initialization: initialize SSM state S = 0 (zeros) at frame 0.
- Chunking: iterate through the trajectory in chunks of T frames (e.g., T = 32 or T = 64).
- Dead State Edge Case: detach the carried state at the start of each new chunk loop (state = state.detach()).
  - Correct: detach before the next chunk forward pass so gradients still flow within the current chunk.
  - Incorrect: detaching inside the model forward pass (breaks backprop for the current chunk).
  - Timing: detach after optimizer.step() / zero_grad() for the current chunk.
- Forward Pass:
  - output, new_state = model(chunk_input, old_state)
  - loss = criterion(output, gt)
- Backward Pass:
  - loss.backward()
  - optimizer.step()
  - optimizer.zero_grad()
- State Detachment (CRITICAL):
  - old_state = new_state.detach()
  - this prevents the gradient graph from growing infinitely while preserving video context.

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
- confidence predictions ĉ_depth, ĉ_covis, b̂_covis, ê_u, c_covis_sharp (via ConfidenceNet)
- pose prediction T̂_{t-1→t} (MambaPose)
- SSM-derived inputs f_flicker, c_final, and m_dyn (computed from Depth Pro diffs + confidence outputs)
- temporal disagreement input: true r_warp (teacher) and/or r_warp_hat (predicted pose branch)
- m_covis_{t-1→t} masks, M_prev maps, and any warp inputs needed for r_warp/r_warp_hat/L_temp/L_flicker_mc

L_temp + L_flicker_mc enforce motion-compensated temporal consistency; L_dyn_spatial covers dynamic regions where warp consistency is weak.
f_flicker is a derived soft cue (not a ConfidenceNet head output) and is always combined with soft anchoring and temporal geometry terms.

Stage 3: qualitative evaluation (no training)
Intent: visually verify stability/generalization on held-out simulated sequences.

Stage 2 losses (poses available):
- L_gt = mean( m_gt · |ρ_final − ρ_gt| )
- L_flicker_mc as in Stage 1
- L_temp (motion-compensated) as in Stage 1
- L_anchor = mean( stopgrad(c_final) · |ρ_final − ρ_pro| )
- L_edge_static (visibility-aware edges) as in Section 6
- L_drift (trusted mean stability)
- L_dyn_spatial (dynamic-region spatial fallback) as in Section 5.9

Total Stage 2 loss:
L_stage2 = λ_gt L_gt
        + λ_flicker L_flicker_mc
        + λ_temp L_temp
        + λ_anchor L_anchor
        + λ_edge_static L_edge_static
        + λ_drift L_drift
        + λ_dyn_spatial L_dyn_spatial

Goal:
- stability over minutes with motion-compensated correction (but lower weight on per-frame L_gt)
- reduce flicker and edge boil in covisible regions
- limit long-run drift and over-corrections
- maintain robustness when r_temporal is sourced from predicted poses instead of perfect geometry

---

## 9. Runtime inference (streaming)

Per frame:
- RGB_t
- Depth Pro output ρ_pro_t
- confidence predictions ĉ_depth_t, ĉ_covis_t, b̂_covis_t, ê_u_t, c_covis_sharp_t
- predicted pose T̂_{t-1→t} from MambaPose (only when external poses are unavailable)
- derived inputs f_flicker_t, c_final_t, and m_dyn_t
- temporal disagreement input r_temporal_t:
  - true r_warp_t when poses+K are available (default and preferred)
  - otherwise r_warp_hat_t computed with T̂_{t-1→t}

Loop:
- process in fixed chunk sizes with continuous state carry (no per-frame Python loops)

State hygiene:
- periodic soft state decay every R frames:
  ssm_state ← (1−β)·ssm_state
  β ~ 0.05, R ~ 256–512

Hard reset policy (enabled only when needed):
- always reset at sequence boundaries
- allow resets on detected scene cut/discontinuity/manual override
- optional safety reset by interval for unstable deployments
  - optional runtime scene-cut detectors:
    - `scene_cut_rho_threshold`: reset when mean |Δρ_pro| between consecutive frames exceeds threshold
    - `scene_cut_luma_threshold`: reset when mean |ΔY| exceeds threshold

---

## 10. VideoMamba state plumbing plan (implementation)

Goal:
- VideoMamba.forward(x, state=(conv_state, ssm_state), return_state=True) carries conv + SSM state
- streaming inference (chunked) matches full-sequence inference

Steps:
1) pass explicit state=(conv_state, ssm_state) through wrapper blocks
2) ensure state shape matches token batching:
   - if using (B*N_patches, T, C) tokens, state is per token stream
3) detach state at trajectory boundaries during training; if memory forces chunking, use the Future extensions plan
4) determinism test:
   - run a sequence in one shot
   - run same sequence streamed with chunked state carry
   - outputs match within tolerance
   - script: `scripts/refiner_ssm/check_ssm_streaming_determinism.py`
Notes:
- Ensure conv_state is cached and restored alongside ssm_state; missing conv_state causes chunk-boundary glitches.
- On the first chunk of a stream, explicitly initialize the state to zeros; do not pass None.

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
- verify high ĉ_depth / ĉ_covis regions get small |Δρ|
- verify high c_final regions stay close to Depth Pro on average, but can move when temporal evidence is strong

## 12. Future extensions (only if needed)
- Overlap blending + L_overlap to suppress chunk boundary artifacts when chunked training is used
- Chunk boundary error metric for overlap-based training runs
- Cut/discontinuity detection to trigger automatic state resets
- Flicker-biased residual boost: Δρ_low_t = Δρ_low_t · (1 + κ · f_flicker_low_t), κ ~ 0.3-0.5

---

## TODO checklist

Data
- [ ] Precompute Depth Pro outputs (ρ_pro)
- [ ] Precompute confidence predictions (ĉ_depth, ĉ_covis, b̂_covis, ê_u, c_covis_sharp)
- [ ] Compute SSM-derived inputs (f_flicker, c_final, m_dyn) from Depth Pro + confidence outputs
- [ ] Produce temporal disagreement input (`r_temporal`):
  - [ ] true r_warp branch (geometry; required for training/eval)
  - [ ] MambaPose + r_warp_hat branch (inference fallback from predicted T̂)
- [ ] Compute m_gt and m_covis masks
- [ ] Precompute M_prev maps (u_prev, v_prev, vflag)

Model
- [ ] Feature builder X_low_t (9ch pack, includes m_dyn)
- [ ] Add ρ input normalization (ρ_in = tanh(ρ_pro / 2.0); keep supervision in raw ρ)
- [ ] Spatial encoder
- [ ] Patchify + temporal VideoMamba core (stateful)
- [ ] Residual head with clamp
- [ ] Learned convex upsampling (RAFT-style)
- [x] Geometry correction gate with pose conditioning token (Section 4.6)

Losses
- [ ] L_gt (ρ-space)
- [ ] motion-compensated L_flicker_mc (M_prev + vflag + r_warp)
- [ ] motion-compensated L_temp (GT warp + covisibility)
- [ ] confidence-weighted soft anchor L_anchor (no forward hard gate)
- [ ] low-frequency drift loss L_drift
- [ ] edge-aware residual smoothness L_smooth
- [ ] dynamic-region fallback smoothness L_dyn_spatial
- [ ] no-new-edges loss L_edge_align
- [ ] stable-edge loss L_edge_static (long-sequence critical)

Training
- [ ] Stage 1 supervised (streaming, continuous state carry)
- [x] Stage 2 long-sequence stability + predicted-pose adaptation (TartanAir v2; mixed teacher/fallback branch with optional frozen pose checkpoint)
- [ ] Add state dropout during training to harden state recovery

Runtime
- [x] streaming state carry (chunked, continuous state)
- [x] periodic state decay + interval-based resets

Evaluation
- [x] motion-compensated temporal stability metric + baseline comparisons (Depth Pro, EMA)
- [x] per-frame Depth Pro vs refined quality curves (and EMA)
- [x] curves plotting + dataset summary (regression tracking)
- [ ] qualitative stability review on held-out simulated sequences
- [ ] Resolution & Upsampler Verification: plot Δρ_low alongside Δρ_up; Δρ_up should track RGB edges sharply; if Δρ_up is blurry, keep stride at 4 and re-check

Engineering
- [x] VideoMamba stateful conv + SSM streaming (chunked)
- [x] streamed vs full-sequence determinism test (stateful)
- [ ] Cap ê_u input (e.g., 10 px) before scaling to avoid outlier skew
