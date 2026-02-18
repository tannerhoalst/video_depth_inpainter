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

Confidence (from `docs/confidence.md`):
- ĉ_warp(x,t): warp-safety confidence at pixel x,t (temporal reprojection reliability)
- ĉ_metric(x,t): per-frame metric confidence at pixel x,t (Depth Pro metric correctness)
- ĉ_covis_prev(x,t): confidence that the frame-`t` pixel/point is visible in frame `t-1` (prev-neighbor query)
- ĉ_covis_next(x,t): confidence that the frame-`t` pixel/point is visible in frame `t+1` (next-neighbor query)
- covis_bi(x,t) = max(ĉ_covis_prev, ĉ_covis_next): bidirectional temporal support
- b̂_covis(x,t): occlusion boundary probability (geometric edge prior)
- ê_u(x,t): expected reprojection error in pixels (geometry reliability)
- ê_u_norm(x,t): normalized expected reprojection error in [0,1] (from u_scale contract)
- T̂_{t-1→t}: predicted relative camera pose (MambaPose, used when external poses are unavailable)
- T_raw_{t-1→t}: pose source used before scale alignment (external pose or T̂)
- T_raw_{t+1→t}: next-direction pose source used before scale alignment (external pose or T̂)
- T_aligned_{t-1→t}: pose after translation-scale alignment to Depth Pro geometry
- T_aligned_{t+1→t}: next-direction pose after translation-scale alignment to Depth Pro geometry
- r_warp_prev(x,t): reprojection disagreement from warping frame t-1 into t (aligned pose)
- r_warp_next(x,t): reprojection disagreement from warping frame t+1 into t (aligned pose)
- r_warp_hat_prev(x,t): predicted-pose disagreement from warping frame t-1 into t
- r_warp_hat_next(x,t): predicted-pose disagreement from warping frame t+1 into t
- r_prev(x,t): disagreement from prev-direction warp (t-1 -> t)
- r_next(x,t): disagreement from next-direction warp (t+1 -> t)
- valid_prev(x,t): validity for prev-direction disagreement
- valid_next(x,t): validity for next-direction disagreement
- r_temporal(x,t): occlusion-robust disagreement channel (`r_min = min(prev,next)` with +inf masking)
- r_temporal_max(x,t): dynamic-sensitive disagreement channel (`r_max = max(prev,next)` with +inf masking)
- valid_temporal(x,t): validity mask for `r_temporal` (1 if at least one temporal direction is valid)
- q_pose(x,t): optional pose reliability from MambaPose in [0,1] (separate trust signal; does not scale r_temporal; not part of the default Refiner SSM input pack)
- f_flicker(x,t): flicker likelihood proxy from Depth Pro temporal diffs
- c_covis_sharp_prev(x,t): direction-aware prev covis confidence (learned with boundary-aware supervision)
- c_covis_sharp_next(x,t): direction-aware next covis confidence (learned with boundary-aware supervision)
- c_covis_sharp_bi(x,t) = max(c_covis_sharp_prev, c_covis_sharp_next)
- c_final(x,t): fused confidence for temporal-support weighting
  - `z_final = w_d * logit(ĉ_warp) + w_c * logit(c_covis_sharp_bi) - w_u * ê_u_norm + b`
  - `c_final = sigmoid(z_final)`
  - use fixed defaults (`w_d=w_c=w_u=1, b=0`) or learn via a 1x1 fusion head
- r_geo(x,t): robust geometric disagreement used for temporal weighting (camera-motion reliability term)
- m_dyn(x,t): dynamic-object probability mask (high disagreement across one/both directions + high warp-safety confidence)

Masks:
- m_gt(x,t): valid GT depth mask (1 if GT depth is valid)
- m_covis_prev(x,t): covisible mask for `t -> t-1` consistency
- m_covis_next(x,t): covisible mask for `t -> t+1` consistency
- M_prev(x,t) = (u_prev, v_prev, vflag_prev): dense correspondence map from frame `t` to frame `t-1`
- M_next(x,t) = (u_next, v_next, vflag_next): dense correspondence map from frame `t` to frame `t+1`
- m_static_high_conf(x,t): high-confidence static support mask for pose-scale alignment
- vflag_prev / vflag_next: validity flags in M_prev / M_next (1 if in-FOV and non-occluded, 0 otherwise)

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
- warp_invdepth_pull_train(ρ_src, D_ref_t, T_{t->src}, K):
  - Differentiable backward warp for training losses (bilinear `grid_sample`).
  - For each target pixel in frame `t`:
    - backproject with `D_ref_t` (default `stopgrad(D_pro_t)`; optional `D_final_t` for full coupling),
    - transform with `T_{t->src}`,
    - project into source frame and bilinear-sample `ρ_src`.
  - Returns `ρ_src_to_t_pull, valid_pull`.
  - Used by `L_temp` (default). `L_flicker_mc` and `L_edge_static` use GT correspondence-map sampling by default.

Offline anchor target:
- ρ_target_mv(x,t): motion-compensated multi-view anchor target from warped neighboring frames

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
    - `fx = fy = 320`
    - resolution `640 x 640`
    - `cx = cy = 320`
    - FoV `90 deg`
  - set `K_t = K_dataset` for all `t` (no focal re-estimation)
  - skip focal-lock rescaling (`D_fixed = D_raw`, `ρ_fixed = ρ_raw`, per-frame scale factor = 1)
- Inference / in-the-wild clips (variable or unknown intrinsics):
  - apply global intrinsics lock for VR stability
  - collect per-frame focal predictions `f_pred_t` from Depth Pro metadata
  - compute robust clip focal:
    - `f_global = exp(median_t(log(f_pred_t)))` (log-median; default)
  - overwrite intrinsics for all frames:
    - `K_t <- K(f_global, c_x, c_y, ...)`
  - rescale raw Depth Pro depth to preserve metric consistency:
    - `D_fixed_t = D_raw_t * (f_global / f_raw_t)`
    - `ρ_fixed_t = ρ_raw_t * (f_raw_t / f_global)`
  - persist locked-intrinsics metadata and per-frame scale factors in manifests/artifacts
  - optional zoom/change-point handling when focal drift is persistent:
    - `l_t = log(max(f_pred_t, eps))`
    - detect persistent deviations from local median baseline `l_med_win(t)` above `τ_zoom`
    - split clip into focal segments
    - lock one focal per segment: `f_seg(k) = exp(median_{t in seg k}(l_t))`
    - use `K_seg(k)` and segment-specific depth scaling

Step 1: generate base artifacts
- `ρ_pro_t` (Depth Pro)
- confidence predictions `ĉ_warp_t`, `ĉ_metric_t`, `ĉ_covis_prev_t`, `ĉ_covis_next_t`, `b̂_covis_t`, `ê_u_t`, `c_covis_sharp_bi_t` (from ConfidenceNet, typically under `pred/`)
- `m_gt_t` valid GT depth mask (1 where GT depth valid, else 0)
- `m_covis_prev_t`, `m_covis_next_t`
- `M_prev_t = (u_prev, v_prev, vflag_prev)`
- `M_next_t = (u_next, v_next, vflag_next)`

Step 2: build derived SSM inputs
- Directional temporal disagreement set:
  - always compute both temporal directions when available (prev->t and next->t)
  - always use aligned poses `T_aligned_{t-1→t}` and `T_aligned_{t+1→t}` (Section 4.1b)
  - training/eval teacher branch: poses+intrinsics -> `T_raw` -> align -> `T_aligned`
  - inference fallback branch: MambaPose -> `T_raw` -> align -> `T_aligned`
  - combine rule:
    - `r_prev_eff = where(valid_prev==1, r_prev_raw, +inf)`
    - `r_next_eff = where(valid_next==1, r_next_raw, +inf)`
    - `r_temporal = min(r_prev_eff, r_next_eff)` (occlusion-robust)
    - `r_temporal_max = max(r_prev_eff, r_next_eff)` (dynamic-sensitive)
    - `valid_temporal = 1[r_temporal < +inf]`
    - numeric fills for Refiner input:
      - `r_temporal = where(valid_temporal==1, r_temporal, 0)`
      - `r_temporal_max = where(valid_temporal==1, r_temporal_max, 0)`
  - boundary behavior: if only one side is valid, min/max channels reduce to the valid side
  - keep disagreement magnitudes raw (do not multiply by pose-reliability scalars)
  - `r_prev` and `r_next` are intermediate signals; keep only for debugging/diagnostics
- Additional derived channels:
  - optional `q_pose_t` (in-the-wild only); prefer using it for derived heuristics (for example `m_dyn` or alignment masks), not as a direct SSM input channel
  - `f_flicker_t` from symmetric temporal Depth Pro diffs (prev+next, validity-aware) gated by `c_covis_sharp_bi`
  - `c_final_t` from logit-space fusion of `ĉ_warp`, `c_covis_sharp_bi`, and `ê_u`
  - `m_dyn_t` from dynamic-sensitive disagreement (`r_temporal_max` + both-direction evidence) and confidence cues

Step 3: build motion-compensated anchor target `ρ_target_mv`
- Minimal temporal support uses `t-1`, `t`, `t+1` (or extend to `[t-k, ..., t+k]`)
- For each neighbor `s != t`:
  - warp neighbor depth into frame `t` via forward splat + z-buffer:
    - `D_{s->t}(x), valid_{s->t}(x) = warp_depth_to_target(D_pro(s), T_{s->t}, K)`
  - convert to frame-`t` inverse depth:
    - `ρ_{s->t}(x) = 1 / (D_{s->t}(x) + eps)`
- Define anchor:
  - `ρ_target_mv(x,t) = median({ρ_pro(x,t)} U {ρ_{s->t}(x) where valid_{s->t}(x)=1})`
- Optional weighted variant:
  - `w_{s->t}(x) = ĉ_warp_{s->t}(x) * c_covis_sharp_bi_{s->t}(x) * exp(-ê_u_{s->t}(x))`
  - use weighted median with these weights

Step 4: enforce training/inference contracts
- Forward-splat warps above are offline precompute only.
- Training losses must not use z-buffer splats:
  - `L_flicker_mc` and `L_edge_static`: use GT correspondence-map sampling (`M_prev/M_next` + `vflag`)
  - `L_temp`: use differentiable pull warp (`warp_invdepth_pull_train`)

#### Scripts and execution order
Scripts:
- `scripts/confidence/precompute_dataset_depthpro.py` (Depth Pro)
- `scripts/confidence/precompute_dataset_geometry.py` (`M_prev` + `M_next` + `m_covis`)
- `scripts/confidence/precompute_dataset_confidence_labels.py` (confidence training labels under `labels/`)
- `scripts/confidence/precompute_confidence_predictions_splits.py` (ConfidenceNet predictions for SSM under `pred/`)
- `scripts/refiner_ssm/precompute_ssm_corpus.py` (required SSM-derived inputs like `f_flicker`/`r_warp` and motion-compensated `ρ_target_mv`)

Recommended precompute order (must match manifest contracts):
1) `scripts/confidence/build_confidence_manifest.py`
2) `scripts/confidence/precompute_confidence_predictions_splits.py`
3) `scripts/refiner_ssm/build_joint_ssm_manifest.py`
4) `scripts/refiner_ssm/precompute_ssm_corpus.py`

Mode note:
- this pipeline assumes offline precomputed confidence predictions (ConfidenceNet uses `t-1`/`t`/`t+1` context)
- SSM refinement runs in offline bidirectional windows with overlap and center-weighted blending
- calibration is offline-only: SSM does not apply runtime confidence/`ê_u` calibration and consumes `confidence/pred/` artifacts as-is

### 2.2 Inference loop-break contract (required when external poses are unavailable)
Break the `Pose <-> Confidence` dependency explicitly:
1) Pose bootstrap:
   - run MambaPose first with confidence-free heuristic masks (for example `m_parallax` plus a lightweight blind dynamic heuristic).
   - emit `T_raw` from this bootstrap pass.
2) Scale alignment:
   - run Section 4.1b alignment immediately on `T_raw` to obtain `T_aligned`.
   - do this before building any MC residuals for ConfidenceNet/SSM.
3) Confidence:
   - build MC features and temporal disagreement channels from `T_aligned`, then run ConfidenceNet.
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
- build low-res per-frame input X_low_t
- spatial encoder -> features F_t
- bidirectional VideoMamba core integrates over time with forward + backward state streams
- residual head predicts d_log_ρ_low_t
- learned convex upsampling produces d_log_ρ_up_t
- output ρ_final_t = ρ_pro_t * exp(d_log_ρ_up_t)

### 4.1 Low-res input pack (optimized 11ch) & Stride Strategy

Interface goal: avoid feeding correlated transforms of the same underlying signal into the temporal core.
- Keep the measured temporal disagreement (`r_temporal`, `r_temporal_max`) as the geometry signal.
- Keep one predicted reliability signal for the SSM (`ê_u_norm`), not both `ê_u` and its squashed derivative (`ĉ_warp`).
- Keep the fused, boundary-aware covis gate (`c_covis_sharp_bi`) plus directional validity (`valid_prev/valid_next`); do not feed the redundant raw covis heads.

Practical diagnosis (what to prune):
- Error trinity redundancy: `ê_u` (predicted error) vs `ĉ_warp` (confidence derived from that error) vs `r_temporal` (measured runtime disagreement). The SSM only needs `r_temporal` and one predicted reliability channel (`ê_u_norm`).
- Covisibility explosion: multiple raw covis heads are useful as ConfidenceNet training regularizers, but the Refiner cares primarily about `c_covis_sharp_bi` and directional validity flags.

Keep vs Cut (Refiner SSM interface):
- Must keep (inputs to the temporal core): `ρ_in_low`, `ê_u_norm`, `c_covis_sharp_bi_low`, `r_temporal_low` (min), `r_temporal_max_low` (max), `valid_prev_low`, `valid_next_low`, `m_dyn_low`, `Y_low`, `gY_low`, `f_flicker_low`.
- Must keep (required elsewhere, but not concatenated into X_low_t): `ĉ_metric` (anchor loss), `b̂_covis_full` (convex upsampling guidance).
- Cut / consolidate from X_low_t:
  - drop `ĉ_warp_low` (keep `ê_u_norm`; the model can learn any squashing internally if needed).
  - drop `r_prev_low` / `r_next_low` (they are intermediates; `r_temporal_{min,max}` + `valid_{prev,next}` carry the needed information).
  - drop `q_pose` by default (retain only for in-the-wild video if you have evidence it improves robustness; prefer using it upstream to shape heuristics/masks rather than as a direct channel).
  - keep raw covis heads (`ĉ_covis_prev/next`, unsharpened variants) as ConfidenceNet training regularizers/diagnostics, but do not feed them into the Refiner SSM.

Stride Strategy:
- Default: Stride 4 (input 640x640 → feature map 160x160).
- Rationale: stride 4 preserves thin structures and improves edge alignment.
- Fallback: if memory/throughput is constrained, increase stride to 8 (feature map 80x80) and re-check thin-structure recall.
  - If OOM at stride 4, prefer AMP for stored state or gradient checkpointing on the Mamba block before reducing stride.

SSM Input Features (11ch):
X_low_t = concat[
  ρ_in_low_t,
  ê_u_norm_low_t,
  c_covis_sharp_bi_low_t (avg-pooled),
  r_temporal_low_t,
  r_temporal_max_low_t,
  valid_prev_low_t,
  valid_next_low_t,
  m_dyn_low_t,
  Y_low_t,
  gY_low_t,
  f_flicker_low_t
]  -> (B,11,H_low,W_low)

Required Auxiliary Signals (not concatenated into X_low_t):
- ĉ_metric: used by `L_anchor_frame` (do-no-harm metric anchor).
- b̂_covis_full: used by the convex upsampler mask head as full-res edge guidance (thin-structure preservation).
- ĉ_warp / ĉ_covis_prev / ĉ_covis_next: kept as ConfidenceNet outputs for losses/diagnostics/regularization, but omitted from the Refiner SSM input pack.

Definitions:
- ρ_in_low_t: normalized model input derived from ρ_pro_low_t (feature scaling only)
  - ρ_in_low_t = (log(ρ_pro_low_t + ε) - μ_train) / σ_train
  - `μ_train, σ_train` are dataset statistics computed on training split only (store in manifest/config for deterministic reuse).
  - Apply in FeatureBuilder/Dataset at runtime; keep stored ρ_pro artifacts in metric units.
  - Keep all losses/warps/drift statistics in raw metric ρ-space (do not use ρ_in in supervision).
- ê_u_norm_low_t: normalized/clamped expected reprojection error in [0,1]
  - compute from `ê_u_low_t` with a fixed, functionally relevant max (e.g., 10 px) before scaling so outliers do not skew inputs.
  - interpretation: safety / expected warp unreliability; large values bias the SSM toward conservative updates even if covisible.
- directional disagreement channels (`r_temporal_low_t`, `r_temporal_max_low_t`, `valid_prev_low_t`, `valid_next_low_t`):
  - define pose sources `T_raw_{t-1→t}` and `T_raw_{t+1→t}`:
    - training/eval teacher branch: external poses from poses+intrinsics
    - inference fallback branch: predicted poses from MambaPose
  - run Scale Alignment Logic (Section 4.1b) to produce `T_aligned_{t-1→t}` and `T_aligned_{t+1→t}`
  - compute SSM disagreement from aligned bidirectional warps:
    - `ρ_prev_to_t_low, valid_prev_to_t_low = warp_invdepth_to_target(ρ_pro_low_{t-1}, T_aligned_{t-1→t}, K_low)`
    - `ρ_next_to_t_low, valid_next_to_t_low = warp_invdepth_to_target(ρ_pro_low_{t+1}, T_aligned_{t+1→t}, K_low)`
    - `r_prev_raw_low = |ρ_pro_low_t − ρ_prev_to_t_low|`
    - `r_next_raw_low = |ρ_pro_low_t − ρ_next_to_t_low|`
    - `r_prev_eff_low = where(valid_prev_to_t_low==1, r_prev_raw_low, +inf)`
    - `r_next_eff_low = where(valid_next_to_t_low==1, r_next_raw_low, +inf)`
    - `r_temporal_low_t = min(r_prev_eff_low, r_next_eff_low)`  (occlusion-robust)
    - `r_temporal_max_low_t = max(r_prev_eff_low, r_next_eff_low)`  (dynamic-sensitive)
    - numeric fills for Refiner SSM input:
      - `r_temporal_low_t = where(isfinite(r_temporal_low_t), r_temporal_low_t, 0)`
      - `r_temporal_max_low_t = where(isfinite(r_temporal_max_low_t), r_temporal_max_low_t, 0)`
    - `valid_prev_low_t = valid_prev_to_t_low`
    - `valid_next_low_t = valid_next_to_t_low`
  - boundary behavior: if only one side is valid, min/max channels reduce to that side
  - keep reliability separate: do not multiply disagreement channels by pose-reliability scalars (if `q_pose` exists, use it upstream to shape masks/heuristics, not to distort the raw disagreement channel).
  - keep any unaligned `r_warp`/`r_warp_hat` artifacts only for diagnostics or teacher-only comparisons; they are not consumed by the Refiner SSM.
- m_dyn_low_t: low-res dynamic-object probability map from precompute (stop-grad in losses); prefer `r_temporal_max` or both-direction-large logic
- use both `r_temporal_low_t` (warp-safety) and `r_temporal_max_low_t` (dynamic sensitivity) for weighting/gating
- f_flicker_low_t: normalize/clamp to [0,1] (flicker likelihood)
- r_temporal_low_t: low-res occlusion-robust disagreement magnitude
- r_temporal_max_low_t: low-res dynamic-sensitive disagreement magnitude

### 4.1b Scale Alignment Logic (fixes pose-depth scale disconnect)
Goal: prevent low-frequency scale breathing caused by translation-scale mismatch between Depth Pro depth and pose translation.
Design note: this is the metric constraint that anchors camera translation to scene scale using Depth Pro geometry.

Given raw pose:
- `T_raw_{t-1→t} = [R_raw, t_raw]`

Build a robust static support mask (low-res):
- standard mode (confidence available):
  - `m_static_high_conf = 1[ĉ_warp_low > τ_depth]`
                      `· 1[c_covis_sharp_bi_low > τ_covis]`
                      `· 1[m_dyn_low < τ_dyn]`
                      `· 1[r_temporal_raw_low < τ_r]`
                      `· 1[||u_flow_raw_low|| < τ_flow]`
- bootstrap mode (confidence unavailable; required loop break):
  - `m_parallax = 1[ρ_pro_low > ρ_min]`
  - `m_blind_dyn = 1[|Δρ_pro_low| < τ_boot_rho] · 1[|ΔY_low| < τ_boot_luma]` (confidence-free heuristic)
  - `m_static_bootstrap = m_parallax · m_blind_dyn`
  - use `m_static_high_conf = m_static_bootstrap` for the first pose-alignment pass.
- `u_flow_raw_low` is the reprojection flow magnitude implied by `T_raw` (or GT/external pose when available).
- If explicit flow magnitude is unavailable, keep the same mask but drop the `||u_flow_raw_low||` term.
- once ConfidenceNet is available, switch to the standard mask and (optionally) rerun alignment once.

Scale factor estimation:
1) Initialization from depth-vs-translation triangulation scale:
   - `s0 = median(|D_pro| on m_static_high_conf) / median(Triangulated(t_raw) on m_static_high_conf)`
2) Pairwise robust objective (local term):
   - `s_pair* = argmin_s median( r_warp(ρ_pro_{t-1}, ρ_pro_t; [R_raw, s · t_raw]) on m_static_high_conf )`
   - This is equivalent to normalizing `|t|` so median reprojection disagreement is minimized on static/high-confidence pixels.
3) Window-global raw candidate collection (parallelizable):
   - do not apply scales yet; first collect a noisy per-frame sequence:
   - `s_raw[t] = argmin_s median( r_warp(ρ_pro_{t-1}, ρ_pro_t; [R_raw_t, s · t_raw_t]) on m_static_high_conf_t )`
   - expected behavior: `s_raw` is jittery and may contain spikes from dynamics / pose outliers.
4) Global anchor fit (required default):
   - fit a stiff, temporally smooth trajectory `S_global[t]` over the full window from `s_raw[t]`:
     - outlier rejection stage: rolling/median filter on `s_raw` (for spike suppression)
     - smooth fit stage: Savitzky-Golay (large odd window, low poly order) or robust B-spline
   - default recommendation:
     - median kernel: `k_med = 7`
     - smooth window: `w_smooth ≈ 1-2 seconds` of frames (odd length, clipped to window length)
     - polynomial order: `poly_order = 1` (very stiff)
   - rationale: suppresses frame-local hallucinations and enforces slow scale evolution to prevent breathing.
5) Apply global scale to aligned poses:
   - for each pair ending at frame `t`:
     - `T_aligned_{t-1→t} = [R_raw_t, S_global[t] · t_raw_t]`
     - `T_aligned_{t+1→t} = [R_raw_{t+1→t}, S_global[t] · t_raw_{t+1→t}]`
   - if a pair-centric parameterization is used, evaluate at pair midpoint `S_global[t_mid]`.
6) Safety clamp and fallback:
   - clamp trajectory values: `S_global[t] = clamp(S_global[t], s_min, s_max)` (example: `[0.25, 4.0]`)
   - if static support is insufficient or window is too short for stable smoothing, fallback to:
     - previous valid `S_global` segment, else
     - constant `S_window` estimated from robust window median, else
     - identity scale (`1.0`) as last resort.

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
  1) initialize `T^(0) = T_raw`
  2) for `k = 0..4` (5 steps), run IRLS update on static-support pixels:
     - residuals: `r_i^(k) = |ρ_pro_t(i) - warp(ρ_pro_{t-1}, T^(k))(i)|`
     - robust scale (MAD): `sigma_k = median(|r^(k) - median(r^(k))|) / 0.6745 + eps`
     - normalized residuals: `u_i = r_i^(k) / sigma_k`
     - Tukey weights:
       - `w_i = (1 - (u_i/c)^2)^2` if `|u_i| <= c`, else `0`
     - weighted objective:
       - `E_k(T) = Σ_i m_static_high_conf(i) * w_i * r_i(T)^2`
     - gradient step:
       - `g_k = ∇_T E_k(T^(k))`
       - `T^(k+1) = boxplus(T^(k), -lr · clip(g_k, g_max))`
     - recommended cutoff: `c = 4.685` (or `c = 3.0` for aggressive dynamic suppression)
     - lookahead implementation check (planar-scene ambiguity):
       - in near-planar views, translation magnitude and global scale can be weakly identifiable (`t_z`/scale tradeoff).
       - coding hygiene: during this IRLS loop, do not introduce a free translation-scale parameter; optimize SE(3) pose only.
       - practical safeguard: damp translation updates slightly more than rotation (or partially freeze translation norm) if instability appears.
  3) set `T_refined = T^(5) = [R_refined, t_refined]`
  4) run the same raw-candidate + smooth-trajectory pipeline on refined poses (replace `R_raw,t_raw` with `R_refined,t_refined`):
     - collect `s_raw_refined[t]` with the pairwise objective on refined poses
     - fit `S_global_refined[t]` with the same robust smoother
  5) final aligned pose:
     - `T_aligned = [R_refined, S_global_refined[t] · t_refined]` (or midpoint indexing for pair-centric mode)
- Fallback behavior:
  - if static support is insufficient in a window (`Σ sum(m_static_high_conf) < N_min_window`), reuse previous valid `S_global` segment or default to `S_global[t]=1`.
- Scope:
  - enable this in predicted-pose fallback mode by default; keep it disabled for trusted external metric poses unless running calibration experiments.
  - rationale: dynamic actors produce large residuals and get near-zero Tukey weights, so optimization locks to static background instead of rotating/translating to follow moving objects.
  - note: any small translation-scale drift introduced during IRLS is corrected by the subsequent window-global scale re-fit (`S_global_refined`).

Aligned poses:
- standard window-global mode: `T_aligned_{t-1→t} = [R_raw, S_global[t] · t_raw]` (or `S_global[t_mid]`)
- optional VR-refine mode: `T_aligned_{t-1→t} = [R_refined, S_global_refined[t] · t_refined]` (or midpoint indexing)
- `T_aligned_{t+1→t}` is computed with the same alignment logic for the next-direction warp

Contract:
- `r_temporal` must be computed from aligned bidirectional poses (`T_aligned_{t-1→t}`, `T_aligned_{t+1→t}`) before entering the SSM.
- directional validities (`valid_prev`, `valid_next`) must accompany temporal disagreement channels.
- if `valid_temporal` is used, define it as `valid_prev OR valid_next` (no ambiguity between invalid and low disagreement).
- Geometry-conditioning tokens/channels in Section 4.6 should also consume aligned poses (not `T_raw`).
- in offline overlap-window mode, do not use independent per-pair scales as the default path; use the smooth window-global trajectory `S_global[t]`.
- For trusted external metric poses, this alignment step is still run as a no-op (`S_global[t]=1`) unless explicitly enabled for calibration experiments.
- For TartanAir-v2 supervised training (fixed known intrinsics + trusted dataset poses), default to this no-op path (`S_global[t]=1`), except when explicitly enabling pose-noise/domain-randomization experiments.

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
   - init `state_fwd = zeros` at each window start (overlap mode default)
   - `(y_fwd, state_fwd_out) = VideoMamba(tokens, state=state_fwd, return_state=True)`
5) Backward pass (T→0):
   - reverse tokens along time: `tokens_rev = reverse_t(tokens)`
   - init `state_bwd = zeros` (or learned query) at each window end (overlap mode default)
   - `(y_bwd_rev, state_bwd_out) = VideoMamba(tokens_rev, state=state_bwd, return_state=True)`
   - unreverse: `y_bwd = reverse_t(y_bwd_rev)`
   - do not carry `state_fwd_out/state_bwd_out` across overlap windows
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
- Guidance alignment requirement:
  - do not pre-pool `HighRes_Features_t` to low-res before final mask prediction.
  - keep a full-resolution guidance path with stride-1 ops through the mask-logit head.
  - this preserves edge phase/location needed for 1-2px structures (wires/fences).
  - prohibited pattern: `HF_low_t = MaxPool(HighRes_Features_t)` as direct guidance input to the mask head.
  - risk: max-pooling destroys phase/alignment, which is exactly what convex upsampling needs for subpixel-thin structures.

Mask predictor head:
- Input change (critical):
  - before: `F_temporal_t` (`C=64`)
  - now: two-branch fusion with late full-res merge
    - low-res branch: `F_low = Conv_low(F_temporal_t)` at `(H_low, W_low)`
    - upsample low-res branch only for fusion: `F_low_up = Upsample(F_low, scale=s)` to `(H, W)`
    - full-res guidance branch: `G_full = Conv_stride1(concat[HighRes_Features_t, b̂_covis_full])` at `(H, W)`
    - late fusion at full-res: `F_fuse_full = concat[F_low_up, G_full]` (no guidance pooling)
    - final stride-1 projection: `mask_logits_full = Conv1x1(Conv3x3(F_fuse_full))` with channels `(9, H, W)`
    - reindex only at the end: `upsample_mask_t = PixelUnshuffle_s(mask_logits_full)` with shape `((s*s*9), H_low, W_low)`
- Output 1: d_log_ρ_low_t (1 x H_low x W_low) — coarse log-residual
- Output 2: upsample_mask_t ((s*s*9) x H_low x W_low), where s = 4 (for Stride 4)
  - Each low-res cell predicts an s x s grid of 3x3 mixing weights (16 high-res pixels per low-res cell)
  - Channel count is 16*9 = 144
  - Ensure the mask head includes a hidden layer (e.g., 256ch) before projecting to the mask space
  - edge priors influence logits through `G_full` at native resolution; no downsampled guidance tensor should be used before logit prediction.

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
- inject aligned bidirectional pose context into the VideoMamba refiner:
  - `T_aligned_{t-1→t}` and `T_aligned_{t+1→t}` as global conditioning tokens (or broadcasted low-res channels).
- keep `r_temporal_low_t` (min) and `r_temporal_max_low_t` (max) as local disagreement cues from aligned bidirectional warps.
- always provide `valid_prev_low_t` and `valid_next_low_t` so invalid temporal regions are explicit.

Logic:
- if `r_temporal` is high and aligned bidirectional poses indicate consistent global motion, bias updates toward geometry-consistent correction.
- gate this logic by `valid_prev OR valid_next` (ignore disagreement where neither temporal direction is valid).
- example intuition: if aligned poses indicate leftward camera motion but local depth implies no expected shift, increase correction magnitude in low-confidence regions.

Implementation notes:
- start with FiLM-style conditioning from a compact bidirectional pose token to avoid destabilizing the temporal core.
- keep conditioning residual (small gain) and clip pose-token magnitude to prevent outlier-driven updates.

---

## 5. Losses (supervised + motion-compensated temporal + soft anchoring)

Train primarily in ρ-space.

Total:
L_total = λ_identity L_identity
        + λ_gt L_gt
        + λ_flicker L_flicker_mc
        + λ_temp L_temp
        + λ_anchor L_anchor_total
        + λ_drift L_drift
        + λ_smooth L_smooth
        + λ_dyn_spatial L_dyn_spatial
        + λ_edge_align L_edge_align
        + λ_edge_static L_edge_static

Curriculum schedule (loss staging):
- Phase 0 / identity warmup (epoch 0–4): `L_identity + strong L_anchor_frame` only.
  - Set `λ_gt = 0` and `λ_mv = 0` in this phase.
  - Goal: force near-identity mapping before any GT-driven correction pressure.
- Phase 1 / supervised ramp-in (epoch 5–9): linearly ramp `λ_gt` (and `λ_mv`) from 0 to target, and add `L_flicker_mc + L_temp`.
- Phase 2 / refinement (epoch 10+): add `L_smooth + L_drift + L_dyn_spatial` (gentle regularization + long-run stabilization).

### 5.0 Identity residual warmup
L_identity = mean( |d_log_ρ_up| )

### 5.1 Ground truth accuracy
L_gt = mean( m_gt · |ρ_final − ρ_gt| )

### 5.2 Motion-compensated flicker loss (primary stability, future-aware occlusion handling)
Use both past and future correspondences computed from GT geometry:
- `M_prev(x,t) = (u_prev, v_prev, vflag_prev)` for `t -> t-1`
- `M_next(x,t) = (u_next, v_next, vflag_next)` for `t -> t+1`

Training warp contract (required):
- Default path: use GT correspondence maps `M_prev/M_next` as sampling grids (training only).
- Do NOT use forward splat + z-buffer inside loss graphs.
- For fallback/ablation only: pull warp (`warp_invdepth_pull_train`) may be used, but its validity mask must still be AND-ed with GT covisibility flags.

Training-only correspondence sampling (occlusion-valid by construction):
- `ρ_prev_to_t = grid_sample(ρ_final_{t-1}, grid=(u_prev, v_prev))`
- `ρ_next_to_t = grid_sample(ρ_final_{t+1}, grid=(u_next, v_next))`
- `valid_prev_to_t = in_bounds(u_prev, v_prev) * vflag_prev`
- `valid_next_to_t = in_bounds(u_next, v_next) * vflag_next`

Directional errors:
- `e_prev_raw = |ρ_final_t − ρ_prev_to_t|`
- `e_next_raw = |ρ_final_t − ρ_next_to_t|`

Occlusion-robust bidirectional error:
- `e_prev_eff = where(valid_prev_to_t == 1, e_prev_raw, +inf)`
- `e_next_eff = where(valid_next_to_t == 1, e_next_raw, +inf)`
- `e_bi = min(e_prev_eff, e_next_eff)`
- `e_max = max(e_prev_eff, e_next_eff)`  (dynamic-sensitive companion)
- `v_bi = 1[e_bi < +inf]`

Practical boundary fallback:
- if only one side is valid (window boundary / first-last frame), use that side
- if neither side is valid, pixel is excluded by `v_bi = 0`.

Separate geometric disagreement from dynamic motion:
- `r_geo_prev = min(r_warp_prev, r_cap)`
- `r_geo_next = min(r_warp_next, r_cap)`
- `r_geo = min(r_geo_prev, r_geo_next)` on pixels where both are valid; otherwise use available side
- `r_geo_max = max(r_geo_prev, r_geo_next)` on pixels where both are valid; otherwise use available side
- `both_valid = valid_prev_to_t * valid_next_to_t`
- `both_large = both_valid * 1[(r_geo_prev > τ_dyn_both) AND (r_geo_next > τ_dyn_both)]`
- m_dyn = stopgrad(
    clamp(
      (0.6 * sigmoid(k_dyn · (r_geo_max_norm − τ_dyn_max)) + 0.4 * both_large) * ĉ_warp * c_covis_sharp_bi,
      0, 1
    )
  )
  where `r_geo_max_norm` is percentile-normalized from `r_geo_max` per sequence/window.
- w_dyn_gate = clamp(1 − m_dyn + η_dyn, η_dyn, 1)

Define visibility-aware weights:
w_flicker = exp(−r_geo / τ_warp)
         · w_dyn_gate
         · clamp(1 − β · b̂_covis, 0, 1)
         · clamp(1 − ê_u_norm, 0, 1)
         · clamp(1 + γ · f_flicker_t, 1, w_max)

Suggested: τ_warp ≈ 0.02 in ρ-space, β ≈ 0.5, γ ≈ 0.5, w_max ≈ 2, η_dyn ≈ 0.1,
`τ_dyn_max` from a high disagreement percentile (for example P75-P85), `τ_dyn_both` slightly lower.
Notes:
- v_bi enforces valid correspondence from either temporal side.
- GT `vflag_prev/vflag_next` are mandatory in `valid_prev_to_t/valid_next_to_t`; in-bounds alone is insufficient.
- r_geo keeps camera-motion weighting robust without letting extreme outliers dominate.
- m_dyn uses dynamic-sensitive disagreement (`max`/both-large), not only `min`, to avoid hiding non-rigid motion.
- w_dyn_gate avoids fully disabling temporal supervision on dynamic pixels.
- b̂_covis guards occlusion boundaries.
- ê_u_norm is ê_u normalized to [0,1] using u_scale.
- If a pixel is newly revealed at `t` (occluded at `t-1`), the `t+1` warp can still stabilize it.
- `min(prev,next)` is retained for warp-safety robustness; dynamic detection should use `max` or both-direction evidence.

Flicker loss:
`L_flicker_mc = mean( w_flicker · v_bi · e_bi )`

### 5.3 Motion-compensated temporal correctness (GT residual match)
Avoid naive per-pixel temporal diffs; match temporal residuals to GT.

Differentiable pull-warp operators using GT geometry:
- `ρ_prev_warp, valid_prev = warp_invdepth_pull_train(ρ_final_{t-1}, D_ref_t, T_{t→t-1}, K)`
- `ρ_next_warp, valid_next = warp_invdepth_pull_train(ρ_final_{t+1}, D_ref_t, T_{t→t+1}, K)`
- `ρ_gt_prev_warp, valid_prev_gt = warp_invdepth_pull_train(ρ_gt_{t-1}, D_ref_t, T_{t→t-1}, K)`
- `ρ_gt_next_warp, valid_next_gt = warp_invdepth_pull_train(ρ_gt_{t+1}, D_ref_t, T_{t→t+1}, K)`

Define weights:
- `w_temp_prev = m_covis_prev * valid_prev * valid_prev_gt`
- `w_temp_next = m_covis_next * valid_next * valid_next_gt`

Directional residual-matching losses:
- `L_temp_prev = mean( w_temp_prev · |(ρ_final_t − ρ_prev_warp) − (ρ_gt_t − ρ_gt_prev_warp)| )`
- `L_temp_next = mean( w_temp_next · |(ρ_final_t − ρ_next_warp) − (ρ_gt_t − ρ_gt_next_warp)| )`
- `L_temp = 0.5 * (L_temp_prev + L_temp_next)`

### 5.4 Split anchoring (do-no-harm per-frame + temporal multi-view stability)
Preserve stable Depth Pro structure while still using temporal support when available.

A) Per-frame do-no-harm anchor:
- weight: w_anchor_frame = stopgrad(ĉ_metric)
- target: ρ_pro
- loss:
  L_anchor_frame = mean(m_gt * w_anchor_frame * abs(ρ_final - ρ_pro))

B) Temporal multi-view anchor:
- weight: w_anchor_mv = stopgrad(ĉ_warp * covis_bi)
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

### 5.6 Drift controller (locks residual scale)
Penalize low-frequency drift introduced by the refiner, not scene-depth-distribution changes.

Trusted mask:
m_trust = stopgrad(c_final > 0.8) · m_gt

Per-frame trusted residual-bias statistic (robust to heavy tails):
Δ_t = trimmed_mean(log(ρ_final + eps) - log(ρ_pro + eps) | m_trust, drop top/bottom 5%)

Low-frequency drift loss (Δ frames apart):
L_drift = |Δ_t − Δ_{t-Δ}|^2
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

Sample both neighbors into frame t with GT correspondence maps (training-only), then compute gradients:
- `ρ_prev_to_t(x,t) = grid_sample(ρ_final_{t-1}, grid=(u_prev, v_prev))`
- `ρ_next_to_t(x,t) = grid_sample(ρ_final_{t+1}, grid=(u_next, v_next))`
- `valid_prev_to_t(x,t) = in_bounds(u_prev, v_prev) * vflag_prev`
- `valid_next_to_t(x,t) = in_bounds(u_next, v_next) * vflag_next`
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
- if input arrives as multiple clips from one video, stitch to one trajectory timeline first, then run overlap windows over that full timeline
- default runtime posture:
  - `window_overlap > 0` (recommended 20-30% of window size)
  - process overlap windows independently (no cross-window state carry)
  - use overlap frames as warm-up context; do not trust/export raw boundary frames
  - solve one shared translation scale per window (`S_window`) from Section 4.1b objective before computing `r_temporal`
  - in overlap regions, blend both depth outputs and window-scale estimates (or solve `S(t)` spline globally) for scale continuity
  - optional scene-cut handling remains available for robustness

---

## 8. Training plan (staged)

Curriculum Schedule (Hard-Coded Safety):
- Warmup / Phase 0 (epoch index 0-4; checkpoints 1-5): `L_identity + strong L_anchor_frame` only (`λ_gt=0`, `λ_mv=0`).
  Goal: force identity mapping first and prevent early over-correction artifacts.
- Stability / Phase 1 (epoch index 5-9; checkpoints 6-10): ramp in `L_gt`/`L_anchor_mv` and add `L_flicker_mc + L_temp`.
  Goal: learn hidden-state temporal smoothing with motion-compensated consistency while introducing GT pressure gradually.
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
  - no cross-window carry in overlap mode (`S_fwd=0`, `S_bwd=0` for every window)
- Chunking: iterate with overlap (for example `T = 96`, `overlap = 24`).
- Forward Pass:
  - `output = model(window_input, state_fwd=zeros, state_bwd=zeros)`
  - compute main loss on center-valid region; treat overlap boundary frames as warm-up
- Backward Pass:
  - loss.backward()
  - optimizer.step()
  - optimizer.zero_grad()

Rationale:
- overlap + carry over overlapping ranges double-counts context and can create seam/state artifacts.
- independent overlap windows preserve a clean, deterministic semantics for blending.

Hyperparameters:
- Keyframe Anchoring: K = 120 frames.
- Window-state dropout (optional): randomly perturb/reset per-window init state (p ~ 0.1) to force robust recovery.
- Gradient Clipping: clip gradients on SSM parameters (tighter than convs) to prevent exploding states.

Stage 2: long-sequence stability + in-the-wild adaptation
Intent: learn long-run stability and then harden the model to realistic pose-estimation error.
Dataset: TartanAir v2 long sequences with GT depth, intrinsics, and poses.

Stage 2a (geometry-teacher long clips):
- use much longer sequences (hundreds–thousands of frames)
- true r_warp is computed from poses + intrinsics (teacher source)
- increase λ_flicker/λ_edge_static/λ_drift relative to λ_gt
- keep motion-compensated L_temp + L_flicker_mc enabled with bidirectional m_covis weighting

Stage 2b (predicted-pose adaptation, frozen MambaPose):
- freeze MambaPose from ConfidenceNet Phase 6c
- replace temporal disagreement source with `r_warp_hat_prev/r_warp_hat_next` derived from predicted poses
- feed aligned predicted poses into the Geometry Correction Gate (Section 4.6)
- optionally mix teacher/fallback branches per batch to avoid overfitting to either perfect or noisy geometry

Precompute per frame:
- Depth Pro ρ_pro
- confidence predictions ĉ_warp, ĉ_metric, ĉ_covis_prev, ĉ_covis_next, b̂_covis, ê_u, c_covis_sharp_bi (via ConfidenceNet)
- pose predictions T̂ (MambaPose, both directions when available)
- SSM-derived inputs:
  - directional disagreement channels (`r_prev`, `r_next`, `r_temporal`, `r_temporal_max`, `valid_prev`, `valid_next`)
  - `f_flicker` (symmetric prev/next construction)
  - `c_final` (logit-fusion confidence)
  - `m_dyn` (dynamic-sensitive from max/both-direction evidence + confidence outputs)
- motion-compensated multi-view anchor target `ρ_target_mv`
- temporal disagreement input: true r_warp (teacher) and/or r_warp_hat (predicted pose branch)
- m_covis_prev/m_covis_next masks, M_prev/M_next maps, and any warp inputs needed for r_warp/r_warp_hat/L_temp/L_flicker_mc

L_temp + L_flicker_mc enforce motion-compensated temporal consistency; L_dyn_spatial covers dynamic regions where warp consistency is weak.
f_flicker is a derived soft cue (not a ConfidenceNet head output) and is always combined with soft anchoring and temporal geometry terms.

Stage 3: qualitative evaluation (no training)
Intent: visually verify stability/generalization on held-out simulated sequences.

Stage 2 losses (poses available):
- L_gt = mean( m_gt · |ρ_final − ρ_gt| )
- L_flicker_mc as in Stage 1
- L_temp (motion-compensated) as in Stage 1
- L_anchor_frame = mean(m_gt * stopgrad(ĉ_metric) * |ρ_final − ρ_pro|)
- L_anchor_mv = mean(m_gt * stopgrad(ĉ_warp * covis_bi) * |ρ_final − ρ_target_mv|)
- L_anchor_total = L_anchor_frame + λ_mv * L_anchor_mv
- L_edge_static (visibility-aware edges) as in Section 6
- L_drift (trusted residual-bias stability)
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
- confidence predictions ĉ_warp_t, ĉ_metric_t, ĉ_covis_prev_t, ĉ_covis_next_t, b̂_covis_t, ê_u_t, c_covis_sharp_bi_t
- predicted poses from MambaPose when external poses are unavailable
- derived inputs f_flicker_t, c_final_t, m_dyn_t, and directional temporal channels
- temporal disagreement inputs (`r_prev_t`, `r_next_t`, `r_temporal_t`, `r_temporal_max_t`, `valid_prev_t`, `valid_next_t`):
  - compute both directions when available (prev->t and next->t), then combine with validity +inf min
  - true geometry branch (default): use `r_warp_prev/r_warp_next` from poses+K
  - fallback branch: use `r_warp_hat_prev/r_warp_hat_next` from predicted poses
  - boundary fallback: if only one side is available, min/max channels reduce to that side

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
- overlap mode default:
  - reset forward state at every window start
  - reset backward state at every window end
  - no state transfer between overlapping windows

Hard reset policy (enabled only when needed):
- always reset at trajectory boundaries (true discontinuities), not at storage/file shard boundaries of the same video
- allow optional scene-cut/discontinuity resets (mostly relevant for non-overlap or non-default modes)
  - optional runtime scene-cut detectors:
    - `scene_cut_rho_threshold`: reset when mean |Δρ_pro| between consecutive frames exceeds threshold
    - `scene_cut_luma_threshold`: reset when mean |ΔY| exceeds threshold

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
- EMA / temporal median on ρ_pro

Metrics:
- MAE in ρ-space (masked)
- motion-compensated temporal stability (`temporal_stability_mc`)
- drift metric: variance of Δ_t over long sequences, where `Δ_t = trimmed_mean(log(ρ_final+eps) - log(ρ_pro+eps) | m_trust)`
- edge boiling metric: mean(|gρ_final_t − gρ_final_{t-1}|) on stable edges

Qualitative evaluation:
- per-frame error curves (Depth Pro vs refined vs EMA) to visualize stability and corrections over time
- aggregate/plot per-sequence curves + dataset summary for regression tracking

Downstream VR proxy:
- warp artifact proxy: hole area, disocclusion artifacts
- visual checks: thin structures, disocclusions, speculars, screens

Confidence alignment:
- verify high ĉ_warp / covis_bi regions get small |Δρ|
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
- [ ] Precompute confidence predictions (ĉ_warp, ĉ_metric, ĉ_covis_prev, ĉ_covis_next, b̂_covis, ê_u, c_covis_sharp_bi)
- [ ] Compute SSM-derived inputs (r_temporal, r_temporal_max, valid_prev, valid_next, f_flicker, c_final, m_dyn) from Depth Pro + confidence outputs (keep r_prev/r_next only for debugging)
- [ ] Produce directional temporal disagreement inputs (`r_prev/r_next/r_temporal/r_temporal_max`):
  - [ ] true r_warp branch (geometry; required for training/eval)
  - [ ] MambaPose + r_warp_hat branch (inference fallback from predicted T̂)
- [ ] Compute m_gt and bidirectional m_covis masks (prev/next)
- [ ] Precompute M_prev maps (u_prev, v_prev, vflag)
- [ ] Precompute M_next maps (u_next, v_next, vflag_next)

Model
- [ ] Feature builder X_low_t (11ch pack: ρ_in, ê_u_norm, c_covis_sharp_bi, r_temporal, r_temporal_max, valid_prev, valid_next, m_dyn, Y, gY, f_flicker)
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
- [ ] Resolution & Upsampler Verification: plot d_log_ρ_low alongside d_log_ρ_up; d_log_ρ_up should track RGB edges sharply; if blurry, keep stride at 4 and re-check

Engineering
- [ ] VideoMamba Bi-Mamba state plumbing (window-local state init/reset in overlap mode)
- [ ] one-shot vs overlapping-window center-region consistency test
- [ ] train-time pose-noise injection path (SE(3) jitter targeting ~0.5-1.0px reprojection noise)
- [ ] Cap ê_u input (e.g., 10 px) before scaling to avoid outlier skew
