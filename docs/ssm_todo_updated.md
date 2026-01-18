# ssm_todo.md — Depth Pro → Video Metric Depth (Stateful VideoMamba Refiner, Supervised + Real-Video Self-Training)

A residual, motion-aware, metric-preserving temporal refiner for VR video depth.

Core approach:
- Depth Pro provides strong per-frame metric depth.
- We refine temporally to reduce flicker and correct errors, but keep a strict do-no-harm posture via confidence-weighted anchoring and residual gating.
- Supervised training uses Hypersim GT depth with motion-compensated temporal losses.
- A small self-training stage on unlabeled real video improves generalization without heavy machinery.
- Long-video consistency uses streaming state carry + keyframe re-anchoring + state hygiene (decay).

We use VideoMamba as the temporal SSM backbone, and modify it to support true streaming by carrying SSM + conv state across frames.

---

## 0. Goals and constraints

Goals:
1) Reduce flicker without ghosting.
2) Correct errors where temporal evidence supports it.
3) Preserve metric scale and avoid low-frequency drift (breathing).
4) Streaming inference on long videos with continuous state carry (frame-by-frame or fixed chunk sizes), no overlap or mid-sequence resets in the core path.
5) Improve VR warping quality downstream (fewer artifacts, less edge boiling).

Constraints:
- Depth Pro is frozen.
- Refinement is residual on inverse depth ρ.
- Confidence maps gate correction strength and anchoring.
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

Confidence (from confidence_todo.md):
- ĉ_depth(x,t)
- ĉ_covis(x,t)
- ê_u(x,t)
- f_flicker(x,t)
- c_final(x,t) = ĉ_depth · ĉ_covis

Masks:
- m_gt(x,t): valid GT depth
- m_covis_{t-1→t}(x): covisible mask for warping/temporal consistency
- m_static (real-video): RGB-based static-region mask
- m_edge_stable (real-video): RGB edge-stability mask

Refiner output:
- Δρ_low(x,t): low-res residual
- Δρ_up(x,t): learned-upsampled residual (full-res)
- ρ_final = ρ_pro + Δρ_up
- D_final = 1/(ρ_final+ε)

---

## 2. Data and precomputation

### 2.1 Supervised dataset: Hypersim
Per frame:
- RGB_t (image_<prefix>/)
- D_gt_t (depth_<prefix>/)
- intrinsics K, baseline B (virtual constant ok)
- poses (required for m_covis)

Precompute:
- ρ_pro_t (Depth Pro)
- confidence maps ĉ_depth_t, ĉ_covis_t, ê_u_t, f_flicker_t, c_final_t
- m_gt_t
- m_covis_{t-1→t} masks

Scripts:
- scripts/confidence/precompute_confidence_sequence.py (Depth Pro + m_covis + labels)
- scripts/confidence/precompute_dataset_geometry.py (geometry-only)

### 2.2 Unlabeled real video dataset (small, for evaluation only)
- A folder of long real clips (your VR footage).
- Used strictly for qualitative evaluation (visual checks) to verify stability learned on TartanAir generalizes.
- No training is performed on this data due to lack of camera poses.

### 2.3 Supervised Sim-to-Real dataset: TartanAir v2
- Used for Stage 2 (long-sequence stability).
- Contains: RGB, GT depth, poses, intrinsics.
- Critical: unlike real video, this dataset allows r_warp and L_temp because poses are known, so the model learns stability mechanisms before evaluation on real footage.

---

## 3. Data loader design (stream-safe)

True streaming (Stage 1; required)
- iterate trajectories in order (per-sequence streaming)
- process frame-by-frame or in fixed chunk sizes for throughput; carry state across boundaries without overlap or mid-sequence reset
- maintain per-trajectory state dict:
  state[trajectory_id] = ssm_state
- detach state only at trajectory boundaries
- reset state on trajectory boundary (cut/discontinuity reset is a future extension)
- allow periodic state decay to stabilize long sequences
- implementation: `SSMStreamingDataset` + `scripts/ssm/train_ssm_refiner_streaming.py` (auto-sized windows)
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

### 4.1 Low-res input pack (8ch)

X_low_t = concat[
  ρ_pro_low_t,
  ĉ_depth_low_t,
  ĉ_covis_low_t,
  ê_u_low_t,
  r_warp_low_t,
  Y_low_t,
  gY_low_t,
  f_flicker_low_t
]  -> (B,8,H_low,W_low)

Definitions:
- ê_u_low_t: normalize/clamp to [0,1] using percentile scaling
- Cap ê_u to a functionally relevant max (e.g., 10 px) before scaling so outliers do not skew inputs.
- ê_u represents expected reprojection error severity and should bias the SSM toward conservative updates when large, even if covisible.
- r_warp_low_t = |ρ_pro_low_t − W_{t-1→t}(ρ_pro_low_{t-1})|
- r_warp uses poses + intrinsics; compute at low-res for speed
- poses are required to compute r_warp
- f_flicker_low_t: normalize/clamp to [0,1] (flicker likelihood)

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
- Optional RGB encoder early features Frgb_t (stride 1 or 2) or a downsampled variant to H_low x W_low

Mask predictor head:
- Output 1: Δρ_low_t (1 x H_low x W_low) — coarse residual
- Output 2: upsample_mask_t ((s*s*9) x H_low x W_low), where s = H/H_low (default 8)
  - Each low-res cell predicts an s x s grid of 3x3 mixing weights (9 per high-res pixel)
  - For s=8, the mask channel count is 64*9 = 576
  - Ensure the mask head includes a hidden layer (e.g., 256ch) before projecting to the high-dimensional mask space

Convex combination (differentiable op):
- Softmax the 9 weights for each high-res pixel so they sum to 1
- Unfold Δρ_low_t into 3x3 neighborhoods
- For each high-res pixel p, take the weighted sum of its 3x3 low-res neighbors
- Δρ_up_t[p] = sum_i (weights_i * neighbor_i)

Notes:
- Guarantees local-range outputs (no extreme hallucinations).
- Sharp edges are possible by concentrating weight on a single neighbor.
- Use `unfold` or a small custom CUDA kernel; unfold is fast enough for inference.

---

## 5. Losses (supervised + motion-compensated temporal + residual honesty)

Train primarily in ρ-space.

Total:
L_total = L_gt
        + λ_temp L_temp
        + λ_anchor L_anchor
        + λ_res_gate L_res_gate
        + λ_drift L_drift
        + λ_smooth L_smooth
        + λ_edge_align L_edge_align
        + λ_edge_static L_edge_static

### 5.1 Ground truth accuracy
L_gt = mean( m_gt · |ρ_final − ρ_gt| )

### 5.2 Motion-compensated temporal consistency (required)
Avoid naive per-pixel temporal diffs; use warping and covisibility.

Warp operator using GT geometry:
- ρ_prev_warp = W_{t-1→t}(ρ_final_{t-1})
- ρ_gt_prev_warp = W_{t-1→t}(ρ_gt_{t-1})

Define flicker-aware weights:
w_temp = m_covis · clamp(1 + γ · f_flicker_t, 1, w_max)
γ small (e.g., 0.5), w_max ~ 2
Notes:
- Do not suppress warp-aligned motion: if the warp explains the change (r_warp is low), avoid extra smoothing even if f_flicker is high.
- f_flicker is a soft cue; m_covis and warp consistency are the primary gates.

Temporal loss (match GT temporal behavior; requires poses/intrinsics already used for warps):
L_temp = mean( w_temp · |(ρ_final_t − ρ_prev_warp) − (ρ_gt_t − ρ_gt_prev_warp)| )

### 5.3 Confidence-weighted teacher anchor (do no harm)
Preserve Depth Pro where it is likely correct.

Let w_anchor = stopgrad(c_final_full).

Low-frequency anchor (avoid double-counting with residual gate):
- define blur(·) as a fixed low-pass filter
- L_anchor = mean( m_gt · w_anchor · |blur(ρ_final) − blur(ρ_pro)| )

### 5.4 Residual gating (make corrections explicitly confidence-shaped)
If Depth Pro is accurate, residual should be near zero.

L_res_gate = mean( m_gt · stopgrad(c_final_full) · |Δρ_up| )
Notes:
- If the model under-corrects, relax this term by lowering λ_res_gate or squaring confidence (stopgrad(c_final_full)^2) to reduce the penalty in mid-confidence regions.

This complements L_anchor and protects fine detail.

### 5.5 Drift controller (locks metric scale)
Penalize low-frequency bias on trusted pixels.

Trusted mask:
m_trust = stopgrad(c_final > 0.8) · m_gt

Per-frame trusted statistic (robust to near-camera heavy tails):
μ_t = trimmed_mean(ρ_final | m_trust, drop top/bottom 5%)

Low-frequency drift loss (Δ frames apart):
L_drift = |μ_t − μ_{t-Δ}|^2
Choose Δ like 16 or 32.

### 5.6 Edge-aware smoothness on residual
Prefer smoothing Δρ, not full ρ.

L_smooth = mean( |∇Δρ_up| · exp(−α gY_full) )
α ~ 10.

### 5.7 Edge alignment / no-new-edges loss (keeps learned upsampling honest)
Penalize residual edges in flat RGB regions (prevents halos and spurious boundaries).

Flat-region mask:
m_flat = 1 where gY_full < τ_flat else 0

Then:
L_edge_align = mean( m_flat · |∇Δρ_up| )

Suggested start:
- τ_flat = 0.03 (tune per luminance scaling)

---

## 6. Separate static stability from motion correctness (edge boiling control)

Motion-compensated L_temp prevents smoothing real motion under known camera motion (supervised).
For real video self-training (no GT/poses), add stability only where the world is stable.

### 6.1 Static-region mask (real-video)
Goal: detect static geometry to enforce strict temporal consistency L_static when poses are unreliable or unavailable (fallback to L_temp).
Also handle true static regions under lighting changes (e.g., moving shadows).
m_static = 1 where (pick one, or combine):
- SSIM(Y_t, Y_{t-1}) > τ_ssim (robust to illumination changes)
- feature distance < τ_feat using a shallow encoder (e.g., frozen VGG/ResNet features)
- fallback luminance heuristic: |Y_t − Y_{t-1}| < τ_Y and |gY_t − gY_{t-1}| < τ_edge_change
Else 0

Suggested start:
- τ_ssim = 0.9
- τ_feat = 0.1 (normalize feature distance)
- τ_Y = 0.02
- τ_edge_change = 0.02

### 6.2 Stable-edge mask (real-video)
Target edge boiling: if RGB edges are stable, depth edges should be stable.

m_edge_stable = 1 where:
- gY_t > τ_edge
- |gY_t − gY_{t-1}| < τ_edge_delta
Else 0

Suggested start:
- τ_edge = 0.05
- τ_edge_delta = 0.02

### 6.3 Edge stability loss (very important for VR)
L_edge_static = mean( m_edge_stable · |gρ_final_t − gρ_final_{t-1}| )

Where gρ_final_t = |∇ρ_final_t|.

Usage:
- In Stage 2 (TartanAir): use a meaningful weight (this is the main Sim-to-Real anti-boil term).
- In supervised training: use a small weight (e.g., λ_edge_static=0.05) as a regularizer (helps shimmer).

---

## 7. Long-video consistency (VDA-like behavior, low scope)

### 7.1 Streaming inference with state carry (inference)
Process long videos by carrying state frame-by-frame or in fixed chunk sizes for throughput:
- state is continuous across the full sequence (no overlap or mid-sequence reset in the core path)

### 7.2 Keyframe re-anchoring (prevents state drift)
Every K frames (e.g., K=120), apply a keyframe anchor:
ρ_final(t_k) ← lerp(ρ_final(t_k), ρ_pro(t_k), w_key)
where w_key = stopgrad(c_final)

Re-locks to a trusted metric reference periodically.

---

## 8. Input corruption (match real Depth Pro artifacts)

Avoid only Gaussian noise. Inject structured corruption on ρ_pro_low input:
- global scale jitter: ρ' = s·ρ (s ~ lognormal)
- low-frequency bias field: ρ' = ρ + b(x) (smooth field)
- edge-local jitter: perturb near depth edges
- temporal breathing: slowly varying s(t) within a clip

Keep corruption mild.

---

## 9. Training plan (staged)

Stage 1: supervised streaming training (Hypersim) [required]
Intent: teach true streaming behavior + state carry on clean GT data.
- stream sequences with continuous state carry (no overlap/mid-sequence resets)
- per-trajectory state dict; no overlap or mid-sequence resets in the core path
- use longer windows/chunks (auto-sized) to expose long context
- keep L_gt/L_temp/L_anchor strong; modestly increase drift/edge stability if needed
- focus on matching streaming inference behavior (state decay + keyframe anchoring optional)
- add state dropout: randomly zero SSM state with prob p (e.g., 0.1) at random timesteps to harden recovery

Stage 2: long-sequence stability training (domain gap closure)
Intent: long clips → learn long-run stability and domain robustness (flicker/edge-boil suppression, drift control).
Dataset: TartanAir v2 long sequences with GT depth plus camera intrinsics and poses.
Benefit: still high-quality videos with depth GT, but also has intrinsics (similar to Hypersim) and longer sequences.
Therefore:
- r_warp is computed from poses + intrinsics (no zero defaults)
- motion-compensated L_temp (GT-warp temporal loss) is enabled
- m_covis can be computed and used for temporal weighting
Compared to Stage 1:
- use much longer sequences (hundreds–thousands of frames)
- increase λ_static/λ_edge_static/λ_drift relative to λ_gt
- optionally add compression/exposure jitter to mimic real video
Precompute per frame:
- Depth Pro ρ_pro
- confidence maps ĉ_depth, ĉ_covis, ê_u, f_flicker, c_final (via ConfidenceNet)
- m_covis_{t-1→t} masks and any warp inputs needed for r_warp/L_temp
L_temp + r_warp enforce motion-compensated temporal consistency; emphasize stability losses to suppress flicker/edge boil without smearing real motion.
f_flicker is predicted by ConfidenceNet and treated as a soft cue; it is not assumed to be perfectly accurate and is always combined with anchor and residual gating.

Stage 3: real-video qualitative evaluation (no training)
Intent: visually verify stability/generalization on real VR footage without poses.

Stage 2 losses (poses available):
- L_gt = mean( m_gt · |ρ_final − ρ_gt| )
- L_temp (motion-compensated) as in Stage 1
- L_anchor_real = mean( stopgrad(c_final) · |ρ_final − ρ_pro| )
- L_res_gate_real = mean( stopgrad(c_final) · |Δρ_up| )
- L_static = mean( m_static · |ρ_final_t − ρ_final_{t-1}| )
- L_edge_static (stable edges): mean( m_edge_stable · |gρ_final_t − gρ_final_{t-1}| )
- L_drift (trusted mean stability)

Total Stage 2 loss:
L_stage2 = λ_gt L_gt
        + λ_temp L_temp
        + λ_anchor_real L_anchor_real
        + λ_res_gate_real L_res_gate_real
        + λ_static L_static
        + λ_edge_static L_edge_static
        + λ_drift L_drift

Goal:
- stability over minutes with motion-compensated correction (but lower weight on per-frame L_gt)
- reduce flicker and edge boil where RGB is stable
- limit long-run drift and over-corrections
- adapt to real-video noise/compression

---

## 10. Runtime inference (streaming)

Per frame:
- RGB_t
- Depth Pro output ρ_pro_t
- confidence maps ĉ_depth_t, ĉ_covis_t, ê_u_t, f_flicker_t, c_final_t

Loop:
- process in fixed chunk sizes with continuous state carry (no per-frame Python loops)
- apply keyframe re-anchoring every K frames

State hygiene:
- periodic soft state decay every R frames:
  ssm_state ← (1−β)·ssm_state
  β ~ 0.05, R ~ 256–512

Reset state on (future extension):
- scene cut
- discontinuity
- manual resets if needed

---

## 11. VideoMamba state plumbing plan (implementation)

Goal:
- VideoMamba.forward(x, state=(conv_state, ssm_state), return_state=True) carries conv + SSM state
- streaming inference (chunked) matches full-sequence inference

Steps:
1) pass explicit state=(conv_state, ssm_state) through wrapper blocks
3) ensure state shape matches token batching:
   - if using (B*N_patches, T, C) tokens, state is per token stream
4) detach state at trajectory boundaries during training; if memory forces chunking, use the Future extensions plan
5) determinism test:
   - run a sequence in one shot
   - run same sequence streamed with chunked state carry
   - outputs match within tolerance
   - script: `scripts/ssm/check_ssm_streaming_determinism.py`
Notes:
- Ensure conv_state is cached and restored alongside ssm_state; missing conv_state causes chunk-boundary glitches.
- On the first chunk of a stream, explicitly initialize the state to zeros; do not pass None.

---

## 12. Evaluation (VR-first)

Baselines:
- raw Depth Pro
- EMA / temporal median on ρ_pro

Metrics:
- MAE in ρ-space (masked)
- motion-compensated temporal stability (Hypersim, `temporal_stability_mc`)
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
- verify low c_final regions are treated conservatively

## 13. Future extensions (only if needed)

- Memory-constrained training: chunked truncated BPTT with state resets between chunks
- Overlap blending + L_overlap to suppress chunk boundary artifacts when chunked training is used
- Chunk boundary error metric for overlap-based training runs
- Cut/discontinuity detection to trigger automatic state resets
- Flicker-biased residual boost: Δρ_low_t = Δρ_low_t · (1 + κ · f_flicker_low_t), κ ~ 0.3-0.5

---

## TODO checklist

Data
- [ ] Hypersim loader with intrinsics and poses
- [ ] Precompute Depth Pro outputs (ρ_pro)
- [ ] Precompute confidence maps (ĉ_depth, ĉ_covis, ê_u, f_flicker, c_final)
- [ ] Compute m_gt and m_covis masks
- [ ] Collect unlabeled real long clips (evaluation only)
- [ ] Build SSIM/feature-based m_static for Stage 2 regularization

Model
- [ ] Feature builder X_low_t (8ch pack)
- [ ] Spatial encoder
- [ ] Patchify + temporal VideoMamba core (stateful)
- [ ] Residual head with clamp
- [ ] Learned convex upsampling (RAFT-style)

Losses
- [ ] L_gt (ρ-space)
- [ ] motion-compensated L_temp (GT warp + covisibility)
- [ ] confidence-weighted L_anchor
- [ ] residual gating L_res_gate
- [ ] low-frequency drift loss L_drift
- [ ] edge-aware residual smoothness L_smooth
- [ ] no-new-edges loss L_edge_align
- [ ] stable-edge loss L_edge_static (Sim-to-Real critical)

Training
- [ ] Stage 1 supervised (streaming, continuous state carry)
- [ ] Stage 2 long-sequence stability training (TartanAir v2; poses+intrinsics available)
- [ ] Add state dropout during training to harden state recovery

Runtime
- [x] streaming state carry (chunked, continuous state)
- [ ] keyframe re-anchoring every K frames
- [x] periodic state decay + interval-based resets

Evaluation
- [x] motion-compensated temporal stability metric + baseline comparisons (Depth Pro, EMA)
- [x] per-frame Depth Pro vs refined quality curves (and EMA)
- [x] optional curves plotting + dataset summary (regression tracking)
- [ ] qualitative real-video stability review (no poses)

Engineering
- [x] VideoMamba stateful conv + SSM streaming (chunked)
- [x] streamed vs full-sequence determinism test (stateful)
- [ ] Cap ê_u input (e.g., 10 px) before scaling to avoid outlier skew
