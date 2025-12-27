# ssm_todo.md — Depth Pro → Video Metric Depth (Stateful VideoMamba Refiner, Supervised + Real-Video Self-Training)

A residual, motion-aware, metric-preserving temporal refiner for VR video depth.

Core approach:
- Depth Pro provides strong per-frame metric depth.
- We refine temporally to reduce flicker and correct errors, but keep a strict do-no-harm posture via confidence-weighted anchoring and residual gating.
- Supervised training uses Hypersim GT depth with motion-compensated temporal losses.
- A small self-training stage on unlabeled real video improves generalization without heavy machinery.
- Long-video consistency uses overlap stitching + keyframe re-anchoring + state hygiene.

We use VideoMamba as the temporal SSM backbone, and modify it to support true streaming by plumbing an ssm_state through selective_scan.

---

## 0. Goals and constraints

Goals:
1) Reduce flicker without ghosting.
2) Correct errors where temporal evidence supports it.
3) Preserve metric scale and avoid low-frequency drift (breathing).
4) Streaming inference on long videos with chunking and state carry.
5) Improve VR warping quality downstream (fewer artifacts, less edge boiling).

Constraints:
- Depth Pro is frozen.
- Refinement is residual on inverse depth ρ.
- Confidence maps gate correction strength and anchoring.
- Only residual is guided-upsampled, never the full depth.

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
- gΔρ_t = |∇Δρ_guided_t| (residual edge magnitude)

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
- Δρ_guided(x,t): guided-upsampled residual (full-res)
- ρ_final = ρ_pro + Δρ_guided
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

### 2.2 Unlabeled real video dataset (small, for self-training)
- A folder of long real clips (your VR footage + any allowed clips)
- For each frame:
  - RGB_t
  - Depth Pro output ρ_pro_t
  - confidence maps (ĉ_depth, ĉ_covis, ê_u, f_flicker; run ConfidenceNet)
  - poses (required for r_warp)

No GT needed.

---

## 3. Data loader design (stream-safe)

Mode A: windowed warmup (debug-only)
- sample clips of length T_clip = 8–16
- reset state per clip
- backprop through clip

Mode B: true streaming (required; core architecture behavior)
- iterate trajectories in order (per-sequence streaming)
- chunk length T_chunk = 16–32 with overlap T_overlap = 8
- maintain per-trajectory state dict:
  state[trajectory_id] = ssm_state
- detach state between chunks (truncated BPTT)
- reset state on trajectory boundary or discontinuity
- allow periodic state decay to stabilize long sequences

Key requirement:
- never mix state across unrelated sequences.

---

## 4. Model architecture (residual inverse depth + temporal VideoMamba)

High-level:
- build low-res per-frame input X_low_t
- spatial encoder -> features F_t
- temporal VideoMamba core integrates over time with streaming state
- residual head predicts Δρ_low_t
- guided upsampling produces Δρ_guided_t
- output ρ_final_t = ρ_pro_t + Δρ_guided_t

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
- ê_u_low_t: normalize/clamp to [0,1] (percentile or fixed scale)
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

Pipeline:
1) Patchify F_t into tokens:
   tokens_t: (B, N_patches, C_feat)
2) Stack over time:
   tokens: (B, T, N_patches, C_feat)
3) Reshape:
   (B*N_patches, T, C_feat)
4) Run temporal Mamba with state carry across chunks:
   (y_tokens, ssm_state_out) = VideoMamba(tokens, ssm_state_in)
5) Reshape back to per-frame feature maps.

### 4.4 Residual head and safety clamp
Per frame:
- Δρ_low_t = Head(F_temporal_t) -> (B,1,H_low,W_low)

Optional flicker bias (soft permission to correct):
- Δρ_low_t = Δρ_low_t · (1 + κ · f_flicker_low_t)
- κ ~ 0.3-0.5

Clamp to prevent catastrophic corrections:
- Δρ_low_t = tanh(Δρ_low_t / s) * s
Choose s based on expected max correction in ρ-space.

### 4.5 Guided upsampling (differentiable)
- upsample Δρ_low to full-res
- apply guided filter / deep guided filtering using RGB/Y edges
- output Δρ_guided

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
        + λ_overlap L_overlap
        + λ_edge_static L_edge_static

### 5.1 Ground truth accuracy
L_gt = mean( m_gt · |ρ_final − ρ_gt| )
Optionally use Huber.

### 5.2 Motion-compensated temporal consistency (required)
Avoid naive per-pixel temporal diffs; use warping and covisibility.

Warp operator using GT geometry:
- ρ_prev_warp = W_{t-1→t}(ρ_final_{t-1})
- ρ_gt_prev_warp = W_{t-1→t}(ρ_gt_{t-1})

Define flicker-aware weights:
w_temp = m_covis · clamp(1 + γ · f_flicker_t, 1, w_max)
γ small (e.g., 0.5), w_max ~ 2

Option A (simple):
L_temp = mean( w_temp · |ρ_final_t − ρ_prev_warp| )

Option B (match GT temporal behavior; safer):
L_temp = mean( w_temp · |(ρ_final_t − ρ_prev_warp) − (ρ_gt_t − ρ_gt_prev_warp)| )

Use option B if you have poses/intrinsics.

### 5.3 Confidence-weighted teacher anchor (do no harm)
Preserve Depth Pro where it is likely correct.

Let w_anchor = stopgrad(c_final_full).

L_anchor = mean( m_gt · w_anchor · |ρ_final − ρ_pro| )

### 5.4 Residual gating (make corrections explicitly confidence-shaped)
If Depth Pro is accurate, residual should be near zero.

L_res_gate = mean( m_gt · stopgrad(c_final_full) · |Δρ_guided| )

This complements L_anchor and protects fine detail.

### 5.5 Drift controller (locks metric scale)
Penalize low-frequency bias on trusted pixels.

Trusted mask:
m_trust = stopgrad(c_final > 0.8) · m_gt

Per-frame trusted mean:
μ_t = mean(m_trust · ρ_final) / (mean(m_trust)+ε)

Low-frequency drift loss (Δ frames apart):
L_drift = |μ_t − μ_{t-Δ}|^2
Choose Δ like 16 or 32.

### 5.6 Edge-aware smoothness on residual
Prefer smoothing Δρ, not full ρ.

L_smooth = mean( |∇Δρ_guided| · exp(−α gY_full) )
α ~ 10.

### 5.7 Edge alignment / no-new-edges loss (keeps guided upsampling honest)
Penalize residual edges in flat RGB regions (prevents halos and spurious boundaries).

Flat-region mask:
m_flat = 1 where gY_full < τ_flat else 0

Then:
L_edge_align = mean( m_flat · |∇Δρ_guided| )

Suggested start:
- τ_flat = 0.03 (tune per luminance scaling)

---

## 6. Separate static stability from motion correctness (edge boiling control)

Motion-compensated L_temp prevents smoothing real motion under known camera motion (supervised).
For real video self-training (no GT/poses), add stability only where the world is stable.

### 6.1 Static-region mask (real-video)
m_static = 1 where:
- |Y_t − Y_{t-1}| < τ_Y
- |gY_t − gY_{t-1}| < τ_edge_change
Else 0

Suggested start:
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
- In real-video self-training: use a meaningful weight (this is the main anti-boil term).
- In supervised training: use a small weight (e.g., λ_edge_static=0.05) as a regularizer (helps shimmer).

---

## 7. Long-video consistency (VDA-like behavior, low scope)

### 7.1 Overlap chunking + stitching (inference)
Process long videos with overlap:
- T_chunk = 32, T_overlap = 8

For overlap region, blend outputs between consecutive chunks with a ramp α(s):
ρ_out = α(s)·ρ_chunkA + (1−α(s))·ρ_chunkB

Prevents boundary flicker at chunk edges.

### 7.2 Keyframe re-anchoring (prevents state drift)
Every K frames (e.g., K=120), apply a keyframe anchor:
ρ_final(t_k) ← lerp(ρ_final(t_k), ρ_pro(t_k), w_key)
where w_key = stopgrad(c_final) or (c_final > 0.8)

Re-locks to a trusted metric reference periodically.

### 7.3 Overlap consistency loss (training)
Simulate chunking during training:
- run the same clip in two overlapping chunks
- enforce overlap agreement:
L_overlap = mean( m_gt · |ρ_overlap_A − ρ_overlap_B| )

Trains away chunk boundary artifacts.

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

Stage 1: supervised windowed training (Hypersim)
- T_clip = 8–16, no cross-clip state
- losses:
  - L_gt + L_temp + L_anchor + L_res_gate + L_drift + L_smooth + L_edge_align
  - L_edge_static (small weight, e.g., λ_edge_static=0.05)
- include structured corruption

Stage 2: supervised streaming training (Hypersim) [required]
- T_chunk=16–32 with overlap
- per-trajectory state dict + truncated BPTT
- add L_overlap
- keep anchors and residual gating strong to prevent over-correction

Stage 3: unlabeled real-video self-training (domain gap closure)
Dataset: long real clips, no GT.
f_flicker is predicted by ConfidenceNet and treated as a soft cue; it is not assumed to be perfectly accurate and is always combined with anchor and residual gating.

Real-video losses:
- L_static = mean( m_static · |ρ_final_t − ρ_final_{t-1}| )
- L_edge_static (stable edges): mean( m_edge_stable · |gρ_final_t − gρ_final_{t-1}| )
- L_anchor_real = mean( stopgrad(c_final) · |ρ_final − ρ_pro| )
- L_res_gate_real = mean( stopgrad(c_final) · |Δρ_guided| )

Total real-video loss:
L_real = λ_static L_static
       + λ_edge_static L_edge_static
       + λ_anchor_real L_anchor_real
       + λ_res_gate_real L_res_gate_real

Goal:
- teach stability under real compression/noise
- prevent hallucination with strong anchor and residual gating
- suppress edge boiling explicitly

---

## 10. Runtime inference (streaming)

Per frame:
- RGB_t
- Depth Pro output ρ_pro_t
- confidence maps ĉ_depth_t, ĉ_covis_t, ê_u_t, f_flicker_t, c_final_t

Loop:
- process in chunks with overlap stitching
- carry ssm_state across chunks
- apply keyframe re-anchoring every K frames

State hygiene:
- periodic soft state decay every R frames:
  ssm_state ← (1−β)·ssm_state
  β ~ 0.05, R ~ 256–512

Reset state on:
- scene cut
- discontinuity
- manual resets if needed

---

## 11. VideoMamba state plumbing plan (implementation)

Goal:
- VideoMamba.forward(x, ssm_state=None) returns (y, ssm_state_out)
- chunked inference matches full-sequence inference

Steps:
1) locate selective_scan call (math kernel)
2) verify kernel supports initial_state and returns final_state
3) add ssm_state plumbing:
   - top-level forward takes ssm_state
   - pass through wrapper blocks to selective_scan(initial_state=ssm_state)
   - return final_state back up
4) ensure state shape matches token batching:
   - if using (B*N_patches, T, C) tokens, state is per token stream
5) detach state between chunks during training
6) determinism test:
   - run a sequence in one shot
   - run same sequence chunked with state carry
   - outputs match within tolerance

---

## 12. Evaluation (VR-first)

Baselines:
- raw Depth Pro
- EMA / temporal median on ρ_pro

Metrics:
- MAE in ρ-space (masked)
- motion-compensated temporal stability (Hypersim)
- chunk boundary error (overlap A vs overlap B)
- drift metric: variance of μ_t over long sequences
- edge boiling metric: mean(|gρ_final_t − gρ_final_{t-1}|) on stable edges

Downstream VR proxy:
- warp artifact proxy: hole area, disocclusion artifacts
- visual checks: thin structures, disocclusions, speculars, screens

Confidence alignment:
- verify high ĉ_depth / ĉ_covis regions get small |Δρ|
- verify low c_final regions are treated conservatively

---

## TODO checklist

Data
- [ ] Hypersim loader with intrinsics and poses
- [ ] Precompute Depth Pro outputs (ρ_pro)
- [ ] Precompute confidence maps (ĉ_depth, ĉ_covis, ê_u, f_flicker, c_final)
- [ ] Compute m_gt and m_covis masks
- [ ] Collect unlabeled real long clips

Model
- [ ] Feature builder X_low_t (8ch pack)
- [ ] Spatial encoder
- [ ] Patchify + temporal VideoMamba core (stateful)
- [ ] Residual head with clamp
- [ ] Differentiable guided upsampling

Losses
- [ ] L_gt (ρ-space)
- [ ] motion-compensated L_temp (GT warp + covisibility)
- [ ] confidence-weighted L_anchor
- [ ] residual gating L_res_gate
- [ ] low-frequency drift loss L_drift
- [ ] edge-aware residual smoothness L_smooth
- [ ] no-new-edges loss L_edge_align
- [ ] overlap consistency loss L_overlap
- [ ] stable-edge loss L_edge_static (real-video critical)

Training
- [ ] Stage 1 supervised (windowed)
- [ ] Stage 2 supervised (streaming + overlap)
- [ ] Stage 3 real-video self-training (static mask + stable edges + anchor)

Runtime
- [ ] chunking with overlap blending
- [ ] keyframe re-anchoring every K frames
- [ ] periodic state decay
- [ ] reset logic at cuts/discontinuities

Engineering
- [ ] VideoMamba selective_scan ssm_state plumbing
- [ ] chunked vs full-sequence determinism test
