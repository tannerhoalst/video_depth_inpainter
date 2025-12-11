# ssm_todo.md — Depth Pro → Video Metric Depth (Temporal + Stereo Ready)

A residual, motion-aware, metric-preserving temporal refiner for VR video depth, with stereo-trained confidence, explicit anti-flicker / anti-drift objectives, and **stateful** temporal modeling.

---

# Goal

Extend **Apple’s Depth Pro** to *video* by adding a temporal SSM residual smoother that:

- preserves **metric scale** (Depth Pro depth in meters is sacred),
- keeps **per-frame accuracy**,
- **reduces flicker** (penalize high-frequency temporal noise),
- avoids **global breathing / drift** (low-frequency wobble),
- sharpens and **respects edges** (no fins/webbing across RGB boundaries),
- uses a **stereo-supervised confidence map** ĉ(x,t) from a 3-frame ConfidenceNet on top of Depth Pro,
- becomes a **drop-in module** for VR stereo warping / inpainting.

**Teacher is frozen.** The student predicts small residual ΔD only.  
Confidence ĉ(x,t) is precomputed by the `confidence_todo.md` pipeline.

---

# Phase 0 — Setup, Baselines & Anti-Collapse Strategy

- [ ] Verify **Depth Pro** single-frame inference:
  - [ ] correct camera intrinsics passed
  - [ ] confirm output depth is **metric (meters)**
  - [ ] fix canonical input resolution (e.g. 512×512 / 768×768)

- [ ] Implement baseline temporal filters:
  - [ ] EMA
  - [ ] temporal bilateral
  - [ ] measure static-region variance → flicker baseline

- [ ] Integrate **ConfidenceNet** (stereo-trained):
  - [ ] implement `confidence_inference.py` for 3-frame windows
  - [ ] load (D_{t−1}, D_t, D_{t+1}, I_{t−1}, I_t)
  - [ ] produce ĉ(x,t)
  - [ ] define c(x,t) = ĉ(x,t) in all later phases

- [ ] Install dependencies:
  - [ ] Torch + CUDA, Depth Pro
  - [ ] **VMamba / Mamba-IR** (Must use 2D Selective Scan kernels, not vanilla 1D Mamba)
  - [ ] decord / PyAV, einops, tqdm, ffmpeg

- [ ] Anti-collapse strategy for SSM (ΔD ≡ 0 & flicker-denial):

  - **GT / pseudo-GT for stability:**
    - [ ] Hypersim GT slices downloaded
    - [ ] sanitize RGB + depth + intrinsics
    - [ ] build manifests with GT fields
    - [ ] add GT mix (5–10%)

  - **Teacher jitter (already planned):**
    - [ ] D_in = s * D_teacher + ε
    - [ ] s ∈ [0.97, 1.03], ε small Gaussian
    - [ ] train student to reconstruct clean D_teacher

  - **NEW: Denoising Objective (synthetic flicker injection):**
    - [ ] On Hypersim GT and **stable Depth Pro chunks**:
      - [ ] Select windows that are visually stable (low motion) or known GT.
      - [ ] Construct *noisy* teacher input:
        - D_noisy[t] = D_clean[t] + n_t(x)
        - n_t(x) can be:
          - white noise with small σ proportional to depth
          - low-frequency Perlin noise patterns that vary frame-to-frame
          - temporal “salt-and-pepper flicker” in low-confidence-like regions
      - [ ] Feed D_noisy as `D_in` to the SSM (and its low-res version).
      - [ ] Supervise against **clean** D_clean / D_teacher_mean:
        - L_denoise = |D_final − D_clean| (log-depth or linear)
      - [ ] Mix denoising batches in (e.g. 10–20%) so the network learns:
        - “Noisy input does **not** mean ‘do nothing’ — it means ‘denoise and smooth’.”

  - **Logging & diagnostics:**
    - [ ] log collapse indicators:
      - mean |ΔD|
      - % of pixels with tiny |ΔD|
      - correlation(|ΔD|, 1 − c(x)) → expect larger residuals where c is low
    - [ ] log denoising effectiveness:
      - on synthetic-flicker batches, measure error vs clean D_clean

- [ ] Temporal window pattern:
  - [ ] length N = 12
  - [ ] overlap To = 6 (for training)
  - [ ] stride Δk = 6

---

# Phase 1 — Precomputation  
(Depth Pro Teacher + Confidence Maps + Motion Guidance)

- [ ] Script: `scripts/precompute_depthpro_with_confidence.py`
  - [ ] decode frames
  - [ ] compute/adjust intrinsics to resized resolution
  - [ ] run Depth Pro → save `D_teacher_t`
  - [ ] run ConfidenceNet:
    - 3-frame windows → c_t(x)
    - handle boundaries (t=0 and t=T−1) via neighbor/EMA
  - [ ] downsample depth + confidence for SSM (×2 or ×4)
  - [ ] precompute guidance edges:
    - RGB Sobel/Laplacian
    - teacher depth edges
    - optional confidence gradients
  - [ ] save manifest with:
    - RGB paths
    - teacher depth paths
    - confidence paths
    - intrinsics

---

# Phase 2 — Dataset & Stateful Streaming

We use a **Multi-Lane Stateful IterableDataset** to allow proper "Truncated BPTT" training without shuffling artifacts.

- [ ] `transforms.py`:
  - [ ] resize/pad RGB + depth (camera-aware)
  - [ ] preserve depth scale
  - [ ] generate RGB-low and depth-low
  - [ ] downsample confidence → `conf_low`
  - [ ] record mapping tensor **M** for upsampling (scales + offsets)

- [ ] `dataset_video.py` (The "Proper" Stateful Loader):
  - [ ] **Type:** `torch.utils.data.IterableDataset` (not standard Dataset).
  - [ ] **Logic:** Maintains `B` parallel "streamers" (lanes).
    - Each lane plays a random video from start to finish.
    - When a video ends, the lane immediately loads a new random video.
  - [ ] **Outputs per step:**
    - `batch_data`: [B, Time, C, H, W]
    - `is_new_video`: [B] (Boolean flag, True if the lane just started a new file).
  - [ ] **Augmentation:** Temporal reversal allowed (handled per-video before streaming starts).

---

# Phase 3 — Temporal Refiner Model (VMamba + Stateful Truncated BPTT)

### Inputs (low-res)

- `depth_low`
- `log_depth_low`
- `confidence_low = c(x)`
- `hidden_state_prev` (managed by training loop)

### Architecture

- Multi-scale with:

  - **Stage 1 — Teacher anchor:**
    - keep `D_teacher_full` as metric baseline

  - **Stage 2 — Low-res SSM refinement (Stateful VMamba):**
    - encode `[D_low, logD_low, c_low, (edges_low)]` with a small CNN
    - **VMamba / VideoMamba Block:**
      - **Crucial:** Must use **2D Selective Scan (SS2D)**.
      - *Why:* Vanilla Mamba flattens images to 1D ($H \times W \to L$), destroying vertical adjacency. VMamba scans TL$\to$BR, BR$\to$TL, etc., preserving 2D spatial context.
      - Process N frames.
    - **State Passing Mechanism (Truncated BPTT):**
      - *Input:* Accept `h_prev`.
      - *Logic inside Loop:*
        - `h_prev = h_prev * (1 - is_new_video)` (Reset state if new video).
        - `h_prev = h_prev.detach()` (Stop gradients flowing to previous batch).
      - *Output:* Return `h_curr` to be fed to next batch.
    - output residual `ΔD_low`

  - **Stage 3 — Edge-aware upsampling (Guided Filter):**
    - initial upsample `ΔD_low` → full-res (bilinear)
    - **Edge-aware diffusion / guided upsample:**
      - refine upsampled residual / depth using a **differentiable guided filter** (PyTorch native):
        - Inputs:
          - guide: RGB_full (or its edge map)
          - signal: `upsampled(ΔD_low)`
        - Behavior: Discourage smoothing across strong RGB edges.

  - **Stage 4 — High-res refinement CNN (optional / light):**
    - small CNN taking:
      - `[D_teacher_full, upsampled(ΔD_low)_guided, confidence_full, edges_full]`
    - outputs δD_full (very small, edge-tweaking corrections)
    - final depth:
      `D_final = D_teacher_full + upsampled(ΔD_low)_guided + δD_full`

---

# Phase 4 — Losses (Confidence-Weighted + Drift-Control)

We explicitly attack "Do Nothing" collapse, Drift, and Frequency noise.

Total loss family:
`L_total = L_teacher + λ_temp L_temp + λ_flicker L_flicker + λ_res L_res + λ_var L_var + λ_drift L_drift + λ_denoise L_denoise`

## 1. Teacher-anchored close loss
`L_teacher = Σ_x,t c(x,t) * |log(D_final) − log(D_teacher)|`

## 2. Temporal consistency on residuals
`L_temp`: Penalize `|ΔD_t - ΔD_{t-1}|` weighted by small-change mask and confidence.

## 3. Flicker-Frequency Loss (Temporal Laplacian)
`L_flicker`: Penalize `|Δ²D_final|` (acceleration/jitter) weighted by confidence.
*Goal:* $E_{flicker\_final} \ll E_{flicker\_teacher}$.

## 4. Residual regularization
`L_res`: `λ * c(x,t) * |ΔD|`. Encourage 0 correction where teacher is trusted.

## 5. Anti-collapse variance
`L_var`: Enforce minimum variance of ΔD in low-confidence regions.

## 6. Global Scale-Invariant Drift Loss (Confidence Aware)
`L_drift`: Penalize mean shift, but weighted by reliability.
$$L_{drift} = \left( \text{mean}(c_{window}) \right) \cdot || \text{mean}(D_{final}) - \text{mean}(D_{teacher}) ||^2$$
*Goal:* Prevents breathing/drift, but only anchors to the teacher's scale if the teacher actually knows what it's looking at (High Confidence). If looking at a white wall (Low Confidence), allow the SSM to maintain its own consistent scale.

## 7. Denoising Objective (Synthetic Flicker)
`L_denoise`: `|D_final - D_clean|` (active only on "denoise" batches).

---

# Phase 5 — Training Loop & Self-Distillation

## Phase 5.1 — Epochs 0–5 (Reconstruction & Denoising)
- Focus: `L_teacher`, `L_res`, `L_denoise`.
- Teach model to output valid metric depth and clean up synthetic noise.

## Phase 5.2 — Epochs 6–10 (Smoothing)
- Add: `L_temp`, `L_flicker`.
- Teach model to smooth sequences over time.

## Phase 5.3 — Epochs 11+ (Constraints)
- Add: `L_drift`, `L_var`.
- Lock down scale and prevent low-confidence collapse.

## Phase 5.5 — Self-Distillation Strategy (V1 Upgrade / Bootstrapping)
*Crucial step to tackle real-world flicker where no GT exists.*

1.  **Train v0 Model:** Complete phases 5.1–5.3. The v0 model is good at denoising (learned from synthetic) but might still fight real flicker.
2.  **Generate Pseudo-Clean Targets:**
    - Run v0 inference on the entire training dataset.
    - Result: `D_v0_smooth` (Smoother than Depth Pro, but maybe over-smoothed or imperfect).
3.  **Train v1 Model:**
    - Initialize v1 from v0 weights.
    - **New Teacher:** Replace `D_teacher` (raw Depth Pro) with `D_v0_smooth` in the `L_teacher` loss function.
    - **Logic:** "The average of my previous predictions is cleaner than the raw input."
    - Keep `D_in` as the raw (jittery) Depth Pro input.
    - This explicitly trains v1 to map "Raw Jittery Input" $\to$ "Stable v0 Output", solidifying the smoothing behavior on real data.

---

# Phase 6 — Inference Pipeline (Stateful & Blended)

1. Decode frames & compute intrinsics.
2. **Depth Pro pass:** Get `D_teacher_t`.
3. **ConfidenceNet pass:** Get `c_t(x)`.
4. **State Initialization:** `h_curr = None`.

5. **Streaming/Window Processing:**
   - Divide video into chunks of size N.
   - For each window:
     - Build low-res inputs.
     - **SSM Inference:** `ΔD_low, h_next = Model(input, h_curr)`.
     - **Update State:** `h_curr = h_next` (This effectively gives infinite temporal context).
     - Upsample `ΔD_low` + Guided Filter $\to$ `ΔD_guided`.
     - `D_final = D_teacher + ΔD_guided`.
     - Store result.

6. **Blending (Optional but Recommended):**
   - Even with state passing, subtle jumps can occur at window boundaries.
   - Use small overlap (e.g., 2-4 frames) and blend predictions linearly in the overlap region if strictly necessary.
   - *Note:* With perfect state passing, overlap blending needs are minimized.

7. **Safety Clamp:**
   - Hard clamp `D_final` based on `D_teacher` and Confidence (looser clamp where c is low).

8. **Export:** `.npy` depth and Side-by-Side verification video.

---

# Phase 7 — Evaluation

- **Metrics:**
  - $E_{flicker}$: Compare Temporal Laplacian energy of `D_final` vs `D_teacher`.
  - Drift: Measure low-frequency deviation from teacher mean.
  - Edge Integrity: Visual check for "bleeding" of depth across RGB edges.
- **A/B Test:** Compare v0 (standard training) vs v1 (self-distilled). Expect v1 to be significantly more stable on complex real-world footage.

---

# Phase 8 — Stereo & VR Integration

- Feed refined `D_final` into VR stereo warping.
- Verify comfort (lack of eye strain from temporal noise).

---




⚠️ The "Hidden State" Warning (Crucial for Phase 3)

There is one specific code modification you will likely need to make.

Most open-source Mamba implementations (including this one) are optimized for Training (taking a whole video clip and outputting a classification). They often hide the hidden state inside the CUDA kernel to save memory.

For your "Stateful Streaming" (Option A), you need access to that state.

    The Issue: The default forward(x) usually returns output.

    The Requirement: You need forward(x, previous_state) → (output, new_state).

Action Item: When you install VideoMamba, look at their block definition (usually in models/videomamba.py or similar). You may need to slightly modify the forward signature of the SSM layer to explicitly return the last_state so you can pass it to the next batch.