# ssm_todo.md — Depth Pro → Video Metric Depth (TartanAir Supervised)

A residual, motion-aware, metric-preserving temporal refiner for VR video depth.
Because we use **TartanAir V2**, this model is trained in a **Supervised** setting: it learns to take "Raw Depth Pro" inputs and transform them into "Ground Truth" quality depth.

**Goal:**
Train a **Stateful Mamba (VMamba)** network that:
1.  Ingests raw (flickering) Depth Pro outputs.
2.  Uses temporal context (video history) to smooth flicker.
3.  Uses Ground Truth supervision to **correct geometric errors**.
4.  Outputs a stable, metric depth map ready for VR warping.

---

# Phase 0 — Setup & Data

- [ ] **Dependencies:**
  - `VMamba` (2D Selective Scan) / `Mamba-IR`.
  - `TartanAir V2` Dataset (e.g., Office/Neighborhood).

- [ ] **Data Pipeline (TartanAir Loader):**
  - **Inputs:**
    - `D_pro_t`: The raw Depth Pro prediction (Precomputed in Phase 0).
    - `RGB_t`: The raw image.
    - `Confidence_t`: The confidence map (Precomputed in Phase 1).
  - **Target:**
    - `D_gt_t`: The Ground Truth Depth from TartanAir.

---

# Phase 1 — Precomputation

- [ ] Script: `scripts/precompute_tartanair_ssm_inputs.py`
  - Ensure all data is aligned:
    - `data/tartanair/depth_pro/` (Input)
    - `data/tartanair/depth_gt/` (Target)
    - `data/tartanair/confidence/` (Weighting)
  - **Normalization Check:** Ensure `D_pro` and `D_gt` are in the same units (Meters). If TartanAir uses a different scale, calculate a global scale factor to match Depth Pro.
  - **Downsampling:** Pre-save low-res versions (e.g., 512px) for the SSM training to speed up iteration.

---

# Phase 2 — Dataset & Augmentation

**We no longer need "Virtual Panning" because TartanAir features real drone motion.**

- [ ] `dataset_ssm.py` (Stateful Loader):
  - [ ] **Stream Loading:** Load sequences of $N=12$ frames.
  - [ ] **Noise Injection (Robustness):**
    - Even though we have real motion, we still want the model to act as a "Denoiser."
    - Add random Gaussian noise to `D_pro_input` during training.
    - *Goal:* Train model to map `(Depth Pro + Noise)` $\to$ `Ground Truth`.

---

# Phase 3 — Temporal Refiner Model (VMamba)

### Architecture
- **Stage 1 — Teacher Anchor:**
  - `D_pro_input` (The base metric depth).
- **Stage 2 — Low-res SSM refinement (Stateful VMamba):**
  - Inputs: `[D_pro_low, Confidence_low, RGB_low]`
  - **VMamba Block (SS2D):**
    - Processes temporal sequence.
    - Learns to use `Confidence` to decide: "Should I trust the current Depth Pro frame (High Conf), or should I look at the History/Neighbors (Low Conf)?"
    - Uses hidden state `h_prev` passed from previous batch.
  - Output: `ΔD_low` (Residual correction).
- **Stage 3 — Guided Upsampling:**
  - Upsample `ΔD_low` using RGB edges.
- **Output:** `D_final = D_pro_input + ΔD_guided`.

---

# Phase 4 — Losses (Supervised!)

We shift from "Self-Supervised Consistency" to "Ground Truth Accuracy."

$$L_{total} = L_{GT} + \lambda_{temp} L_{temp} + \lambda_{drift} L_{drift}$$

## 1. Ground Truth Accuracy ($L_{GT}$)
The most important loss. Make the output match reality.
$$L_{GT} = || D_{final} - D_{gt} ||_1$$
*Effect:* This forces the model to fix Depth Pro's systematic errors using temporal cues.

## 2. Temporal Consistency ($L_{temp}$)
$$L_{temp} = || \nabla_t D_{final} - \nabla_t D_{gt} ||$$
Penalize flickering that *doesn't exist* in the Ground Truth.
*Note:* We compare against $\nabla_t D_{gt}$ (Ground Truth motion) so we don't accidentally penalize real object motion.

## 3. Drift Loss ($L_{drift}$)
$$L_{drift} = || \text{mean}(D_{final}) - \text{mean}(D_{gt}) ||^2$$
Ensure the global scale stays locked to the metric Ground Truth.

---

# Phase 5 — Training Loop

1.  **Load Batch:** Get 12 frames of [Depth Pro, GT, Confidence].
2.  **Noise Injection:** Add noise to Depth Pro input.
3.  **Forward:** Pass through VMamba.
4.  **Loss:** Compare Output vs Ground Truth.
5.  **State Update:** Detach `h_curr` and save for next batch.

---

# Phase 6 — Inference (Runtime on VR Video)

- [ ] **State Management:**
  - Initialize `h = None`.
  - Process video in chunks.
  - Pass `h` from chunk to chunk.
  - **No Augmentation:** Run on the raw video.
  - **Generalization:** Since the model learned "Physics" from TartanAir (how depth changes when camera moves), it will correctly smooth your stationary VR video without ghosting.