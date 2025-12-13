# confidence_todo.md — Final Temporal Confidence CNN (Inverse Depth + Weighted Loss)

A lightweight CNN that ingests Depth Pro outputs across **3 frames** (t−1, t, t+1) and an optimized **8-channel feature set**, predicting per-pixel confidence for VR stereo warping.

**Goal:**
Build a small temporal CNN that predicts a high-fidelity confidence map $\hat{c}(x,t) \in [0,1]$.
Training uses **TartanAir V2 (moving drone data)** to learn geometric parallax, while using **Weighted Loss** (Texture) to handle ambiguous surfaces (white walls).

**Key Design Principles:**
- **Dataset:** Trained on **TartanAir V2** (Moving Stereo) to learn motion/parallax.
- **Inference:** Deployed on **Stationary VR Video** (Generalizes well due to physics-based training).
- **Scale Invariance:** All depth metrics are calculated in **Inverse Depth ($\rho$)**.
- **No Flow at Inference:** Temporal reasoning is handled by lightweight difference features and the Context Stem.
- **Weighted Supervision:** Loss is weighted by image texture to ignore unreliable stereo signals.

---

## Concept & Notation

Depth model is fixed: **Depth Pro**. We work in **Inverse Depth** space ($\rho = 1/D$).

For each eye and time t:

- $\rho_{pred}(x)$  = Inverse depth predicted by Depth Pro = $1 / (D_{pred}(x) + \epsilon)$
- $\rho_{gt}(x)$    = Ground Truth Inverse Depth (from TartanAir)
- $Y_t(x)$      = Luminance (grayscale) image at t
- $E_{stereo}(x,t)$ = Absolute Error vs Ground Truth: $| \rho_{pred} - \rho_{gt} |$
- $c^*(x,t)$     = Target confidence label derived from Error
- $W_{text}(x,t)$ = Continuous weight [0,1] derived from image texture
- $\hat{c}(x,t)$      = Model’s predicted confidence

---

# Phase 0 — Data Setup (TartanAir V2)

We replace the custom video decoding script with a standard dataset loader, as TartanAir provides pre-extracted frames.

### 0.1 Dataset Preparation
- [ ] **Download:** TartanAir V2 (e.g., `Office` or `Neighborhood` scene).
- [ ] **Structure Verification:** Ensure folders exist for:
  - `image_left/` (RGB)
  - `image_right/` (RGB - needed for stereo context if expanding later)
  - `depth_left/` (Ground Truth Depth)
- [ ] **Script:** `scripts/precompute_tartanair_depthpro.py`
  - Iterate through TartanAir `image_left` folder.
  - Run **Depth Pro** on each image.
  - Save output: `data/tartanair/depth_pro_pred/left_inv_depth_{t:06d}.npy` (Float16).
  - *Note:* We do not need to save RGB (it already exists in the dataset).

---

# Phase 1 — Ground Truth Confidence Labels $c^*(x,t)$

**Why Ground Truth?**
Although our final goal is stereo warping, training on raw warping error introduces noise (occlusion artifacts) that confuses the model. By training on **Ground Truth Error** from TartanAir, we teach the model to detect *actual depth errors* with high precision. This results in a better "Safety Map" for the warping engine at runtime.

### 1.1 True Error Calculation
Script: `scripts/precompute_tartanair_labels.py`

For each frame $t$:
- [ ] **Load Data:** Load `DepthPro_Pred` (Prediction) and `Depth_GT` (Ground Truth) from TartanAir.
- [ ] **Compute Absolute Error:**
  $$E(x,t) = | \rho_{pred}(x,t) - \rho_{gt}(x,t) |$$
  *(Note: Ensure GT is converted to Inverse Depth first to match Depth Pro's output space).*

### 1.2 Texture Weight $W_{text}(x,t)$
We calculate $W_{text}$ to ensure we don't punish the model for errors on textureless walls (where Depth Pro is expected to fail, but the "Inpainting" fallback will handle it).

- [ ] **Compute Gradient Magnitude:** Sobel filter on Grayscale Image $Y_t$.
- [ ] **Map to Weight:**
  $$W_{text}(x,t) = \text{clamp} \left( \frac{\text{Mag}(x,t) - \tau_{\text{low}}}{\tau_{\text{high}} - \tau_{\text{low}}}, 0, 1 \right)$$
  - *Params:* $\tau_{\text{low}} \approx 0.02$, $\tau_{\text{high}} \approx 0.1$.

### 1.3 Soft Labels $c^*(x,t)$
- [ ] **Confidence Label:** Map the error $E(x,t)$ to a confidence $c^*(x,t)$:
  $$c^*(x,t) = \exp \left( - \frac{E(x,t)^2}{2 \sigma_{\rho}^2} \right)$$
  - $\sigma_{\rho} \approx 0.1$ (inverse meters).
  - *Interpretation:* If Error is 0, Confidence is 1.0. If Error is large, Confidence drops to 0.

- [ ] Save: `labels/conf_label_{t}.npy`, `labels/texture_weight_{t}.npy`.

---

# Phase 2 — Input Feature Construction (8-Channel Stack)

Standardize inputs to make the model robust to lighting changes.

### 2.1 Per-frame features
For frames $k \in \{t-1, t, t+1\}$:
- [ ] Compute $\nabla \rho_k(x)$ (spatial inverse-depth gradient magnitude).

### 2.2 Temporal & Scale features
- [ ] **Center Absolute Inverse Depth:** $\rho_t$ (Globally Scaled).
  - Normalization: $\rho_{norm} = \text{clamp}(\rho_t \times 0.5, 0, 1)$.

- [ ] **Temporal Inverse Depth Diffs:**
  - $\rho_{diff, prev} = \rho_t - \rho_{t-1}$
  - $\rho_{diff, next} = \rho_{t+1} - \rho_t$

- [ ] **Temporal Luminance Diffs (Exposure Robust):**
  - Normalize locally: $Y' = (Y - \mu) / (\sigma + \epsilon)$.
  - $Y_{diff, prev} = |Y'_t - Y'_{t-1}|$
  - $Y_{diff, next} = |Y'_{t+1} - Y'_t|$

### 2.3 Final Input Channel Layout (C_in = 8)
1. Frame $t-1$: $[\nabla \rho_{t-1}]$
2. Frame $t$: $[\rho_{norm}, \nabla \rho_t]$ (2 channels)
3. Frame $t+1$: $[\nabla \rho_{t+1}]$
4. Diff Prev: $[\rho_{diff, prev}]$
5. Diff Next: $[\rho_{diff, next}]$
6. Luma Prev: $[Y_{diff, prev}]$
7. Luma Next: $[Y_{diff, next}]$

**Total $C_{in} = 8$ channels.**

---

# Phase 3 — ConfidenceNet Architecture

Lightweight U-Net (Context-Aware).

### 3.1 Context Stem
- Input ($C_{in}=8$) → Conv2d(8, 32)
- **Dilated Block:** Stack 2-3 Conv layers with increasing dilation (e.g., $d=1, 2, 4$) to capture local motion patterns without heavy optical flow.

### 3.2 Encoder-Decoder
- Standard U-Net structure (3-level).
- **Output:** Conv2d(..., 1, k=1) $\rightarrow$ Sigmoid $\rightarrow \hat{c}(x,t) \in [0,1]$.

---

# Phase 4 — Training Loop (The "Soft Switch")

We train the model to trust the Stereo/GT signal ONLY when texture is present.

**Loss Function:**
$$L_{total} = L_{match} + \lambda_{flat} \cdot L_{flat} + \lambda_{grad} \cdot L_{grad}$$

1.  **Match Loss ($L_{match}$):** Where texture is high ($W_{text} \approx 1$), force prediction to match the calculated Confidence Label $c^*$.
    $$L_{match} = \text{mean} \left( W_{text} \cdot | \hat{c} - c^* | \right)$$

2.  **Flat Prior ($L_{flat}$):** Where texture is low ($W_{text} \approx 0$), force confidence to 1.0 (Trust the Prior).
    $$L_{flat} = \text{mean} \left( (1 - W_{text}) \cdot | \hat{c} - 1.0 | \right)$$

3.  **Smoothness:** $L_{grad} = |\nabla \hat{c}|$.

**Params:** $\lambda_{flat} \approx 1.0$, $\lambda_{grad} \approx 0.1$.

---

# Phase 5 — Evaluation

- [ ] **Train/Test Split:** Train on TartanAir "Office", Test on "Neighborhood".
- [ ] **AUSE:** Area Under Sparsification Error (Standard metric).
- [ ] **Generalization Check:**
  - Run the trained model on your **Stationary VR Video**.
  - *Expectation:* It should highlight edges and complex geometry as "Low Confidence" (due to learned physics) if they flicker, while keeping walls "High Confidence".

---

# Phase 6 — Runtime Integration

- [ ] **Input Buffer:** Rolling buffer of 3 inverse depth maps and 2 RGB images for feature computation.
- [ ] **Inference:** Compute $\hat{c}(x,t)$.
- [ ] **Application:** Use $\hat{c}$ to weight the stereo warping in the VR player (blend between Warped View and Fallback View).

---

# Phase 7 — Risks & Mitigation

### 7.1 The "Lazy Student" Risk
**Risk:** TartanAir GT is very clean. The model might just learn to predict 1.0 everywhere if Depth Pro performs too well on this synthetic data.
**Mitigation:**
- **Metric Monitoring:** Track `mean_pred_confidence`.
- **Hard Negative Mining:** If confidence stays >0.98, introduce "Synthetic Jitter" to the input Depth Pro maps (artificially creating errors) and force the model to detect them.