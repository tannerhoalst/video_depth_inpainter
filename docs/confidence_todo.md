# confidence_todo.md — Final Temporal Confidence CNN (Inverse Depth + Weighted Loss)

A lightweight CNN that ingests Depth Pro outputs across **3 frames** (t−1, t, t+1) and an optimized **8-channel feature set**, predicting per-pixel confidence for VR stereo warping.

Goal:
Build a small temporal CNN that predicts a high-fidelity confidence map ĉ(x,t) ∈ [0,1]. Training uses **Weighted Loss** based on image texture, ensuring the model is not penalized when the stereo verification signal is ambiguous (e.g., on white walls).

**Key Design Principles:**
- **Offline Processing:** Full 3-frame lookahead (t−1, t, t+1) is used.
- **Scale Invariance:** All depth metrics are calculated in **Inverse Depth ($\rho$)**.
- **No Flow at Inference:** Temporal reasoning is handled by lightweight difference features and the Context Stem.
- **Weighted Supervision:** Loss is weighted by image texture to ignore unreliable stereo signals.

---

## Concept & Notation

Depth model is fixed: **Depth Pro**. We work in **Inverse Depth** space ($\rho = 1/D$).

For each eye and time t:

- ρ_t(x)      = Inverse depth = 1 / (D_t(x) + ε)
- Y_t(x)      = Luminance (grayscale) image at t
- ∇ρ_t(x)     = Spatial gradient magnitude of ρ_t
- ρ_diff_prev = ρ_t(x) − ρ_{t-1}(x) (signed)
- ρ_diff_next = ρ_{t+1}(x) − ρ_t(x) (signed)
- Y_diff_prev = |Y_t(x) − Y_{t-1}(x)| (Luminance magnitude difference)
- Y_diff_next = |Y_{t+1}(x) − Y_t(x)|
- E_stereo(x,t) = Raw stereo error in inverse depth units
- c*(x,t)     = Target confidence label derived from E_stereo
- W_text(x,t) = Continuous weight [0,1] derived from image texture
- ĉ(x,t)      = Model’s predicted confidence

---

# Phase 0 — Data & Precomputation

### 0.1 & 0.2 Precompute Depth Pro depths
- [ ] Script: `scripts/precompute_depthpro_vr.py`
  - For each frame t, run Depth Pro to get $D_t$.
  - **Convert to Inverse Depth:** $\rho_t = 1.0 / (D_t + 1e-5)$.
  - Save: `left_inv_depth_t.npy`, `right_inv_depth_t.npy`.
  - Save: `left_rgb_t.jpg`, `right_rgb_t.jpg` (used for luminance features).

---

# Phase 1 — Stereo-Based Confidence Labels $c^*(x,t)$ and Weights $W_{text}$

### 1.1 Stereo Error Calculation
Script: `scripts/precompute_stereo_labels.py`

For each frame t (using $t-1, t, t+1$ context):
- [ ] **Occlusion Masking:** Compute the bidirectional Left↔Right reprojection consistency mask $M_{occ}(x,t)$.
- [ ] **Inverse Depth Error:** Compute the raw stereo error $E_{stereo}(x,t) = |\rho_{warped} - \rho_{native}|$.
- [ ] **Final Error:** Apply the occlusion mask to the error: $E(x,t) = E_{stereo}(x,t) \cdot M_{occ}(x,t)$.

### 1.2 Texture Weight $W_{text}(x,t)$
We calculate $W_{text}$ based on the gradient magnitude of the center frame $I_t$ to handle ambiguous stereo signals on textureless surfaces.

- [ ] **Compute Gradient Magnitude:** Use a **Sobel filter** on the grayscale image $Y_t$ to compute the spatial gradient magnitude $\text{Mag}(x,t)$.
- [ ] **Map to Weight:** Map the magnitude to a continuous weight $W_{text}(x,t) \in [0,1]$ using a soft clamping/linear ramp:
  $$W_{text}(x,t) = \text{clamp} \left( \frac{\text{Mag}(x,t) - \tau_{\text{low}}}{\tau_{\text{high}} - \tau_{\text{low}}}, 0, 1 \right)$$
  - *Params:* $\tau_{\text{low}} \approx 0.02$ (filters sensor noise), $\tau_{\text{high}} \approx 0.1$ (defines trustworthy texture).

### 1.3 Soft Labels $c^*(x,t)$
- [ ] **Confidence Label:** Map the error $E(x,t)$ to a confidence $c^*(x,t)$:
  $$c^*(x,t) = \exp \left( - \frac{E(x,t)^2}{2 \sigma_{\rho}^2} \right)$$
  ($\sigma_{\rho}$ is the inverse depth error scale).

- [ ] Save: `left_conf_label_t.npy`, `left_texture_weight_t.npy`.

---

# Phase 2 — Input Feature Construction (Optimal 8-Channel Stack)

We use an 8-channel input stack that balances lightness with necessary context (Motion, Texture, and Absolute Scale).

### 2.1 Per-frame features
For frames $k \in \{t-1, t, t+1\}$:
- [ ] Compute $\nabla \rho_k(x)$ (spatial inverse-depth gradient magnitude).

### 2.2 Temporal & Scale features
- [ ] **Center Absolute Inverse Depth:** $\rho_t$ (Normalized 0-1 range).
      *Why: Provides global context (Near vs. Far) which affects expected parallax error.*
- [ ] **Temporal Inverse Depth Diffs:**
  - $\rho_{diff, prev} = \rho_t - \rho_{t-1}$
  - $\rho_{diff, next} = \rho_{t+1} - \rho_t$
- [ ] **Temporal Luminance Diffs (Noise Reduced):**
  - $Y_{diff, prev} = |Y_t - Y_{t-1}|$
  - $Y_{diff, next} = |Y_{t+1} - Y_t|$

### 2.3 Final Input Channel Layout (C_in = 8)

- Frame $t-1$: $[\nabla \rho_{t-1}]$ → 1 channel
- Frame $t$: $[\rho_t, \nabla \rho_t]$ → **2 channels** (Includes Absolute Scale)
- Frame $t+1$: $[\nabla \rho_{t+1}]$ → 1 channel
- **Temporal $\rho$ Diffs:** $[\rho_{diff, prev}, \rho_{diff, next}]$ → 2 channels
- **Temporal Y Diffs:** $[Y_{diff, prev}, Y_{diff, next}]$ → 2 channels

**Total $C_{in} = 8$ channels.**

---

# Phase 3 — ConfidenceNet Architecture (Context-Aware)

We use a lightweight U-Net style CNN starting with a Context Stem to handle motion misalignment without optical flow.

### 3.1 Context Stem (Motion Robustness)
- Input ($C_{in}=8$) → Conv2d(8, 32, k=3, p=1)
- **Dilated Block:** Stack 2-3 Conv layers with increasing dilation (e.g., $d=1, 2, 4$) to quickly expand the receptive field without downsampling. This helps capture small local motion patterns (pixel misalignment) that span a few pixels.

### 3.2 Encoder-Decoder
- Use a standard 3-level or 4-level U-Net structure (as detailed in the original document) with skip connections.
- **Output:** Conv2d(..., 1, k=1) $\rightarrow$ Sigmoid $\rightarrow \hat{c}(x,t) \in [0,1]$.

---

# Phase 4 — Training Loop (Weighted Loss)

### 4.1 Loss Function (Weighted MAE + Gradient Consistency)
We use the texture weight $W_{text}$ to scale the Mean Absolute Error (MAE) loss, and add a gradient penalty for sharpness.

Let $M_{occ}$ be the occlusion mask (pixels where a label exists).

$$L_{base} = \text{mean}_{x} \left( M_{occ}(x) \cdot W_{text}(x) \cdot | \hat{c}(x) - c^*(x) | \right)$$

$$L_{grad} = \text{mean} ( |\nabla \hat{c}| - |\nabla c^*| )$$

$$L_{total} = L_{base} + \lambda_{grad} \cdot L_{grad}$$

### 4.2 Dataset & Augmentations
- [ ] **Loader:** Must load the 8 input features, $c^*$, $M_{occ}$, and $W_{text}$ consistently.
- [ ] **Augmentation:** Random crops and photometric augmentations applied consistently across $t-1, t, t+1$.

---

# Phase 5 — Evaluation

- [ ] **MAE/RMSE:** Calculated only over pixels where $M_{occ}=1$.
- [ ] **AUSE (Area Under the Sparsification Curve):** Standard metric for evaluating confidence reliability (desired behavior: high $\hat{c}$ corresponds to low error $E$).
- [ ] **Qualitative Check:** Ensure $\hat{c}$ is high and stable on smooth, textureless surfaces (white walls, ceilings) where $W_{text}$ was close to zero during training.

---

# Phase 6 — Runtime Integration

- [ ] **Input Buffer:** Maintain a rolling buffer of 3 inverse depth maps and 2 RGB images for feature computation.
- [ ] **Inference:** Compute the 8-channel input stack on the fly and run ConfidenceNet → $\hat{c}(x,t)$.
- [ ] **Usage:** $\hat{c}(x,t)$ is used as a blending weight between the warped view and the fallback view in the VR pipeline.