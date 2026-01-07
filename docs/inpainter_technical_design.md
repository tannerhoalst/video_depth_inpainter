# inpainting_todo.md — Mamba-Guided Diffusion Inpainting (Real-World Self-Supervision)

**Status:** APPROVED (Revised for Single GPU Feasibility)
**Hardware Target:** Single NVIDIA RTX 5090 (32GB VRAM)

A hybrid diffusion pipeline for stereoscopic occlusion filling. It utilizes a pre-trained Stable Video Diffusion (SVD) backbone, guided by a lightweight VideoMamba adapter.

**Training Philosophy: "Photometric Self-Supervision"**
Instead of using synthetic data, we train directly on **Real Stereo VR Footage**. We use the pipeline's own inferred depth (from SSM) to perform the warp, and use the **Real Target Eye** as the Ground Truth for the inpainter.

---

## 0. Notation

For pixel $x$ at time $t$. Let $Src$ be the source eye and $Tgt$ be the target eye (randomly swapped).

**Inputs (Warped $Src \to Tgt$):**
- $I_{warp}(x,t)$: $Src$ RGB warped to $Tgt$ viewpoint.
- $D_{warp}(x,t)$: **Predicted** $Src$ Depth (from SSM) warped to $Tgt$.
- $\hat{c}_{depth}(x,t)$: **Predicted** $Src$ Depth Confidence warped.
- $\hat{e}_u(x,t)$: Reprojection error map (warped).

**The "Hard" Mask ($M$):**
To prevent Identity Mapping (lazy copying), the mask is strictly aggressive:
- $M_{geo} = ( \hat{e}_u > \tau ) \cup ( \text{Missing Pixels} )$
- $M_{hard} = \text{Dilate}(M_{geo}, 5px) \cup \text{RandomBoxMask}(p=0.3)$
- **Final Mask:** $M = M_{hard}$

**Targets (Real Ground Truth):**
- $I_{real\_tgt}(x,t)$: The actual **Real Target** video frame.
- $\hat{D}_{teacher}(x,t)$: Depth of the Real Target (Depth Pro).

---

## 1. Data Setup (Real Stereo Footage)

**Dataset:** Custom VR Stereo Video.
**Prerequisite:** Stereo Camera Calibration (Intrinsics $K$ and Baseline $B$).

**Preprocessing (Offline Cache):**
*Note: We pre-compute as much as possible to save VRAM.*
1.  **Run SSM:** Process **Left AND Right** videos $\to \hat{D}_{L}, \hat{D}_{R}$.
2.  **Run Depth Pro (Offline):** Generate high-quality metric depth maps for **Left AND Right**. Save to disk. (Used for Mamba Context & Loss Target).

**StereoWarpLoader (Bidirectional + Hard Masking):**
```python
class RealStereoLoader(Dataset):
    def __getitem__(self, idx):
        # 1. Randomly decide direction: L->R or R->L
        direction = random.choice(['L2R', 'R2L'])

        # 2. Load Real Src/Tgt RGB & Depth (SSM)
        
        # 3. Warp Src -> Tgt
        # Use SSM Depth to reproject pixels.
        
        # 4. Compute "Hard" Mask (Crucial Step)
        # Identify geometric holes
        mask_geo = (reproj_error > tau) | (pixel_is_empty)
        # Aggressive Dilation (force network to fix edges)
        mask_dilated = cv2.dilate(mask_geo, kernel=ones(5,5))
        # Random Block Masking (prevent overfitting to specific hole shapes)
        mask_blocks = generate_random_blocks(h, w)
        
        final_mask = mask_dilated | mask_blocks

        # 5. Return inputs (warped Src) and targets (Real Tgt)
```

---

## 2. Architecture: SVD + Mamba Adapter

We use **LoRA** for SVD to fit on a 32GB card. The Adapter is trained fully.

### 2.1 The Adapter (VideoMamba)
**Goal:** Compress the "Scene Context" into a latent that guides the Diffusion model.

**Input Tensor ($X_{context}$ - 7 Channels):**
1.  $R_{warp}$ (masked, 0 in holes)
2.  $G_{warp}$ (masked, 0 in holes)
3.  $B_{warp}$ (masked, 0 in holes)
4.  $M$ (binary mask: 1=hole)
5.  $D_{warp}$ (SSM inferred depth, normalized $0..1$)
6.  $\hat{e}_{u,warp}$ (reprojection error, normalized)
7.  $\hat{c}_{depth,warp}$ (depth confidence)

**Why this works:** The Mamba encoder uses Channel 7 ($\hat{c}_{depth}$) as a gate. If confidence is low, it ignores the geometric warp and relies on RGB context.

### 2.2 The Generator (SVD Inpainting)
**Base:** Stable Video Diffusion XT 1.1 Inpainting.
**Refinement:** **Latent Noise Injection**.

* **Problem:** Warped images have aliasing/resampling artifacts.
* **Fix:** Add Gaussian noise ($\epsilon \sim N(0, 0.05)$) to $I_{warp}$ *before* VAE encoding. This forces the adapter to act as a denoiser, robustifying it against warp artifacts.

---

## 3. Training Strategy (Self-Supervised)

### Phase 1: Adapter Alignment (Photometric)
* **Freeze:** SVD UNet & VAE.
* **Train:** Mamba Adapter only.
* **Loss:** $L1 + LPIPS$.

### Phase 2: Depth-Aware Fine-tuning
* **Unfreeze:** SVD LoRA layers.
* **Train:** Adapter + LoRA.
* **Loss:** $L1 + LPIPS + \text{Depth Distillation}$.

---

## 4. Losses (Memory-Optimized)

**Total Loss:**
$$L_{total} = L_{rec} + \lambda_{lpips} L_{lpips} + \lambda_{distill} L_{distill}$$

### 4.1 Reconstruction Loss ($L_{rec}$)
$$L_{rec} = || ( I_{pred} - I_{real\_tgt} ) \odot M ||_1$$

### 4.2 Masked LPIPS ($L_{lpips}$)
Standard perceptual loss, masked to the inpainting region.

### 4.3 Memory-Safe Depth Distillation ($L_{distill}$)
**The Constraint:** Running Depth Pro on generated frames is VRAM-heavy (~4.5GB burst for 14 frames).
**The Solution:** Chunked Inference + Mixed Precision.

**Algorithm:**
* **Model:** Depth Pro (Frozen).
* **Precision:** `bfloat16` (Halves activation memory).
* **Mode:** `torch.no_grad()` (Strictly enforced).
* **Chunking:** Do not feed 14 frames at once. Feed 4 frames at a time. Accumulate gradients on the main model, but compute loss in small batches.

$$L_{distill} = \sum_{chunks} || ( D_{pro}(I_{pred\_chunk}) - \hat{D}_{target\_chunk} ) \odot M_{chunk} ||_1$$

---

## 5. Inference Pipeline (Cascaded)

**Step 1: Inpainting (SVD + Mamba)**
* **Input:** Warped frames (512p).
* **Mask:** Generated from ConfidenceNet.

**Step 2: Spatial Upscaling**
* **Model:** Real-ESRGAN (Video optimized) $\to$ 2048p.

---

## 6. Implementation Plan & TODO

### 6.1 Scripts Structure
* `scripts/inpainting/preprocess_real_data.py`: (Offline) Runs SSM and Depth Pro.
* `scripts/inpainting/train_real.py`: (Online) Main training loop with memory safety.
* `src/models/loss_provider.py`: Contains the `DepthProLoss` class.

### 6.2 TODO Checklist

**Data & Precomputation**
- [ ] **Data Ingestion:** Organize Real VR footage (Left/Right folders).
- [ ] **Offline Depth Pro:** Run `depth_pro_infer` on all raw footage. Save as `.npy` float16.
- [ ] **Loader:** Implement `RealStereoLoader` with **Hard Masking** (Dilation + Random Box).

**Architecture**
- [ ] **Noise Injection:** Add `torch.randn_like` to input frames before VAE encode.
- [ ] **Mamba Adapter:** Implement `VideoMambaEncoder` (7 input channels).
- [ ] **SVD LoRA:** Initialize SVD with LoRA config (rank=128).

**Losses (The Tricky Part)**
- [ ] **Depth Pro Wrapper:** Implement `DepthProLossProvider` class.
    - [ ] Force `bfloat16`.
    - [ ] Implement `chunk_size=4` loop for forward pass.
    - [ ] Ensure `requires_grad=False` on the wrapper.

**Training**
- [ ] **Phase 1:** Train Adapter (Photometric only).
- [ ] **Phase 2:** Enable LoRA + Depth Loss.