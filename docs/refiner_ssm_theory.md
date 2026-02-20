# refiner_ssm_theory.md — Mathematical Formulation of the Bidirectional VideoMamba Refiner

This document details the mathematical foundation, State Space Model (SSM) mechanics, and objective functions used in the VideoMamba depth refiner.

---

## 1. The State Space Model (SSM) Formulation

The core of the temporal refiner is a **Structured State Space Model (SSM)**. Unlike Transformers ($O(T^2)$) or 3D-CNNs (local receptive fields), SSMs map a 1D input signal $u(t)$ to an output $y(t)$ through a latent state $h(t)$ with linear complexity $O(T)$ and global context.

### 1.1 Continuous-Time Dynamics
The fundamental SSM is defined by the linear ordinary differential equation (ODE):

$$
\frac{d h(t)}{dt} = h'(t) = \mathbf{A}h(t) + \mathbf{B}u(t)
$$

$$
y(t) = \mathbf{C}h(t) + \mathbf{D}u(t)
$$

Where:
* $t$: Continuous time variable.
* $h'(t)$: The derivative of $h(t)$ with respect to time, i.e., how fast the hidden state changes at time $t$.
* $u(t) \in \mathbb{R}^{D}$: Input feature vector at time $t$.
* $h(t) \in \mathbb{R}^{N}$: Latent state (the SSM memory) at time $t$.
* $y(t) \in \mathbb{R}^{M}$: Output feature vector at time $t$.
* $\mathbf{A} \in \mathbb{R}^{N \times N}$: State transition dynamics matrix.
* $\mathbf{B} \in \mathbb{R}^{N \times D}$: Input-to-state projection matrix.
* $\mathbf{C} \in \mathbb{R}^{M \times N}$: State-to-output projection matrix.
* $\mathbf{D} \in \mathbb{R}^{M \times D}$: Direct input-to-output (skip) matrix.

Intuition:
* The first equation says: "current state change = state-driven dynamics + input-driven update."
* The second equation says: "output = readout from memory + optional direct passthrough from input."

### 1.2 Discretization (Zero-Order Hold)
To process discrete video frames, the continuous system is discretized using a timescale parameter $\Delta$. This transforms the ODE into a recurrence relation suitable for digital computation:

$$
h_k = \bar{\mathbf{A}}_k h_{k-1} + \bar{\mathbf{B}}_k u_k
$$

$$
y_k = \mathbf{C}_k h_k + \mathbf{D} u_k
$$

The discretized matrices are derived as:
$$
\bar{\mathbf{A}} = \exp(\Delta \mathbf{A})
$$
$$
\bar{\mathbf{B}} = (\Delta \mathbf{A})^{-1} (\exp(\Delta \mathbf{A}) - \mathbf{I}) \cdot \Delta \mathbf{B}
$$

### 1.3 Selectivity (The "Mamba" Mechanism)
Standard SSMs are time-invariant ($\mathbf{A}, \mathbf{B}, \Delta$ are constant). **Mamba** makes these parameters input-dependent functions of $u_k$:

$$
\Delta_k, \mathbf{B}_k, \mathbf{C}_k = \text{Linear}(u_k)
$$

This **Selectivity** allows the model to:
1.  **Reset State:** Set $\Delta_k \to \infty$ (or equivalent) to forget history at scene cuts.
2.  **Focus:** Ignore irrelevant frames (noise) by scaling $\mathbf{B}_k \approx 0$.

### 1.4 Bidirectional Fusion
To handle occlusions and disocclusions, we process the video in two directions:

1.  **Forward Stream ($0 \to T$):** Carries history $h_{\text{fwd}}$ (past context).
2.  **Backward Stream ($T \to 0$):** Carries history $h_{\text{bwd}}$ (future context).

The final feature representation $y_{\text{fused}, t}$ is a gated combination:

$$
g_t = \sigma(\text{Linear}([y_{\text{fwd}, t}, y_{\text{bwd}, t}]))
$$

$$
y_{\text{fused}, t} = g_t \odot y_{\text{fwd}, t} + (1 - g_t) \odot y_{\text{bwd}, t}
$$

Where $\sigma$ is the sigmoid function and $\odot$ is element-wise multiplication.

---

## 2. Refinement Pipeline

The model predicts a **multiplicative log-residual** to refine the input metric depth $\rho_{\text{pro}}$.

### 2.1 Inputs (Active Pack)
The input $X_{\text{low}, t}$ is an 11-channel tensor comprising:
* $\rho_{\text{in}}$: Normalized inverse depth.
* $\hat{e}_{u, \text{norm}}$: Expected reprojection error (confidence).
* $r_{\text{temporal}}$: Geometric disagreement (motion magnitude).
* $Y, gY$: Luminance and edge magnitude.

### 2.2 Residual Prediction
The SSM outputs a low-resolution log-residual $d_{\log \rho, \text{low}}$. This is upsampled to full resolution using **Learned Convex Upsampling**.

The final metric inverse depth is:

$$
\rho_{\text{final}, t} = \rho_{\text{pro}, t} \cdot \exp(d_{\log \rho, \text{up}, t})
$$

Using the exponential ensures $\rho_{\text{final}} > 0$ strictly, preventing invalid negative depth values.

### 2.3 Learned Convex Upsampling
To recover sharp edges from low-res (Stride 4) predictions:
1.  The model predicts a mask $W_t \in \mathbb{R}^{H_{\text{low}} \times W_{\text{low}} \times (K^2 \cdot S^2)}$, where $K=3$ (kernel size) and $S=4$ (stride).
2.  Each high-res pixel $p$ is calculated as a weighted sum of its $3 \times 3$ low-res neighbors:

$$
d_{\text{up}}[p] = \sum_{i \in \mathcal{N}(p)} w_i[p] \cdot d_{\text{low}}[i]
$$

This allows the boundary of the depth map to be sharper than the resolution of the SSM feature map.

---

## 3. Loss Landscape

The training objective balances geometric stability (temporal consistency) against the original metric priors.

$$
L_{\text{total}} = \lambda_{\text{gt}} L_{\text{gt}} + \lambda_{\text{flicker}} L_{\text{flicker}} + \lambda_{\text{anchor}} L_{\text{anchor}} + \lambda_{\text{smooth}} L_{\text{smooth}}
$$

### 3.1 Motion-Compensated Flicker Loss ($L_{\text{flicker}}$)
This term penalizes depth changes that do not align with camera motion.
Given pose $T_{t \to t-1}$, we warp the previous frame's depth to the current frame:

$$
\rho_{\text{prev} \to t} = \operatorname{Warp}(\rho_{\text{final}, t-1}, T_{t \to t-1})
$$

The bidirectional error uses the minimum of past and future errors to handle occlusions (if a point is occluded in the past, we rely on the future):

$$
e_{\text{bi}}(x, t) = \min \left( |\rho_{\text{final}, t} - \rho_{\text{prev} \to t}|, \quad |\rho_{\text{final}, t} - \rho_{\text{next} \to t}| \right)
$$

$$
L_{\text{flicker}} = \operatorname{mean}(w_{\text{conf}} \cdot e_{\text{bi}})
$$

Where $w_{\text{conf}}$ down-weights dynamic objects and low-confidence regions.

### 3.2 Anchor Loss ($L_{\text{anchor}}$)
Ensures the refinement does not drift from the metric scale provided by Depth Pro.

$$
L_{\text{anchor}} = \operatorname{mean}(\hat{c}_{\text{metric}} \cdot |\rho_{\text{final}} - \rho_{\text{pro}}|)
$$

This effectively treats Depth Pro as a "soft constraint"—we trust it only where its internal confidence $\hat{c}_{\text{metric}}$ is high.

### 3.3 Geometric Smoothness ($L_{\text{smooth}}$)
Encourages the *residual* to be smooth, except where image edges exist (edge-aware smoothing).

$$
L_{\text{smooth}} = \operatorname{mean} \left( |\nabla d_{\log \rho}| \cdot e^{-\alpha |\nabla Y|} \right)
$$

This prevents high-frequency noise ("boiling") in textureless regions while allowing sharp corrections at object boundaries.
