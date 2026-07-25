# Temporal depth stabilizer

## 1. Purpose

The temporal depth stabilizer converts frame-independent metric depth estimates into a stable
metric-depth video. Its product interface is intentionally small:

```text
RGB frames + framewise Depth Pro depth
                    ↓
bidirectional RGB-D temporal stabilization
                    ↓
one stabilized metric-depth frame per input frame
```

The stabilizer removes prediction flicker, scale breathing, and boiling boundaries while
preserving real changes caused by camera motion, object motion, and visibility. It does not
generate RGB, render the right eye, reconstruct a complete 3D scene, or hallucinate missing depth.

The source video is processed shot by shot. No temporal evidence, feature cache, or normalization
state crosses a shot boundary.

## 2. Required contract

Runtime requires:

- rectangular RGB frames in presentation order;
- positive finite optical-axis Depth Pro depth in metres;
- timestamps or frame rate;
- shot boundaries;
- the frozen correspondence estimator and stabilizer checkpoints.

Pinhole intrinsics and camera poses are optional runtime metadata. They improve diagnostics and
static-scene validation but are not required model inputs. Ground-truth depth, flow, segmentation,
pose, and scene flow are training or evaluation fields only.

For every input frame \(I_t\) and raw depth \(Z_t^{DP}\), the stage emits:

- stabilized depth \(Z_t^{S}\) at the same resolution and timestamp;
- bounded log-inverse-depth correction \(\Delta\ell_t\);
- calibrated correction confidence \(g_t\in[0,1]\);
- temporal-support and invalidity diagnostics;
- the checkpoint, flow, window, and shot identifiers needed for reproducibility.

## 3. Stabilization is not generic smoothing

The desired output is motion-compensated consistency:

- the same visible surface should not change depth because the single-frame predictor flickered;
- a surface whose camera-space depth genuinely changes must retain that change;
- a newly visible, occluded, or unmatched pixel must not inherit depth from another surface;
- a moving-object boundary must not be averaged into its background.

Same-pixel averaging cannot satisfy this contract. Temporal evidence must first be associated with
the target frame through image correspondence.

## 4. Canonical architecture

### 4.1 Target-centered sliding window

The default window is five frames:

```text
[t-2, t-1] → target t ← [t+1, t+2]
```

A seven-frame window is an ablation, not the default. Every frame becomes the target of exactly one
canonical prediction. At shot endpoints, use the available one-sided context and an explicit
context-validity mask; do not copy or reflect frames in a way that invents motion.

Five frames bound memory, match the local nature of visible correspondence, and allow offline
inference to use both past and future evidence. Longer context is promoted only if it improves
locked long-shot metrics after feature caching and runtime are included.

### 4.2 Shared RGB-D encoder

Each frame is encoded once with shared weights. Encoder inputs are:

- normalized RGB;
- log inverse Depth Pro depth;
- inverse-depth gradients;
- finite/valid-depth mask.

The encoder produces a full-detail target skip and multi-scale features at approximately
one-quarter, one-eighth, and one-sixteenth resolution. The implementation should use a compact
convolutional or hybrid image encoder with stable normalization under batch size one. The encoder
must not independently normalize metric depth per frame, because doing so would erase scale
breathing from the signal the model must correct.

Encoded frame features are cached and reused by overlapping target windows. Each RGB-D frame is
encoded once per shot, not once per window.

### 4.3 Flow-guided local deformable cross-attention

The target feature supplies queries. Neighbor features supply keys and values. Bidirectional
optical flow predicts the center of a small target-to-neighbor search region; local deformable
cross-attention then samples a bounded number of positions around that center.

For target location \(x\), neighbor \(s\), and feature level \(k\):

\[
q_{t,k}(x)=W_qF_{t,k}(x),
\]

\[
c_{s\to t,k}(x)=
\operatorname{Attn}\!\left(
q_{t,k}(x),
\{W_kF_{s,k}(x+f_{t\to s}(x)+\delta_i)\}_{i=1}^{N},
\{W_vF_{s,k}(x+f_{t\to s}(x)+\delta_i)\}_{i=1}^{N}
\right).
\]

The learned offsets \(\delta_i\) are bounded. The default sample count should remain small, such as
four to eight samples per neighbor and level. Attention is performed only at reduced resolution;
global full-frame attention and full-resolution attention are prohibited by the memory contract.

Flow is a correspondence proposal, not a depth target. A match does not imply equal camera-space
depth across frames. The model learns the appropriate temporal correction under supervised
temporal-depth losses.

### 4.4 Correspondence validity

Every neighbor contribution is conditioned on:

- forward/backward flow agreement;
- in-bounds sampling;
- photometric or feature compatibility;
- flow confidence;
- occlusion and disocclusion evidence;
- target and source depth validity;
- learned attention entropy or match confidence.

Invalid evidence receives zero fusion weight. One valid direction may support a target when the
other direction is occluded. The implementation preserves directional masks until after
directional attention and never replaces them with an unconditional bidirectional maximum.

### 4.5 Confidence-gated fusion

The fusion module combines:

- current target RGB-D features;
- direction-specific attended neighbor features;
- correspondence confidence and validity;
- raw-depth and RGB edge features.

It predicts a temporal feature and correction gate. The gate answers whether temporal evidence is
trustworthy enough to alter the current Depth Pro estimate. It should approach zero at:

- hard cuts;
- disocclusions and out-of-frame motion;
- inconsistent flow;
- ambiguous repeated patterns;
- unsupported dynamic boundaries;
- invalid or extreme raw depth.

### 4.6 Bounded residual output

The model predicts a bounded residual in log inverse depth:

\[
\ell_t^{DP}=\log(\rho_t^{DP}+\varepsilon),\qquad
\widehat{\Delta\ell}_t=
\Delta_{\max}\tanh(h_\theta),
\]

\[
\ell_t^S=\ell_t^{DP}+g_t\widehat{\Delta\ell}_t,\qquad
\rho_t^S=\exp(\ell_t^S),\qquad
Z_t^S=(\rho_t^S+\varepsilon)^{-1}.
\]

This parameterization:

- preserves positive finite depth;
- keeps metric Depth Pro as an explicit skip connection;
- limits the maximum correction ratio;
- allows exact identity output when confidence is zero;
- makes correction magnitude auditable.

Initialize the correction head and gate conservatively so the initial model reproduces Depth Pro.

### 4.7 Detail-preserving decoder

Temporal reasoning corrects low-frequency scale and surface variation most strongly. High-frequency
detail is recovered from current-frame RGB and raw-depth skips through a compact edge-aware
decoder. Learned convex upsampling or an equivalent bounded operator may be used.

The decoder must pass:

- no-new-edge tests;
- thin-structure recall tests;
- boundary non-regression tests;
- identity reconstruction tests;
- tiled-versus-untiled equivalence tests.

RGB edges are guidance, not proof of a depth discontinuity. The decoder may preserve a raw depth
edge but must not create a strong depth edge solely because texture changes.

## 5. Correspondence provider

The canonical provider is a frozen bidirectional optical-flow model operating on RGB. It exports
forward and backward flow, cycle error, confidence, in-bounds validity, and occlusion evidence.
See [Temporal correspondence](temporal_correspondence.md).

Flow is precomputed for training. At inference it may be precomputed and cached or produced
incrementally. Stabilizer gradients never update the flow model in the first release. This keeps
training reproducible and prevents a depth loss from corrupting correspondence.

## 6. Training data

The model must train on the same type of input it receives in production:

> Run the pinned Depth Pro checkpoint on every training RGB frame and store that exact prediction
> as the raw-depth input.

Ground-truth depth must never be substituted for the raw input. Generic noise augmentation alone
does not reproduce Depth Pro's structured errors.

The supervised mixture is:

1. **TartanAir v2** for diverse camera motion, metric depth, flow, poses, and static-scene geometry.
2. **Virtual KITTI 2** for metric outdoor depth, moving vehicles, optical flow, scene flow,
   segmentation, intrinsics, and poses.
3. **Dynamic Replica** for articulated people and animals in dynamic indoor scenes.

Split by environment or source sequence before extracting windows. Near-duplicate renders,
weather variants, or adjacent trajectory sections must not cross splits.

After supervised training, adapt only the temporal attention, fusion, gate, and decoder on diverse
unlabeled real videos. Real adaptation uses raw Depth Pro as the spatial teacher and validated
flow consistency as temporal evidence. It must include handheld, static-camera dynamic, indoor,
outdoor, faces, text, thin structures, blur, compression, and difficult lighting.

## 7. Augmentation

Apply temporally coherent RGB augmentation before flow generation or recompute flow afterward.
Depth-input corruption may include:

- shot-level and frame-level multiplicative metric-scale jitter;
- low-frequency spatial bias;
- boundary-localized noise;
- range-dependent error;
- dropped or invalid depth;
- small independent high-frequency flicker.

Corruption statistics should be fitted to held-out Depth Pro residuals. Augmentations supplement,
but never replace, actual Depth Pro predictions. Synthetic hard cuts reset windows and losses.

## 8. Losses

### 8.1 Metric accuracy

Use robust metric log-depth supervision:

\[
L_{\mathrm{metric}}=
\operatorname{mean}_{m_{gt}}
\psi(\log Z_t^S-\log Z_t^*).
\]

Retain an absolute metric term. A purely scale-and-shift-invariant objective is insufficient for
stereo disparity.

### 8.2 Temporal-gradient correctness

Corresponding pixels may change camera-space depth. Supervise the predicted change against the
ground-truth change:

\[
L_{\mathrm{tgrad}}=
\operatorname{mean}_{w}
\psi\left[
(\rho_t^S-\mathcal C_{s\to t}\rho_s^S)
-
(\rho_t^*-\mathcal C_{s\to t}\rho_s^*)
\right].
\]

\(\mathcal C\) follows validated ground-truth correspondence during supervised training. This loss
removes prediction flicker without flattening real motion.

### 8.3 Static consistency

Where ground-truth or validated metadata identifies a visible static surface, use the full
camera-transform depth warp and compare target-camera optical-axis depth. Dynamic, occluded,
out-of-frame, or unsupported pixels receive zero static-equality weight.

### 8.4 Depth Pro anchor

Penalize unnecessary correction:

\[
L_{\mathrm{anchor}}=
\operatorname{mean}w_{\mathrm{anchor}}|\widehat{\Delta\ell}_t|.
\]

The weight is strongest at reliable raw boundaries and where temporal evidence is weak. A
nonzero safety floor keeps the learned output close to the single-frame prior under distribution
shift.

### 8.5 Edge and detail preservation

Use multi-scale gradient and boundary losses against metric ground truth where available. Apply
edge-aware smoothness to the correction, not directly to final depth. Penalize newly created depth
edges unsupported by raw depth, ground truth, or stable multi-frame evidence.

### 8.6 Confidence and correction calibration

Supervise the correction gate with whether the learned correction reduces held-out metric and
temporal error. Calibrate the emitted confidence on a dedicated split. Uniformly low confidence is
not acceptable; reports include coverage and risk together.

### 8.7 Cross-window consistency

During training, predict selected targets from more than one valid surrounding window and require
their outputs to agree. This prevents window-position artifacts and makes cached sliding inference
deterministic.

### 8.8 Total objective

\[
L=
\lambda_mL_{\mathrm{metric}}
+\lambda_tL_{\mathrm{tgrad}}
+\lambda_cL_{\mathrm{static}}
+\lambda_aL_{\mathrm{anchor}}
+\lambda_eL_{\mathrm{edge}}
+\lambda_gL_{\mathrm{gate}}
+\lambda_wL_{\mathrm{window}}.
\]

Every temporal term has a valid numerator and denominator. Empty masks skip the term and increment
a diagnostic counter.

## 9. Training curriculum

1. **Identity and metric warmup:** train the decoder near identity with metric, anchor, and edge
   losses.
2. **Short-window correspondence:** enable adjacent-frame attention and temporal-gradient losses.
3. **Full five-frame fusion:** enable all four neighbors, confidence gating, and cross-window loss.
4. **Dynamic-data expansion:** mix moving-object datasets and enforce dynamic/occlusion masks.
5. **Real-video adaptation:** freeze most spatial weights and adapt temporal modules with validated
   flow and the raw-depth teacher.

Before scaling a phase, overfit a 32-frame analytic clip with injected flicker. Failure to recover
that clip blocks larger training.

## 10. Single-RTX-5090 resource contract

The first implementation must be trainable and runnable on one 32 GB RTX 5090:

- approximately 5–20 million trainable parameters;
- BF16 mixed precision;
- 384 or 512 pixel training crops;
- batch size one or two with gradient accumulation;
- activation checkpointing where measured useful;
- precomputed Depth Pro and flow;
- five-frame default windows;
- no global or full-resolution attention;
- training peak allocation below 30 GB;
- inference peak allocation below 28 GB.

Inference processes one target at a time with cached frame features. Memory is constant with video
duration. The performance gates at 1080p are:

- minimum: 3 output frames/s including flow;
- target: 6 output frames/s including flow;
- stretch: 10 output frames/s with cached flow.

At the target rate, one minute of 1080p60 source requires approximately ten minutes for temporal
depth stabilization. End-to-end conversion is measured separately because Depth Pro and M2SVid
have their own costs.

## 11. Evaluation and promotion

The locked matrix contains:

1. raw Depth Pro;
2. same-pixel EMA;
3. geometry-aware robust filtering;
4. the learned RGB-D temporal stabilizer.

Report static, dynamic, boundary, occlusion, unsupported, and shot-transition regions separately.
The stabilizer is promoted only if it:

- improves motion-compensated temporal depth error;
- improves right-eye disparity flicker;
- preserves metric accuracy within the locked tolerance;
- preserves or improves depth-boundary F1 and thin-structure recall;
- does not increase dynamic ghosting;
- does not increase stereo warp holes;
- passes window, cache, tiling, shot-reset, determinism, memory, and throughput gates.

EMA establishes whether removable flicker exists but cannot be promoted when it erases boundaries.
An improvement in a single aggregate temporal score is insufficient.

## 12. Required tests

1. zero correction reproduces Depth Pro bit-exactly before encoding;
2. output depth is positive and finite under adversarial inputs;
3. flow direction and scale remain correct after every resize and crop;
4. invalid or cycle-inconsistent flow contributes zero neighbor weight;
5. an occluded neighbor cannot overwrite the target surface;
6. true changing depth is not forced temporally constant;
7. five-frame cached inference matches uncached inference;
8. window position does not change an interior target prediction beyond tolerance;
9. no state or cache crosses a shot boundary;
10. tiled and untiled inference agree in their common supported region;
11. synthetic global scale flicker is reduced without boundary loss;
12. synthetic moving-object depth is preserved without trails;
13. emitted confidence is calibrated and has useful coverage;
14. 1080p memory and throughput remain inside the single-GPU contract.

## 13. Research basis

The design adopts the most relevant demonstrated principles rather than reproducing any one model:

- [Neural Video Depth Stabilizer](https://openaccess.thecvf.com/content/ICCV2023/html/Wang_Neural_Video_Depth_Stabilizer_ICCV_2023_paper.html):
  plug-in RGB-D stabilization with short-window inter-frame attention.
- [Buffer Anytime](https://arxiv.org/abs/2411.17249):
  temporal attention trained from a strong single-image prior and validated flow consistency.
- [Video Depth Anything](https://openaccess.thecvf.com/content/CVPR2025/html/Chen_Video_Depth_Anything_Consistent_Depth_Estimation_for_Super-Long_Videos_CVPR_2025_paper.html):
  explicit temporal-depth-gradient supervision and long-video execution.

