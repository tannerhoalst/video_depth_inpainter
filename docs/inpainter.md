# Stereo video inpainter

The stereo video inpainter completes and refines the virtual right eye after geometric rendering.
It is allowed to synthesize content only because a monocular source cannot reveal surfaces hidden
behind foreground objects.

The current `src/inpainter` implementation includes a production adapter for the released M2SVid
mask-aware one-step model plus the renderer/compositing contract. This document defines both that
baseline and the quality gates required before release; passing an inference smoke test is not a
substitute for calibrated stereo evaluation.

## 1. Problem

For each shot, the stereo renderer supplies:

- original left video \(I^L\);
- warped right video \(I^{R,\mathrm{warp}}\);
- stereo edit mask \(M_{\mathrm{edit}}\);
- hard disocclusion seed \(M_{\mathrm{seed}}\);
- refined depth or disparity;
- coverage, collision, edge-uncertainty, warp-confidence, and provenance maps.

The inpainter predicts \(I^{R,\mathrm{pred}}\), a temporally coherent right view. The final eye is
confidence-aware composition, not an unconstrained regeneration:

\[
I^R=(1-\alpha)I^{R,\mathrm{warp}}+\alpha I^{R,\mathrm{pred}},
\]

where \(\alpha=1\) in true disocclusions, approaches zero on reliable source-supported pixels, and
changes smoothly across the editable boundary band.

## 2. Training data

Use real paired stereo video when licensing and calibration permit. Every sequence requires:

- synchronized left and right frames or timestamps;
- calibrated \(K_L,K_R\), distortion, and \(T_{R\leftarrow L}\);
- stereo rectification maps;
- baseline in metres;
- eye order and orientation;
- shot boundaries;
- color/exposure metadata where available.

Reject or separately model samples with excessive synchronization error, rolling-shutter mismatch,
unresolved vertical disparity, autofocus mismatch, or severe cross-eye exposure differences.

After rectification, vertical disparity should be near zero. Crop to the common valid rectangle and
update both intrinsics. Rectification, resize, crop, and random augmentation must be identical for
the source/target geometric relationship.

Training randomly uses left-to-right and right-to-left directions. The baseline transform and
disparity sign are reversed together. A direction swap is not a horizontal image flip.

The real target eye is supervised ground truth. Depth estimated on it is a pseudo-label.

## 3. Renderer-derived masks

The canonical masks come from `geometry.md`:

\[
M_{\mathrm{seed}}
=\neg\mathrm{coverage}
\lor\mathrm{invalid\_depth}
\lor\mathrm{unresolved\_collision}.
\]

The editable region includes a small resolution-scaled boundary band and low-confidence source
warps. Its dilation radius is expressed relative to training resolution or disparity magnitude,
not as an unexplained fixed number of pixels.

Random free-form or box masks may regularize the model, but they supplement real stereo hole shapes.
Track the fraction of training pixels from geometric holes, uncertainty bands, and artificial masks.

Temporal reprojection risk can reduce trust in the warp. It does not identify stereo disocclusion.

## 4. Conditioning

The model receives enough information to distinguish evidence from missing content:

- original left RGB video;
- masked warped-right RGB video;
- hard and soft stereo masks;
- normalized disparity or inverse depth;
- right-view target depth after rendering;
- warp confidence and provenance;
- collision and boundary uncertainty;
- optional temporal flow features.

Continuous fields are normalized with training-split statistics. Binary masks remain binary until
encoded. Invalid values use explicit masks.

Depth confidence gates depth-dependent conditioning explicitly. A useful form is

\[
F_{\mathrm{geom}}=g\odot\phi(D,\mathrm{disparity},\mathrm{warp}),
\qquad g\in[0,1],
\]

rather than assuming a generic encoder will learn the intended gate from channel ordering.

## 5. Recommended model

The primary baseline is an M2SVid-style extension of Stable Video Diffusion: condition jointly on
the left video, warped right video, and disocclusion masks, and give missing pixels access to full
temporal context. The released [M2SVid](https://github.com/google-research/m2svid) implementation is
the first benchmark because it addresses this exact task.

The published SVD 1.1 checkpoint is image-to-video, not a native masked-video-inpainting model.
Production code must not silently fall back from a requested inpainting pipeline to ordinary SVD.
If the required architecture or weights are unavailable, fail clearly.

The concrete implementation is `inpainter.M2SVideoInpainter`. It uses the official M2SVid and
OpenCLIP checkpoints, pads short clips to the released 25-frame contract, processes longer shots
with deterministic overlap, and overlap-tiles large frames. `StereoVideoPipeline` restores the
renderer-supported region after generation, making known-pixel preservation an exact invariant
rather than a learned preference. Windows never cross a detected shot boundary.

The inference code is a curated, package-internal snapshot under
`src/inpainter/_vendor/m2svid_runtime`; it is not an editable external checkout. Only modules needed
by the released inference graph are retained, together with the upstream licenses, pinned commit,
and local compatibility-patch record in `PROVENANCE.md`. Checkpoints remain separate generated
assets under ignored `checkpoints/` paths.

A Mamba adapter is optional. It is justified only if ablation shows better long-range consistency,
latency, or memory than the baseline temporal layers. Its output may condition the denoiser through
cross-attention, feature modulation, or ControlNet-style residuals.

## 6. Training formulation

Choose one declared generator formulation:

### 6.1 Diffusion fine-tuning

For a conventional diffusion model, train the scheduler's noise or velocity prediction objective
at sampled noise levels. Add image-space losses only through decoded predicted-clean latents at a
controlled subset of steps or through a suitable reconstruction parameterization.

### 6.2 Single-step distilled refinement

For low-latency production, distill the video model to predict a clean right-eye latent in one or a
few steps. In this case direct image-space reconstruction and perceptual losses are appropriate.
The documentation, checkpoints, and inference code must identify the formulation.

Do not describe a standard diffusion model while training it only with an unspecified decoded L1
objective.

## 7. Losses

Let \(M_h\) be the hard disocclusion mask, \(M_b\) its uncertainty boundary band, and
\(M_k=1-M_{\mathrm{edit}}\) the reliable known region.

### 7.1 Reconstruction

\[
L_{\mathrm{hole}}
=\frac{\lVert M_h\odot(I^{R,\mathrm{pred}}-I^{R,*})\rVert_1}
{\lVert M_h\rVert_1+\varepsilon},
\]

\[
L_{\mathrm{boundary}}
=\frac{\lVert M_b\odot(I^{R,\mathrm{pred}}-I^{R,*})\rVert_1}
{\lVert M_b\rVert_1+\varepsilon}.
\]

Boundary loss is important because a perfect hole interior with a visible seam is not acceptable.

### 7.2 Known-region preservation

\[
L_{\mathrm{known}}
=\frac{\lVert M_k\odot(I^{R,\mathrm{pred}}-I^{R,\mathrm{warp}})\rVert_1}
{\lVert M_k\rVert_1+\varepsilon}.
\]

Where real target evidence shows a systematic renderer error, the editable uncertainty band may be
supervised toward the real target instead. Reliable known pixels remain strongly constrained.

### 7.3 Perceptual loss

Compute perceptual features on masked crops with context, or mask feature maps at each feature
resolution. Multiplying the final scalar LPIPS value by a pixel mask is not a defined masked LPIPS
operation. Include both holes and their seam context.

### 7.4 Temporal consistency

Use validated target-eye optical flow or correspondence to compare predictions across time:

\[
L_{\mathrm{video}}
=\operatorname{mean}_{m_F}
\psi(I^{R,\mathrm{pred}}_t-mathcal W_F(I^{R,\mathrm{pred}}_{t-1})).
\]

The validity mask rejects occlusion and inconsistent flow. Camera pose alone cannot align dynamic
content.

### 7.5 Stereo consistency

On source-supported pixels, warp the predicted right eye back to the left and compare robust
features or color after exposure compensation. Do not apply this loss inside true right-eye
disocclusions, which have no left-eye observation.

### 7.6 Depth consistency

An optional frozen depth network may compare generated right-eye depth with a target-eye pseudo
label. To train the generator through this loss:

- freeze the depth network's parameters;
- set it to evaluation mode;
- retain autograd with respect to generated pixels;
- do **not** wrap its forward pass in `torch.no_grad()` or detach its output.

If memory is excessive, use activation checkpointing, lower-resolution differentiable depth,
feature distillation, or omit the loss. Chunking alone does not preserve a gradient that was
disabled.

### 7.7 Total objective

For the single-step formulation, a representative objective is

\[
L=
\lambda_hL_{\mathrm{hole}}
+\lambda_bL_{\mathrm{boundary}}
+\lambda_kL_{\mathrm{known}}
+\lambda_pL_{\mathrm{perceptual}}
+\lambda_vL_{\mathrm{video}}
+\lambda_sL_{\mathrm{stereo}}
+\lambda_dL_{\mathrm{depth}}.
\]

For diffusion fine-tuning, add these carefully weighted terms to the canonical diffusion objective.

## 8. Long videos and resolution

Train on clips but infer per shot with overlap. Windows use deterministic temporal weights and
consistent noise initialization in overlaps. Generated content must not change identity at window
boundaries.

For high resolution, prefer spatial tiling with overlap, globally shared low-resolution context,
and deterministic tile blending. A framewise image upscaler is not acceptable because it can
reintroduce flicker. Use a temporally consistent video super-resolution stage only if native or
tiled generation cannot meet the target resolution.

## 9. Inference

1. Render the right-eye warp and all masks at output geometry.
2. Enforce disparity safety before generation so conditioning matches final geometry.
3. Build normalized conditioning without target-eye leakage.
4. Run overlapping video inference within each shot.
5. Compose predicted and warped right eyes with confidence-aware \(\alpha\).
6. Apply temporal seam and tile blending.
7. Validate stereo geometry and comfort before encoding.

The model never modifies the original left eye except through explicitly declared output color
management.

## 10. Evaluation gates

The inpainter must improve or preserve:

- hole-region L1/PSNR/SSIM and perceptual quality;
- boundary-seam error;
- known-region preservation;
- temporal warping error in generated regions;
- left/right feature consistency on source-supported surfaces;
- disparity and vertical-alignment correctness;
- long-window identity consistency;
- human preference and VR comfort.

Report metrics separately for hard holes, boundary bands, reliable known pixels, dynamic objects,
thin structures, and shot boundaries.

## 11. Required ablations

- warped right only versus left + warped right;
- renderer mask versus renderer mask plus artificial masks;
- no depth versus depth versus confidence-gated depth;
- base temporal model versus Mamba adapter;
- unconstrained output versus known-region preservation/compositing;
- no temporal loss versus flow-valid temporal loss;
- native resolution versus tiled generation or video super-resolution.

Complexity is retained only when it wins the relevant held-out gate.
