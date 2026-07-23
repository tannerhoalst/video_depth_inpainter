# VR180 video completion

The VR180 video completion stage completes and refines both spherical eye views after geometric
rendering. It may synthesize content for two distinct reasons: a monocular source cannot reveal
surfaces hidden from the virtual right eye, and a conventional rectilinear source does not observe
the peripheral hemisphere required by immersive VR180.

The current `src/inpainter` implementation includes a production adapter for the released M2SVid
mask-aware one-step model plus the rectilinear renderer/compositing contract. That implementation is
a right-eye disocclusion baseline, not yet a spherical peripheral-completion model. This document
defines the VR180 target and its release gates; passing the existing inference smoke test is not a
VR180 quality claim.

## 1. Problem

For each shot, the stereo renderer supplies:

- source video, source projection, and source angular-footprint mask;
- warped VR180 left and right videos $I^{L,\mathrm{warp}},I^{R,\mathrm{warp}}$;
- stereo edit mask $M_{\mathrm{edit}}$;
- hard disocclusion seed $M_{\mathrm{seed}}$;
- unsupported-periphery mask $M_{\mathrm{periphery}}$ for each eye;
- refined source depth and spherical target-eye range;
- coverage, collision, edge-uncertainty, warp-confidence, and provenance maps.

The model predicts temporally coherent spherical views $I^{e,\mathrm{pred}}$ for
$e\in\{L,R\}$. Each final eye is confidence-aware composition, not unconstrained regeneration:

$$
I^e=(1-\alpha_e)I^{e,\mathrm{warp}}+\alpha_e I^{e,\mathrm{pred}},
$$

where $\alpha_e=1$ in unsupported periphery and true disocclusions, approaches zero on reliable
source-supported pixels, and changes smoothly across the editable boundary band. Provenance keeps
peripheral generation distinct from stereo-disocclusion generation.

## 2. Training data

Use real paired stereo video when licensing and calibration permit. Every sequence requires:

- synchronized left and right frames or timestamps;
- calibrated $K_L,K_R$, distortion, and $T_{R\leftarrow L}$;
- stereo rectification maps;
- baseline in metres;
- eye order and orientation;
- shot boundaries;
- color/exposure metadata where available.

VR180 training additionally requires a calibrated per-eye fisheye/mesh-to-sphere mapping or a
known spherical target projection, head-relative eye origins, pole orientation, angular coverage,
and solid-angle weights. Rectilinear stereo pairs supervise only their reprojected angular
footprint; they provide no peripheral ground truth outside it.

Reject or separately model samples with excessive synchronization error, rolling-shutter mismatch,
unresolved vertical disparity, autofocus mismatch, or severe cross-eye exposure differences.

For rectilinear data, rectify before spherical reprojection and update both intrinsics. For native
VR180, validate the supplied ray maps directly. Projection, resize, crop, atlas construction, and
random augmentation must preserve the source/target ray relationship. A planar crop or horizontal
flip is not automatically a valid spherical augmentation.

Training randomly uses left-to-right and right-to-left directions. The baseline transform and
disparity sign are reversed together. A direction swap is not a horizontal image flip.

The real target eyes are supervised ground truth. Depth or spherical range estimated on them is a
pseudo-label.

## 3. Renderer-derived masks

The canonical stereo-hole masks come from `geometry.md`:

$$
M_{\mathrm{seed}}
=\neg\mathrm{coverage}
\lor\mathrm{invalid\_geometry}
\lor\mathrm{unresolved\_collision}.
$$

The editable region includes a small resolution-scaled boundary band and low-confidence source
warps. Its dilation radius is expressed relative to training resolution or disparity magnitude,
not as an unexplained fixed number of pixels.

Random free-form or box masks may regularize the model, but they supplement real stereo hole shapes.
Track the fraction of training pixels from geometric holes, uncertainty bands, and artificial masks.

Temporal reprojection risk can reduce trust in the warp. It does not identify stereo disocclusion.
The source angular-footprint complement defines unsupported periphery and is never inferred from
temporal confidence. Peripheral and stereo-hole masks may overlap only under an explicit precedence
rule in the provenance schema.

## 4. Conditioning

The model receives enough information to distinguish evidence from missing content:

- source RGB video;
- masked warped-left and warped-right spherical videos;
- source-footprint, periphery, hard-hole, and soft uncertainty masks;
- normalized inverse depth, per-eye range, and tangent-space angular stereo features;
- immutable per-eye ray or atlas-position encoding;
- warp confidence and provenance;
- collision and boundary uncertainty;
- optional temporal flow features.

Continuous fields are normalized with training-split statistics. Binary masks remain binary until
encoded. Invalid values use explicit masks.

Depth confidence gates depth-dependent conditioning explicitly. A useful form is

$$
F_{\mathrm{geom}}=g\odot\phi(D,\mathrm{disparity},\mathrm{warp}),
\qquad g\in[0,1],
$$

rather than assuming a generic encoder will learn the intended gate from channel ordering.

## 5. Recommended model

The rectilinear right-eye baseline is an M2SVid-style extension of Stable Video Diffusion:
condition jointly on the left video, warped right video, and disocclusion masks, and give missing
pixels access to full temporal context. The released
[M2SVid](https://github.com/google-research/m2svid) implementation is the first benchmark for that
subproblem.

VR180 production requires a spherical adaptation or a separately validated model. Learned
processing runs on overlapping tangent tiles or a cubemap-like atlas with shared low-resolution
spherical context and per-ray positional encoding. Applying the planar M2SVid checkpoint directly
to a half-equirectangular raster, especially across pole rows, is not a supported substitution.
Peripheral completion must generate both eyes jointly or share a world-consistent latent so the two
views do not invent incompatible scene content.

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

For eye $e\in\{L,R\}$, let $M_{h,e}$ be the hard stereo-disocclusion mask,
$M_{p,e}$ the unsupported-periphery mask, $M_{b,e}$ the uncertainty boundary band, and
$M_{k,e}=1-M_{\mathrm{edit},e}$ the reliable known region. Every spherical image reduction uses
the solid-angle weight $w_\Omega$ from `geometry.md`.

### 7.1 Reconstruction

$$
L_{\mathrm{hole}}
=\frac{\sum_e\lVert w_\Omega M_{h,e}\odot(I^{e,\mathrm{pred}}-I^{e,*})\rVert_1}
{\sum_e\lVert w_\Omega M_{h,e}\rVert_1+\varepsilon},
$$

$$
L_{\mathrm{periphery}}
=\frac{\sum_e\lVert w_\Omega M_{p,e}\odot(I^{e,\mathrm{pred}}-I^{e,*})\rVert_1}
{\sum_e\lVert w_\Omega M_{p,e}\rVert_1+\varepsilon},
$$

$$
L_{\mathrm{boundary}}
=\frac{\sum_e\lVert w_\Omega M_{b,e}\odot(I^{e,\mathrm{pred}}-I^{e,*})\rVert_1}
{\sum_e\lVert w_\Omega M_{b,e}\rVert_1+\varepsilon}.
$$

Peripheral loss is enabled only where calibrated VR180 ground truth exists. Boundary loss is
important because a perfect hole interior with a visible seam is not acceptable.

### 7.2 Known-region preservation

$$
L_{\mathrm{known}}
=\frac{\sum_e\lVert w_\Omega M_{k,e}\odot(I^{e,\mathrm{pred}}-I^{e,\mathrm{warp}})\rVert_1}
{\sum_e\lVert w_\Omega M_{k,e}\rVert_1+\varepsilon}.
$$

Where real target evidence shows a systematic renderer error, the editable uncertainty band may be
supervised toward the real target instead. Reliable known pixels remain strongly constrained.

### 7.3 Perceptual loss

Compute perceptual features on masked crops with context, or mask feature maps at each feature
resolution. Multiplying the final scalar LPIPS value by a pixel mask is not a defined masked LPIPS
operation. Include both holes and their seam context.

### 7.4 Temporal consistency

Use validated target-eye optical flow or correspondence to compare predictions across time:

$$
L_{\mathrm{video}}
=\operatorname{mean}_{e,m_F,w_\Omega}
\psi(I^{e,\mathrm{pred}}_t-\mathcal W_F(I^{e,\mathrm{pred}}_{t-1})).
$$

The validity mask rejects occlusion and inconsistent flow. Camera pose alone cannot align dynamic
content.

### 7.5 Stereo consistency

On source-supported pixels, warp the predicted right eye back to the left and compare robust
features or color after exposure compensation. Do not apply this loss inside true right-eye
disocclusions, which have no left-eye observation.

In generated periphery, use calibrated real stereo targets when available. Otherwise enforce
binocular feature and geometry consistency through a predicted or frozen spherical range field,
while preserving an uncertainty mask so self-consistency cannot be reported as ground truth.

### 7.6 Geometry consistency

An optional frozen geometry network may compare generated per-eye spherical range with a target-eye
pseudo-label. To train the generator through this loss:

- freeze the geometry network's parameters;
- set it to evaluation mode;
- retain autograd with respect to generated pixels;
- do **not** wrap its forward pass in `torch.no_grad()` or detach its output.

If memory is excessive, use activation checkpointing, lower-resolution differentiable depth,
feature distillation, or omit the loss. Chunking alone does not preserve a gradient that was
disabled.

### 7.7 Total objective

For the single-step formulation, a representative objective is

$$
L=
\lambda_hL_{\mathrm{hole}}
+\lambda_oL_{\mathrm{periphery}}
+\lambda_bL_{\mathrm{boundary}}
+\lambda_kL_{\mathrm{known}}
+\lambda_pL_{\mathrm{perceptual}}
+\lambda_vL_{\mathrm{video}}
+\lambda_sL_{\mathrm{stereo}}
+\lambda_iL_{\mathrm{binocular}}
+\lambda_gL_{\mathrm{geometry}}.
$$

For diffusion fine-tuning, add these carefully weighted terms to the canonical diffusion objective.

## 8. Long videos and resolution

Train on clips but infer per shot with overlap. Windows use deterministic temporal weights and
consistent noise initialization in overlaps. Generated content must not change identity at window
boundaries.

For high resolution, use overlapping spherical tangent tiles or an equivalent cubemap atlas with
globally shared low-resolution context. Blending is solid-angle-aware, depth-aware at geometric
boundaries, and deterministic in temporal overlaps. Do not use periodic padding across the two
rear boundaries, and do not blend across packed eyes. A framewise image upscaler is not acceptable
because it can reintroduce flicker. Use a temporally consistent video super-resolution stage only
if native or tiled generation cannot meet the target resolution.

## 9. Inference

1. Render both eye warps, range, footprint, disocclusion, and periphery masks on the spherical
   atlas.
2. Enforce angular-parallax safety before generation so conditioning matches final geometry.
3. Reproject trustworthy neighboring-frame evidence into holes before invoking the generator.
4. Build normalized per-ray conditioning without target-eye leakage.
5. Run overlapping spherical-atlas video inference within each shot.
6. Compose predicted and warped eye views with confidence-aware $\alpha_e$.
7. Resolve atlas seams and pole caps in direction space, then resample once to the export texture.
8. Validate stereo geometry, metadata, and headset comfort before encoding.

The model never modifies source-supported left-eye samples except inside an explicitly declared
uncertainty band. Spherical reprojection and peripheral generation are unavoidable changes to the
left output canvas and remain visible in provenance.

## 10. Evaluation gates

The inpainter must improve or preserve:

- hole-region L1/PSNR/SSIM and perceptual quality;
- boundary-seam error;
- pole-cap and spherical-atlas seam error;
- known-region preservation;
- temporal warping error in generated regions;
- left/right feature consistency on source-supported surfaces;
- tangent-space angular disparity and vertical-alignment correctness;
- binocular consistency in generated periphery;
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
- planar raster processing versus spherical-atlas processing;
- independent-eye versus joint/world-consistent peripheral completion;
- generator-only holes versus temporal source-evidence fusion followed by generation.

Complexity is retained only when it wins the relevant held-out gate.
