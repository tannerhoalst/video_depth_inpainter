# Stereo video inpainter

The inpainter completes holes in the rectangular right eye after same-frame depth warping. The
default model is M2SVid because it was designed for this exact monocular-to-stereo task.

## 1. Inputs and output

For each shot, the renderer supplies:

- original left video $I^L$;
- warped right video $I^{R,\mathrm{warp}}$;
- target-view depth, validity, and confidence;
- disocclusion, collision, and edge-uncertainty masks;
- an occluder-relative lower depth bound and bound-validity mask for attributable
  disocclusions.

The edit mask is:

$$
M_{\mathrm{edit}}
=M_{\mathrm{disocclusion}}
\cup M_{\mathrm{declared\ uncertainty}},
$$

where the uncertainty region is a narrow, resolution-aware band around unreliable warp
boundaries. Production admits edge uncertainty only when it lies within one pixel of a genuine
disocclusion, then applies the release-locked two-pixel final edit-mask dilation. Independent
monocular-depth
edges are trustworthy warped content, not missing content, and must not trigger broad
regeneration. The mask should not expand merely to make generation easier.

The final dilation is an explicit release parameter. The locked 1/2/3-pixel calibration selected
two pixels: it removed the residual renderer-contaminated contour while preserving exact known
pixels and avoided the unnecessary generated-area expansion and boundary regression measured at
three pixels. Future release calibration must likewise select
the narrowest radius that removes renderer-contaminated antialiasing at the causative
disocclusion boundary. Every variant must keep the edge-admission rule, renderer, depth, model,
global noise, and all other settings fixed.

M2SVid predicts $I^{R,\mathrm{pred}}$. The production output is the complete prediction:

$$
I^R=I^{R,\mathrm{pred}}.
$$

The warp and edit mask remain conditioning inputs, but no final right-eye pixel is locked to the
warp. Every spatial tile is generated. Headset A/B testing found this composition substantially
better on the initial evaluation clips.

The `masked-exact` comparison mode restores the former policy:

$$
I^R=(1-M_{\mathrm{edit}})I^{R,\mathrm{warp}}
+M_{\mathrm{edit}}I^{R,\mathrm{pred}}.
$$

This exact-composition baseline remains important for detecting full-frame identity, texture,
text, or fine-detail regressions.

The depth bound does not assign a guessed depth to a hole. It says only that a generated hidden
surface must remain behind the foreground surface that revealed it:

$$
Z_{\mathrm{generated}}\ge Z_{\mathrm{occluder}}+\Delta_Z.
$$

This gives the completion model useful depth ordering while leaving appearance and exact
background geometry to temporal RGB context.

## 2. Why M2SVid

The released [M2SVid](https://github.com/google-research/m2svid) architecture conditions jointly
on:

- the original left video;
- the depth-reprojected right video;
- the disocclusion mask.

It uses temporal context for missing pixels and was trained specifically for stereo right-view
inpainting and refinement. This is a much closer match than a generic image-to-video or arbitrary
video-inpainting model.

The implementation uses `inpainter.M2SVideoInpainter`. The required inference source is a curated,
licensed snapshot under `src/inpainter/_vendor/m2svid_runtime`; checkpoints remain separate ignored
assets.

## 3. Alternatives

M2SVid remains the production baseline until another model wins a controlled comparison.

| Model class | Role |
| --- | --- |
| M2SVid | Default; exact task match with released code and weights |
| StereoCrafter | Older stereo-specific benchmark; not the default |
| DreamStereo | Promising future benchmark if reproducible code and weights are available |
| Eye2Eye-style direct synthesis | Research alternative for transparency/reflections; not a hole-inpainting drop-in |
| Generic video diffusion | Not preferred because it lacks stereo-specific conditioning |

Ordinary Stable Video Diffusion is image-to-video, not a native masked stereo inpainter.
Production code must fail clearly rather than silently substitute it.

## 4. Conditioning contract

`InpaintConditioning` exposes:

- `left_video`;
- `warped_right`;
- `target_depth`;
- `target_depth_valid`;
- `renderer_confidence`;
- `disocclusion`;
- `collision`;
- `edge_uncertainty`;
- `occluder_depth_lower_bound`;
- `occluder_bound_valid`;
- final `mask`.

The converter uses the released M2SVid checkpoint. An optional geometry-conditioning
adapter starts with zero-initialized residual projections. The base conditioning remains left RGB,
warped-right RGB, and the edit mask. The adapter encodes:

- z-buffered target depth and its validity;
- renderer confidence and boundary uncertainty;
- the occluder-relative depth bound and its validity;
- optional signed distance to the causative disocclusion boundary.

Zero initialization preserves the released model's behavior at the start of fine-tuning. The
implemented adapter injects residual features after M2SVid encoder blocks 2, 5, 8, and 11,
corresponding to the four latent resolutions. It does not overload mask values or append untrained
channels to an existing checkpoint. Its nine channels are normalized target depth, depth validity,
renderer confidence, disocclusion, collision, edge uncertainty, normalized occluder lower bound,
bound validity, and the edit mask. An adapter-enabled release identifies both the base M2SVid checkpoint and
a compatible geometry-adapter checkpoint. Execution fails closed when a configured adapter is
missing, has the wrong SHA-256, declares a different architecture, or was trained against another
base checkpoint.

The checked-in production bundle deliberately leaves the adapter disabled until a trained
checkpoint beats frozen M2SVid. An untrained adapter is exactly neutral because every residual
projection is initialized to zero.

No target-right image, target-right depth, or evaluation-only label may enter runtime
conditioning.

## 5. Long videos and high resolution

The released model uses 25-frame clips. Production inference:

1. splits work at shot boundaries;
2. pads shots shorter than one model window;
3. uses deterministic overlapping windows for long shots;
4. blends the complete predictions from overlapping windows;
5. retains mask-aware exact overlap behavior in the `masked-exact` comparison mode;
6. uses overlap tiling for frames larger than the model's practical resolution.

The production video runner passes the probed source frame rate to M2SVid's `fps_id`
conditioning, preserving fractional rates. This is separate from the fixed 25-frame window
length and does not resample playback. The render report and cache identity record
`inpainter_fps_condition`; older render caches are invalidated. Direct backend callers must
supply their video's frame rate through `M2SVideoConfig.fps_condition` (default 30 for callers
without video metadata, including the still-image comparison backend).

Each global frame owns deterministic diffusion noise and separate deterministic conditioning
augmentation noise. Spatial tiles crop those same latent fields, and temporal windows reuse them
for repeated global frame indices. Tile positions are balanced across the image rather than
leaving an oversized final overlap. Flat cores and complementary raised-cosine halos form a smooth
partition of unity; temporal overlaps use the same complementary policy. Tile boundaries and
temporal-window boundaries remain mandatory release measurements.

## 6. Training data

Fine-tuning requires synchronized calibrated rectangular stereo:

- matching left/right timestamps;
- $K_L$, $K_R$, distortion, and $T_{R\leftarrow L}$;
- baseline in metres;
- common rectified crop;
- eye order and orientation;
- shot boundaries and color metadata.

The real target eye is supervised ground truth. Estimated target-eye depth is a pseudo-label.
Training masks should primarily come from the production renderer so their geometry matches
inference. Artificial masks may be used only as declared regularization.

Each training example also carries renderer-derived target-depth validity and
occluder-relative bounds. Calibrated right-eye depth may supervise the geometry adapter and depth
ordering, but it is a label only and is never runtime conditioning.

## 7. Training objectives

If fine-tuning becomes necessary, optimize the actual model formulation:

- diffusion noise/velocity prediction for a conventional diffusion model;
- direct latent/image supervision for a declared single-step distilled model.

Useful auxiliary objectives include:

- hole reconstruction;
- boundary-seam reconstruction;
- known-region preservation;
- masked perceptual quality;
- flow-valid temporal consistency;
- stereo consistency on source-supported surfaces;
- differentiable depth consistency;
- depth-order compliance in attributable disocclusions.

Do not apply left/right consistency inside true right-eye disocclusions, because no left-eye sample
exists there.

For a generated or auxiliary predicted hole depth $\widehat Z$, the one-sided ordering loss is

$$
\mathcal L_{\mathrm{order}}
=m_{\mathrm{bound}}\,
\operatorname{ReLU}
\left(Z_{\mathrm{lower\ bound}}-\widehat Z\right).
$$

The loss is evaluated only where `occluder_bound_valid` is true. A jointly trained auxiliary
right-depth head is preferred for this loss; repeatedly applying an unrelated monocular depth
model to generated RGB is acceptable only as a measured ablation.

## 8. Inference sequence

1. Select the comfort-safe shot baseline.
2. Render the rectangular right eye.
3. Derive disocclusion, uncertainty, and occluder-relative depth-bound metadata.
4. Build RGB, mask, and geometry conditioning.
5. Run shot-local overlapping inference.
6. Use the complete M2SVid-predicted frame as the right eye.
7. Blend complete predicted temporal windows and spatial tiles without visible seams.
8. Validate stereo geometry, seams, temporal stability, and comfort.

The original left eye is unchanged except for declared output color handling and encoding.
The 32 GiB RTX 5090 release profile uses 320-pixel spatial tiles with 64-pixel overlap. This keeps
workspace headroom for released 25-frame M2SVid windows on landscape and square 960-pixel inputs.
Larger tiles can request multi-gigabyte convolution workspaces and are not the production default.

## 9. Evaluation gates

Measure:

- hole-region PSNR/SSIM/perceptual quality;
- boundary seam error;
- source-supported-region quality and change relative to the warp;
- exact known-region preservation in the masked-exact baseline;
- temporal warping error in generated regions;
- non-motion-compensated generated-region temporal L1 as a diagnostic, reported alongside the
  same-pixel left-eye value and generated-pair coverage;
- generated-region spatial-gradient retention and edit-boundary gradient ratios;
- depth-order violation rate in attributable disocclusions;
- left/right feature consistency on source-supported surfaces;
- disparity and vertical alignment;
- temporal-window and spatial-tile seams;
- identity, face, text, and thin-structure stability;
- human preference and headset comfort;
- runtime and peak memory.

Required baseline comparisons are:

- warp only;
- M2SVid without final trusted-pixel restoration;
- M2SVid with exact composition;
- base M2SVid versus the depth-bound geometry adapter;
- raw versus temporally refined depth;
- native versus tiled/windowed inference.

Complexity is added only when it improves a locked held-out gate.

## 10. Future experiments

If the canonical depth-conditioned M2SVid pipeline leaves a repeatable failure, evaluate the
smallest targeted change first:

1. mask calibration;
2. depth/boundary improvement;
3. geometry-adapter or declared M2SVid fine-tuning;
4. an alternative stereo-specific completion model;
5. only then explicit multi-view recovery or layered depth.

Scene flow, neighboring-frame right-view reprojection, and LDI are not current implementation
requirements.


## Reproduce the evaluation

Run the base model on a prepared calibrated sequence from the repository root.

```bash
python scripts/inpainter/evaluate_m2svid.py --sequence /path/to/prepared-sequence \
  --output artifacts/inpainter_smoke/evaluation.json --frames 25 --resolution 512
```

For the tile-size and mask-radius experiments, see the [spatial-context audit](benchmarks/inpainting_spatial_context.md).
