# Stereo video inpainter

The inpainter completes holes in the rectangular right eye after same-frame depth warping. The
default model is M2SVid because it was designed for this exact monocular-to-stereo task.

## 1. Inputs and output

For each shot, the renderer supplies:

- original left video $I^L$;
- warped right video $I^{R,\mathrm{warp}}$;
- target-view depth and confidence;
- disocclusion, collision, and edge-uncertainty masks.

The edit mask is:

$$
M_{\mathrm{edit}}
=M_{\mathrm{disocclusion}}
\cup M_{\mathrm{declared\ uncertainty}},
$$

where the uncertainty region is a narrow, resolution-aware band around unreliable warp
boundaries. The mask should not expand merely to make generation easier.

M2SVid predicts $I^{R,\mathrm{pred}}$. Final output is:

$$
I^R=(1-M_{\mathrm{edit}})I^{R,\mathrm{warp}}
+M_{\mathrm{edit}}I^{R,\mathrm{pred}}.
$$

Reliable warped pixels are therefore preserved exactly before encoding.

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
- `renderer_confidence`;
- `disocclusion`;
- `collision`;
- `edge_uncertainty`;
- final `mask`.

The released M2SVid checkpoint directly consumes left RGB, warped-right RGB, and the mask.
Additional learned channels require a separately trained compatible checkpoint; they must not be
silently concatenated.

No target-right image, target-right depth, or evaluation-only label may enter runtime
conditioning.

## 5. Long videos and high resolution

The released model uses 25-frame clips. Production inference:

1. splits work at shot boundaries;
2. pads shots shorter than one model window;
3. uses deterministic overlapping windows for long shots;
4. blends only pixels editable in both overlapping windows;
5. prefers a trusted result if either window marks a pixel as known;
6. uses overlap tiling for frames larger than the model's practical resolution.

Spatial tiles share deterministic blending. Tile boundaries and temporal-window boundaries must be
included in release evaluation.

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
- optional differentiable depth consistency.

Do not apply left/right consistency inside true right-eye disocclusions, because no left-eye sample
exists there.

## 8. Inference sequence

1. Select the comfort-safe shot baseline.
2. Render the rectangular right eye.
3. Derive disocclusion and uncertainty masks.
4. Build M2SVid conditioning.
5. Run shot-local overlapping inference.
6. Composite generated pixels only under the edit mask.
7. Blend temporal windows and spatial tiles without altering trusted pixels.
8. Validate stereo geometry, seams, temporal stability, and comfort.

The original left eye is unchanged except for declared output color handling and encoding.

## 9. Evaluation gates

Measure:

- hole-region PSNR/SSIM/perceptual quality;
- boundary seam error;
- exact known-region preservation;
- temporal warping error in generated regions;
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
- raw versus temporally refined depth;
- native versus tiled/windowed inference.

Complexity is added only when it improves a locked held-out gate.

## 10. Future experiments

If the M2SVid baseline leaves a repeatable failure, evaluate the smallest targeted change first:

1. mask calibration;
2. depth/boundary improvement;
3. M2SVid fine-tuning;
4. an alternative stereo-specific completion model;
5. only then explicit multi-view recovery or layered depth.

Scene flow, neighboring-frame right-view reprojection, and LDI are not current implementation
requirements.
