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

The production architecture initializes from the released M2SVid checkpoint and adds a
zero-initialized geometry-conditioning adapter. The base conditioning remains left RGB,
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
bound validity, and the edit mask. Production assets identify both the base M2SVid checkpoint and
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

## 11. Reproducible spatial-context diagnosis

`scripts/inpainter/audit_spatial_context.py` reconstructs conditioning from a completed,
identity-matched `generated-full` / raw-depth run. It retains the original shot baseline,
intrinsics, renderer mask settings, frame numbers, and checkpoint. It exports synchronized source,
fixed-scale depth, warp, edit mask, completed eye, and actual spatial/temporal boundary overlays.
Preparation refuses mismatched cached render reports or clips spanning a shot cut.

The experimental sweep compares native 320-, 384-, and 512-pixel tiles, an eight-pixel-aligned
320-pixel control, and a reduced-resolution pair. Both members of the reduced-resolution pair
use the same aspect-preserving resize, conservative mask reduction, replicate padding to a
384-pixel square, and final crop. One uses four overlapping 320-pixel tiles; the other uses one
384-pixel window. This avoids confusing a resolution change with the effect of removing tiling.
These diagnostics do not change production configuration.

`scripts/inpainter/measure_context_audit.py` computes bidirectional RAFT on the original left and
existing production right. All experimental right eyes share the same reference flow and
forward/backward validity. No photometric rejection removes high-residual pixels. Reports include
accepted coverage, motion-compensated RGB/depth/disparity residuals, mask changes, generated border
and interior regions, changes introduced by the model on source-supported regions, and descriptive
associations with window boundaries and trajectories crossing original tile edges. Empty regions
are missing values, not zero error. The first and last 12 frames are excluded from aggregate
comparisons to avoid shortened-context effects.

The estimated flow is not ground truth; temporal residuals alone cannot establish perceptual
quality or stereo fidelity. Blurring or erasing a detail can lower a temporal score. Compare
source-supported appearance and image gradients, inspect named failures, and distinguish
same-resolution controls from downsampled diagnostics. A newly generated 320-pixel control is
included because reproductions of older cached outputs are not bit-exact across execution paths
and environments. Runtime figures are diagnostic, not isolated throughput benchmarks.

Example (run from the repository root with the pinned environment and GPU access):

```bash
.venv/bin/python scripts/inpainter/audit_spatial_context.py prepare \
  --work artifacts/stereo_smoke/savannah_portrait_production_work \
  --report artifacts/stereo_smoke/savannah_portrait_production_sbs.report.json \
  --cache /tmp/stereo_context_audit/savannah_event.npz --start 182 --frames 77

.venv/bin/python scripts/inpainter/audit_spatial_context.py sweep \
  --cache /tmp/stereo_context_audit/savannah_event.npz \
  --output artifacts/context_audit_20261023/savannah_event --measure

.venv/bin/python scripts/inpainter/audit_spatial_context.py overview \
  --cache /tmp/stereo_context_audit/savannah_event.npz \
  --output artifacts/context_audit_20261023/savannah_event

.venv/bin/python scripts/inpainter/export_context_comparison.py \
  --cache /tmp/stereo_context_audit/savannah_event.npz \
  --output artifacts/context_audit_20261023/savannah_event
```

Each variant preserves its input/checkpoint identity, exact tile/window layout, completion or
allocation-failure status, peak GPU memory, lossless predicted frames, and overlapping-window
disagreement. The exporter writes native and reduced-resolution comparison videos, a
`masked-exact` diagnostic, native `[ LEFT | RIGHT ]` SBS clips, temporal plots, and JSON tables.
The reported seven-second event also has separate pre-blend predictions for selected frames.
All video exports use the installed PyAV codecs rather than an external FFmpeg executable.

### Measured findings: 2026-10-24

Artifacts are under `artifacts/context_audit_20261023/`. The audit uses Savannah frames 26–102
and 182–258, plus a second portrait video at frames 26–76. The complete 286-frame Savannah
stage overview is also exported. The user-identified MP4 and the cached production MP4 have
the same SHA-256. These are small diagnostic excerpts, not a release qualification set.

The reported foreground disappearance is reproducible at frame 218 (7.27 seconds): source RGB
and the fixed warp preserve detail that the 320-pixel full-frame prediction removes. Two
inspection regions (`x=90:210,y=500:620` and `x=300:420,y=500:620`) contain no edit-mask pixels.
Both independently generated windows starting at 195 and 208 already contain the error, before
their temporal blend. The failure therefore starts in M2SVid's reconstruction of valid content;
it is not introduced by the video encoder or solely by overlap blending. The aligned 320-pixel
control still shows the failure. Native 384- and 512-pixel tiles preserve this detail substantially
better while retaining the complete-prediction composition policy.

In the fixed foreground inspection box `x=80:440,y=480:640`, averaged over frames 216–226 and
excluding edit-mask pixels, RGB MAE against the unchanged warp is 0.02473 for the newly run
320-pixel control, 0.01198 for 384, and 0.01093 for 512: reductions of 52% and 56%. Aligned 320
achieves 0.02285 and does not resolve the visual failure. This is a post hoc localization metric
against the warp, not a ground-truth right-eye score.

The broader temporal results are mixed. Motion-compensated temporal change in the model's
source-supported edits, relative to the freshly run 320-pixel baseline (lower is better), is:

| Excerpt | Native 384 | Native 512 |
| --- | ---: | ---: |
| Savannah, early | +1.6% | −6.7% |
| Savannah, reported event | −4.6% | −13.8% |
| Second portrait | +6.6% | +1.5% |

The second portrait's 512-pixel output changes source-supported appearance less than 320 and
retains stronger gradients, but does not reduce every temporal metric. Smaller temporal residuals
alone would have missed the foreground erasure. The reduced-resolution whole-frame control does
not provide a consistent improvement over its equally resized tiled counterpart. The unsupported
right border also has no consistent improvement from larger native tiles.

Observed peak allocated/reserved GPU memory on the RTX 5090 is approximately 11.5/16.8 GiB for
320, 14.0/21.5 GiB for 384, and 20.3/29.8 GiB for 512 on the Savannah excerpts. The 512-pixel
run completed after a recoverable convolution-workspace allocation retry. These observations do
not guarantee that every resolution or mask density fits. Larger tiles are useful quality
candidates for the named failure; no production-default promotion follows from this audit.

The full 286-frame Savannah 512-pixel run completed in 329.9 seconds with 22.3/28.6 GiB peak
allocated/reserved memory. Its SBS export is
`artifacts/stereo_smoke/savannah_portrait_512_full/savannah_portrait_512_Full_SBS.mp4`.

A subsequent 576-pixel test covers frames 182–258 at the same native resolution, seed, frozen
conditioning, and 25-frame context. The audit-only `--pad-to-tile` flag replicates the rightmost
36 columns of RGB and masks before inference, then crops the prediction to 540×960. This avoids
the normal short-dimension clamp to 512. The layout changes from four 512-pixel tiles to two
576-pixel tiles, so the comparison tests both context and tile layout; padding adds no new scene
information. Production defaults are unchanged.

The first 576 attempt exhausted GPU memory. Retrying with the expandable CUDA allocator completed
in 68.2 seconds, with 24.1/29.3 GiB peak allocated/reserved memory. Reproduce the successful run:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python \
  scripts/inpainter/audit_spatial_context.py generate \
  --cache /tmp/stereo_context_audit/savannah_event.npz \
  --output artifacts/context_audit_20261023/savannah_event/native576_expandable \
  --tile 576 --pad-to-tile
```

That directory contains the 576 right eye, SBS excerpt, and normal/quarter-speed 512-versus-576
comparisons. This establishes that this excerpt fits, not that 576 is universally better or that
every clip fits. Remaining work is headset comparison, continued diagnosis of unsupported-border
completion, and qualified temporal-depth evaluation. The audit does not justify a new model or
a new geometry pipeline by itself.

The full 576-pixel Savannah baseline subsequently completed all 286 frames in 232.4 seconds,
with 26.3/29.3 GiB peak allocated/reserved memory. Its SBS export is
`artifacts/stereo_smoke/savannah_portrait_576_full/savannah_portrait_576_Full_SBS.mp4`.

For the temporal-overlap comparison, keep that baseline's frozen conditioning, 576-pixel tiles,
padding, seed, and 25-frame context, and vary only the overlap:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python \
  scripts/inpainter/audit_spatial_context.py generate \
  --cache /tmp/stereo_context_audit/savannah_full.npz \
  --output artifacts/stereo_smoke/savannah_portrait_576_overlap20_full \
  --tile 576 --pad-to-tile --temporal-overlap 20
```

The audit's `--temporal-overlap` defaults to 12 and accepts 0–24. Overlap 20 advances by five
frames and produces 54 windows for this clip instead of 22; it does not increase the 25-frame
context seen by a single prediction. The final window is anchored to the clip's end, so its
overlap can exceed the requested value. Complete predictions use the same sequential temporal
blend as the baseline. The run report records the exact window starts, overlap, and allocator.

The overlap-20 run completed in 517.2 seconds with 26.3/30.1 GiB peak allocated/reserved memory.
Four inspected raw predictions from the shared window starting at frame 195 matched the
overlap-12 baseline byte for byte, confirming unchanged inference for that shared window.
Headset comparison is still needed to determine whether the increased overlap reduces the
reported background shimmer without introducing visible softness or other artifacts.

### H3 source-frame-rate comparison: 2026-10-27

The first H3 garden conversion used the backend's default 30 fps conditioning despite a 24 fps
source. Production now passes the source rate explicitly and records it in the render identity.
The complete 124-frame clip was rerun at 24 fps conditioning with the same native 1344×768 RGB,
raw Depth Pro maps, calibration, selected baseline, seed 17, 576-pixel tiles, 25-frame windows,
20-frame temporal overlap, and complete-prediction composition. The 30 fps baseline was retained.

The corrected output and validation artifacts are under
`artifacts/stereo_smoke/h3_garden_576_overlap20_fps24_full/`. The run completed in 681.6 seconds.
Both MP4 exports decode all 124 frames at 24 fps and retain the source AAC packets exactly.
The SBS contains equal 1344×768 eyes in left/right order. Comparison verified 249 unchanged
RGB/depth/calibration file checksums, identical remaining render settings, and identical left-eye
pixels across every lossless output frame.

The mean absolute right-eye difference from the 30 fps baseline is 0.04634 on an 8-bit 0–255
scale; the maximum channel difference is 13. The sampled comparison frames look very similar.
These are change measurements, not quality scores: this clip does not demonstrate a substantial
quality gain from correcting the conditioning, and headset comparison remains subjective.
