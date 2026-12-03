# Implementation status

## Single-image extension

`src/image_inpainter/` provides the StereoGen adapter and a thin singleton-frame wrapper around
the existing rendering, mask, and composition core. `scripts/run_image_pipeline.py` estimates
depth from one photograph or illustration, applies the shared baseline selector, and exports
full-SBS PNG plus diagnostics. The photo profile uses Depth Pro metric depth. The illustration
profile uses pinned DA3MONO-LARGE relative depth mapped to explicit virtual metres, with adjustable
relief and numeric disparity diagnostics. Optional PaddleOCR detection plus local mask refinement
supports text preservation or a foreground caption plane. A size threshold leaves small background
lettering at scene depth, and manual masks bypass detection. Text restoration respects target-space
visibility. `scripts/download_stereogen.py` and `scripts/download_image_models.py` install pinned,
verified assets. Model inference and preprocessing use local files only.
M2SVid is available as a single-image comparison backend. Image quality promotion remains pending;
see [image workflow](images.md). The video production policy is unchanged.

This page separates the approved architecture from completed implementation and release-quality
validation. Design approval is not a claim that the corresponding code or checkpoint exists.

## Canonical product path

```text
rectangular left video
→ temporally stable metric depth
→ rectangular right-eye warp, mask, and valid depth bounds
→ depth-conditioned M2SVid completion
→ complete M2SVid-predicted right eye
→ [ LEFT | RIGHT ] full-SBS export
```

Explicit neighboring-frame right-view recovery, multi-view fusion, scene flow, layered depth
images, and spherical rendering are not part of the product path.

## Approved temporal-depth design

Raw Depth Pro is the default. The converter also accepts `--depth-smoother rgbd-symmetric`
and `--depth-smoother rgbd-posthoc`. Both use the same five-frame RGB-D network and ship
with frozen inference weights. The CNN learns how much weight to give each same-pixel depth
observation. Training follows visible 3D surfaces using TartanAir camera poses and metric labels.
Inference needs the left RGB frames, their Depth Pro estimates, and shot boundaries.

See the [RGB-D smoother and benchmark results](temporal_depth_stabilizer.md).

## Implemented product components

### Metric Video Depth Anything backend and comparison

`generate_vr_video.py --depth-model video-depth-anything` selects the tested metric Large model
through the normal stereo pipeline, including `--save-stages` and resume support. Depth Pro
performs the recording-level focal calibration only. The model retains its official temporal
inference and resets at shot boundaries. Depth caches pin the model installation, source-frame
hashes, timing, shot boundaries, and every depth file. Model memory is released before M2SVid.
The option is explicit; the default Depth Pro backend is unchanged, and broader quality
qualification remains pending.

`scripts/experiments/evaluate_video_depth.py` evaluates the official Metric Video Depth Anything
Large checkpoint against a saved stereo run. It preserves source frames, camera intrinsics,
rendering, and completion settings, and records the actual parallax-limited camera separation.
The upstream temporal inference is retained; only the independent spatial encoder is batched
to reduce memory. Model provenance, raw depth, stage videos, and comparison diagnostics are
saved separately. See the
[comparison command](commands/pipeline_commands.md#experimental-metric-video-depth-anything-comparison).

### Rectangular stereo renderer

`warping.RectilinearStereoRenderer` implements general
$(K_L,K_R,T_{R\leftarrow L})$ projection with:

- FP32 metric geometry;
- depth-aware subpixel splatting;
- nearest-depth z-buffering;
- warped right RGB and target depth;
- target-depth validity;
- coverage and disocclusion;
- collision and edge uncertainty;
- confidence and source-pixel coordinates;
- conservative occluder-relative depth lower bounds and validity for attributable interior
  disocclusions.

Depth-bound attribution follows a bracketed interior scanline gap with a material depth
discontinuity. Border and unsupported gaps remain invalid. Calibrated real-stereo evaluation of
attribution precision and coverage is still required.

`AngularParallaxBaselineSelector` chooses one comfort-bounded physical baseline per shot. The
renderer does not use spherical projection, toe-in, disparity clamping, or a post-render texture
shift.

### Rectangular stereo calibration data

The corpus manifest, recording-scoped segmentation, held-out rectification gates, locked focal
policy, and effective-scale evaluator are implemented. The representative clip's bounded
calibration ladder now supports separate per-eye principal points, small per-eye export scales
around one shared physical focal, and one radial `k1` coefficient per eye. Radial artifacts apply
the complete camera model to points and frames with cached single-pass remapping.

The best sparse tier admits 15,574/72,030 frames (21.6%) through the held-out 2-pixel
rectification gate, but all three admitted leaves fail the locked effective-scale error gates
despite held-out R² of 0.94–0.98. The motion-rich synchronization audit confirms byte-identical
packet timing and selects integer offset zero; its sub-frame/readout model is consistent with zero
and does not improve unseen median error, so no correction is applied.

Dense qualification now evaluates every fresh two-second sample inside those three leaves and
reports low/medium/high monocular-motion strata. It evaluates 130 additional frames with no
calibration/validation reuse. All three leaves fail: maximum per-frame vertical P95 is 2.22, 5.94,
and 3.19 pixels, while feature-support gates remain strong. The middle leaf also fails positive
horizontal-disparity support. The qualified manifest therefore admits zero frames and publishes
no rectification reference. No new Depth Pro or effective-scale run is justified, so real-stereo
warp/M2SVid evaluation and adapter fine-tuning remain blocked pending original calibration
metadata or newly fitted shorter geometry-stable units. See
[Stereo dataset audit](stereo_dataset_audit.md).

### M2SVid completion

`inpainter.M2SVideoInpainter` adapts the released mask-aware M2SVid one-step model. It:

- loads the official M2SVid and OpenCLIP weights lazily;
- accepts left video, warped right video, and edit mask;
- pads short clips to the model's 25-frame contract;
- assigns diffusion and conditioning-augmentation noise from global frame and spatial coordinates,
  so the same pixel receives identical stochastic conditioning in every overlapping invocation;
- processes long shots with complementary raised-cosine temporal overlap;
- balances spatial tile positions and uses flat-core, raised-cosine halo weights;
- exposes final renderer-supported mask dilation as a release identity for locked boundary-cleanup
  ablations; the current production release locks two pixels after the 1/2/3-pixel comparison;
- reports generated-region temporal change and sharpness, edit-boundary gradients, generated-pair
  coverage, tile seams, and source-supported-region change.

`inpainter.StereoVideoPipeline` derives the edit mask from the same-frame render, invokes the
inpainter, and uses its complete prediction as the production right eye. The former exact
warp/prediction compositor remains available through `masked-exact` for controlled comparisons.
Ordinary SVD is rejected rather than silently substituted for a stereo-inpainting checkpoint.

`InpaintConditioning` carries target-depth validity and occluder-relative bounds. A
zero-initialized geometry branch now encodes nine declared renderer channels on the latent grid and
injects residuals after encoder blocks 2, 5, 8, and 11. Its zero projections reproduce the frozen
base path exactly. Adapter checkpoints are weights-only-loaded, SHA-pinned, architecture checked, and
bound to the exact base-M2SVid checkpoint. No adapter is enabled in the production bundle until a
calibrated-stereo-trained checkpoint wins the locked promotion evaluation; the current deployed
completion path therefore remains frozen base M2SVid.

### Temporal-depth implementation

The RGB-D runtime ships two checksum-pinned inference checkpoints and uses overlapping
spatial tiles for full-frame inference. Its cache identifies input content, weights, and shots.
The training loader derives visibility from simulator cameras and corrected ground-truth depth.
The [RGB-D smoother and benchmark results](temporal_depth_stabilizer.md) include synthetic and end-to-end comparisons.

The first canonical manifest builder targets the prepared TartanAir v2 layout. Virtual KITTI 2,
Dynamic Replica, and diverse real-video evaluation remain future data work. Full-resolution
quality, memory, throughput, and downstream stereo gates remain before release.

### Export

`scripts/run_stereo_pipeline.py` implements resumable:

1. decode and shot detection;
2. calibration-prepass Depth Pro with one recording-locked focal;
3. temporal depth stage integration point;
4. shot-stable baseline selection;
5. same-frame rectangular right-eye rendering;
6. M2SVid completion with temporal/spatial overlap;
7. complete M2SVid right-eye composition;
8. left-first full-SBS encoding;
9. optional standalone right-eye encoding;
10. audio and source-metadata remux.

## Release work remaining

Code completeness is not model-quality validation. Before calling the system production-ready:

Evaluate the smoother on longer, full-resolution clips with camera motion, fast foreground
motion and thin structures. Measure memory, throughput, disparity stability and outline
preservation. Add independent environments and calibrated stereo before considering promotion.

1. evaluate same-frame renderer masks and depth bounds against calibrated real stereo;
2. fine-tune and calibrate the M2SVid geometry-conditioning adapter;
3. benchmark base and depth-conditioned M2SVid on calibrated rectangular stereo;
4. validate temporal overlap, spatial tiling, complete-prediction quality against masked-exact,
    comfort, and SBS playback;
5. lock color, encoder, memory, throughput, and viewing-comfort budgets.

If M2SVid fails a locked quality gate, first tune masks, depth, warping, overlap, or M2SVid itself.
Consider multi-view recovery, LDI, scene flow, or another generator only after a focused ablation
shows that the simpler fixes are insufficient.
