# Implementation status

This page separates the approved architecture from completed implementation and release-quality
validation. Design approval is not a claim that the corresponding code or checkpoint exists.

## Canonical product path

```text
rectangular left video
→ temporally stable metric depth
→ rectangular right-eye warp, mask, and valid depth bounds
→ depth-conditioned M2SVid completion
→ exact trusted-pixel composition
→ [ LEFT | RIGHT ] full-SBS export
```

Explicit neighboring-frame right-view recovery, multi-view fusion, scene flow, layered depth
images, and spherical rendering are not part of the product path.

## Approved temporal-depth design

The normative depth stage is [Temporal depth stabilizer](temporal_depth_stabilizer.md):

```text
RGB + framewise Depth Pro
→ frozen bidirectional flow and validity
→ five-frame flow-aligned robust log-inverse-depth estimate
→ calibration-locked raw/temporal blend
→ stabilized metric depth
```

Required production properties include:

- RGB and raw Depth Pro are the only visual runtime inputs;
- neighboring evidence is associated through validated flow before robust aggregation;
- unsupported pixels preserve raw high-resolution Depth Pro exactly;
- the blend ratio is calibration selected under metric and boundary constraints;
- inference caches only local frames and flow pairs and uses constant memory with video duration;
- one 32 GB RTX 5090 supports inference;
- 1080p inference achieves at least 3 output frames/s and targets 6 output frames/s including flow.

The calibrated prior, runtime contracts, bounded checkpoint-free full-shot inference, corpus
preprocessing, calibration, locked baseline evaluation, and end-to-end integration are
implemented. The sequence-disjoint TartanAir pilot selected blend ratio `0.8` and passed locked
temporal, metric, and boundary validation. The learned residual candidate did not beat that prior
and is not part of deployment.

## Implemented product components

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
  coverage, tile seams, and exact trusted-pixel preservation.

`inpainter.StereoVideoPipeline` derives the edit mask from the same-frame render, invokes the
inpainter, and copies all pixels outside the mask exactly from the warped right eye. Ordinary SVD
is rejected rather than silently substituted for a stereo-inpainting checkpoint.

`InpaintConditioning` carries target-depth validity and occluder-relative bounds. A
zero-initialized geometry branch now encodes nine declared renderer channels on the latent grid and
injects residuals after encoder blocks 2, 5, 8, and 11. Its zero projections reproduce the frozen
base path exactly. Adapter checkpoints are weights-only-loaded, SHA-pinned, architecture checked, and
bound to the exact base-M2SVid checkpoint. No adapter is enabled in the production bundle until a
calibrated-stereo-trained checkpoint wins the locked promotion evaluation; the current deployed
completion path therefore remains frozen base M2SVid.

### Temporal-depth implementation

`temporal_depth` implements the first canonical replacement layer:

- strict frame, provider, metric-depth, directional-correspondence, and stabilized-depth
  contracts;
- atomic, versioned, pickle-free tensor artifacts;
- source-frame SHA-256 identities that invalidate only dependent raw-depth and flow artifacts when
  an RGB frame changes;
- flow resizing with pixel-unit correction;
- target-to-neighbor sampling;
- forward/backward cycle error and resolution-aware validity;
- explicit rejection across shot boundaries;
- lazy frozen bidirectional RAFT using the pinned `C_T_SKHT_V2` weights;
- cycle- and photometric-derived directional confidence and occlusion evidence;
- one atomic compact cache record per unordered pair, with both directions stored at the
  quarter-resolution temporal grid;
- a target-centered five-frame calibrated temporal prior;
- flow-aligned robust log-inverse-depth aggregation;
- exact raw Depth Pro fallback when temporal evidence is invalid;
- positive finite metric output over one unchanged target grid;
- supervised metric, inverse-depth, scale-invariant, boundary, correction, and confidence losses;
- motion-compensated temporal-gradient supervision that preserves real camera-space depth change.
- raw-depth anchoring weighted toward thin/raw boundaries and weak temporal support;
- bounded-correction and near-bound regularization;
- alternate-context cross-window consistency;
- denominator, coverage, and empty-mask diagnostics for every stabilizer objective;
- a checkpoint-free calibrated-prior runtime;
- bounded five-frame and pair-flow caches;
- one frame load and one flow estimate per unique local pair;
- explicit cache reset and invalid endpoint context at every shot boundary;
- BF16 model execution with FP32 depth output;
- atomic schema-checked checkpoints loaded with `weights_only=True`, strict state matching, and
  required SHA-256 verification;
- deterministic hard-cut detection for runtime state isolation.
- sequence-disjoint train/calibration/validation/test manifests with source-group leakage
  rejection and source-file checksums;
- shot-safe five-frame dataset windows with deterministic crops and target-only ground truth;
- resumable pinned Depth Pro and bidirectional RAFT corpus preprocessing;
- deterministic BF16/FP16/FP32 training with exact optimizer, scaler, scheduler, sampler, and RNG
  resume;
- a deterministic injected-flicker analytic overfit gate and exact one-batch resume smoke gate;
- calibration-only raw/flow-robust log-depth blend selection with one locked validation check;
- an explicit calibrated temporal prior selected on calibration and locked on validation;
- direct prior deployment without an attention checkpoint;
- locked raw Depth Pro, EMA, flow-robust, temporal-prior, and learned-stabilizer evaluation;
- held-out correction-confidence calibration and fail-closed checkpoint promotion.

The first canonical manifest builder targets the prepared TartanAir v2 layout. Virtual KITTI 2,
Dynamic Replica, and diverse real-video evaluation remain future data work. Full-resolution
quality, memory, throughput, and downstream stereo gates remain before release.

### Export

`scripts/run_stereo_pipeline.py` implements resumable:

1. decode and shot detection;
2. Depth Pro;
3. temporal depth stage integration point;
4. shot-stable baseline selection;
5. same-frame rectangular right-eye rendering;
6. M2SVid completion with temporal/spatial overlap;
7. exact trusted-pixel composition;
8. left-first full-SBS encoding;
9. optional standalone right-eye encoding;
10. audio and source-metadata remux.

## Release work remaining

Code completeness is not model-quality validation. Before calling the system production-ready:

1. run canonical manifest creation and checksum validation on the prepared TartanAir v2 pilot;
2. materialize and validate the exact pinned Depth Pro and RAFT caches;
3. pass the analytic overfit and one-batch exact-resume gates on the RTX 5090;
4. archive the passing TartanAir calibrated-prior result and reproduce it from a clean checkout;
5. add non-finite corpus scanning, flow-provider quality evaluation, full-resolution validation,
   and RTX 5090 memory/throughput gates;
6. add Virtual KITTI 2, Dynamic Replica, and diverse real-video adapters before full production
   training;
7. qualify the locked prior on broader sequence-disjoint synthetic and real-video evaluation;
8. keep temporal support diagnostic-only until a downstream mask policy passes stereo evaluation;
9. evaluate same-frame renderer masks and depth bounds against calibrated real stereo;
10. fine-tune and calibrate the M2SVid geometry-conditioning adapter;
11. benchmark base and depth-conditioned M2SVid on calibrated rectangular stereo;
12. validate temporal overlap, spatial tiling, exact trusted-pixel composition, comfort, and SBS
    playback;
13. lock color, encoder, memory, throughput, and viewing-comfort budgets.

If M2SVid fails a locked quality gate, first tune masks, depth, warping, overlap, or M2SVid itself.
Consider multi-view recovery, LDI, scene flow, or another generator only after a focused ablation
shows that the simpler fixes are insufficient.

The production command must fail closed until the calibrated-prior configuration, compatible
correspondence provider, renderer, and M2SVid assets are present.
