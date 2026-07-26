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
→ five-frame target-centered local cross-attention
→ confidence-gated bounded log-inverse-depth residual
→ stabilized metric depth
```

Required production properties include:

- RGB and raw Depth Pro are the only visual runtime inputs;
- neighboring evidence is associated through flow-guided local feature attention;
- raw high-resolution Depth Pro remains an explicit detail-preserving skip;
- corrections are bounded and confidence gated;
- inference caches frame features and uses constant memory with video duration;
- one 32 GB RTX 5090 supports training and inference;
- 1080p inference achieves at least 3 output frames/s and targets 6 output frames/s including flow.

The canonical stabilizer model, runtime contracts, safe checkpoint format, bounded full-shot
inference, corpus preprocessing, training, calibration, locked baseline evaluation, promotion
tooling, and end-to-end integration are implemented. The real pilot has not yet been run with
these tools, and no temporal-depth checkpoint in the repository is approved for release.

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
- processes long shots with deterministic temporal overlap;
- processes large frames with spatial overlap tiles.

`inpainter.StereoVideoPipeline` derives the edit mask from the same-frame render, invokes the
inpainter, and copies all pixels outside the mask exactly from the warped right eye. Ordinary SVD
is rejected rather than silently substituted for a stereo-inpainting checkpoint.

`InpaintConditioning` now carries target-depth validity and occluder-relative bounds. The released
M2SVid backend does not yet consume those fields. The production blueprint requires a
zero-initialized geometry-conditioning adapter fine-tuned with calibrated stereo. Until that
compatible adapter is trained and validated, the existing RGB-plus-mask M2SVid path is a
development baseline rather than a release-complete inpainter.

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
- a target-centered five-frame RGB-D stabilizer;
- three-scale flow-guided local deformable cross-attention;
- target-self fallback when temporal evidence is invalid;
- confidence-gated bounded correction in log inverse depth;
- conservative identity initialization and positive finite metric output;
- supervised metric, inverse-depth, scale-invariant, boundary, correction, and confidence losses;
- motion-compensated temporal-gradient supervision that preserves real camera-space depth change.
- raw-depth anchoring weighted toward thin/raw boundaries and weak temporal support;
- bounded-correction and near-bound regularization;
- alternate-context cross-window consistency;
- denominator, coverage, and empty-mask diagnostics for every stabilizer objective;
- reusable per-frame RGB-D feature encoding;
- bounded five-frame feature and pair-flow caches;
- one encode per frame and one flow estimate per unique local pair;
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
- locked raw Depth Pro, EMA, flow-robust, and learned-stabilizer evaluation;
- held-out correction-confidence calibration and fail-closed checkpoint promotion.

The first canonical manifest builder targets the prepared TartanAir v2 layout. Virtual KITTI 2,
Dynamic Replica, and real-video adaptation adapters remain future data work. The analytic and
one-batch gates are implemented and unit-tested on compact fixtures, but must still be executed on
the RTX 5090 before an expensive real pilot. No trained or promoted stabilizer checkpoint is
shipped.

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
4. train the TartanAir pilot and pass the locked raw/EMA/flow-robust/stabilizer matrix;
5. add non-finite corpus scanning, flow-provider quality evaluation, full-resolution validation,
   and RTX 5090 memory/throughput gates;
6. add Virtual KITTI 2, Dynamic Replica, and diverse real-video adapters before full production
   training;
7. train on the complete sequence-disjoint corpus and pass automatic promotion gates;
8. calibrate a downstream depth-safety signal before using learned confidence to widen the stereo
   edit mask;
9. evaluate same-frame renderer masks and depth bounds against calibrated real stereo;
10. fine-tune and calibrate the M2SVid geometry-conditioning adapter;
11. benchmark base and depth-conditioned M2SVid on calibrated rectangular stereo;
12. validate temporal overlap, spatial tiling, exact trusted-pixel composition, comfort, and SBS
    playback;
13. lock color, encoder, memory, throughput, and viewing-comfort budgets.

If M2SVid fails a locked quality gate, first tune masks, depth, warping, overlap, or M2SVid itself.
Consider multi-view recovery, LDI, scene flow, or another generator only after a focused ablation
shows that the simpler fixes are insufficient.

The production command must fail closed until a promoted temporal-depth checkpoint and compatible
correspondence, normalization, confidence-calibration, renderer, and M2SVid assets are present.
