# Implementation status

This page distinguishes implemented contracts from work that still requires trained artifacts,
dataset calibration, or end-to-end release validation.

## Implemented

### Environment and tests

- TileLang is paired with the CUDA-13-compatible `apache-tvm-ffi==0.1.9` runtime.
- Test-time TileLang caches use a writable repository-local directory.
- Pytest collection, Ruff, and the CPU test suite are clean. The formerly skipped VideoMamba
  streaming and forward tests also pass on the target RTX 5090 with the rebuilt CUDA extensions.

### Explicit temporal geometry

`src/geometry_engine` implements:

- typed configuration and versioned immutable pair artifacts;
- Torchvision RAFT-Large/Small correspondence providers;
- bidirectional forward/backward flow validation;
- stratified metric 3D-to-2D correspondence construction;
- bidirectional RANSAC SQPnP and joint robust (SE(3)) refinement;
- deterministic rejection diagnostics and zero-reliability failure artifacts;
- directional static/dynamic motion evidence and pixel reliability;
- sliding-window shot-level motion-only bundle adjustment;
- regeneration of all transform-dependent maps after bundle adjustment;
- optional held-out logistic reliability calibration;
- manifest-driven precompute, explicit shot-boundary records, and compact directional pair
  artifacts;
- on-demand per-frame views, avoiding a second dense-map copy of the corpus.

PoseSSM has been removed. No active source, script, configuration, manifest, package entry, or test
imports it.

### ConfidenceNet

ConfidenceNet now predicts distinct previous- and next-direction reprojection-error distributions.
Training labels, Student-t losses, calibration, evaluation, and prediction precompute preserve that
directionality. Runtime support is computed independently as

$$
s_d=v_d\,c_{\mathrm{covis},d}\,p_{\mathrm{safe},d}\,w_{g,d}\,p_{\mathrm{static},d}.
$$

The geometry precompute exports the reliability, static probability, flow confidence, and dynamic
probability tensors consumed by this equation.

### Refiner SSM

The canonical model input has fifteen channels, matching `confidence.md`. Dataset loading,
training input construction, device transfer, and model packing support the directional contract.
Inverse-depth temporal warps now transform the represented 3D point into the target camera before
computing target optical-axis inverse depth. Analytic tests cover identity and axial translation.

### Rectilinear stereo renderer and M2SVid inpainter

`warping.RectilinearStereoRenderer` implements general (K_L,K_R,T_{R\leftarrow L}) projection,
depth-aware subpixel splatting, a z-buffer, and the following outputs:

- warped right RGB and target depth;
- coverage and disocclusion;
- depth collision and edge uncertainty;
- propagated confidence;
- source-pixel provenance.

`inpainter.StereoVideoPipeline` converts those artifacts into a video-inpainting condition,
invokes a pluggable temporal inpainter, and composites generated pixels only under the declared
mask. Known warped pixels are preserved bit-for-bit. The real-stereo training input builder uses
the same renderer rather than the legacy CUDA-only rectified warp.

`M2SVideoInpainter` is a production adapter for the released mask-aware M2SVid one-step model. It
loads the official model and OpenCLIP weights lazily, uses 25-frame shot-local windows, and supports
deterministic temporal overlap and spatial overlap tiling. The ordinary SVD adapter explicitly
rejects non-inpainting checkpoints instead of silently substituting an incompatible model.
The required upstream inference code is a curated, licensed snapshot inside `src/inpainter`; no
runtime dependency on a `third_party/` checkout remains.

`warping.SphericalStereoRenderer` implements the physical left-eye-to-right-eye VR180 geometry:

- shared pinhole, Kannala-Brandt fisheye, and half-equirectangular projection interfaces;
- explicit optical-axis-depth versus radial-range unprojection;
- right-eye unit directions and Euclidean range from `transform_right_from_left`;
- five overlapping tangent faces covering the front hemisphere without rear-boundary wrapping;
- depth-edge-aware EWA footprints;
- a compiled RTX 5090 CUDA backend with a nearest-range/collision pass followed by visible
  RGB/attribute/source-UV accumulation;
- one analytic resample to half-equirectangular output with solid-angle weights and categorical
  provenance.

`AngularParallaxBaselineSelector` selects one physical baseline for every detected shot. The
production rectilinear command now uses this angular policy and no longer clamps projected pixels
or applies a convergence texture shift. `TemporalEvidenceFusion` combines visibility-consistent
neighboring renders before generation while preserving current-frame supported pixels by default.

The obsolete flow-only CUDA warper and preview command were removed; there is one rectilinear and
one spherical rendering implementation.

The RTX 5090 rectilinear real-footage smoke test passes finite-output and exact known-pixel
invariants. Its
machine-readable report is written under `artifacts/inpainter_smoke_real/`; seam and temporal
metrics remain release-quality baselines to improve on a calibrated stereo validation set.

### Rectilinear end-to-end command

`scripts/run_stereo_pipeline.py` implements resumable decode, shot detection, Depth Pro,
geometry, directional ConfidenceNet, 15-channel Refiner, stereo render/inpaint, disparity comfort
limits, side-by-side encode, audio copy, and source-metadata remux. It validates every release
asset before processing, so the command cannot accidentally run with legacy checkpoints.

This command still emits conventional side-by-side rectilinear stereo. The reusable VR180 renderer
is implemented, but end-to-end spherical video orchestration, binocular peripheral completion,
VR180 packing/metadata export, and headset playback validation are not yet wired into this command.

## Remaining release work

Implementation does not by itself establish model quality. Before a production release:

1. finish calibrated GPU validation of atlas seams, pole caps, and source angular-footprint masks;
2. implement joint peripheral completion for both eyes and adapt or replace the planar M2SVid
   backend for spherical-atlas processing;
3. implement Spherical Video V2 and selected headset/platform export profiles with metadata
   round-trip tests;
4. precompute `geometry-v2-production` on the locked train, calibration, validation, and test
   splits, then regenerate all transform-dependent labels and inputs;
5. retrain and calibrate the directional ConfidenceNet checkpoint;
6. retrain the fifteen-channel Refiner checkpoint and pass the gates in `evaluation.md`;
7. benchmark the released M2SVid backend and spherical alternatives against calibrated VR180, then
   tune or fine-tune them if seam, temporal, stereo-consistency, or geometry-consistency gates fail;
8. run the complete command on representative source videos and lock color, encoder, memory,
   headset comfort, and throughput budgets.

The held-out geometry calibration is now locked from 1,190 metric-pose pairs: 858 positive and 332
negative examples. At 95% target precision, the selected reliability threshold achieves 95.04%
precision and 69.23% recall. Coefficients and the threshold are frozen in
`configs/geometry_engine/precompute.production.yaml`; the full report remains machine-readable
under `artifacts/geometry_calibration/`.

`scripts/run_production_training.py` owns the remaining long-running dependency order. Its stage
ledger prevents a partially completed corpus or checkpoint from being mistaken for a finished
release and makes multi-day RTX 5090 jobs resumable without weakening artifact immutability.

The checked-in production configuration intentionally names new checkpoint paths. Until those
artifacts exist and pass evaluation, the end-to-end command fails closed. Implementation
completeness is not a claim of trained-model release readiness.
