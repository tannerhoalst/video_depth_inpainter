# Implementation status

This page distinguishes implemented contracts from work that still requires trained artifacts,
dataset calibration, or end-to-end release validation.

## Implemented

### Environment and tests

- TileLang 0.1.8 is paired with `apache-tvm-ffi==0.1.11`.
- Test-time TileLang caches use a writable repository-local directory.
- Pytest collection, Ruff, and the CPU test suite are clean. CUDA-only VideoMamba execution is
  skipped automatically when CUDA is unavailable to the test process.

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
- manifest-driven precompute and directional per-frame exports.

PoseSSM has been removed. No active source, script, configuration, manifest, package entry, or test
imports it.

### ConfidenceNet

ConfidenceNet now predicts distinct previous- and next-direction reprojection-error distributions.
Training labels, Student-t losses, calibration, evaluation, and prediction precompute preserve that
directionality. Runtime support is computed independently as

\[
s_d=v_d\,c_{\mathrm{covis},d}\,p_{\mathrm{safe},d}\,w_{g,d}\,p_{\mathrm{static},d}.
\]

The geometry precompute exports the reliability, static probability, flow confidence, and dynamic
probability tensors consumed by this equation.

### Refiner SSM

The canonical model input has fifteen channels, matching `confidence.md`. Dataset loading,
training input construction, device transfer, and model packing support the directional contract.
Inverse-depth temporal warps now transform the represented 3D point into the target camera before
computing target optical-axis inverse depth. Analytic tests cover identity and axial translation.

### Stereo renderer and inpainter boundary

`warping.StereoRenderer` implements general (K_L,K_R,T_{R\leftarrow L}) projection,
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

## Remaining release work

Implementation does not by itself establish model quality. Before a production release:

1. precompute geometry on the locked train/calibration/validation splits;
2. label and fit the reliability calibrator, then freeze its coefficients in configuration;
3. retrain and calibrate directional ConfidenceNet checkpoints;
4. retrain the fifteen-channel Refiner checkpoint and pass the gates in `evaluation.md`;
5. train or select a genuinely mask-aware temporal diffusion inpainter and pass known-region,
   seam, temporal, stereo-consistency, and depth-consistency gates;
6. add the final video decode, shot detection, long-video windowing, stereo packing, audio remux,
   color metadata, and encode command;
7. run CUDA performance tests on the target RTX 5090 and lock memory/throughput budgets.

The existing SVD wrapper is infrastructure, not a claim that an ordinary SVD checkpoint is a
masked-video inpainter. A release must use compatible weights and demonstrate the quantitative
gates rather than relying on visual examples alone.
