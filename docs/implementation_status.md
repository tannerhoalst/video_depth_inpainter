# Implementation status

This page separates existing code from release-quality model validation.

## Canonical product path

```text
rectangular left video
→ temporally stable metric depth
→ rectangular right-eye warp and mask
→ M2SVid completion
→ exact trusted-pixel composition
→ [ LEFT | RIGHT ] full-SBS export
```

Explicit neighboring-frame right-view recovery, multi-view fusion, scene flow, layered depth
images, and spherical rendering are not part of the product path.

## Implemented

### Temporal depth stack

`src/geometry_engine` implements bidirectional flow, robust metric PnP, SE(3) refinement,
shot-level motion refinement, motion separation, solver diagnostics, and calibrated geometry
reliability.

ConfidenceNet predicts directional depth and reprojection uncertainty, covisibility, and temporal
support. Refiner SSM consumes the declared fifteen-channel contract and predicts bounded residuals
in log inverse depth.

Together these modules implement temporal depth stabilization. Their camera-motion estimates are
not used to copy neighboring RGB into the right eye.

Offline Refiner overlap windows are independent and raised-cosine blended; no forward state is
carried across shared input frames. Temporal correctness, flicker, and static-edge losses use full
camera transforms, target-camera optical-axis depth, visibility, and z-buffering. The production
path disables the old unwarped temporal-median anchor, writes calibrated refined-depth confidence,
and passes it into the stereo edit mask.

The evaluator implements the locked raw Depth Pro, EMA, geometry-aware robust, and Refiner SSM
matrix plus a fail-closed promotion report. This code does not by itself promote the currently
checked-in legacy Refiner weights.

### Rectangular stereo renderer

`warping.RectilinearStereoRenderer` implements general
$(K_L,K_R,T_{R\leftarrow L})$ projection with:

- FP32 metric geometry;
- depth-aware subpixel splatting;
- nearest-depth z-buffering;
- warped right RGB and target depth;
- coverage and disocclusion;
- collision and edge uncertainty;
- confidence and source-pixel coordinates.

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

### Export

`scripts/run_stereo_pipeline.py` implements resumable:

1. decode and shot detection;
2. Depth Pro;
3. temporal geometry, ConfidenceNet, and Refiner SSM;
4. shot-stable baseline selection;
5. same-frame rectangular right-eye rendering;
6. M2SVid completion with temporal/spatial overlap;
7. exact trusted-pixel composition;
8. left-first full-SBS encoding;
9. optional standalone right-eye encoding;
10. audio and source-metadata remux.

The obsolete spherical/VR180 renderer, projection adapters, CUDA kernels, and tests have been
removed.

## Deliberately removed

The previous experimental path that reprojected previous/next RGB and depth into the current right
eye has been removed. Its temporal renderer, depth-aware fusion, geometry-evidence adapter,
configuration, tests, diagnostics, and production-script integration are no longer active.

The reason is architectural: M2SVid already provides temporal context for stereo completion, while
explicit multi-view recovery adds camera-motion, visibility, fusion, and wrong-surface failure
modes. The simple baseline must be measured before such complexity can be justified.

## Release work remaining

Code completeness is not model-quality validation. Before calling the system production-ready:

1. regenerate the locked temporal-geometry artifacts on train, calibration, validation, and test
   splits;
2. train and calibrate the directional ConfidenceNet checkpoint;
3. train the fifteen-channel Refiner checkpoint and pass temporal-depth gates;
4. run the locked four-system depth matrix and pass the automatic Refiner promotion gate;
5. evaluate same-frame renderer masks against calibrated real stereo;
6. benchmark the released M2SVid backend on calibrated rectangular stereo;
7. validate temporal overlap, spatial tiling, and exact trusted-pixel composition;
8. test baseline comfort and full-SBS playback on target headsets and players;
9. lock color, encoder, memory, throughput, and viewing-comfort budgets.

If M2SVid fails a locked quality gate, first tune masks, depth, warping, overlap, or M2SVid itself.
Consider multi-view recovery, LDI, scene flow, or another generator only after a focused ablation
shows that the simpler fixes are insufficient.

The checked-in production configuration intentionally names release assets that may not yet exist.
The end-to-end command fails closed until those assets are present.
