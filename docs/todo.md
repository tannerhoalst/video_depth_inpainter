# Implementation TODO

This checklist is the execution plan for bringing the codebase into conformance with the approved
documentation. It is ordered by dependency. A checked item means the implementation, tests,
artifacts, and documentation all satisfy the stated contract; creating a file or making a command
run is not sufficient by itself.

The normative design remains:

```text
rectangular left-eye video
→ framewise metric Depth Pro
→ optional RGB-D temporal depth stabilization
→ calibrated rectangular right-eye rendering
→ edit mask + valid occluder-relative depth bounds
→ depth-conditioned M2SVid completion
→ complete M2SVid-predicted right eye
→ [ LEFT | RIGHT ] full-SBS export
```

Relevant specifications:

- [System architecture](architecture.md)
- [Temporal correspondence](temporal_correspondence.md)
- [Temporal depth stabilizer](temporal_depth_stabilizer.md)
- [Geometry contract](geometry.md)
- [Stereo video inpainter](inpainter.md)
- [Data and artifacts](data.md)
- [Evaluation](evaluation.md)
- [Pipeline command contract](pipeline_commands.md)
- [Current implementation status](implementation_status.md)

## 0. Protect the product contract

- [ ] Add an end-to-end contract test proving that a rectangular input is treated as the left eye.
- [x] Add a packing test proving full-SBS output is exactly `[ LEFT | RIGHT ]`.
- [x] Add a test proving the optional right-eye output matches the right half of the pre-encode
  SBS frames.
- [x] Add a test proving pixels outside `M_edit` remain bit-exact before encoding.
- [x] Make spherical, equirectangular, fisheye, VR180, and peripheral-generation configuration
  fail validation.
- [ ] Prevent explicit neighboring-frame RGB/depth reprojection, multi-view fusion, scene flow, or
  LDI from entering the production pipeline through stale configuration.
- [x] Give every temporal-depth checkpoint, cache, and manifest a schema version and compatibility
  identity.

## 1. Repository scope hygiene

- [x] Keep the production package limited to Depth Pro, canonical temporal depth, rectilinear
  warping, M2SVid completion, and export.
- [x] Keep only tests, configuration, commands, dependencies, and checkpoint contracts used by the
  canonical architecture.
- [x] Ensure production imports and configuration contain no superseded temporal model, unrelated
  camera-reconstruction stack, or unrelated projection path.
- [x] Keep generated datasets, reports, and checkpoints out of tracked source.
- [x] Keep all planned command interfaces aligned with the canonical temporal-depth workflow.

Generated datasets and large checkpoints should be archived or deleted only through an explicit,
reviewed cleanup command. They must never be removed as an incidental code migration.

## 2. Reproducible environment

- [ ] Make `pip install '.[dev,inpainter]'` install every Python dependency needed for development,
  training, evaluation, rendering, inpainting, and export.
- [ ] Maintain a compatible Python 3.12/CUDA/PyTorch constraint set for the RTX 5090.
- [ ] Pin Depth Pro, RGB-D weights, base M2SVid, OpenCLIP, and geometry-adapter source
  and checkpoint identities.
- [ ] Make asset setup resumable, checksum-verified, and independent of a developer's home
  directory.
- [ ] Add one installation smoke command that imports the complete production runtime, checks CUDA,
  and performs a tiny forward pass through every compiled extension.
- [ ] Make `python -m pip check`, `ruff check .`, and `pytest -q` pass in a clean environment.

## 3. Shared contracts and artifact schemas

- [ ] Define typed frame, shot, intrinsics, depth, flow, confidence, renderer, inpainting, and
  export records.
- [ ] Standardize metric optical-axis depth as positive `float32` metres.
- [x] Standardize inverse depth as `rho = 1 / Z` and name every metric/inverse-depth field
  unambiguously.
- [ ] Standardize transform direction and pixel-coordinate conventions according to
  [Geometry](geometry.md).
- [ ] Record frame identity, shot identity, timestamp, resolution, crop/resize history, color
  metadata, provider identity, and checksum in every artifact.
- [ ] Use boolean validity masks; never use a numeric fill value as evidence of validity.
- [ ] Make artifact writes atomic and distinguish complete, partial, incompatible, and failed
  artifacts.
- [ ] Reject teacher-only fields in inference manifests.
- [ ] Add round-trip and incompatible-schema tests for every persisted artifact.

## 4. Simulator correspondence

- [x] Derive visible surface matches from metric depth and frame-aligned camera poses.
- [x] Use these matches for training labels and validation scoring.

## 5. Dataset and preprocessing pipeline

- [x] Implement sequence-disjoint train, calibration, validation, and test manifests.
- [ ] Add validated adapters for TartanAir v2, Virtual KITTI 2, and Dynamic Replica.
- [ ] Add a diverse real monocular-video adaptation set with declared provenance.
- [ ] Validate RGB ordering, timestamps, shots, metric-depth units, intrinsics, poses, flow, and
  segmentation where available.
- [x] Run the exact pinned Depth Pro model on every RGB frame used for training or evaluation.
- [x] Keep ground-truth depth strictly target-only.
- [x] Precompute Depth Pro once, with source/checkpoint/configuration checksums and
  resumable atomic completion indexes.
- [ ] Compute normalization statistics from the training split only.
- [x] Add split-leakage, duplicate-sequence, stale-cache, and missing-frame checks.
- [x] Build the rectangular stereo corpus manifest and recording-scoped held-out rectification
  preparer.
- [x] Lock one source-left focal and evaluate bounded per-eye principal point, export-scale, and
  radial-`k1` calibration tiers without validation leakage.
- [x] Apply radial calibration with the complete point/frame camera model and cached remap.
- [x] Audit packet timing, integer/sub-frame eye offset, and rolling readout on disjoint motion-rich
  frames; zero integer offset wins and no sub-frame/readout correction passes unseen gates.
- [ ] Recover original camera/export calibration metadata; the containers expose only matching
  FFmpeg/NVENC timing and no camera model.
- [x] Replace ten-second interval admission with dense unseen two-second validation and
  low/medium/high motion-stratum reporting; 0/3 sparse leaves survive the unchanged gates.
- [ ] Recover or fit shorter geometry-stable units from dense change points, with their own
  disjoint calibration/validation partitions, before reconsidering effective scale.
- [ ] Pass locked effective-scale validation before using real stereo as M2SVid supervision.
- [ ] Add complete non-finite-data validation over every materialized tensor.
- [ ] Build a small deterministic analytic corpus containing injected depth flicker, camera
  motion, object motion, occlusion, thin structures, and shot cuts.

## 6. RGB-D depth smoothing

- [x] Train and evaluate the five-frame RGB-D reliability network.
- [x] Bundle both frozen finalists and expose them in the normal converter.
- [x] Render a forest and a moving-foreground clip with each finalist and raw Depth Pro.
- [ ] Extend the stereo comparison to longer, full-resolution clips and calibrated right eyes.

See [training and benchmark results](temporal_depth_stabilizer.md).

## 8. Rectilinear right-eye renderer

- [x] Retain general calibrated pinhole backprojection, left-to-right transform, projection,
  subpixel splatting, and nearest-depth z-buffering.
- [ ] Consume stabilized metric depth and calibrated confidence together.
- [x] Emit warped right RGB, target-camera depth, depth validity, source UV, coverage,
  disocclusion, collision, edge uncertainty, and warp confidence.
- [x] Derive the hard missing mask from same-frame visibility.
- [x] Derive only a narrow, resolution-aware uncertainty expansion.
- [x] Keep the mask-reason channels separate for diagnostics.
- [x] Lock the final two-pixel mask dilation through a controlled 1/2/3-pixel M2SVid ablation.
- [x] Select one comfort-bounded physical baseline per shot.
- [x] Never use toe-in, per-pixel disparity clamping, spherical projection, or an unrelated
  post-render convergence shift.
- [ ] Add FP32 projection and z-buffer precision tests at production resolutions.
- [ ] Pass every analytic test listed in [Geometry](geometry.md).

## 9. Occluder-relative disocclusion bounds

- [x] Attribute each eligible interior disocclusion to its bracketing foreground visibility
  boundary.
- [x] Emit `occluder_depth_lower_bound` in target-camera metric depth.
- [x] Emit `occluder_bound_valid` separately.
- [ ] Define and version the positive separation-margin policy.
- [ ] Provide the equivalent inverse-depth upper bound only through an explicit conversion.
- [x] Never fill the unknown background with foreground depth.
- [x] Never infer a bound through unrestricted nearest-neighbor morphology.
- [ ] Mark border-originating, invalid-geometry, multi-boundary, and otherwise ambiguous holes
  invalid.
- [x] Test that every valid metric bound is farther than its attributed foreground occluder.
- [ ] Evaluate attribution precision, valid-bound coverage, and bound violations against calibrated
  right-eye depth.

## 10. Depth-conditioned M2SVid

- [x] Preserve the pinned released M2SVid path as the frozen comparison baseline.
- [x] Extend `InpaintConditioning` with target-depth validity, renderer confidence, boundary
  uncertainty, occluder-relative depth bounds, and bound validity.
- [x] Implement a zero-initialized geometry-conditioning adapter.
- [x] Inject adapter residuals only at declared M2SVid blocks.
- [x] Do not overload the binary edit mask or silently append channels to incompatible weights.
- [x] Require exact base-M2SVid and geometry-adapter checkpoint compatibility.
- [ ] Prepare calibrated rectangular stereo training examples with production-renderer masks and
  bounds.
- [ ] Keep real target-right RGB/depth label-only.
- [ ] Implement the correct M2SVid diffusion/distillation objective for the pinned model.
- [ ] Add masked reconstruction, boundary seam, known-region preservation, temporal consistency,
  and stereo-supported consistency objectives.
- [ ] Add a supervised auxiliary right-depth head or another declared differentiable mechanism for
  the one-sided depth-order loss.
- [ ] Apply depth-order loss only where `occluder_bound_valid` is true.
- [ ] Implement `scripts/inpainter/train_m2svid_geometry_adapter.py`.
- [x] Preserve deterministic 25-frame temporal overlap and spatial overlap tiling.
- [x] Generate every spatial tile and use the complete predicted RGB as the production right eye.
- [x] Retain and test exact `M_edit` composition as the masked-exact comparison profile.

### Ready to train the M2SVid adapter

Adapter training may begin only when:

- [ ] The renderer and depth-bound tests in Sections 8 and 9 pass.
- [ ] Calibrated stereo train/calibration/validation splits are leakage-free.
- [ ] The frozen base M2SVid evaluation is reproducible.
- [ ] Adapter initialization reproduces the frozen base output within numerical tolerance.
- [ ] A one-batch forward/backward/resume smoke test passes within the RTX 5090 memory budget.

## 11. Inpainter evaluation and promotion

- [ ] Compare warp-only, frozen base M2SVid, and depth-conditioned M2SVid.
- [ ] Measure hole-region PSNR, SSIM, perceptual quality, and boundary seams.
- [ ] Measure source-supported-region quality for generated-full and bit-exact preservation for
  masked-exact.
- [ ] Measure temporal warping error and window/tile seams.
- [ ] Measure identity, faces, text, repeated patterns, and thin structures.
- [ ] Measure stereo disparity, vertical alignment, and generated depth-order violations.
- [ ] Report depth-order metrics only with their valid-bound coverage.
- [ ] Run blinded human preference and headset-comfort evaluation.
- [ ] Promote the geometry adapter only if it beats the frozen base checkpoint without unacceptable
  quality, geometry, temporal, memory, or runtime regression.

## 12. End-to-end pipeline and export

- [x] Expose the two frozen RGB-D presets in the standard converter.

- [x] Connect renderer depth validity and occluder-relative bounds to M2SVid conditioning.
- [x] Reset depth windows, M2SVid overlap, and shot baseline at every hard cut.
- [x] Keep the decoded left eye unchanged except for declared color, resize, orientation, and
  encoding operations.
- [ ] Preserve frame count, timestamps, frame rate, orientation, and color metadata.
- [x] Export equal-resolution rectangular eyes.
- [x] Export full-SBS in `[ LEFT | RIGHT ]` order.
- [x] Optionally export the generated right eye by itself.
- [x] Copy or remux audio without changing video synchronization.
- [ ] Make every stage resumable with atomic completion markers.
- [x] Fail closed on missing, stale, or incompatible assets.
- [ ] Emit one machine-readable run manifest and validation report.

## 13. Repository-wide verification

- [ ] Unit tests cover tensor shapes, dtypes, devices, validity, and finite outputs.
- [ ] Analytic tests cover flow, transforms, disparity sign, z-buffering, occlusion bounds, eye
  order, exact composition, shot resets, and overlap.
- [ ] Integration tests use a tiny local fixture and require no large checkpoint unless explicitly
  marked.
- [ ] GPU tests are clearly marked and exercised in the RTX 5090 release environment.
- [x] `python -m pip check` passes in the current complete environment.
- [x] `ruff check .` passes.
- [x] `pytest -q` passes with no unexplained skips.
- [ ] The documented installation smoke test passes in a newly created environment.
- [ ] Every command in [Pipeline commands](commands/pipeline_commands.md) either exists and passes
  `--help` or is clearly marked pending in [Implementation status](implementation_status.md).
- [ ] Documentation names, configuration keys, artifact schemas, and public Python APIs agree.
- [x] No production import or configuration depends on removed legacy components.

## 14. Final release gate

The project is ready for real conversion runs only when all of the following are true:

- [ ] The selected RGB-D checkpoint passes broader quality and full-resolution throughput gates.

- [ ] Renderer masks and occluder-relative bounds pass calibrated stereo evaluation.
- [ ] A promoted M2SVid geometry-adapter checkpoint exists.
- [ ] Complete-prediction composition beats masked-exact on locked visual, stereo, and temporal
  evaluation before encoding.
- [ ] Full-SBS output passes automated eye-order, dimensions, timing, and metadata checks.
- [ ] Representative outputs pass human quality and headset-comfort review.
- [ ] Peak memory and throughput meet the locked RTX 5090 budgets.
- [ ] The complete run is reproducible from a clean environment and immutable configuration.
- [ ] The archived report contains every automatic metric, asset identity, configuration checksum,
  and promotion decision.

Completing this checklist establishes that the implementation matches the approved architecture.
It does not guarantee perfect reconstruction of genuinely unseen content, but it does establish a
tested, reproducible, and measurable product pipeline whose remaining limitations are model
quality rather than missing infrastructure.
