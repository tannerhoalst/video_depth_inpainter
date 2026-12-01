# Implementation TODO

This checklist is the execution plan for bringing the codebase into conformance with the approved
documentation. It is ordered by dependency. A checked item means the implementation, tests,
artifacts, and documentation all satisfy the stated contract; creating a file or making a command
run is not sufficient by itself.

The normative design remains:

```text
rectangular left-eye video
→ framewise metric Depth Pro
→ flow-guided RGB-D temporal depth stabilization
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
- [ ] Pin Depth Pro, the optical-flow provider, base M2SVid, OpenCLIP, and geometry-adapter source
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

## 4. Frozen temporal correspondence

- [x] Select and pin the production bidirectional optical-flow model.
- [x] Implement target-to-neighbor and neighbor-to-target flow for offsets required by the
  five-frame window.
- [x] Implement in-bounds validity, forward/backward cycle error, directional occlusion evidence,
  and a deterministic confidence signal ready for held-out calibration.
- [x] Keep flow direction explicit at every canonical correspondence API boundary.
- [x] Reset correspondence and feature caches at shot boundaries.
- [x] Precompute correspondence deterministically with resumable, versioned artifacts.
- [x] Store one compact bidirectional artifact per unordered pair at the temporal feature grid.
- [x] Support feature-space flow resizing with correct pixel-unit scaling.
- [x] Add analytic translation, resize, direction, cycle, occlusion, and shot-reset tests.
- [ ] Evaluate correspondence independently before allowing depth training.
- [x] Fail closed when required correspondence is absent, stale, or incompatible.

## 5. Dataset and preprocessing pipeline

- [x] Implement sequence-disjoint train, calibration, validation, and test manifests.
- [ ] Add validated adapters for TartanAir v2, Virtual KITTI 2, and Dynamic Replica.
- [ ] Add a diverse real monocular-video adaptation set with declared provenance.
- [ ] Validate RGB ordering, timestamps, shots, metric-depth units, intrinsics, poses, flow, and
  segmentation where available.
- [x] Run the exact pinned Depth Pro model on every RGB frame used for training or evaluation.
- [x] Keep ground-truth depth strictly target-only.
- [x] Precompute Depth Pro and frozen flow once, with source/checkpoint/configuration checksums and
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

## 6. Temporal depth stabilizer

### Conservative temporal-prior candidate

- [x] Implement a target-centered five-frame window.
- [x] Mask invalid, occluded, out-of-bounds, and low-confidence temporal evidence.
- [x] Require symmetric past/future evidence and reject one-sided corrections.
- [x] Use nearest-neighbor depth sampling and exclude depth-boundary neighborhoods.
- [x] Weight accepted evidence by continuous correspondence confidence.
- [x] Reject contradictory candidate pairs and hard-bound accepted corrections.
- [x] Select a raw/robust blend using calibration only and evaluate it once on locked validation.
- [x] Preserve raw Depth Pro exactly wherever no validated temporal support exists.
- [x] Implement bounded full-shot prior inference with no attention checkpoint.
- [x] Keep runtime memory constant with video duration and reset all state at shot boundaries.
- [ ] Recalibrate the repaired algorithm on the sequence-disjoint pilot; the retired `0.8`
  calibration is incompatible.
- [ ] Pass full-resolution raw-versus-prior diagnostics and downstream stereo gates on Savannah
  and diverse real videos.

### Experimental learned candidate

- [x] Implement the shared RGB-D spatial encoder.
- [x] Preserve raw high-resolution Depth Pro through an explicit detail-preserving skip path.
- [x] Implement a target-centered five-frame window.
- [x] Implement flow-guided local deformable cross-attention around proposed correspondence.
- [x] Mask invalid, occluded, out-of-bounds, and low-confidence temporal evidence before fusion.
- [x] Implement target-frame self features so the model remains valid when every neighbor is
  rejected.
- [x] Select a raw/flow-robust log-depth blend using calibration only and evaluate it once on
  locked validation.
- [x] Use the selected blend as the explicit temporal prior for attention training and inference.
- [x] Predict a bounded residual in log inverse depth rather than unconstrained absolute depth.
- [x] Predict correction confidence and use it to gate refinement of the temporal prior.
- [x] Penalize learned refinements that fail to improve the prior's correspondence-aligned
  temporal error.
- [x] Guarantee finite positive metric depth after conversion back from inverse depth.
- [x] Prevent model evidence from crossing declared shot boundaries.
- [x] Cache each frame's encoded features once during inference.
- [x] Keep inference memory constant with video duration.
- [x] Support BF16 model execution while retaining FP32 depth and projection geometry.

### Stabilizer losses

- [x] Add supervised metric/inverse-depth accuracy losses on valid ground truth.
- [x] Add scale-aware and scale-invariant terms without discarding metric scale.
- [x] Share confidence-weighted, bilinear log-depth temporal scoring across training, prior
  calibration, and checkpoint selection.
- [x] Score boundary and thin-structure gradients only along axes with valid endpoints.
- [x] Add raw-Depth-Pro anchoring and bounded-correction regularization.
- [x] Add a proper confidence-improvement objective and held-out calibration.
- [x] Ensure dynamic or invalid correspondence contributes no false temporal equality loss.
- [x] Log every loss denominator and valid-mask coverage to detect silently inactive objectives.

### Stabilizer training and runtime

- [x] Implement `scripts/temporal_depth/run_analytic_overfit.py`.
- [x] Implement canonical manifest building, Depth Pro precompute, correspondence precompute,
  manifest validation, pilot, production training, calibration, evaluation, and promotion
  commands.
- [x] Implement deterministic resume with optimizer, scaler, scheduler, sampler, RNG, and
  checkpoint compatibility state.
- [x] Implement atomic, schema-checked, SHA-pinned stabilizer checkpoint save/load.
- [ ] Add visible single-line progress, ETA, memory, throughput, and resumable stage logs.
- [ ] Fit training within the documented RTX 5090 memory budget.
- [ ] Implement tiled/high-resolution inference without feature or depth seams.
- [ ] Emit stabilized depth, bounded correction, calibrated confidence, and provenance.

## 7. Temporal-depth evaluation and promotion

- [x] Lock the same held-out windows, masks, and metrics for all temporal-depth comparisons.
- [x] Evaluate raw Depth Pro.
- [x] Evaluate simple EMA.
- [x] Evaluate the flow-guided robust non-learned filter.
- [x] Evaluate the calibration-selected temporal prior.
- [x] Evaluate the RGB-D temporal stabilizer.
- [x] Measure motion-compensated inverse-depth stability.
- [x] Measure metric/inverse-depth accuracy.
- [ ] Measure boundary F1, thin-structure recall, and dynamic-object ghosting.
- [ ] Measure downstream disparity flicker and stereo warp-hole rate.
- [x] Fit correction-confidence calibration and measure Brier score and expected calibration error.
- [ ] Measure accepted-pixel risk/coverage curves.
- [ ] Measure 1080p throughput and peak training/inference memory on the RTX 5090.
- [x] Fail promotion on insufficient temporal gain or unacceptable metric, boundary, calibration,
  analytic, or resume-smoke results.
- [ ] Add dynamic-motion, memory, and throughput thresholds to automatic promotion.
- [x] Require analytic, resume-smoke, calibration, and locked held-out gates before a stabilizer
  checkpoint can be promoted.
- [x] Require learned checkpoints to beat the fixed prior temporally and fall back to an exact
  zero-residual prior checkpoint when none qualifies.
- [ ] Deploy the repaired prior only after it passes the new locked and downstream gates;
  production uses raw depth meanwhile.

### Learned-model research gate

A new learned temporal-depth experiment may begin only when:

- [ ] Sections 2 through 6 pass their unit and analytic tests.
- [ ] Train/calibration/validation/test splits are leakage-free.
- [ ] Depth Pro and flow caches are complete and version compatible.
- [x] Verify repeatable overfitting of the synthetic moving-depth clip and exact fallback on
  conflicting observations on the RTX 5090. The pilot reruns this gate with its selected prior.
- [ ] A one-batch forward/backward/resume smoke test passes within the RTX 5090 memory budget.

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

- [x] Replace the temporal-depth integration point in `scripts/run_stereo_pipeline.py` with the
  schema-checked, SHA-pinned RGB-D stabilizer runtime. The release config remains a placeholder
  until a checkpoint passes promotion.
- [ ] Connect calibrated stabilizer confidence to renderer confidence and edit-mask policy.
- [x] Connect renderer depth validity and occluder-relative bounds to M2SVid conditioning.
- [x] Reset flow caches, depth windows, M2SVid overlap, and shot baseline at every hard cut.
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

- [ ] A new locked, validated calibrated-prior temporal-depth configuration exists for the
  repaired algorithm.
- [ ] A compatible frozen flow provider passes full-resolution quality and throughput gates.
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
