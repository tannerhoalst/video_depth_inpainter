# Data and artifact contracts

This document defines dataset boundaries and persistent artifact requirements. Geometry semantics
come from `geometry.md`; module-specific tensor semantics come from the corresponding module doc.

## 1. General rules

- Split by source sequence or environment before extracting clips.
- Never place neighboring clips from one trajectory in different splits.
- Training-derived statistics are computed on the training split once and versioned.
- Calibration uses a dedicated calibration or validation subset and never test data.
- Every artifact records units, resolution, dtype, coordinate convention, producer version, and
  source frame identity in a sequence-level manifest.
- Arrays containing a numeric fill also contain an explicit validity mask.
- Paths are not semantics. Consumers validate metadata instead of inferring units from filenames.

### Repository storage policy

The repository-root `artifacts/` directory is the default local workspace for generated smoke-test
reports, calibration rows, stage ledgers, and resumable production outputs. It is intentionally
Git-ignored: these files are derived, frequently large, machine-specific, and may be regenerated
from tracked code, configuration, manifests, and immutable model/data identifiers. Do not import
Python source or required static runtime assets from `artifacts/`.

Keep an artifact while it is an input to a downstream stage, the only checkpoint for a resumable
job, or evidence for a release decision. Delete disposable smoke outputs after their findings have
been recorded. Publish release-critical artifacts to versioned external storage with checksums;
Git should contain their schema, producing configuration, and immutable identity, not their payload.

## 2. Prepared temporal-depth sequence

A prepared sequence contains the logical fields below. Physical filenames may evolve, but manifest
keys remain stable.

```text
sequence/
├── image/                         RGB frames
├── depth/                         ground-truth optical-axis depth, training only
├── K.npy                          per-sequence or per-frame intrinsics
├── projection.json                calibrated pinhole model and distortion state
├── poses.npy                      world-from-camera poses, training only
├── sequence.json                  geometry, timing, provenance, and shot metadata
├── depthpro/                      per-frame predicted depth and inverse depth
├── geometry_teacher/
│   ├── maps/                      ground-truth correspondence + validity, training only
│   └── masks/                     ground-truth directional covisibility, training only
├── geometry_engine/
│   ├── flow/                      bidirectional flow, cycle error, and confidence
│   ├── pairwise/                  SE(3), inliers, diagnostics, and pair reliability
│   ├── maps/                      rigid correspondence, validity, residual, motion probability
│   └── trajectory/                refined shot trajectory and graph diagnostics
├── confidence/
│   ├── mc/                        motion-compensated inference features
│   ├── labels/                    training labels
│   ├── pred/                      calibrated predictions
│   └── meta/                      scales and calibration identifiers
├── refiner_ssm/                   refiner inputs and refined depth
└── right_view/
    ├── warp/                      same-frame right RGB, depth, confidence, and masks
    ├── inpaint/                   generated right-eye predictions
    └── output/                    composed right eye and optional SBS frames
```

Ground-truth fields are forbidden in inference manifests.

## 3. Sequence metadata

`sequence.json` or the manifest entry should include:

- stable sequence ID and source provenance;
- width, height, frame count, timestamps or frame rate;
- color space and orientation;
- shot boundaries;
- pinhole intrinsics source and whether it varies by frame;
- distortion and rectification state;
- source depth convention and any conversion to optical-axis $Z$;
- pose convention and conversion to world-from-camera CV coordinates;
- rectangular stereo orientation, side-by-side eye order, and per-eye dimensions;
- renderer, mask-policy, and M2SVid artifact versions;
- temporal-window and spatial-tile overlap policies;
- artifact schema version.

Do not hard-code `640×640` or one intrinsic matrix as a universal contract. Those values may be a
specific prepared TartanAir baseline.

## 4. TartanAir v2

TartanAir is the primary supervised geometry dataset. Preparation must:

1. select a declared camera stream;
2. convert poses to the CV coordinate convention;
3. verify whether source depth is ray distance or optical-axis depth and convert when necessary;
4. save the exact post-crop/post-resize intrinsics;
5. reject frames with missing or invalid geometry;
6. run analytic reprojection checks before label generation.

Train, calibration/validation, and test splits are environment- or trajectory-disjoint. Dataset
licenses and downloaded source revisions are recorded outside generated model artifacts.

## 5. Real stereo data

Each real stereo sequence requires:

- synchronized left/right frame streams;
- $K_L,K_R$, distortion, and $T_{R\leftarrow L}$;
- rectification transforms and common valid crop;
- baseline in metres;
- timestamps, frame rate, eye order, orientation, and color metadata;
- shot boundaries;
- calibration quality report.

Preprocessing emits equal-size, synchronized rectangular eye streams under one calibrated pinhole
projection contract. It records residual vertical disparity and synchronization error. Sequences
outside configured tolerances are excluded or placed in explicit robustness subsets.

Temporal-depth calibration records trusted temporal camera poses and rolling-shutter state when
available. Frozen runtime geometry remains the required product evaluation path even when teacher
poses exist.

## 6. Correspondence maps

Temporal correspondence for a center-frame pixel stores:

- subpixel neighbor coordinate $(u,v)$;
- binary visibility/validity;
- optional projected depth and occlusion margin.

Direction is center-to-neighbor. A map named `prev` answers whether and where the center surface is
visible in the previous frame. Stereo correspondence is stored separately and includes source-eye
and target-eye labels.

## 7. Refined-depth artifacts

Production inference stores one refined inverse-depth map and one calibrated confidence map per
frame. Confidence is metric safety multiplied by sharp temporal covisibility, lies in $[0,1]$, and
uses the same frame index, resolution, and shot identity as refined depth. The stereo renderer
must load both artifacts together.

## 8. Right-view artifacts

Persisted renderer artifacts contain:

- warped right RGB and target-camera depth;
- coverage, disocclusion, collision, edge uncertainty, and confidence;
- dominant source UV;
- the final binary edit mask and its mask-policy version.

Inpainter artifacts record the M2SVid checkpoint, window/tile settings, generated prediction, and
final composed right eye. Evaluation may retain the pre-encode SBS frames to verify eye order and
exact known-pixel preservation.

## 9. Calibration and statistics

Version the following with checkpoints:

- inverse-depth feature normalization;
- residual/error normalization;
- metric and reprojection risk standardization;
- Student-$t$ degrees of freedom and variance bounds;
- distributional calibration parameters;
- covisibility calibration;
- runtime error tolerances used to derive safe probabilities.
- stereo-renderer confidence and mask thresholds;
- M2SVid temporal-window and spatial-tile overlap settings.

Percentiles are computed from valid training samples with a declared sampling strategy and seed.
Never compute a new percentile independently for each inference clip.

## 10. Precision and storage

- Geometry labels and transforms are generated in float32 or float64 as numerically appropriate.
- Model feature caches may use float16/bfloat16 after an error-bound test.
- Depth stored in float16 must pass near/far quantization analysis; float32 is the safe default.
- Masks are boolean or uint8.
- Large arrays may be memory-mapped, but writes are atomic at the artifact level.
- Generated metadata includes checksums or completion markers so partial precompute is detectable.

## 11. Provenance and leakage

Every model input is classified as:

- available at product inference;
- teacher-only training geometry;
- target/pseudo-target;
- derived from one of the above.

Manifest builders reject teacher-only fields in inference packs. Evaluation reports record
geometry source (`ground_truth`, `perturbed_teacher`, `explicit_runtime`, `external`, or
`foundation_proposal`) because teacher-geometry scores are not product-runtime scores. Every
runtime geometry artifact records the correspondence provider, solver configuration, reliability
calibrator, and whether an external pose was accepted or rejected.

Real target-right RGB/depth is label-only. It may score stereo visibility, masks, and generation,
but it may not enter an inference conditioning artifact.

## 12. Temporal geometry artifacts

The persistent schema from `geometry_engine.md` is keyed by shot and ordered frame pair. At minimum
it contains:

- source and target frame IDs and timestamps;
- $K_s,K_t,T_{t\leftarrow s}$, transform direction, and coordinate convention;
- forward/backward flow, cycle consistency, flow validity, and flow confidence;
- PnP inlier mask, static probability, dynamic probability, and rigid residual;
- directional pixel reliability $w_{g,s\to t}$ and pair reliability;
- inlier count and ratio, image coverage, parallax, residual quantiles, condition diagnostics, and
  explicit failure code;
- raw pairwise transform and shot-level refined transform;
- software/configuration hashes and schema version.

Rejected pairs still produce a complete metadata record, an explicit failure code, invalid
transform status, and zero reliability. Consumers must never infer rejection from a missing file.

## 13. Validation

Before training, validate:

- frame and tensor counts agree;
- all tensors are finite on valid masks;
- depth is positive and in metres;
- pinhole intrinsics match frame resolution;
- target geometry uses optical-axis `depth_target`;
- disocclusion, uncertainty, and edit masks are mutually consistent;
- all pixels outside the edit mask remain unchanged by final composition;
- temporal windows and spatial tiles preserve trusted pixels;
- packed-eye boundaries remain isolated;
- pose round trips are identity within tolerance;
- correspondence has plausible in-bounds and occlusion fractions;
- rejected or degenerate geometry has exactly zero reliability;
- refined adjacent transforms and stored shot trajectory agree within tolerance;
- splits are disjoint;
- training statistics reference only the training split;
- no ground-truth path is present in runtime manifests.
