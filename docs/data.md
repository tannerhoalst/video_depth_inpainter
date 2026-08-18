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
├── depthpro_artifacts/            per-frame raw-depth `.npz` artifacts + `index.json`
├── correspondence/
│   ├── LLLLLL_HHHHHH.npz         one compact bidirectional artifact per unordered pair
│   └── index.json                 provider, storage, pair-count, and completion identity
├── stabilizer/
│   ├── targets/                   training-only metric and temporal targets
│   ├── features/                  optional resumable feature cache
│   ├── output/                    stabilized depth, correction, and confidence
│   └── meta/                      model, window, flow, and shot identity
└── right_view/
    ├── warp/                      same-frame right RGB, depth, confidence, and masks
    ├── inpaint/                   generated right-eye predictions
    └── output/                    composed right eye and optional SBS frames
```

Ground-truth fields are forbidden in inference manifests.

The canonical training manifest is schema
`temporal-depth-training-manifest-v2`. Each sequence entry stores ordered RGB and ground-truth
paths plus a SHA-256 digest for every source file. Raw-depth and correspondence artifacts use
schema `temporal-depth-v2`; they bind the provider checkpoint/configuration identity to the exact
target RGB digest and, for flow, the exact neighbor RGB digest. Resume reuses an artifact only
when all identities match, so changing one frame invalidates that frame's depth and only the flow
pairs that depend on it.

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
- renderer, mask-policy, base M2SVid, and geometry-adapter artifact versions;
- temporal-window and spatial-tile overlap policies;
- artifact schema version.

Do not hard-code `640×640` or one intrinsic matrix as a universal contract. Those values may be a
specific prepared TartanAir baseline.

## 4. Temporal-depth datasets

The supervised training mixture must cover camera motion, dynamic objects, metric scale, and thin
boundaries. Run the pinned Depth Pro checkpoint on every RGB frame in every dataset; those
predictions are model inputs, while ground-truth depth remains a target.

### 4.1 TartanAir v2

TartanAir supplies varied camera motion, dense metric depth, optical flow, poses, and diverse
synthetic environments. Preparation must:

1. select a declared camera stream;
2. convert poses to the CV coordinate convention;
3. verify whether source depth is ray distance or optical-axis depth and convert when necessary;
4. save the exact post-crop/post-resize intrinsics;
5. reject frames with missing or invalid geometry;
6. run analytic reprojection checks before label generation.

Train, calibration/validation, and test splits are environment- or trajectory-disjoint. Dataset
licenses and downloaded source revisions are recorded outside generated model artifacts.

### 4.2 Virtual KITTI 2

Virtual KITTI 2 supplies metric outdoor depth, moving vehicles, optical flow, scene flow,
segmentation, camera parameters, and poses. Use it to train and evaluate dynamic foreground,
occlusion, large depth range, weather, and illumination behavior.

Weather and camera variants derived from one source sequence remain in the same split. Record the
official release identity and license.

### 4.3 Dynamic Replica

Dynamic Replica supplies articulated people and animals in dynamic indoor scenes. Use it for
moving-object boundaries, self-occlusion, non-rigid motion, and indoor depth ranges. Access,
redistribution, and model-use policy must follow the dataset's license; manifests record the
accepted license revision and source checksum.

### 4.4 Real unlabeled monocular video

Real adaptation data should include handheld and static cameras, people, faces, text, thin
structures, indoor and outdoor scenes, blur, compression, illumination changes, and fast motion.
It does not require metric depth labels. The pinned Depth Pro output is the spatial teacher and
validated flow supplies temporal evidence.

Split by original source video before clip extraction. Near-duplicate encodes, edits, and adjacent
shots from one source remain in one split.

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

Temporal-depth evaluation records trusted temporal camera poses and rolling-shutter state when
available. Runtime stabilization still consumes only RGB, raw Depth Pro, timing, shot boundaries,
and the frozen correspondence provider.

## 6. Correspondence artifacts

One persistent correspondence record stores both directions for an unordered frame pair:

- low-to-high and high-to-low flow;
- calibrated directional confidence;
- conservative directional validity.

The precompute stage uses full-resolution bidirectional flow, cycle error, in-bounds tests, and
directional occlusion evidence to derive those final confidence and validity fields. Intermediate
diagnostics are not duplicated in the persistent training cache. The six consumed arrays are
stored at the temporal model's quarter-resolution grid: flow and confidence use float16 and
validity uses boolean storage. Flow remains measured in pixels of the stored grid.

The loader validates both source-frame checksums, selects the requested direction, and reconstructs
full-resolution flow with displacement scaling before crop and batching. Every artifact records
the low/high frame IDs, original resolution, storage downsample factor, temporal offset, provider
identity, and shot identity. Stereo correspondence is stored separately and includes source-eye
and target-eye labels.

## 7. Stabilized-depth artifacts

Production inference stores one stabilized inverse-depth map, one bounded correction map, and one
calibrated correction-confidence map per frame. They use the same frame index, resolution,
timestamp, and shot identity. The stereo renderer loads stabilized depth and confidence together.
Metadata records the raw Depth Pro, stabilizer, flow provider, window, cache, and calibration
identifiers.

## 8. Right-view artifacts

Persisted renderer artifacts contain:

- warped right RGB, target-camera depth, and target-depth validity;
- coverage, disocclusion, collision, edge uncertainty, and confidence;
- occluder-relative metric-depth lower bounds and bound validity;
- dominant source UV;
- the final binary edit mask and its mask-policy version.

Inpainter artifacts record the base M2SVid checkpoint, geometry-adapter checkpoint, window/tile
settings, generated prediction, and final composed right eye. Evaluation may retain the pre-encode
SBS frames to verify eye order, depth-order compliance, source-supported detail retention, and
exact preservation in the masked-exact comparison profile.

## 9. Calibration and statistics

Version the following with checkpoints:

- RGB and inverse-depth feature normalization;
- bounded residual scale;
- flow-cycle, confidence, and occlusion policy;
- correction-gate calibration;
- window offsets and local-attention search bounds;
- model crop, resize, and padding policy;
- stereo-renderer confidence and mask thresholds;
- stereo-renderer depth-bound margin and attribution policy;
- M2SVid temporal-window and spatial-tile overlap settings.

Percentiles are computed from valid training samples with a declared sampling strategy and seed.
Never compute a new percentile independently for each inference clip.

## 10. Precision and storage

- Geometry labels and transforms are generated in float32 or float64 as numerically appropriate.
- Model feature caches may use float16/bfloat16 after an error-bound test.
- Frozen temporal correspondence uses one compact pair record, quarter-resolution float16
  flow/confidence, and conservative boolean validity. Do not persist duplicate ordered records or
  full-resolution validation intermediates.
- Depth stored in float16 must pass near/far quantization analysis; float32 is the safe default.
- Masks are boolean or uint8.
- Large arrays may be memory-mapped, but writes are atomic at the artifact level.
- Generated metadata includes checksums or completion markers so partial precompute is detectable.

## 11. Provenance and leakage

Every model field is classified as:

- available at product inference;
- teacher-only training geometry;
- target/pseudo-target;
- derived from one of the above.

Manifest builders reject teacher-only fields in inference packs. Evaluation reports record
correspondence source (`ground_truth`, `frozen_runtime`, or `external`) because teacher-flow scores
are not product-runtime scores. Every runtime correspondence artifact records the provider,
configuration, confidence policy, temporal offset, and explicit failure state.

Real target-right RGB/depth is label-only. It may score stereo visibility, masks, and generation,
but it may not enter an inference conditioning artifact.

## 12. Temporal correspondence schema

The persistent schema from `temporal_correspondence.md` is keyed by shot and unordered frame pair,
with frame IDs stored in ascending order. At minimum it contains:

- low and high frame IDs, timestamps, and temporal offset;
- low-to-high and high-to-low flow in stored-grid pixels;
- directional confidence and conservative validity;
- original resolution, storage-grid resolution, downsample factor, and flow-vector scaling rule;
- crop, resize, padding, and flow-vector scaling metadata;
- provider checkpoint, preprocessing, precision, software/configuration hashes, and schema version;
- explicit completion or failure state.

Cycle, bounds, and occlusion diagnostics are transient producer inputs unless an evaluation corpus
explicitly requests them. Rejected pairs still produce a complete metadata record, an explicit
failure code, and zero validity. Consumers must never infer rejection from a missing file.

## 13. Validation

Before training, validate:

- frame and tensor counts agree;
- all tensors are finite on valid masks;
- depth is positive and in metres;
- pinhole intrinsics match frame resolution;
- target geometry uses optical-axis `depth_target`;
- disocclusion, uncertainty, and edit masks are mutually consistent;
- source-supported-region change is measured for complete-prediction composition;
- temporal windows and spatial tiles blend complete predictions without visible seams;
- the `masked-exact` comparison profile preserves all pixels outside the edit mask exactly;
- packed-eye boundaries remain isolated;
- pose round trips are identity within tolerance;
- correspondence has plausible in-bounds and occlusion fractions;
- rejected or cycle-inconsistent correspondence has exactly zero validity;
- flow scaling and direction remain correct after every resize and crop;
- cached and freshly computed correspondence agree within tolerance;
- splits are disjoint;
- training statistics reference only the training split;
- no ground-truth path is present in runtime manifests.
