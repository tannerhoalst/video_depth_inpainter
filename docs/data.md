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
├── rgbd-symmetric/                converter output for the selected smoother
│   ├── 000000.npy ...            metric center-frame depth, zero where invalid
│   └── manifest.json             input, checkpoint, shot and output identities
└── right_view/
    ├── warp/                      same-frame right RGB, depth, confidence, and masks
    ├── inpaint/                   generated right-eye predictions
    └── output/                    composed right eye and optional SBS frames
```

Ground-truth fields are forbidden in inference manifests.

New training manifests use `temporal-depth-training-manifest-v4`. The loader also accepts
v2 and v3 for existing pilots. Each entry identifies the ordered RGB and ground-truth files
by SHA-256. Raw depth artifacts bind each RGB frame to the Depth Pro checkpoint,
configuration and focal length. Training camera entries record calibration and aligned poses.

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
Unlabeled video supports downstream stereo inspection. The supervised pilot uses simulator depth and poses.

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
available. Runtime RGB-D smoothing consumes only the left images, their Depth Pro estimates
and shot boundaries.

## Simulator labels and converter depth artifacts

The trainer calculates each center-frame displacement and its visibility from metric labels and
camera poses at sample time. The converter writes one float32 metric depth image per frame in
the chosen preset’s directory. Its completion manifest binds those files to the ordered RGB and
raw-depth content, shot boundaries and checkpoint digest. [Simulator geometry](temporal_correspondence.md)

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
- model crop, resize, and padding policy;
- stereo-renderer confidence and mask thresholds;
- stereo-renderer depth-bound margin and attribution policy;
- M2SVid temporal-window and spatial-tile overlap settings.

Percentiles are computed from valid training samples with a declared sampling strategy and seed.
Never compute a new percentile independently for each inference clip.

## 10. Precision and storage

- Geometry labels and transforms are generated in float32 or float64 as numerically appropriate.
- Model feature caches may use float16/bfloat16 after an error-bound test.
- Simulator correspondences exist only for the current sample.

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

Manifest builders keep teacher-only geometry out of inference packs. Evaluation reports identify the correspondence source used for scoring.

Real target-right RGB/depth is label-only. It may score stereo visibility, masks, and generation,
but it may not enter an inference conditioning artifact.

## 12. Temporal correspondence

See [simulator correspondence](temporal_correspondence.md) for the pixel convention and visibility criteria.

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
- occluded or out-of-bounds simulator matches have zero validity;
- flow scaling and direction remain correct after every resize and crop;
- splits are disjoint;
- training statistics reference only the training split;
- no ground-truth path is present in runtime manifests.
