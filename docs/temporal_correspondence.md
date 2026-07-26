# Temporal correspondence

## 1. Responsibility

Temporal correspondence proposes where visible image content moved between RGB frames. It supports
the [temporal depth stabilizer](temporal_depth_stabilizer.md); it does not estimate final depth,
camera pose, stereo disparity, right-eye disocclusion, or right-eye RGB.

The product boundary is:

```text
neighboring RGB frames
        ↓
frozen bidirectional optical flow
        ↓
flow + cycle validity + confidence + occlusion evidence
        ↓
local feature-attention search regions
```

This is feature correspondence inside depth stabilization. It is not neighboring-frame RGB/depth
reprojection into the generated right eye.

## 2. Direction convention

For target frame $t$ and neighbor $s$, $f_{t\to s}(x)$ maps target pixel $x$ to:

$$
x_s=x+f_{t\to s}(x).
$$

Every stored pair records:

- source and target frame IDs;
- direction;
- original and storage-grid resolution;
- displacement units in storage-grid pixels;
- crop and resize history;
- estimator checkpoint and configuration;
- dtype and validity schema.

Flow vectors scale with image resize. Cropping changes coordinate origins but not displacement
magnitudes. Horizontal flips negate and reorder horizontal flow consistently.

## 3. Bidirectional validation

For a target-to-neighbor match:

$$
e_{\mathrm{cycle}}(x)=
\left\|
f_{t\to s}(x)
+
f_{s\to t}(x+f_{t\to s}(x))
\right\|_2.
$$

The directional match is valid only when:

- the sampled coordinate is in bounds;
- both flow directions are finite;
- cycle error is below a resolution-aware threshold;
- the estimator confidence passes its calibrated policy;
- no hard cut lies between the frames.

Occlusion probability combines forward/backward inconsistency, many-to-one compression, boundary
evidence, and learned flow confidence. It remains directional.

## 4. Use by local attention

Flow initializes the center of a bounded local search. The attention module may adjust that
location with small learned deformable offsets. It may also reject the match entirely.

Flow never directly overwrites depth and never creates an equality target by itself. Two
corresponding image points can have different optical-axis depth because of camera or object
motion. Supervised temporal-gradient losses determine the correct depth evolution.

## 5. Provider policy

The flow estimator is frozen for the first release. Train-time and runtime flow use the same
checkpoint, preprocessing, precision, and resize policy. Ground-truth flow is label-only and may
evaluate or supervise confidence, but may not enter production inference.

The selected provider must support:

- bidirectional dense flow;
- 1080p inference directly or through validated resizing;
- deterministic output under locked settings;
- confidence or enough signals to calibrate confidence;
- BF16/FP16 acceleration with finite FP32 outputs where needed.

Provider replacement requires rerunning all correspondence, temporal-depth, stereo-flicker,
memory, and throughput gates.

## 6. Caching

Flow is cached once per unordered frame pair within a shot. One record contains explicit
low-to-high and high-to-low fields, so direction is never inferred from tensor order. The default
five-frame stabilizer needs target-to-neighbor correspondence for offsets one and two.
Implementations may compose adjacent flows only if composed-flow error passes an ablation against
directly estimated longer-offset flow.

The production storage format keeps only what training consumes: two directional flows, two
directional confidence maps, and two conservative validity masks. These are stored at the model's
quarter-resolution temporal grid using float16 flow/confidence and boolean masks. Cycle,
in-bounds, and occlusion diagnostics are computed at production time to form confidence and
validity but are not redundantly persisted in every training record. The dataset loader selects a
direction, restores the requested resolution, and scales flow displacements exactly.

Cache records are atomic and resumable. Rejected pairs still emit metadata with an explicit
failure reason and zero validity. Missing files are never interpreted as valid zero motion.

## 7. Training data

Use datasets with ground-truth flow, segmentation, depth, and motion metadata to calibrate
validity:

- TartanAir v2;
- Virtual KITTI 2;
- Dynamic Replica where the required annotations and license permit.

Include real-video robustness subsets with blur, compression, repeated texture, illumination
changes, large motion, small motion, and dynamic foregrounds. Real flow confidence can be trained
or calibrated from cycle consistency and teacher agreement without exposing depth ground truth at
runtime.

## 8. Evaluation

Report:

- endpoint error and outlier rate where ground truth exists;
- forward/backward cycle error;
- accepted-match coverage;
- occlusion precision, recall, and boundary F1;
- confidence reliability and Brier score;
- results by motion magnitude, texture, blur, dynamic class, and image boundary;
- direct versus composed longer-offset flow;
- runtime and peak memory at 512p, 720p, 1080p, and 4K.

Flow quality is ultimately judged by downstream temporal depth. A provider with lower endpoint
error is not promoted if it worsens depth stability, boundaries, or throughput.

## 9. Required tests

1. flow direction cannot be swapped by filename or tensor order;
2. identity frames produce near-zero valid flow;
3. known synthetic translation has the correct sign and magnitude;
4. resizing scales flow vectors exactly;
5. out-of-bounds samples are invalid;
6. cycle-inconsistent samples receive zero canonical validity;
7. shot boundaries reject every cross-shot pair;
8. cached and freshly computed flow agree;
9. rejected pairs cannot masquerade as zero motion;
10. flow-guided sampling remains inside its declared local search bound.
