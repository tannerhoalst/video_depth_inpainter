# Rectangular stereo dataset audit

Date: 2026-08-10

## Decision

`/mnt/vrdata/clips` is promising supervised data for the rectangular left-to-right product
pipeline. The files are already separated into equal-size left and right eye streams, their eye
order is consistent with the renderer contract, and the representative pair is synchronized at
the container and content levels.

The raw files are not yet admissible as *calibrated* stereo training examples. They contain no
camera intrinsics, distortion model, extrinsics, or metric baseline, and the representative pair
has up to 6.54 pixels of residual vertical disparity at native resolution. Prepare and validate a
common rectification before renderer evaluation or M2SVid adapter training.

## Dataset inventory

- Root: `/mnt/vrdata/clips`
- Size: 226 GB
- Source groups: 12
- MP4 files: 292
- Nominal stereo pairs: 146
- Pairing audit: every `_left_` path has an exact `_right_` counterpart after normalizing the eye
  token; no unmatched files were found.
- Layout: one independent file per eye; no packed-eye spatial extraction is required.

Complete source groups must remain together when assigning train, calibration, validation, and
test splits. Clips from one named group are not independent source groups.

## Corpus manifest

The schema-versioned corpus manifest now records absolute paths, SHA-256 identities, byte sizes,
nanosecond mtimes, exact stream metadata, pair IDs, source groups, physical-rig identities,
recording-geometry identities, and one source-group-disjoint split per pair. Its checksum cache
makes a repeat build incremental while still recomputing any file whose size or mtime changes.

| Split | Source groups | Stereo pairs | Source bytes |
| --- | ---: | ---: | ---: |
| Train | 6 | 81 | 119,640,239,829 |
| Calibration | 2 | 23 | 43,497,615,059 |
| Validation | 2 | 21 | 39,107,940,754 |
| Test | 2 | 21 | 39,800,143,452 |

The current manifest SHA-256 is
`b89d45e7983da16cf551911b51b3eddabf9768a59a035b2a9e4024c2d4514525`. Camera identity is not
present in the source containers, so every source group currently has a deliberately unverified
rig ID. Because the exports demonstrably change geometry across clips, all 146 pairs receive
distinct `recording:<pair_id>` rectification units by default. Rig identity can describe a shared
physical capture system without incorrectly asserting that its post-export pixel geometry is
shared. The split assignment still does not treat clips from the same source group as independent.

## Representative pair

The audit selected clip 01 from `mfhmanniepierce_8kvr265`:

| Eye | File | SHA-256 |
| --- | --- | --- |
| Left | `mfhmanniepierce_8kvr265_left_flat_2880x2688_h265_clip01.mp4` | `1068f8a3cbe2aea8f8ab1e7e8eb42ad3c27f6dd17da30884ec4f3017cc6efb09` |
| Right | `mfhmanniepierce_8kvr265_right_flat_2880x2688_h265_clip01.mp4` | `11054207682ff370a34e1719818cd77201d1eb80c1205c76c8794992f2c1e4fc` |

Both streams have the following properties:

| Property | Value |
| --- | --- |
| Projection observed in decoded frames | Rectangular/flat perspective view |
| Resolution | 2880 × 2688 |
| Pixel aspect ratio | 1:1 |
| Codec | HEVC Main, `hev1` |
| Pixel format | 8-bit YUV 4:2:0 |
| Color | Limited-range BT.709 |
| Frame rate | 60000/1001 (59.94005994 fps) |
| Frame count | 72,030 |
| Start timestamp | 0.202 s |
| Duration | 1,201.7005 s |
| Audio | None |

Dimensions, frame rate, frame count, start time, duration, pixel format, and color metadata match
exactly between the eyes. Frame `n` should initially pair with frame `n`; the common content-relative
timestamp is `n × 1001 / 60000` seconds, and its container timestamp adds the common 0.202-second
start offset.

## Empirical stereo geometry

The reproducible audit sampled frames 7,203, 36,014, and 64,826. It detected SIFT features at a
maximum analysis dimension of 1,440 pixels, retained mutual Lowe-ratio matches, estimated a
fundamental matrix with MAGSAC, and reports disparities rescaled to the native 2,880-pixel width.

| Relative time | Geometric inliers | Inlier rate | Median vertical disparity | P95 absolute vertical disparity | Median horizontal disparity | P05–P95 horizontal disparity | Positive horizontal fraction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 120.170 s | 1,449 | 89.61% | -0.095 px | 5.803 px | 17.651 px | 3.354–110.912 px | 98.76% |
| 600.834 s | 1,333 | 89.82% | -2.008 px | 5.956 px | 12.679 px | 2.547–156.277 px | 99.02% |
| 1,081.514 s | 359 | 78.73% | -2.680 px | 6.545 px | 7.243 px | 0.661–79.011 px | 97.21% |

Interpretation:

- `u_left - u_right` is overwhelmingly positive, confirming the declared left/right eye order.
- The pair contains strong, useful physical stereo parallax.
- Median vertical offset varies during the sequence and the P95 residual remains near six pixels.
  The raw pair therefore fails the provisional two-pixel native-resolution rectification gate.
- Median Sampson error is 0.42–0.46 native pixels, with P95 at 1.37–1.60 pixels. Individual frames
  have coherent stereo geometry, but a held-out temporal gate is still required to detect drift.
- Close content reaches approximately 156 pixels of horizontal disparity in one sample. Training
  data should retain this signal, while production rendering may still select a smaller
  comfort-bounded virtual baseline.

## Synchronization

At the middle sample, right-eye offsets from -3 through +3 frames were compared against the same
left frame. Zero offset produced the highest geometric-inlier count: 1,333, versus 1,322 at -1 and
1,320 at -3. Zero is therefore the selected initial alignment and agrees with the identical
container timing.

This is descriptor/epipolar evidence, not a complete rolling-shutter or sub-frame synchronization
calibration. Static background makes adjacent 59.94-fps frames similar. The full preparation pass
must repeat the offset test on motion-rich windows and report whether any source group has a stable
nonzero or fractional-frame offset.

## Photometric agreement

Across geometrically verified feature correspondences:

- median right-minus-left RGB offset is approximately `(1, 1, 1)` code value;
- median absolute per-channel difference is 4/255.

This pair does not need aggressive color matching. Dataset preparation should still estimate a
robust, low-capacity per-shot photometric correction from source-supported correspondences and
record both the unmodified target and correction parameters. It must not learn away actual
disocclusions or use the target eye as runtime conditioning.

## Calibration status

The MP4 containers do not expose:

- `K_left` or `K_right`;
- lens-distortion coefficients;
- a left-to-right rigid transform;
- physical baseline in metres;
- rectification maps;
- rolling-shutter state.

No non-MP4 sidecars are present under the corpus root. The remaining tags identify an FFmpeg/NVENC
export (`Lavf62.3.100`, `Lavc62.11.100 hevc_nvenc`) but contain no original camera or projection
calibration. Original rig metadata therefore cannot be recovered from the local dataset as stored.

A fundamental matrix establishes projective stereo geometry but does not recover metric scale.
These files can already support synchronization, rectification, right-eye RGB supervision, and
qualitative stereo evaluation. They cannot yet support calibrated pinhole rendering, metric
right-depth labels, depth-bound validation, or a defensible physical-baseline claim.

### Multi-frame held-out result

The preparer fitted one projective rectification from three frames in each of clips 01–04, then
evaluated it on two frames in each of unseen clips 05–06. Validation used every correspondence
accepted by an independently estimated frame-local fundamental model; shared-model inliers were
reported as a separate support gate. This prevents the shared model from selecting the points on
which its own rectification error is measured.

The declared source-group rig unit failed:

| Gate | Required | Observed | Result |
| --- | ---: | ---: | --- |
| Worst held-out P95 absolute vertical disparity | ≤ 2.0 px | 20.335 px | Fail |
| Minimum held-out shared-model inlier count | ≥ 100 | 160 | Pass |
| Minimum held-out shared-model inlier fraction | ≥ 50% | 12.43% | Fail |

The fitted common crop is `(x=32, y=22, width=2726, height=2626)`, retaining 92.47% of the native
canvas, but it must not be consumed because the artifact is marked `decision: fail` and the loader
rejects failed artifacts by default.

This failure is not simply a lack of texture. The held-out frames each supplied 1,089–1,723
frame-local geometric inliers. A diagnostic fit on one frame of clip 05 generalized to a second
frame of that same clip at 1.596 px P95; clip 06 similarly reached 1.632 px. The evidence therefore
points to clip-specific image-space geometry—such as stabilization, crop, or export transforms—
rather than one reusable rectification for the whole named source group. Until physical rig and
export metadata is recovered, rectification should be scoped per recording or to empirically
verified geometry clusters. It would be incorrect to weaken the two-pixel gate or relabel the
whole source group as one calibrated rig.

### Recording-scoped held-out result

Manifest v2 separates likely physical-rig identity from recording export geometry. For clip 01,
the preparer fitted frames at 15%, 50%, and 85% of the recording and evaluated distinct held-out
frames at 25% and 65%. The recording-scoped unit improved dramatically over the pooled source
group, but still failed the unchanged vertical gate:

| Gate | Required | Observed | Result |
| --- | ---: | ---: | --- |
| Worst held-out P95 absolute vertical disparity | ≤ 2.0 px | 2.522 px | Fail |
| Minimum held-out shared-model inlier count | ≥ 100 | 649 | Pass |
| Minimum held-out shared-model inlier fraction | ≥ 50% | 52.04% | Pass |

The earlier held-out frame passes at 1.814 px, while the later frame reaches 2.522 px with a
1.494-pixel median vertical shift. The 85% calibration frame is worse still at 3.740 px. This is
evidence of temporal export/stabilization drift inside clip 01, not insufficient feature support.
The artifact remains fail-closed. The next honest geometry scope is a stable shot/window segment,
or a distortion/stabilization model justified by broader measurements; lowering the gate would
hide the problem.

### Geometry-stable segment result

The segment preparer sampled clip 01 every 10 seconds, retained up to 1,000 frame-local geometric
matches per sample, and decoded each of the 121 sampled stereo frames exactly once. Candidate
intervals use alternating calibration and held-out validation samples. Failed intervals split at
the strongest adjacent local-fundamental disagreement that leaves at least 20% of the samples on
each side; this prevents pathological edge peeling while preserving geometry-driven boundaries.
Leaves require at least five samples, which gives at least three calibration frames and two
held-out validation frames.

The recursive run made 33 fit attempts and produced 17 contiguous leaves. Eight leaves pass every
locked gate and publish loadable rectification artifacts; nine remain rejected and publish no
artifact. The passing leaves admit 35,491 of 72,030 frames, or 592.108 seconds (49.27%) of clip 01.

| Frames | Time range | Duration | Held-out P95 vertical | Minimum support | Crop retained |
| --- | --- | ---: | ---: | ---: | ---: |
| 0–3,953 | 0.000–65.949 s | 65.949 s | 1.623 px | 93.40% | 89.55% |
| 3,953–8,146 | 65.949–135.902 s | 69.953 s | 1.573 px | 93.90% | 90.11% |
| 12,339–20,126 | 205.856–335.769 s | 129.913 s | 1.995 px | 83.70% | 92.48% |
| 29,710–32,705 | 495.662–545.628 s | 49.967 s | 1.756 px | 91.20% | 89.81% |
| 32,705–36,299 | 545.628–605.588 s | 59.960 s | 1.631 px | 92.80% | 89.05% |
| 51,274–54,868 | 855.421–915.381 s | 59.960 s | 1.992 px | 87.15% | 94.69% |
| 62,655–65,650 | 1,045.294–1,095.261 s | 49.967 s | 1.987 px | 85.34% | 91.91% |
| 65,650–72,030 | 1,095.261–1,201.701 s | 106.440 s | 1.934 px | 85.49% | 87.72% |

This is sufficient yield to continue the baseline on admitted segments, but it also shows that
rectification cannot be assigned merely from filenames. Corpus-wide preparation must retain the
same fail-closed behavior and source-group split ownership.

### Effective stereo-scale result

Sixteen previously unused calibration frames from the untouched source-left video first passed
through Depth Pro's FOV head. Their predictions ranged from 1,219.050 to 1,700.997 pixels. All 16
were robust inliers, and their geometric median locked the recording focal at **1,384.533 pixels**
for the 2,880-pixel source width. No held-out stereo-scale validation frame participated in focal
selection.

Depth Pro then ran on all 32 untouched source-left frames with exactly that focal. Two frames per
segment fitted the robust model
`horizontal_disparity_px = alpha_px_m / depth_m + beta_px`; two distinct frames evaluated it.
Depth was sampled at source-left feature coordinates, while stereo correspondences were transformed
only for measuring the existing projectively rectified disparity. Every frame retained well over
the required 100 correspondences.

None of the eight segments passed the locked effective-scale gates:

| Gate | Required | Observed range | Passing segments |
| --- | ---: | ---: | ---: |
| Held-out median absolute disparity error | ≤ 2.0 px | 6.474–21.975 px | 0/8 |
| Held-out P95 absolute disparity error | ≤ 8.0 px | 28.021–74.260 px | 0/8 |
| Held-out disparity R² | ≥ 0.5 | -0.013–0.584 | 2/8 |
| Positive effective scale | `alpha_px_m > 0` | 18.549–54.479 px·m | 8/8 |

The best segment still misses the median and P95 limits by large margins. The fitted intercepts
also range from -67.895 to -15.398 pixels. This is not a threshold-edge failure and the scale
artifacts are therefore not published. The aggregate report SHA-256 is
`1097b2be9b6ed2b77b5be1cd31954ad540a3708fa93807871b75f87b02856080`.

The controlled rerun removes per-frame focal variation and avoids applying Depth Pro to projective
warps, but the result remains failed. This isolates the principal remaining limitation of the
current artifacts: uncalibrated projective rectification makes epipolar lines horizontal but does
not preserve the calibrated pinhole disparity law required by the renderer. Monocular depth error
may contribute, but it does not make these failed artifacts safe to consume. Warp-only and frozen-
M2SVid evaluation are intentionally blocked until a metric-compatible rectification passes the
same held-out test.

### Shared-focal calibrated-pinhole result

The next preparer replaced projective rectification with an explicit shared-focal pinhole model.
It used the locked 1,384.533-pixel source focal, centered principal points, zero distortion, a
direct MAGSAC essential-matrix fit on calibration-only correspondences, cheirality-selected
left-to-right pose, and OpenCV calibrated stereo rectification. The physical baseline remained a
unit direction so that Depth Pro could fit its magnitude only after geometry passed.

The complete 121-frame sparse pass again recursively segmented the recording and produced 19
leaves. No leaf passed. Eighteen leaves produced measurable calibrated rectifications and all 18
failed the unchanged vertical-disparity gate; one additional leaf failed because its common crop
retained fewer than 16 held-out matches. Held-out P95 vertical disparity ranged from 3.652 to
41.543 pixels, versus the required maximum of 2.0 pixels. The closest leaf was frames 0–3,953 at
3.652 pixels. The report SHA-256 is
`a0ccab1db3fcde0c0da29ba13241d0423b5164ee3d85432efc2fd514e8bb2319`.

This run is fail-closed and publishes no calibrated rectification artifact, so effective-scale,
warp-only, and M2SVid evaluation do not run. The evidence rules out the current *centered,
shared-intrinsics, zero-distortion* model; it does not prove the stereo footage is unusable. The
remaining likely explanations are per-eye export crop/principal-point differences, a constrained
per-eye image scale despite matched physical lenses, residual distortion, or a non-pinhole export
transform. Any next model must add those parameters explicitly and earn them on calibration
frames while retaining the same unseen-frame gate.

### Bounded per-eye calibration ladder

The follow-up kept the recording's physical focal fixed at **1,384.533 pixels** and fitted each
extension only on alternating calibration frames. Every reported yield below is from disjoint
held-out frames passing the unchanged 2-pixel vertical gate plus support, cheirality, and disparity-
sign gates. Failed leaves publish no artifact.

| Calibration tier | Added freedom | Passing leaves | Admitted frames | Coverage |
| --- | --- | ---: | ---: | ---: |
| Separate principal points | `cx, cy` per eye, bounded to ±5% of image size | 2/19 | 5,781 | 8.0% |
| Per-eye export scale | previous tier plus ±5% scale around the shared focal | 1/18 | 7,787 | 10.8% |
| Low-order radial | previous tier plus one `k1` per eye bounded to ±0.10 | 3/18 | 15,574 | 21.6% |

The principal-point leaves pass at held-out P95 vertical errors of 1.926 and 1.884 pixels. The
export-scale leaf passes at 1.993 pixels with actual scales 1.0021 and 0.9952. The radial leaves
pass at 1.743, 1.960, and 1.671 pixels, retain 99.43% common crop area, and fit only tiny radial
coefficients (`|k1| <= 0.0024`). No accepted radial-tier parameter approaches its configured
bound. Because the radial implementation also re-estimates essential geometry after candidate
undistortion, the increased yield should not be attributed to strong lens distortion alone.

The radial artifacts store intrinsics, distortion, rectification rotations, and projections.
Point evaluation and frame rendering consume that complete model; frames use a cached single-pass
`initUndistortRectifyMap`/`remap` path rather than approximating distortion with a homography.

Effective-scale validation still rejects every admitted artifact:

| Tier | Scale passes | Held-out median error | Held-out P95 error | Held-out R² |
| --- | ---: | ---: | ---: | ---: |
| Principal points | 0/2 | 3.243–4.508 px | 5.962–10.419 px | -1.116–0.741 |
| Export scale | 0/1 | 5.045 px | 19.001 px | 0.937 |
| Radial `k1` | 0/3 | 4.262–6.157 px | 13.740–19.055 px | 0.937–0.977 |

All radial-tier fits have positive effective scale and strong held-out correlation, but none meets
the locked median/P95 limits of 2/8 pixels. The fixed-focal scale preparer now consumes the exact
focal-report identity used by rectification and refuses a mismatch; it no longer re-estimates focal
from the smaller scale subset. Consequently, there is still no publishable effective-scale
artifact and warp-only or M2SVid fine-tuning remains blocked for this recording.

Report SHA-256 identities are:

- principal-point segments: `714efd24258887cc86352a16774fca27cab351387d6ceee9314bb695fd8c14cd`;
- principal-point scale: `f162bfb6e23a48e7cbc9bc20073e6cb4b45389a12b8d9a23ea676d58f019af82`;
- export-scale segments: `e7ffa747d528535e451deae846ee6a00c3df0144c3bada3d64f34a5924cf7002`;
- export-scale validation: `1235b41f0ebfc5122471502ed0d6dd41957e0ef5692009cb37c54cdb71cafe94`;
- radial segments: `46fd6a8f0a0d832b440e59c15499c7046a8ad81e1a09c308256634cd4c2a3b20`;
- radial scale: `bdc5dfac92f3b22c10bcc333deedb704a9158fdc2ab2971273b23e01d3765c44`.

### Motion-rich synchronization and rolling-readout result

The synchronization audit first inspected all 72,030 packet timestamps from each eye. Their PTS,
DTS, and duration streams are byte-for-byte identical, including common start PTS 12,120, packet
duration 1,001 on the 60,000-Hz time base, and common final timing. Container tags expose only the
FFmpeg/NVENC export stack; they contain no camera, lens, baseline, synchronization, or projection
metadata.

The empirical audit then excluded every frame previously used to fit or validate rectification,
sampled new two-second candidates inside the three radial leaves, and independently selected the
three strongest vertical-motion frames per segment for calibration and validation. It evaluated
right-eye integer offsets from -2 through +2 frames, then fitted a center offset and a linear
top-to-bottom readout span from tracked stereo features. The fit used nine calibration frames and
6,750 correspondences; nine unseen frames and another 6,750 correspondences were opened only for
the locked gates.

Integer offset **0** is the calibration optimum and also the unseen optimum. Adjacent offsets have
similar median frame errors in some mostly static regions, but produce unseen per-frame P95
outliers of 15.27–34.62 pixels; zero offset's unseen median frame P95 is 1.599 pixels. No integer
correction is retained.

The sub-frame estimate is **-0.0161 frame** at image center (about -0.27 ms at 59.94 fps), with a
95% grouped-bootstrap interval of -0.0984 to +0.0359 frame. The fitted top-to-bottom readout span
is **+0.0054 frame** (about +0.09 ms), with a much wider interval of -0.3493 to +0.1706 frame. Both
intervals include zero. Calibration and validation vertical-motion support are 1.075 and 1.666
pixels/frame, respectively, so this is not the earlier under-excited sparse sample.

Applying the fitted correction makes the unseen median absolute residual 0.90% worse. Pooled P95
changes from 1.962 to 1.941 pixels, but the worst unseen motion-rich frame remains 3.681 pixels and
fails the unchanged 2-pixel gate. The bootstrap readout interval is also 0.520 frame wide versus
the locked maximum of 0.500. Therefore the synchronization decision is **fail**, no correction is
published or applied, and effective-scale evaluation is not rerun against altered video.

This result rules out an integer eye shift and provides no evidence for a useful global sub-frame
or rolling-readout correction. It also reveals that the prior ten-second rectification sampling
was too sparse to certify every frame inside an admitted interval: newly sampled motion-rich
frames can fail even when the original leaf passed. The three radial artifacts remain diagnostic
only and must not be used as M2SVid supervision. The synchronization report SHA-256 is
`437066b6153fa2ad67be4027f74b8ad72f4b2f891a0e9b2027985f97b7c6cf2e`.

### Dense motion-stratified geometry qualification

The sparse radial leaves were subsequently treated only as hypotheses, not as admitted training
data. Dense qualification sampled every fresh two-second candidate inside each of the three
leaves, excluded all frames previously used for calibration or validation, and evaluated 130 new
frames in total. Each frame uses the artifact's complete radial camera model and the unchanged
vertical-disparity, shared-support, and positive-horizontal-disparity gates. Centered monocular
feature motion is measured independently and used only to report low, medium, and high motion
strata; it does not alter admission.

No leaf survives. The 35-frame first leaf reaches 2.215-pixel vertical P95 on a low-motion frame
and 2.160 pixels on a high-motion frame. The 65-frame middle leaf reaches 5.939 pixels, contains
failures in every motion stratum, and falls to 0.414 positive-horizontal-disparity support on its
worst sign-consistency frame. The 30-frame final leaf reaches 3.193 pixels in its low-motion
stratum and 2.306 pixels in its high-motion stratum. Minimum shared-model support remains 882,
515, and 874 correspondences, respectively, and all shared-support fractions remain at or above
0.515. These are therefore geometry failures rather than feature-starvation failures.

The dense manifest admits **0/72,030 frames**, strips every rectification artifact reference, and
is the fail-closed input for any downstream stereo-scale preparation. Depth Pro and effective
scale were not rerun because there is no qualified interval. Its SHA-256 is
`20258bda8f9c8f70d5234b8835317d69cf648d8facd28612ee1433f2ce4e77c8`.

## Model strategy

Rectification remains valuable regardless of the completion model: it defines the target epipolar
geometry and makes warp-only, learned-completion, and future diffusion systems comparable. The
recommended baseline remains calibrated depth warping plus masked pretrained-video completion,
with trustworthy warped pixels copied exactly. This corpus is appropriate for evaluating or
adapting a pretrained model after geometry preparation, but not for training a general-purpose
video diffusion foundation model from scratch.

## Remaining preparation before trainer implementation

1. Recover original camera/export calibration if it exists. The bounded intrinsic and motion-rich
   synchronization ladders are complete and did not pass effective scale.
2. Use the dense failures as change-point evidence to fit shorter geometry-stable units with new,
   disjoint calibration and validation samples. Do not reuse the dense gate frames for fitting or
   weaken a gate merely because alignment looks plausible.
3. Run the geometry preparer corpus-wide only after a metric-compatible representative path
   passes, then measure admitted duration per source group.
4. Run warp-only and frozen-base-M2SVid evaluation against the true right eye only on segments
   with loadable rectification and effective-scale artifacts.
5. Implement the geometry-adapter trainer only after those gates pass.

## Reproduction

The machine-readable result is generated at
`reports/stereo_data/mfhmanniepierce_clip01_audit.json` (reports are intentionally ignored by Git):

```bash
python scripts/stereo_data/audit_stereo_pair.py \
  --left /mnt/vrdata/clips/mfhmanniepierce_8kvr265/mfhmanniepierce_8kvr265_left_flat_2880x2688_h265_clip01.mp4 \
  --right /mnt/vrdata/clips/mfhmanniepierce_8kvr265/mfhmanniepierce_8kvr265_right_flat_2880x2688_h265_clip01.mp4 \
  --output reports/stereo_data/mfhmanniepierce_clip01_audit.json
```

Build or incrementally refresh the corpus manifest:

```bash
python scripts/stereo_data/build_corpus_manifest.py \
  --config configs/stereo_data/clips_manifest.yaml
```

Fit the locked multi-frame recording calibration and write its pass/fail artifact and report:

```bash
python scripts/stereo_data/calibrate_rectification.py \
  --config configs/stereo_data/mfhmanniepierce_rectification.yaml
```

Recursively prepare geometry-stable segments for the representative recording:

```bash
python scripts/stereo_data/prepare_geometry_segments.py \
  --config configs/stereo_data/mfhmanniepierce_clip01_segments.yaml
```

Run the shared-focal calibrated-pinhole segment gate:

```bash
python scripts/stereo_data/prepare_geometry_segments.py \
  --config configs/stereo_data/mfhmanniepierce_clip01_calibrated_segments.yaml
```

Run the bounded calibration ladder (each command writes only held-out passing leaves):

```bash
python scripts/stereo_data/prepare_geometry_segments.py \
  --config configs/stereo_data/mfhmanniepierce_clip01_principal_points_segments.yaml
python scripts/stereo_data/prepare_geometry_segments.py \
  --config configs/stereo_data/mfhmanniepierce_clip01_export_scale_segments.yaml
python scripts/stereo_data/prepare_geometry_segments.py \
  --config configs/stereo_data/mfhmanniepierce_clip01_radial_segments.yaml
```

Audit packet timing, integer/sub-frame synchronization, and rolling readout on newly selected
motion-rich frames:

```bash
python scripts/stereo_data/audit_stereo_synchronization.py \
  --config configs/stereo_data/mfhmanniepierce_clip01_synchronization.yaml
```

Densely qualify each sparse admitted leaf on fresh two-second samples and report motion strata:

```bash
python scripts/stereo_data/validate_geometry_segments.py \
  --config configs/stereo_data/mfhmanniepierce_clip01_dense_validation.yaml
```

Reproduce the earlier sparse-leaf effective-scale diagnostic (it is not a qualification input):

```bash
python scripts/stereo_data/fit_effective_stereo_scale.py \
  --config configs/stereo_data/mfhmanniepierce_clip01_radial_effective_scale.yaml
```

The calibration and scale commands intentionally exit nonzero when no artifact passes. Machine-
generated manifests, checksum caches, rectification arrays, scale artifacts, and reports live
under `artifacts/stereo_data/` and `reports/stereo_data/`; they are ignored by Git while their
schemas and generators are tested.
