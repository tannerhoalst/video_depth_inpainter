# System architecture

## 1. Objective

Given a rectangular monocular video $V=\{I_t\}_{t=0}^{T-1}$, produce synchronized rectangular
stereo:

$$
V_{\mathrm{stereo}}=\{(I^L_t,I^R_t)\}_{t=0}^{T-1},
\qquad I^L_t=I_t.
$$

The generated right eye should have stable disparity, plausible disocclusions, preserved source
detail, and comfortable stereo strength. The deliverable is full side-by-side video:

```text
[ LEFT | RIGHT ]
```

## 2. Canonical pipeline

```text
input rectangular video
        │
        ▼
decode, color/orientation handling, shot detection
        │
        ▼
metric depth and focal estimation
        │
        ▼
temporal depth refinement
        │
        ▼
comfort-bounded rectangular stereo warp
        │
        ├── warped right eye
        ├── disocclusion/uncertainty mask
        └── visible depth + valid occluder-relative depth bounds
                    │
                    ▼
        depth-conditioned M2SVid right-eye completion
                    │
                    ▼
        complete M2SVid-predicted right eye
                    │
                    ▼
        full-SBS and optional right-eye export
```

There is no explicit neighboring-frame RGB/depth reprojection stage between the stereo warp and
M2SVid. M2SVid provides temporal context for completion; the depth stack provides temporal
consistency for geometry.

## 3. Shot-level preprocessing

Every continuous shot is processed independently:

1. apply container orientation metadata;
2. decode into a declared RGB/color convention;
3. preserve frame timing;
4. detect hard cuts and reset all temporal state at each cut;
5. use trustworthy camera intrinsics when available;
6. otherwise estimate one recording-level focal from an evenly distributed source-frame prepass,
   lock it for every Depth Pro depth inference, and record the calibration predictions;
7. update intrinsics after every resize or crop.

The renderer assumes a calibrated pinhole image. Distorted inputs should be undistorted first.
Fisheye, equirectangular, and spherical inputs are out of scope.

## 4. Temporally stable depth

Depth Pro initializes positive optical-axis depth $Z_t$ in metres independently for every frame.
The canonical stabilizer then uses:

```text
RGB + framewise Depth Pro
        ↓
frozen bidirectional optical flow and validity
        ↓
confidence-weighted bracketing log-inverse-depth estimate
        ↓
calibration-locked raw/temporal blend
        ↓
stable metric depth
```

The stage is target-centered and bidirectional. Neighboring depth contributes only after validated
flow alignment into target coordinates, symmetric past/future support, confidence weighting, and
depth-boundary exclusion. Every correction is bounded. Unsupported pixels preserve raw Depth Pro
exactly. The blend ratio is selected on calibration only under locked temporal, metric, and
boundary constraints; no temporal-depth model checkpoint is required. Until the repaired prior is
requalified, the production release uses raw Depth Pro as its fail-safe.

The minimum contract for this stage is:

- required runtime inputs are RGB, positive metric Depth Pro, timing, and shot boundaries;
- one output depth frame matches every input frame and timestamp;
- stable metric scale and boundaries within each shot;
- real camera-space depth changes remain present;
- invalid, occluded, or ambiguous correspondence cannot force a correction;
- no frame, flow-pair cache, or temporal evidence crosses a shot boundary;
- inference fits one 32 GB RTX 5090 under the declared resource budget.

The normative design is [Temporal depth stabilizer](temporal_depth_stabilizer.md). Flow direction,
validity, caching, and confidence follow [Temporal correspondence](temporal_correspondence.md).

## 5. Virtual stereo rig

The source frame is the left camera. The default virtual right camera has the same orientation and
is translated horizontally by a positive physical baseline $B$. Under equal rectified intrinsics,

$$
d=u_L-u_R=\frac{f_xB}{Z}.
$$

The renderer still uses the general 3D pinhole projection and z-buffer. The scalar disparity
formula is an analytic check, not the implementation.

One effective baseline is selected per shot. It may be reduced from the requested value to satisfy
the configured angular-parallax comfort bound. The renderer does not toe in cameras, clamp pixels,
or apply an unrelated post-render convergence shift.

## 6. Rectangular right-eye rendering

For each left-eye frame and refined depth map, the renderer:

1. backprojects source pixels into left-camera 3D;
2. applies $T_{R\leftarrow L}$;
3. projects into the right pinhole camera;
4. splats with subpixel weights;
5. resolves visibility with a nearest-depth z-buffer.

It returns:

- warped right RGB;
- right-camera target depth;
- target-depth validity;
- source coordinates;
- coverage and disocclusion;
- collision and depth-edge uncertainty;
- propagated confidence;
- an occluder-relative metric-depth lower bound and validity for attributable disocclusions.

The edit mask is built directly from disocclusion plus a narrow declared uncertainty band. It
should be as small as possible while covering genuine cracks and unreliable depth boundaries.

## 7. M2SVid completion

M2SVid is the default completion model because its released architecture directly matches this
task. The production model initializes from those weights and uses a zero-initialized
geometry-conditioning adapter. It conditions on:

- the original left video;
- the depth-warped right video;
- the right-eye disocclusion/edit mask;
- z-buffered target depth and validity;
- renderer confidence and boundary uncertainty;
- the valid one-sided constraint that a revealed surface lies behind its foreground occluder.

The model uses temporal context to fill missing right-eye regions and refine warp artifacts.
The depth condition is an inequality, not a filled-in hidden-depth estimate. In metric depth,
$Z_{\mathrm{hidden}}\ge Z_{\mathrm{occluder}}+\Delta_Z$; in inverse depth the inequality reverses.
Long shots use overlapping, shot-local 25-frame windows. Large frames use spatial overlap tiling.
Neither windowing nor tiling may mix the two packed eyes.

Generic image-to-video SVD is not a masked stereo-inpainting replacement. If the M2SVid
architecture or weights are unavailable, production execution fails clearly.

## 8. Production composition

M2SVid predicts a complete right-eye frame. Production uses that complete prediction:

$$
I^R=I^{R,\mathrm{pred}}.
$$

The geometric warp and renderer-derived edit mask remain model conditioning, so the prediction is
anchored to calibrated stereo geometry. Controlled headset A/B testing found the complete
prediction substantially more coherent than restoring warped pixels after generation. Every
spatial tile is therefore evaluated, including tiles with no renderer holes.

Temporal-window overlap blends the complete predicted frames. The former `masked-exact` policy
remains available as a comparison mode; it restores source-supported warped pixels exactly and
blends only mutually editable regions. Evaluation must continue measuring identity, text,
fine-detail, binocular consistency, and temporal stability in the complete prediction.

## 9. Output

The exporter produces:

- equal-size synchronized rectangular left and right eyes;
- full side-by-side video in `[ LEFT | RIGHT ]` order;
- optional standalone right-eye video;
- matching frame rate, timestamps, orientation, and color metadata;
- copied audio where supported;
- a machine-readable validation report.

The full-SBS frame is twice the per-eye width. Players should use their `3D SBS`, `SBS`, or
`left/right` mode.

## 10. Failure policy

- Unreliable depth: reduce stereo strength and enlarge only the justified uncertainty mask.
- Hard cut: reset flow caches, depth stabilization, and M2SVid overlap.
- Unsupported dynamic motion: avoid aggressive temporal depth correction.
- Excessive parallax: lower the shot baseline.
- Missing M2SVid assets: fail rather than silently substitute an incompatible generator.
- Generator regression: compare against the `masked-exact` profile and revert the release policy
  if full-frame prediction fails the locked visual or stereo gates.
- Unsupported projection: reject instead of fabricating pinhole intrinsics for spherical media.

## 11. Non-goals and future experiments

The production pipeline does not include:

- neighboring-frame RGB/depth reprojection into the right eye;
- multi-view fusion or pixel provenance tracking;
- dynamic scene-flow recovery;
- layered depth images;
- unconditioned direct novel-view generation without the calibrated warp and renderer mask;
- spherical, equirectangular, fisheye, or VR180 rendering.

Explicit multi-view recovery or a layered representation may be reconsidered if calibrated
evaluation shows persistent M2SVid failures on text, identity, or thin boundaries. Such work begins
as an isolated ablation and is promoted only if it clearly beats the simple pipeline.

## 12. Release order

1. Validate depth units, intrinsics, transforms, and analytic stereo geometry.
2. Validate temporal correspondence, depth stability, and do-no-harm behavior.
3. Validate the same-frame rectangular warp and edit mask.
4. Establish M2SVid quality at its native training resolution.
5. Validate temporal-window and spatial-tile stitching.
6. Validate complete-prediction quality against the exact masked-composition baseline.
7. Validate comfort and full-SBS playback on target headsets and players.
8. Only then evaluate optional architectural additions.
