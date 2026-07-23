# System architecture

## 1. Objective

For a monocular input video $V=\{I_t\}_{t=0}^{T-1}$, produce a stereoscopic sequence

$$
V_{\mathrm{stereo}}=\{(I^L_t,I^R_t)\}_{t=0}^{T-1}
$$

where each eye is a front-hemisphere spherical view for immersive VR180. Source-supported samples
from the original video are preserved in the left eye, and the right eye is a temporally coherent
virtual view. The system must preserve source identity, complete any unsupported peripheral field
of view, produce plausible stereo disocclusions, and satisfy explicit headset comfort bounds.

## 2. End-to-end pipeline

```text
input video
    │
    ├── decode, orient, color-normalize, detect shots and source projection
    │
    ├── Depth Pro per frame ─────────────────────────┐
    │        metric depth + focal estimate            │
    ├── bidirectional optical flow ──────────────────┤
    │                                                 ▼
    ├── temporal geometry engine ───── metric PnP + robust SE(3)
    │        motion separation + window BA + reliability
    │                                                 ▼
    ├── ConfidenceNet ───────────── directional risk + covisibility
    │                                      │
    └──────────────────────────────────────▼
                                  Refiner SSM
                           temporally stable metric depth
                                           │
                                           ▼
                           spherical stereo renderer
                     per-eye VR180 rays + visibility/provenance
                                           │
                                           ▼
                         VR180 video completion
                 peripheral completion + right-eye disocclusions
                                           │
                                           ▼
                    angular comfort safety + VR180 export
```

The temporal geometry path improves depth consistency. It does not create stereo disparity: the
stereo renderer and inpainter create the second eye. Camera motion is still required to align
static evidence through time, but it is estimated explicitly from metric depth and flow rather
than by a custom PoseSSM.

## 3. Shot-level preprocessing

Processing is performed independently per continuous shot.

Before model inference:

1. Apply container rotation/orientation metadata.
2. Decode into a declared linear or transfer-encoded RGB convention.
3. Preserve timestamps; do not infer timing solely from frame indices when variable-rate input is
   supported.
4. Detect hard cuts and strong dissolves. No recurrent state, pose trajectory, focal smoother, or
   overlap blend may cross a hard cut.
5. Read camera intrinsics from trustworthy metadata when available.
6. Track crop, resize, stabilization, and lens-distortion transforms. Every spatial transform must
   update intrinsics.
7. Classify the source projection as calibrated pinhole, calibrated fisheye, monoscopic VR180, or
   an explicitly unsupported model. Record its pixel-to-ray mapping and angular footprint.
8. Select the immutable target projection and packing profile before rendering or generation.

Inputs should be undistorted before pinhole warping. If distortion is intentionally retained, all
projection functions must use the same calibrated distortion model; mixing distorted RGB with
pinhole geometry is invalid.

For immersive VR180, a conventional rectilinear frame supplies only its calibrated angular
footprint. It cannot be stretched to fill the hemisphere. The uncovered periphery is a separate
generation problem for both eyes and remains explicitly masked as `unsupported_periphery`. A
source that already represents a calibrated $180^\circ$ fisheye or monoscopic VR180 hemisphere
does not require this peripheral expansion.

The existing Depth Pro and metric-PnP path is a pinhole-source implementation. A fisheye or
spherical source must use projection-calibrated tangent views with reconciled predictions, or a
depth and correspondence provider that natively consumes its ray model. It must not pass
half-equirectangular pixels and a fabricated $K$ through the pinhole path.

## 4. Depth initialization

Depth Pro supplies per-frame metric depth and, when metadata is absent, a focal estimate. Internally
the pipeline stores positive optical-axis depth $Z_t$ and inverse depth $\rho_t=1/Z_t$.

When a trusted focal length $f_t$ is known, pass it to Depth Pro. When it is unknown, use the
model estimate and smooth it within a shot. For Depth Pro canonical inverse depth $C_t$, metric
depth obeys

$$
Z_t=\frac{f_t}{W C_t}.
$$

Therefore changing the adopted focal from $f_{\mathrm{pred},t}$ to $f_{\mathrm{adopted},t}$
requires

$$
Z_{\mathrm{adopted},t}
=Z_{\mathrm{pred},t}
\frac{f_{\mathrm{adopted},t}}{f_{\mathrm{pred},t}}.
$$

Use this relation only for the focal-depth ambiguity represented by Depth Pro. It is not a generic
method for correcting arbitrary depth errors.

Focal policy, in priority order:

1. calibrated or reliable container/camera metadata;
2. a robust smooth focal trajectory estimated within the shot;
3. a shot-level robust constant when evidence supports a fixed lens.

Do not clamp valid metadata to a generic field-of-view range. Do not interpret every smooth focal
change as model noise; gradual optical or digital zoom must be retained.

## 5. Temporal geometry and confidence

The [temporal geometry engine](geometry_engine.md) computes bidirectional optical flow, rejects
cycle-inconsistent matches, lifts source pixels to metric 3D using Depth Pro, and solves adjacent
camera transforms with RANSAC PnP followed by robust SE(3) refinement. It then separates static
and independently moving pixels, optimizes shot-level motion-only bundle adjustment, and
calibrates directional
geometry reliability from solver diagnostics. Metric PnP fixes translation scale; no post-hoc
monocular pose-scale search is permitted.

The engine must not consume ConfidenceNet output on its canonical first pass. This preserves the
dependency order and prevents a confidence/geometry feedback cycle. ConfidenceNet predicts:

- metric depth-error distribution;
- temporal reprojection-error distribution;
- directional temporal covisibility;
- temporal occlusion boundaries.

The Refiner SSM consumes these signals and predicts a bounded residual in log inverse depth. Its
job is conservative correction: reduce flicker and per-frame error without inventing temporal
correspondence where none exists.

Rigid camera reprojection is valid only for static scene points. Dynamic pixels use validated
optical-flow or scene-flow correspondence when available. Otherwise they are explicitly
downweighted and receive spatial refinement only. A dynamic mask is a safety mechanism, not a
replacement for motion correspondence.

## 6. VR180 stereo rendering

The original camera is treated as the left eye unless a cyclopean calibration is declared. The
default virtual rig has parallel eye orientations and translates the right-eye origin horizontally
by baseline $B$. Each output eye is rendered from its own origin onto the canonical spherical ray
grid in `geometry.md`. Rendering returns:

- warped left and right VR180 RGB within the source-supported angular footprint;
- target-eye range and source coordinates;
- geometric coverage;
- separate unsupported-periphery and stereo-disocclusion masks;
- collision and depth-edge uncertainty;
- per-pixel and per-eye provenance.

A CUDA spherical forward splat with a nearest-range z-buffer is the baseline renderer. Production
quality should use subpixel solid-angle footprints on overlapping tangent tiles or a cubemap-like
atlas. Atlas seams must share analytic rays, preserve depth competition, and be blended before a
single resample to the half-equirectangular output. The two rear boundaries do not wrap; pole caps
are fused in direction space.

Stereo strength is controlled by effective baseline and binocular angular parallax, not raw
equirectangular pixel displacement. The exporter chooses a shot-smoothed effective baseline so
viewer-tangent angular disparity stays inside the configured headset profile. The canonical rig
has parallel eyes and zero parallax at infinity. Global texture shifts and toe-in convergence are
forbidden because their error varies with spherical direction.

## 7. Right-eye completion

The completion model receives at least:

- source video and its spherical angular-footprint mask;
- geometrically warped left and right VR180 videos;
- unsupported-periphery, stereo-disocclusion, and unreliable-warp masks;
- refined source depth plus target-eye range or angular stereo features;
- warp provenance and confidence;
- temporal correspondence features.

It may modify a narrow uncertainty band around warp and atlas boundaries, but known
high-confidence samples are preserved through loss constraints and final confidence-aware
compositing. Peripheral synthesis and right-eye disocclusion synthesis remain different provenance
classes because the former may cover most of the hemisphere for a narrow-FOV source.

Training with synchronized, calibrated real stereo pairs is supervised training. Rectilinear pairs
must be reprojected through their calibrated rays into the target spherical domain; native VR180
pairs retain their calibrated mesh or fisheye-to-sphere mapping. The real target eye is the ground
truth. Depth or range estimated on that eye is a pseudo-label, not independent ground truth.

## 8. Output contract

The production exporter must produce:

- equal-size, synchronized $180^\circ\times180^\circ$ left and right eye views;
- identical frame timestamps and color metadata;
- a declared side-by-side, top-bottom, or layered stereo layout;
- declared eye order, half-equirectangular or mesh mapping, $180^\circ$ coverage, and orientation;
- validated Spherical Video V2 VR180 metadata and/or a separately selected platform profile such as
  Apple Projected Media Profile;
- no silent frame duplication or dropping;
- a machine-readable run manifest containing model versions, source and target projection
  descriptors, per-eye ray convention, effective baseline, angular-comfort limits, packing,
  provenance fractions, and quality-gate results.

Source-supported left-eye samples should remain perceptually identical after the required spherical
resampling and chosen encoding path. Exact bitwise identity is not meaningful after a projection
change. Any generated left-eye periphery or boundary editing must be explicit in provenance and
must remain binocularly consistent with the right eye.

## 9. Failure policy

The system must degrade conservatively:

- Missing or unreliable depth: reduce local disparity toward zero and increase inpainting risk.
- Unknown or uncalibrated source projection: fail closed rather than guessing a $180^\circ$ field
  of view.
- Narrow source field of view: preserve its angular footprint and mark the remainder as unsupported
  periphery; never silently stretch it.
- Unreliable or degenerate geometry: set the affected directional reliability and temporal support
  to zero; never treat an invalid warp as zero residual.
- Dynamic motion without correspondence: use spatial refinement and retain the per-frame anchor.
- Shot boundary: reset all temporal state and disable cross-shot blending.
- Excessive binocular angular parallax: reduce the effective baseline for the shot or local region
  under a spatially and temporally smooth policy.
- Pole or atlas-seam uncertainty: fuse alternate atlas samples or increase the editable mask; do
  not wrap across the rear boundary.
- Inpainter uncertainty: prefer lower stereo strength and source-supported pixels over unconstrained
  hallucination.

## 10. Stage gates

Development proceeds only when the previous stage passes `evaluation.md`:

1. Verify depth and coordinate conventions with analytic scenes.
2. Verify temporal geometry under ground-truth correspondence and poses.
3. Verify the explicit geometry engine, including flow, static-motion separation, metric PnP,
   degeneracy rejection, window bundle adjustment, and reliability calibration.
4. Verify ConfidenceNet calibration with both teacher and frozen runtime geometry.
5. Verify Refiner do-no-harm behavior, first with teacher geometry and then with frozen runtime
   geometry artifacts.
6. Verify spherical per-eye rays, range visibility, pole behavior, and atlas seams analytically.
7. Verify VR180 stereo rendering without completion.
8. Train and verify peripheral and right-eye completion on calibrated VR180 stereo pairs.
9. Verify platform metadata, headset playback, angular comfort, and long-video consistency.
