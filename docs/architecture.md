# System architecture

## 1. Objective

For a monocular input video \(V=\{I_t\}_{t=0}^{T-1}\), produce a stereoscopic sequence

\[
V_{\mathrm{stereo}}=\{(I^L_t,I^R_t)\}_{t=0}^{T-1}
\]

where the original video is the left eye and the right eye is a temporally coherent virtual view.
The system must preserve source identity, produce plausible disocclusions, and satisfy explicit
stereo-comfort bounds.

## 2. End-to-end pipeline

```text
input video
    │
    ├── decode, orient, color-normalize, detect shots and focal changes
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
                                  stereo renderer
                         warped right + visibility/provenance
                                           │
                                           ▼
                              stereo video inpainter
                         completed and refined right eye
                                           │
                                           ▼
                           disparity safety + stereo export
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

Inputs should be undistorted before pinhole warping. If distortion is intentionally retained, all
projection functions must use the same calibrated distortion model; mixing distorted RGB with
pinhole geometry is invalid.

## 4. Depth initialization

Depth Pro supplies per-frame metric depth and, when metadata is absent, a focal estimate. Internally
the pipeline stores positive optical-axis depth \(Z_t\) and inverse depth \(\rho_t=1/Z_t\).

When a trusted focal length \(f_t\) is known, pass it to Depth Pro. When it is unknown, use the
model estimate and smooth it within a shot. For Depth Pro canonical inverse depth \(C_t\), metric
depth obeys

\[
Z_t=\frac{f_t}{W C_t}.
\]

Therefore changing the adopted focal from \(f_{\mathrm{pred},t}\) to \(f_{\mathrm{adopted},t}\)
requires

\[
Z_{\mathrm{adopted},t}
=Z_{\mathrm{pred},t}
\frac{f_{\mathrm{adopted},t}}{f_{\mathrm{pred},t}}.
\]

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

## 6. Stereo rendering

The original frame is treated as the left camera. The default virtual rig is rectified, with the
right camera translated horizontally by baseline \(B\). Rendering uses the full equations in
`geometry.md` and returns:

- warped right RGB;
- target-view depth and source coordinates;
- geometric coverage;
- disocclusion mask;
- collision and depth-edge uncertainty;
- per-pixel provenance.

A CUDA forward splat with a nearest-depth z-buffer is the baseline renderer. Production quality
should use subpixel footprint splatting or a differentiable soft rasterizer during training to
reduce cracks without allowing background color to bleed across foreground boundaries.

Stereo strength is controlled by effective disparity, not merely by a nominal interpupillary
distance. Let raw disparity be

\[
d_t(x)=\frac{f_{x,t}B}{Z_t(x)}.
\]

The exporter chooses an effective baseline and optional convergence shift so that disparity
percentiles stay within the configured display and comfort envelope. This permits deterministic
content-dependent reduction in stereo strength, never an unconstrained increase.

## 7. Right-eye completion

The inpainter receives at least:

- original left video;
- geometrically warped right video;
- stereo disocclusion and unreliable-warp masks;
- refined depth or disparity;
- warp provenance and confidence;
- temporal correspondence features.

It may modify a narrow uncertainty band around warp boundaries, but known high-confidence warped
pixels are preserved through loss constraints and final confidence-aware compositing. The model is
not asked to regenerate the whole frame without evidence.

Training with synchronized, rectified, real stereo pairs is supervised training. The real target
eye is the ground truth. Depth estimated on that eye is a pseudo-label, not independent ground
truth.

## 8. Output contract

The final exporter must produce:

- equal-size, synchronized left and right streams;
- identical frame timestamps and color metadata;
- side-by-side, over-under, or two-track stereo layout;
- declared eye order and projection metadata;
- no silent frame duplication or dropping;
- a machine-readable run manifest containing model versions, intrinsics, effective baseline,
  convergence shift, disparity limits, and quality-gate results.

The left eye should remain bitwise or perceptually identical to the decoded source after the chosen
encoding path. Any left-eye processing must be explicit and symmetric where required for color
matching.

## 9. Failure policy

The system must degrade conservatively:

- Missing or unreliable depth: reduce local disparity toward zero and increase inpainting risk.
- Unreliable or degenerate geometry: set the affected directional reliability and temporal support
  to zero; never treat an invalid warp as zero residual.
- Dynamic motion without correspondence: use spatial refinement and retain the per-frame anchor.
- Shot boundary: reset all temporal state and disable cross-shot blending.
- Excessive predicted disparity: reduce the effective baseline for the shot or local region under
  a spatially smooth policy.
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
6. Verify stereo rendering without inpainting.
7. Train and verify right-eye completion on real stereo pairs.
8. Verify complete VR comfort and long-video consistency.
