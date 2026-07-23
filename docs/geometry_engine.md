# Temporal geometry engine

The temporal geometry engine estimates camera motion and pixel correspondence for depth refinement.
It replaces the learned PoseSSM with an explicit, auditable pipeline:

```text
bidirectional optical flow
→ correspondence validation
→ metric 3D-to-2D matches from Depth Pro
→ robust PnP
→ SE(3) refinement
→ shot-level pose-graph refinement
→ solver-derived geometry reliability
```

The engine is deterministic for fixed model weights, inputs, and solver settings. It has no
trainable pose network and no dependency on ConfidenceNet, which removes the previous
pose-confidence cycle.

All coordinate frames, depth units, transforms, and warp semantics follow
[the geometry contract](geometry.md).

## 1. Responsibilities

For every adjacent pair $(s,t)$, the engine produces:

- relative camera transform $T_{t\leftarrow s}\in SE(3)$ plus explicit validity/status;
- forward and backward dense optical flow;
- flow validity and confidence;
- static-background probability and dynamic probability;
- PnP inlier mask and reprojection residual;
- geometry reliability $w_{g,s\to t}\in[0,1]$;
- rigid depth warp, residual, coverage, and visibility;
- diagnostics sufficient to explain rejection or degradation.

The transform describes global camera motion. Optical flow describes total image motion, including
independently moving objects. Downstream modules use the two sources according to their validity;
neither is treated as a substitute for the other.

The geometry engine is used to align temporal evidence for depth refinement. It is not used to
define the per-frame left-to-right stereo transform, and the product pipeline does not reproject
neighboring RGB into the right eye.

A valid global trajectory does not make every pixel safe for temporal depth constraints. Dynamic
regions require validated correspondence and otherwise remain unsupported.

## 2. Inputs

Required per shot:

- RGB frames $I_t$ with timestamps;
- Depth Pro optical-axis depth $Z_t$ in metres;
- adopted per-frame intrinsics $K_t$, after the focal policy in `architecture.md`;
- depth validity;
- shot boundaries.

Optional inputs:

- lens distortion, if frames have not already been undistorted;
- trusted external camera poses;
- semantic masks for sky, mirrors, screens, or other unreliable geometry;
- a foundation-geometry proposal used only as a separately evaluated backend.

ConfidenceNet predictions are deliberately not inputs to the canonical first pass.

## 3. Correspondence backend

### 3.1 Canonical baseline

Use a frozen bidirectional dense optical-flow model. The initial production candidate is
[SEA-RAFT](https://github.com/princeton-vl/SEA-RAFT), which exposes flow and uncertainty and uses a
permissive BSD-3-Clause code license. The integration is behind a `CorrespondenceProvider`
interface so the backend can be replaced without changing geometry or artifact semantics.

[Torchvision RAFT-Large](https://docs.pytorch.org/vision/stable/auto_examples/others/plot_optical_flow.html)
is the dependency-minimal reference backend and analytic-test fixture. A backend switch is
explicit in configuration; never silently substitute weights or preprocessing.

The provider contract is:

```text
estimate(I_s, I_t)
→ flow_s_to_t [H,W,2] in source-resolution pixels
→ confidence_s_to_t [H,W] in [0,1]
→ model_valid_s_to_t [H,W] bool
```

Any resize or padding used by the flow network is inverted exactly. Flow vectors are scaled back to
the original image axes. RGB normalization, padding, checkpoint hash, and model version are stored
in metadata.

### 3.2 Bidirectional validation

For source pixel $p$, define

$$
p'=p+F_{s\to t}(p),
$$

$$
e_{\mathrm{fb}}(p)=
\left\|F_{s\to t}(p)+F_{t\to s}(p')\right\|_2.
$$

Backward flow is bilinearly sampled at $p'$. Correspondence validity requires:

- both model-valid flags;
- finite flow;
- $p'$ inside strict target sampling bounds;
- backward sample inside bounds;
- forward/backward error below
  $\tau_{\mathrm{fb,abs}}+\tau_{\mathrm{fb,rel}}\lVert F_{s\to t}\rVert_2$.

Canonical flow confidence combines model confidence and cycle consistency:

$$
c_F(p)=c_{\mathrm{model}}(p)
\exp\!\left(-e_{\mathrm{fb}}(p)/\tau_{\mathrm{fb}}\right)
\mathbf 1[\mathrm{valid}_{\mathrm{fb}}].
$$

Thresholds scale with resolution and are locked on validation data.

### 3.3 Optional long tracks

Long tracks can improve pose-graph constraints and dynamic segmentation. They are optional because
many current point trackers have licensing or deployment constraints. If enabled, they implement a
separate `TrackProvider`; adjacent dense flow remains the canonical per-pixel artifact.

## 4. Metric PnP correspondences

For every valid source pixel:

$$
X_s(p)=Z_s(p)K_s^{-1}\tilde p,
\qquad
p_t^{\mathrm{obs}}=p+F_{s\to t}(p).
$$

This creates metric 3D-to-2D correspondences $(X_s,p_t^{\mathrm{obs}})$. Because $X_s$ is in
metres, PnP translation is metric; there is no free monocular translation-scale variable.

Candidate selection requires:

- valid, finite Depth Pro depth inside configured near/far limits;
- valid bidirectional flow;
- minimum flow confidence;
- exclusion of a narrow input-depth discontinuity band;
- optional exclusion of sky, reflections, and display surfaces;
- spatial and depth-distribution coverage.

Do not select only the highest-confidence cluster. Use stratified sampling over a fixed image grid
and inverse-depth quantiles so the solve covers the frame and multiple depths. Cap the point count
for predictable runtime while retaining all points for final diagnostics.

## 5. Robust pose estimation

### 5.1 Initialization

Use calibrated PnP inside RANSAC. EPnP is the default minimal/nonminimal solver; a more stable
implementation may use SQPnP when available. Sampling probabilities are proportional to flow
confidence but retain a nonzero floor across occupied spatial cells.

The reprojection residual is

$$
r_i(R,t)=
\pi_{K_t}(RX_{s,i}+t)-p^{\mathrm{obs}}_{t,i}.
$$

RANSAC thresholds are specified in target-resolution pixels. Reject hypotheses with negative-depth
violations, insufficient inliers, poor spatial coverage, or physically implausible motion for the
timestamp interval.

### 5.2 One transform from both directions

Run PnP candidates from $s\to t$ using $Z_s$ and from $t\to s$ using $Z_t$. Invert the
backward candidates into the $T_{t\leftarrow s}$ convention, reject invalid candidates, and score
the remainder on both directional correspondence sets. This yields one physical pair transform,
not two unrelated directional poses.

Starting from the best joint candidate, refine a single $T=T_{t\leftarrow s}$ with the symmetric
objective

$$
E(T)=
\sum_{i\in s} \alpha_i\rho(\lVert\pi(K_tTX_{s,i})-p^{\mathrm{obs}}_{t,i}\rVert/\sigma_i)
+
\sum_{j\in t} \beta_j\rho(\lVert\pi(K_sT^{-1}X_{t,j})-p^{\mathrm{obs}}_{s,j}\rVert/\sigma_j).
$$

Source-depth errors differ by direction, so pixel reliability and validity remain directional even
though the camera transform is shared. Emit an inverse-consistency diagnostic comparing the two
independent initializers before joint refinement.

### 5.3 Robust SE(3) refinement

Refine the accepted joint hypothesis directly on $SE(3)$. For one directional term:

$$
\xi^*=\arg\min_{\xi\in\mathfrak{se}(3)}
\sum_i c_{F,i}\,w_i
\rho\!\left(\left\|r_i(\exp(\xi)T)\right\|_2/\sigma_r\right).
$$

Use Levenberg-Marquardt or Gauss-Newton with Huber loss for early iterations and Tukey or another
redescending loss for the final static-background fit. Update robust scale from the median absolute
deviation with finite lower and upper bounds.

At each IRLS iteration:

1. project all candidate 3D points;
2. apply positive-depth and in-bounds validity;
3. compute robust residual scale;
4. update weights from residual and flow confidence;
5. solve a damped six-dimensional normal equation;
6. apply an $SE(3)$ box-plus update;
7. stop on declared parameter and objective tolerances.

Translation is never independently rescaled after this solve. A post-hoc scale search against depth
flicker is forbidden because it can prefer artificially small motion.

### 5.4 Static and dynamic probabilities

After convergence, use robust residual normalized by expected flow uncertainty:

$$
z_i=\frac{\lVert r_i\rVert_2}
{\sigma_{F,i}+\sigma_{\mathrm{model}}+\varepsilon},
$$

$$
q_{\mathrm{static},i}=\exp(-\tfrac12z_i^2).
$$

This is an uncalibrated motion-consistency score, not yet a probability. Calibrate it on held-out
static/dynamic motion labels to obtain $p_{\mathrm{static}}$, then set
$p_{\mathrm{dyn}}=1-p_{\mathrm{static}}$. If such labels are unavailable, retain the name
`static_score` and do not claim probabilistic calibration. This is motion segmentation, not
semantic object segmentation. Propagate dynamic regions only with an edge-aware method that does
not cross depth discontinuities.

Re-estimate pose once using the static weights. Do not iterate pose and segmentation without a hard
bound on iteration count; two robust passes are the canonical baseline.

## 6. Degeneracy detection

Every solve emits a `GeometryDiagnostics` record containing:

- candidate and inlier counts;
- weighted inlier fraction;
- median, P90, and maximum reprojection residual;
- occupied grid-cell fraction;
- inverse-depth range and depth quantile coverage;
- median flow and rotation-compensated parallax;
- positive-depth fraction;
- normal-matrix eigenvalues and condition number;
- RANSAC iteration count and termination reason;
- refined objective reduction;
- timestamp interval.

Hard rejection conditions include:

- too few or too concentrated inliers;
- nonfinite transform or residuals;
- excessive cheirality failure;
- ill-conditioned translation block;
- implausible motion given the time interval;
- hard shot boundary.

The pair status is one of `accepted`, `rotation_only`, `rejected_degenerate`, `rejected_motion`,
`rejected_correspondence`, or `shot_boundary`. A rejected record may store identity as a numeric
placeholder only when `transform_valid=false` and all geometry reliability is exactly zero. No
consumer may infer validity from transform values.

Pure rotation and very distant scenes can support rotation while leaving translation weak. Preserve
the rotation estimate, set translation reliability low, and prevent translation-dependent temporal
losses from receiving full weight.

## 7. Geometry reliability

Geometry reliability is derived from solver evidence rather than predicted by another neural
network. It has two distinct levels.

Pair reliability is

$$
q_{g,s\to t}=g_{\mathrm{pair}}(\phi_{\mathrm{pair}})\in[0,1],
$$

where $\phi_{\mathrm{pair}}$ contains log residual quantiles, inlier fraction, coverage, parallax,
normal-matrix spectrum, cheirality, bidirectional-initializer disagreement, and flow-cycle
statistics. Rejected pairs have $q_g=0$ by construction.

Pixel reliability is

$$
w_{g,s\to t}(x)=
q_{g,s\to t}\,
g_{\mathrm{pixel}}(\phi_x)\in[0,1].
$$

Local features include cycle error, correspondence validity, reprojection residual, point depth,
and pose-induced projection uncertainty. Estimate the pose covariance from the final robust normal
system only when it is well-conditioned. Propagate it through the projection Jacobian:

$$
\Sigma_{u,x}=J_{\pi,x}\Sigma_\xi J_{\pi,x}^{\top},
\qquad
\sigma_{u,x}=\sqrt{\operatorname{tr}(\Sigma_{u,x})}.
$$

An invalid covariance or projection forces local reliability to zero; it is not replaced by a
large finite confidence. Depth-error risk and static probability remain separate downstream
factors, so `geometry_reliability` does not silently absorb their semantics.

The baseline calibrators are monotonic hand-specified mappings with hard zero on rejected solves.
Production may fit logistic regression or isotonic calibration on held-out ground-truth geometry.
These calibrators are small, versioned, auditable, and cannot change the transform.

Pair calibration targets a declared event such as

$$
E_{g,\mathrm{pair}}=
\mathbf 1\!\left[
\operatorname{median}_{x\in\mathcal S}
\left\|\pi(\hat T X_x)-\pi(T^*X_x)\right\|_2<\delta_{g,\mathrm{pair}}
\right].
$$

Pixel calibration targets the analogous per-pixel reprojection event. Report Brier score,
reliability diagrams, and accepted-pair/pixel coverage for both levels. Never infer reliability
from temporal depth agreement alone, because a zero-motion failure can appear artificially stable.

## 8. Shot-level refinement

Independent pairwise solves can jitter. Refine accepted poses within each shot using motion-only
sliding-window bundle adjustment as the canonical implementation:

- variables: camera poses, with source 3D points held fixed for each observation edge;
- residuals: directional 3D-to-2D reprojection from adjacent and longer-baseline validated tracks;
- robust weights: flow confidence, static probability, geometry reliability, and reprojection
  covariance;
- gauge: first camera fixed;
- metric scale: inherited from Depth Pro 3D points.

Optimize reprojection residuals, not an arbitrary pose-smoothness loss. A weak motion prior may
regularize truly degenerate windows, but it must not smooth across abrupt real camera motion.

For very long shots, use overlapping keyframe windows and reconcile them through shared nodes.
Loop closure is optional for depth stabilization but useful for long revisited trajectories. If a
pair is rejected, local temporal support stays zero even when the trajectory is bridged by a valid
longer-baseline constraint.

## 9. Rigid and flow warp products

For each direction, schema v2 exports a `DirectionalGeometry` record containing:

- `observed_flow`: dense source-to-target correspondence;
- `valid`, `flow_confidence`, and `flow_fb_error`;
- `static_probability` and `dynamic_probability`;
- `pixel_reliability`;
- `rigid_inlier` and `rigid_reprojection_error`.

`PairGeometry` stores `source_to_target` and `target_to_source` records around one shared
`transform_target_from_source`, transform validity, enumerated status, pair reliability, and solver
diagnostics. Rigid inverse-depth warp residuals used by ConfidenceNet and Refiner are computed with
the same accepted transform and the physical warp in `refiner_ssm.geometry`; they are not confused
with pixel-space PnP reprojection error.

Rigid depth warping uses the accepted transform and z-buffer contract in `geometry.md`. Flow warping
uses target-grid sampling and its own validity. Their masks are never interchangeable. The stored
transform is the refined shot-trajectory transform; the raw pairwise transform remains in
diagnostics for evaluation and reproducibility.

## 10. Trusted external poses

The engine accepts calibrated external poses through the same artifact contract. External pose is
not automatically trusted: compute flow/PnP residual diagnostics and attach reliability. Do not
rescale a metric external trajectory unless an explicit calibration procedure proves a unit error.

Ground-truth poses are teacher-only and identified as `teacher` in manifests.

## 11. Foundation-geometry backend

[VGGT-Ω](https://github.com/facebookresearch/vggt-omega), MegaSaM, or another joint video-geometry
model may implement an optional `GeometryProposalProvider`. Its cameras can initialize or benchmark
the explicit solver, but it does not change downstream artifacts.

Requirements:

- pin checkpoint and license-compatible weights;
- convert camera conventions explicitly;
- align any nonmetric scale to Depth Pro using validated 3D-to-2D correspondences;
- process long shots with deterministic overlap and trajectory reconciliation;
- benchmark dynamic scenes, weak parallax, focal changes, runtime, and memory;
- retain the explicit PnP baseline as the correctness oracle and fallback.

The production backend is selected by held-out gates, not by model novelty.

## 12. Public implementation contract

The Python boundary uses typed immutable records rather than unstructured dictionaries:

```text
CorrespondenceProvider.estimate(source_rgb, target_rgb) -> FlowResult
PairGeometryEstimator.estimate_from_flows(...) -> PairGeometry
TemporalGeometryEngine.estimate_shot(...) -> ShotGeometry
GeometryArtifactStore.write_pair/read_pair(...) -> versioned immutable artifacts
```

Tensor conventions are fixed:

- images: `[3,H,W]`, float32 model range declared by the provider;
- depth: `[H,W]`, float32 optical-axis metres;
- flow: `[H,W,2]`, float32 source-resolution pixels in `(du,dv)` order;
- scalar maps: `[H,W]`, float32; masks: `[H,W]`, bool;
- intrinsics and transforms: float64 in solvers and serialization, with transforms `[4,4]`;
- map generation/refinement: CUDA where beneficial; small RANSAC and (6\times6) solves may run on
  CPU only when transfer overhead is measured to be negligible.

Artifact writes are atomic and resumable. Cache identity includes frame checksum, adopted
intrinsics, Depth Pro version, correspondence weights/preprocessing, solver configuration,
calibrator version, and schema version. A cache mismatch is an error, not a warning.

Configuration must validate near/far depth, RANSAC pixels, minimum counts/coverage, robust-loss
scales, motion bounds per second, calibration artifact, batch size, precision, deterministic mode,
and failure policy. Thresholds are expressed in physical or native-resolution units and are not
silently copied across resolutions.

## 13. Module layout to implement

```text
src/geometry_engine/
├── config.py                  typed configuration and validation
├── correspondence.py          provider protocol and flow preprocessing
├── flow_consistency.py        bidirectional validation and confidence
├── sampling.py                spatial/depth-stratified candidates
├── pnp.py                     RANSAC initialization
├── se3_refine.py              robust differentiable/analytic refinement
├── motion_segmentation.py     static/dynamic probability
├── reliability.py             diagnostics and calibration
├── pose_graph.py              shot-level refinement
├── warps.py                   rigid and flow artifact construction
├── artifacts.py               versioned schema and IO
└── pipeline.py                shot orchestration

scripts/geometry_engine/
├── precompute_geometry.py
├── calibrate_reliability.py
└── eval_geometry.py

configs/geometry_engine/
├── precompute.yaml
├── calibrate.yaml
└── eval.yaml
```

Core geometry math belongs in shared tested utilities rather than scripts.

## 14. Required tests

1. identity flow and constant depth recover identity pose;
2. analytic translation and rotation recover the known $SE(3)$;
3. metric depth produces metric translation;
4. forward/backward consistency rejects injected correspondence outliers;
5. RANSAC recovers pose with a declared outlier fraction;
6. dynamic foreground outliers do not pull the static-camera solution;
7. pure rotation is detected as translation-degenerate;
8. spatially concentrated matches reduce reliability;
9. post-refinement objective does not increase;
10. pair composition and pose-graph gauge follow the transform contract;
11. rejected geometry forces $w_g=0$ and zero temporal support;
12. teacher, external, explicit-solver, and foundation backends serialize the same schema;
13. no geometry stage reads ConfidenceNet predictions in the canonical first pass;
14. no translation-scale search is performed after metric PnP.

15. forward and backward initialization produce one inverse-consistent shared transform;
16. rejected placeholder transforms can never create a valid warp or nonzero support;
17. cache identity changes when any geometry-defining input or configuration changes.

## 15. Evaluation gates

The engine must pass:

- rotation geodesic error;
- translation direction and metric magnitude error;
- relative pose and shot-trajectory error;
- reprojection error on static ground-truth points;
- flow endpoint and forward/backward consistency error;
- static/dynamic motion-segmentation precision and recall;
- reliability calibration and accepted-frame coverage;
- robustness to dynamic foregrounds, blur, compression, zoom, weak parallax, and cuts;
- downstream ConfidenceNet calibration and Refiner non-regression;
- throughput and memory targets on the RTX 5090.

Teacher geometry, explicit-solver geometry, external geometry, and foundation-model geometry are
reported as separate experimental conditions.
