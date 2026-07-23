# ConfidenceNet

ConfidenceNet predicts calibrated evidence about metric depth and temporal reprojection. It does
not estimate camera pose, optical flow, static motion, or stereo disocclusion. Those responsibilities
belong to the [temporal geometry engine](geometry_engine.md) and stereo renderer.

All transforms, depths, projections, and masks follow [the geometry contract](geometry.md).

## 1. Dependency contract

The production dependency order is fixed:

```text
RGB + Depth Pro
      ↓
temporal geometry engine
      ↓
ConfidenceNet
      ↓
Refiner SSM
```

The geometry engine must not consume ConfidenceNet predictions on its first and canonical pass.
ConfidenceNet may consume frozen geometry-engine artifacts. This acyclic contract makes failures
auditable and permits either module to be evaluated independently.

## 2. Outputs

For center-frame pixel (x), ConfidenceNet predicts:

- $(\mu_m,v_m)$: Student-$t$ distribution over log metric-depth error;
- $(\mu_{u,p},v_{u,p})$: distribution over log reprojection error toward the previous frame;
- $(\mu_{u,n},v_{u,n})$: distribution over log reprojection error toward the next frame;
- $c_{\mathrm{covis},p}$ and $c_{\mathrm{covis},n}$: directional static-surface
  covisibility probabilities;
- $b_{\mathrm{temporal\_occ}}$: temporal visibility-boundary probability.

Previous and next reprojection distributions are separate heads. A bidirectional minimum is not a
training target because it can hide one systematically bad direction.

Covisibility heads are trained to be boundary sharp and calibrated directly. The boundary head is
an auxiliary temporal visibility signal; it is neither a generic object edge nor a stereo-hole
mask.

## 3. Input context

Offline inference uses the triplet $(t-1,t,t+1)$. The canonical inputs are:

- center log inverse depth and inverse-depth gradient;
- luminance and luminance gradient;
- directional rigid depth residual and validity;
- directional normalized appearance residual and validity;
- bidirectional flow confidence and cycle error;
- directional geometry reliability $w_{g,d}$;
- static and dynamic probabilities from the frozen geometry engine.

Every numeric residual has a separate validity channel. Invalid values use a documented finite
sentinel only for storage; validity always gates normalization, pooling, loss, and consumption.
Ground-truth depth, correspondence, and pose may create labels but never enter an inference pack.
Photometric features are recomputed after augmentation.

## 4. Label geometry

Training uses TartanAir v2 depth, intrinsics, and poses after conversion to the repository geometry
contract. Ground-truth temporal correspondence is generated independently for both directions by
backprojection, transformation, projection, and z-buffer visibility testing.

### 4.1 Metric-error target

With Depth Pro estimate $Z_{\mathrm{pro}}$ and ground truth $Z^*$, define

$$
E_m=
\left|\log(Z_{\mathrm{pro}}+\varepsilon_Z)
-\log(Z^*+\varepsilon_Z)\right|,
\qquad
y_m=\log(E_m+\varepsilon_m).
$$

Metric supervision applies wherever $Z^*$ is valid and does not require temporal visibility.

### 4.2 Directional reprojection-error targets

For neighbor $d\in\{p,n\}$, use the same ground-truth transform for both projections:

$$
p^{\mathrm{pro}}_d
=\pi_{K_d}\!\left(T_{d\leftarrow t}
Z_{\mathrm{pro}}K_t^{-1}\tilde p_t\right),
$$

$$
p^*_d
=\pi_{K_d}\!\left(T_{d\leftarrow t}
Z^*K_t^{-1}\tilde p_t\right),
\qquad
E_{u,d}=\lVert p^{\mathrm{pro}}_d-p^*_d\rVert_2,
$$

$$
y_{u,d}=\log(E_{u,d}+\varepsilon_u).
$$

A direction is supervised only when its ground-truth correspondence and both projections are
valid. Errors are clipped to a versioned finite training cap before the logarithm. Directional
labels and masks remain separate through batching and loss computation.

Rigid reprojection labels apply to static scene points. Dynamic pixels require ground-truth scene
flow to define an equivalent geometric label; otherwise their reprojection NLL and rigid
covisibility losses are masked out.

## 5. Runtime-geometry training mixture

Teacher-only geometry would create an avoidable train/runtime gap. Training therefore samples a
versioned mixture of:

1. ground-truth geometry;
2. realistically perturbed ground-truth geometry;
3. frozen artifacts from the exact production geometry-engine version.

The source identity is recorded for stratified evaluation but is not supplied as a feature. The
runtime component must include real solver failures, not only synthetic Gaussian pose noise.
Validation reports each source separately and reports the locked production mixture.

Rigid depth residuals use z-buffered forward warping. Appearance residuals use target-grid pull
sampling. Both preserve direction-specific validity. Optical-flow features may describe dynamic
correspondence, but flow alone does not make camera-axis depth equal across frames.

## 6. Distributional heads

For $y\in\{y_m,y_{u,p},y_{u,n}\}$, predict location $\mu$ and log variance $v$:

$$
\sigma=\exp\!\left(\tfrac12\operatorname{clamp}(v,v_{\min},v_{\max})\right).
$$

Ignoring prediction-independent constants, Student-(t) negative log likelihood is

$$
L_{\mathrm{NLL}}
=\tfrac12v+
\frac{\nu+1}{2}
\log\!\left(1+\frac{(y-\mu)^2}{\nu\exp(v)}\right).
$$

The median and conservative (q)-quantile in original units are

$$
e_{\mathrm{med}}=\max(\exp(\mu)-\varepsilon,0),
$$

$$
e^{(q)}_{\mathrm{risk}}
=\max\!\left(\exp(\mu+t_\nu^{-1}(q)\sigma)-\varepsilon,0\right).
$$

Variance bounds prevent collapse or unbounded uncertainty. Calibration quality, rather than small
predicted variance, is the objective.

## 7. Safe probabilities and temporal support

For runtime tolerances $\delta_u$ pixels and $\delta_m$ log-depth error:

$$
p_{\mathrm{safe},d}
=F_{t,\nu}\!\left(
\frac{\log(\delta_u+\varepsilon_u)-\mu_{u,d}}{\sigma_{u,d}}
\right),
$$

$$
p_{\mathrm{metric,safe}}
=F_{t,\nu}\!\left(
\frac{\log(\delta_m+\varepsilon_m)-\mu_m}{\sigma_m}
\right).
$$

Tolerances are versioned runtime policy, not binary label thresholds. For each direction,

$$
s_d=
v_{\mathrm{rigid},d}
\,c_{\mathrm{covis},d}
\,p_{\mathrm{safe},d}
\,w_{g,d}
\,p_{\mathrm{static},d}.
$$

All factors lie in $[0,1]$. The canonical center-frame support is

$$
\mathrm{support}=\max(s_p,s_n).
$$

The maximum means either direction may support the center prediction; it is never substituted for
$s_d$ inside a directional warp or loss. If geometry is invalid or degenerate, the engine forces
$w_{g,d}=0$, making $s_d=0$. Unsupported stored risks use a pessimistic finite value and are
never interpreted as low error.

Dynamic flow confidence is exported separately. Without scene flow, it must not enter rigid-depth
support or equality-style depth losses.

## 8. Objective

Directional covisibility uses class-balanced BCE or focal loss, with additional weight near
ground-truth visibility boundaries. The auxiliary boundary head uses a boundary-aware binary loss.
The complete objective is

$$
L_{\mathrm{conf}}
=\lambda_mL_{m,\mathrm{NLL}}
+\lambda_u(L_{u,p,\mathrm{NLL}}+L_{u,n,\mathrm{NLL}})
+\lambda_c(L_{c,p}+L_{c,n})
+\lambda_bL_b
+\lambda_sL_{\mathrm{smooth}}
+\lambda_\sigma L_\sigma.
$$

Every term uses its own valid-pixel numerator and denominator. An empty mask skips the term and
increments a logged counter. Smoothness is weak and masked so the network cannot solve the task by
copying RGB edges.

## 9. Refiner input contract

At Refiner resolution, the canonical pack has fifteen channels:

1. standardized log inverse depth;
2. standardized metric-risk quantile;
3. previous-direction standardized reprojection-risk quantile;
4. next-direction standardized reprojection-risk quantile;
5. previous-direction support (s_p);
6. next-direction support (s_n);
7. previous-direction rigid depth residual;
8. next-direction rigid depth residual;
9. previous-direction rigid validity;
10. next-direction rigid validity;
11. bidirectional flow confidence;
12. dynamic probability;
13. luminance;
14. luminance-gradient magnitude;
15. inverse-depth-gradient magnitude.

Residuals and risk use masked, validity-aware pooling. Probabilities use area pooling unless a
consumer explicitly requires conservative reduction. Binary validity uses max pooling. Intrinsics
are scaled whenever geometry is recomputed at reduced resolution; precomputed full-resolution
warps are not silently reinterpreted at another resolution.

Full-resolution auxiliaries include directional correspondence, directional covisibility,
temporal boundaries, static/dynamic probabilities, geometry reliability, and general depth edges.

## 10. Calibration

Fit distributional location/scale calibration and covisibility probability calibration on the
dedicated calibration split. Lock artifacts before Refiner training. All robust scales and feature
statistics are computed once from the training split and never per inference clip.

Required reports include:

- NLL and calibrated empirical coverage for all three distributions;
- directional `p_safe` Brier score and reliability at production tolerances;
- metric and directional reprojection sparsification/AUSE;
- directional covisibility precision, recall, F1, and boundary F1;
- support coverage and error on accepted pixels;
- slices by geometry source, solver reliability, motion, texture, and depth range.

## 11. Artifact contract

Per-frame artifacts include:

- metric mean, log variance, median, risk quantile, and safe probability;
- previous and next reprojection mean, log variance, median, risk quantile, and safe probability;
- calibrated directional covisibility;
- temporal visibility boundary;
- directional support (s_p,s_n) and aggregate support;
- the exact geometry artifact identifiers used to construct features.

Metadata records units, direction semantics, resolution, risk quantile, tolerances, calibration
version, training statistics, geometry-engine version, intrinsics version, checkpoint hash, and
schema version.

## 12. Required tests

1. previous and next labels cannot be swapped by filename or tensor order;
2. one invalid direction cannot affect the other direction's loss or support;
3. unsupported residuals remain pessimistic after downsampling;
4. no ground-truth field can enter an inference feature pack;
5. calibration preserves finite bounded variance and improves or preserves held-out calibration;
6. a zero geometry-reliability value produces exactly zero directional support;
7. degenerate or corrupted runtime geometry reduces support rather than producing false certainty;
8. dynamic flow without scene flow never enables rigid-depth equality support;
9. high-risk corruption cannot cause unbounded Refiner correction;
10. temporal confidence is never consumed as a stereo-disocclusion mask.
