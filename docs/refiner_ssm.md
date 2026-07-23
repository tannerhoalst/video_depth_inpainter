# Refiner SSM

The Refiner SSM converts per-frame Depth Pro estimates into a temporally stable metric-depth video.
It predicts conservative residual corrections; it does not synthesize RGB or the right eye.

All geometry follows [the geometry contract](geometry.md), and all confidence semantics follow
[ConfidenceNet](confidence.md).

## 1. Goals

The Refiner must improve temporal stability and, where supervision permits, depth accuracy while
preserving:

- metric scale;
- thin structures and depth discontinuities;
- moving-object boundaries;
- shot independence;
- high-confidence Depth Pro estimates.

The failure mode to avoid is a visually smooth but geometrically wrong depth video. Temporal
consistency is never optimized without a per-frame accuracy and anchoring constraint.

## 2. Inputs

The canonical low-resolution feature pack contains fifteen channels:

$$
X_t=\operatorname{concat}[
\ell_{\rho},z_{m},
z_{u,p},z_{u,n},
s_p,s_n,
r_p,r_n,
v_p,v_n,
c_{\mathrm{flow}},m_{\mathrm{dyn}},
Y,gY,g_{\rho}].
$$

The current baseline uses spatial factor four. Factor eight is an optimization candidate only after
thin-structure and edge-recall gates show no material regression.

Auxiliary full-resolution tensors used by losses or upsampling include:

- raw Depth Pro depth/inverse depth;
- ground-truth depth during supervised training;
- directional temporal correspondence and covisibility;
- directional geometry reliability and static/dynamic probabilities;
- bidirectional flow and flow-cycle confidence;
- metric-risk maps;
- temporal occlusion boundaries;
- general depth-edge cues;
- optional scene flow for supervised dynamic-depth correspondence.

Each $s_d$ combines rigid validity, directional covisibility, reprojection safety, geometry
reliability, and static probability as defined in `confidence.md`. The Refiner never reconstructs
these factors from an aggregate support map. Flow may align features on moving objects, but without
scene flow it does not authorize equality-style temporal depth smoothing.

## 3. Output parameterization

Predict a bounded residual in log inverse depth:

$$
\ell_{\mathrm{pro}}=\log(\rho_{\mathrm{pro}}+\varepsilon),
\qquad
\Delta\ell=\Delta_{\max}\tanh(h_\theta(X)),
$$

$$
\rho_{\mathrm{final}}=\exp(\ell_{\mathrm{pro}}+\Delta\ell),
\qquad
Z_{\mathrm{final}}=1/(\rho_{\mathrm{final}}+\varepsilon).
$$

This multiplicative parameterization preserves positivity and bounds the correction ratio. The
bound is a safety limit, not a target magnitude. Initialize the residual head near identity.

## 4. Architecture

### 4.1 Spatial encoder

A lightweight encoder processes the low-resolution feature pack without discarding validity
channels. Normalization must not mix unsupported sentinel values into supported statistics.

### 4.2 Bidirectional temporal core

For spatial token $j$, process the temporal sequence in both directions:

$$
h^\rightarrow_{t,j}=\operatorname{Mamba}_\rightarrow(z_{0:t,j}),
\qquad
h^\leftarrow_{t,j}=\operatorname{Mamba}_\leftarrow(z_{T-1:t,j}).
$$

Fuse with a learned gate conditioned on local validity and support:

$$
g_{t,j}=\sigma(W_g[h^\rightarrow,h^\leftarrow,z]),
\qquad
h_{t,j}=g_{t,j}h^\rightarrow+(1-g_{t,j})h^\leftarrow.
$$

The gate may prefer one direction at one-sided occlusions. It does not turn an invalid direction
into evidence.

### 4.3 Upsampling

Use learned convex upsampling or a similarly bounded edge-aware decoder. Guidance combines:

- full-resolution luminance features;
- refined or input inverse-depth gradients;
- temporal occlusion boundaries;
- warp validity and uncertainty.

Temporal occlusion probability alone is not a complete depth-edge guide. RGB edges are likewise
not assumed to be depth edges. The learned guide must pass no-new-edge and thin-structure tests.

## 5. Temporal state and long videos

The preferred offline execution is an exact two-pass shot scan:

1. process the forward temporal stream in chronological chunks while carrying forward state;
2. process the backward stream in reverse chunks while carrying backward state;
3. fuse direction features and decode;
4. reset both directions only at shot boundaries.

Chunking is an execution detail and must match one-shot execution within tolerance.

If the installed temporal kernel cannot expose separable full-shot states, use independent
overlapping windows:

- initialize both directional states at every window boundary;
- export center-supported frames;
- blend overlaps with deterministic raised-cosine weights;
- never feed the final state of one overlapping window into another, because overlapping frames
  would be consumed twice.

These two modes are distinct and must not be mixed. Reports identify the mode used.

## 6. Supervision and correspondence

Teacher training uses TartanAir ground-truth depth, pose, intrinsics, and temporal correspondence.
Runtime adaptation uses frozen artifacts from the production temporal geometry engine. Depth Pro
remains the input anchor in both cases.

For static geometry, correspondence comes from ground-truth reprojection. For independently moving
objects, use ground-truth scene flow when available or validated optical flow. When neither exists,
exclude those pixels from equality-style temporal losses and retain spatial/per-frame supervision.

Every temporal loss has an explicit mask and valid denominator. Occluded, out-of-frame, dynamic,
or unsupported pixels are not zero-error samples.

## 7. Losses

### 7.1 Per-frame accuracy

Use a robust log-depth or inverse-depth loss:

$$
L_{\mathrm{gt}}
=\operatorname{mean}_{m_{\mathrm{gt}}}
\psi(\log Z_{\mathrm{final}}-\log Z^*).
$$

Optionally add a scale-invariant gradient loss, but retain an absolute metric term.

### 7.2 Motion-compensated flicker

For static direction $s\to t$, apply the full temporal forward warp from `geometry.md` to the
source prediction. This backprojects the predicted source depth, applies
$T_{t\leftarrow s}$, projects, and z-buffers target-camera depth; it does not merely sample the
source inverse-depth scalar. The notation below converts inverse depth to depth before the warp and
converts valid target depth back to inverse depth afterward:

$$
e_{s\to t}(x)=
|\rho_{\mathrm{final},t}(x)-
\mathcal W_{T_{t\leftarrow s}}(\rho_{\mathrm{final},s})(x)|.
$$

The detached weight is

$$
w_{s\to t}=
m_{s\to t}\,
s_{t\to s}\,
(1-b_{\mathrm{occ}})\,
(1-m_{\mathrm{dyn,unsupported}}),
$$

where $m_{s\to t}$ is the forward-warp coverage/visibility mask and $s_{t\to s}$ is the
target-centered directional support for the source neighbor. All probabilistic factors are
detached and softly bounded in implementation. Then

$$
L_{\mathrm{flicker}}
=\frac{\sum w_{s\to t}\psi(e_{s\to t})}
{\sum w_{s\to t}+\varepsilon}.
$$

Use both directions separately. A masked minimum may summarize diagnostics but must not hide a bad
direction inside the training loss.

### 7.3 Temporal correctness

Even a static world point can change optical-axis depth between camera frames. The geometric warp
above accounts for this. For dynamic points with ground-truth scene flow—or validated image flow
plus ground-truth depths at both endpoints—supervise the predicted temporal difference against the
ground-truth temporal difference:

$$
L_{\mathrm{temp}}
=\operatorname{mean}_w
\psi\!\left(
(\rho_t-\mathcal C_{s\to t}\rho_s)
-(\rho^*_t-\mathcal C_{s\to t}\rho^*_s)
\right).
$$

Here $\mathcal C$ follows the validated dynamic correspondence. This loss discourages flattening
legitimate temporal geometry merely to reduce flicker. It is disabled on dynamic pixels when
endpoint identity or depth is unavailable.

### 7.4 Per-frame anchor

Metric risk controls how strongly the output remains near Depth Pro:

$$
w_{\mathrm{anchor}}
=\operatorname{stopgrad}\!\left(
\max(w_{\min},\exp(-e_{m,\mathrm{risk}}/\tau_m))
\right),
$$

$$
L_{\mathrm{anchor}}
=\operatorname{mean}
w_{\mathrm{anchor}}|\Delta\ell|.
$$

The floor prevents complete removal of the input prior when confidence is corrupted.

### 7.5 Drift control

Penalize low-frequency residual bias on static, high-support pixels within each shot:

$$
L_{\mathrm{drift}}
=\left|
\frac{\sum m_{\mathrm{trust}}\Delta\ell}
{\sum m_{\mathrm{trust}}+\varepsilon}
\right|.
$$

Do not penalize changes in the scene's actual depth distribution across frames.

### 7.6 Spatial regularization and edges

Apply edge-aware total variation to the residual, not directly to final depth:

$$
L_{\mathrm{smooth}}
=|\partial_x\Delta\ell|w_x+|\partial_y\Delta\ell|w_y.
$$

Weights use a learned combination of depth gradients, geometric boundaries, and luminance. Add an
edge-alignment loss that penalizes new strong output edges unsupported by input depth or geometric
evidence. Evaluate edge recall separately so suppression does not erase thin structures.

### 7.7 Total objective

$$
L=
\lambda_{\mathrm{gt}}L_{\mathrm{gt}}
+\lambda_fL_{\mathrm{flicker}}
+\lambda_tL_{\mathrm{temp}}
+\lambda_aL_{\mathrm{anchor}}
+\lambda_dL_{\mathrm{drift}}
+\lambda_sL_{\mathrm{smooth}}
+\lambda_eL_{\mathrm{edge}}.
$$

Start with the smallest set that passes the gates. Add a loss only when it addresses a measured
failure and has its own diagnostic metric.

## 8. Training curriculum

1. **Identity warmup:** residual head near zero; optimize per-frame accuracy and strong anchoring.
2. **Teacher temporal training:** add flicker and temporal-correctness losses with ground-truth
   geometry.
3. **Edge and long-shot training:** add drift and edge regularization; increase temporal span.
4. **Runtime adaptation:** mix perturbed teacher geometry and frozen production geometry-engine
   artifacts, including real rejection and degeneracy cases.
5. **Optional real-video adaptation:** use consistency and pseudo-labels only behind do-no-harm
   validation gates.

Train and evaluate only center-supported frames when using independent overlap windows. Reset state
at every overlapping-window boundary as well as synthetic and real shot boundaries. A state from
one overlap window must never seed the next window; those frames are already present in both
windows and would otherwise be consumed twice. Non-overlapping streaming is a separate,
forward-state-carry mode and is not mixed with bidirectional overlap inference.

## 9. Runtime

Runtime order per shot:

1. load focal-normalized Depth Pro predictions;
2. load the matching frozen geometry-engine and calibrated ConfidenceNet artifacts;
3. validate schema versions, intrinsics, frame identity, direction, and resolution;
4. construct the canonical fifteen-channel pack with validity-aware reductions;
5. execute full-shot two-pass or declared independent-window inference;
6. upsample the bounded residual;
7. recover metric depth and write validity/uncertainty metadata;
8. pass final depth to the stereo renderer.

The current Refiner does not claim a learned calibrated uncertainty head. Until one is trained and
calibrated, its runtime confidence is the strict conjunction of calibrated ConfidenceNet metric
safety and sharp temporal covisibility, with no training floor:

$$
c_{\mathrm{refined}}=p_{\mathrm{metric\ safe}}\,c_{\mathrm{covis,\ sharp}}.
$$

This map travels with refined depth into the stereo renderer. Low-confidence projected pixels join
the edit mask and are delegated to M2SVid; confidence is never silently replaced by an all-ones
map.

No ground-truth correspondence, pose, depth, or training-only statistic may be read at runtime.

## 10. Evaluation gates

The Refiner must simultaneously satisfy:

- improved motion-compensated temporal stability;
- non-regressed metric accuracy within the configured tolerance;
- bounded residual drift and scale breathing;
- non-regressed depth-boundary F1 and thin-structure recall;
- no increased ghosting on dynamic objects;
- high-support regions receive small average correction;
- low-support regions remain bounded by residual and anchor safeguards;
- chunk/window determinism and shot-reset correctness;
- improved downstream stereo warp quality or no regression.

An improvement in flicker alone is insufficient.

The locked comparison contains exactly four systems using identical frames, masks, camera
geometry, stereo baseline, and resolution:

1. raw Depth Pro;
2. same-pixel causal EMA;
3. symmetric geometry-aware robust filtering of physically warped neighboring depth;
4. learned Refiner SSM.

The Refiner is promoted only if it beats the best non-learned system on motion-compensated depth
stability, disparity flicker, depth-boundary F1, and warp-hole rate, while remaining within the
declared metric-accuracy regression budget.

## 11. Required tests

1. zero residual reproduces Depth Pro exactly;
2. residual bounds preserve positive finite depth;
3. unsupported temporal pixels contribute no temporal loss;
4. directional loss masks do not use bidirectional max as a substitute;
5. dynamic pixels without correspondence are excluded from rigid equality loss;
6. full-shot chunking matches one-shot execution;
7. independent overlap mode does not carry state across overlapping windows;
8. deterministic blending has positive total weight for every exported frame;
9. adversarial overconfidence cannot cause unbounded correction;
10. upsampling does not create unsupported depth edges in analytic fixtures.
