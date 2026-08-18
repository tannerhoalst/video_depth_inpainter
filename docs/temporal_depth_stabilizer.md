# Temporal depth stabilization

## 1. Purpose

Depth Pro estimates each video frame independently. The temporal-depth stage is intended to
convert those framewise metric estimates into a motion-compensated, temporally stable metric-depth
sequence:

```text
rectangular RGB + framewise metric Depth Pro
                    ↓
validated bidirectional optical flow
                    ↓
flow-aligned robust temporal estimate
                    ↓
calibration-locked raw/temporal blend
                    ↓
one stabilized metric-depth frame per input frame
```

The stage must reduce prediction flicker, scale breathing, and boiling depth boundaries without
inventing cross-surface mixtures. It does not render the right eye, synthesize RGB, construct a
navigable 3D scene, or infer unseen background depth.

The source video is processed shot by shot. No correspondence, temporal window, or cache may cross
a hard cut.

## 2. Runtime contract

Required inputs are:

- rectangular RGB frames in presentation order;
- positive optical-axis Depth Pro depth in metres at the RGB resolution;
- timestamps or frame rate;
- hard-cut boundaries;
- a frozen bidirectional optical-flow provider;
- an immutable calibrated-prior configuration.

The repaired candidate configuration is:

```text
window size:                   5 frames
minimum supporting neighbors: 2, with past and future support
maximum pair disagreement:    0.05 log inverse depth
maximum correction:           0.12 log inverse depth
boundary exclusion threshold: 0.05 log inverse depth, dilated by 1 pixel
valid depth range:             0.05 m to 500 m
flow model:                    pinned RAFT C_T_SKHT_V2
```

For each input frame, the stage emits:

- stabilized positive metric depth at the same resolution and timestamp;
- log-inverse-depth correction relative to raw Depth Pro;
- temporal-support and correction-strength maps;
- shot, flow-provider, algorithm, and configuration identities.

The runtime does not require an attention-model checkpoint.

## 3. Geometry-correct temporal association

### 3.1 Target-centered window

The default window is:

```text
[t-2, t-1] → target t ← [t+1, t+2]
```

At shot endpoints, unavailable slots are explicitly invalid. Frames are never reflected or copied
as invented evidence. Every source frame still produces exactly one output frame.

### 3.2 Validated correspondence

For every target-neighbor pair, bidirectional flow provides target-to-neighbor sampling
coordinates. A neighbor contributes only where all of the following hold:

- target and neighbor belong to the same shot;
- target-to-neighbor sampling is in bounds;
- forward/backward flow is cycle consistent;
- photometric confidence passes the locked threshold;
- the sample is not classified as occluded;
- target and sampled neighbor depth are valid.

Invalid evidence receives zero weight. Flow proposes correspondence; it does not assert that
camera-space depth must stay numerically constant when true motion changes it.

### 3.3 Conservative flow-aligned estimate

Let inverse depth be $\rho=1/Z$ and log inverse depth be $\ell=\log(\rho)$. Neighboring log-depth
maps are sampled into target coordinates using nearest-neighbor sampling and validated
target-to-neighbor flow. Nearest sampling is deliberate: bilinear interpolation of depth can mix
foreground and background surfaces.

Evidence must bracket the target in time. For each available symmetric offset $k$, one candidate
is the midpoint of the aligned past and future values:

$$
c_k(x)=\frac{1}{2}\left(
\mathcal{W}_{t\rightarrow t-k}\ell_{t-k}^{DP}(x)+
\mathcal{W}_{t\rightarrow t+k}\ell_{t+k}^{DP}(x)
\right).
$$

This interpolation preserves first-order camera-space depth change at time $t$ instead of
assuming that a tracked point has constant depth. A candidate is rejected if either side is
invalid, if the target or sampled neighbor touches a detected depth discontinuity, or if valid
candidates disagree beyond the configured log-depth threshold. The remaining candidates are
combined using their continuous correspondence confidence. A single one-sided observation can
never modify the target.

The correction relative to raw target depth is bounded. If bracketing support, consensus, or
confidence is insufficient, the estimate falls back exactly to raw Depth Pro.

### 3.4 Calibration-locked raw/temporal blend

The final stabilized log inverse depth is:

$$
\ell_t^S(x)=
\left(1-\alpha_t(x)\right)\ell_t^{DP}(x)
+\alpha_t(x)\ell_t^R(x),
$$

where $\alpha_t(x)=\alpha C_t(x)$ and $C_t(x)\in[0,1]$ combines correspondence confidence and
cross-pair consensus. Thus marginal evidence makes only a marginal correction; support is no
longer reduced to a boolean gate followed by a strong fixed blend.

The scalar $\alpha$ is selected on the calibration split only:

1. sweep the locked candidate ratios from zero to one;
2. reject candidates outside metric-depth or boundary-regression limits;
3. find the eligible candidate with the lowest motion-compensated temporal error;
4. select the smallest candidate within 1% of that best temporal score;
5. evaluate the selected ratio exactly once on validation.

The smallest-ratio plateau rule is deliberately conservative: when several candidates are nearly
tied, it retains more of Depth Pro's per-frame estimate.

Depth is reconstructed as:

$$
Z_t^S(x)=\exp\left(-\ell_t^S(x)\right),
$$

then clamped to the declared valid metric range. Invalid target pixels remain invalid rather than
borrowing unsupported depth from another frame.

## 4. Safety properties of the repaired candidate

This method satisfies the actual product need with the smallest measured system:

- it aligns surfaces before temporal aggregation;
- it requires bracketing temporal evidence and rejects contradictory pairs;
- it avoids interpolating depth across object boundaries;
- it preserves raw Depth Pro exactly without validated support;
- it scales corrections continuously with evidence confidence;
- it places a hard bound on every accepted correction;
- it has no learned residual that can reintroduce flicker;
- its behavior is deterministic, inspectable, and calibration locked;
- it uses bounded memory for videos of arbitrary duration;
- it requires no temporal-depth training checkpoint.

The pilot's learned attention residual did not beat this prior. Additional learned temporal
aggregation is therefore not part of the production path. It may be reconsidered only after a
specific downstream failure is measured and a locked candidate improves on this baseline.

## 5. Calibration and data discipline

Calibration, validation, and test sequences must be sequence disjoint. Adjacent trajectory
sections, alternate weather renders, or near-duplicate camera paths must not cross splits.

Depth Pro preprocessing must use:

- the exact pinned model identity;
- known dataset focal length when available;
- one stable focal policy per real-video shot otherwise;
- one optical-axis and metric-unit convention;
- source-frame and configuration checksums.

Flow preprocessing must store both directions, validity, confidence, and compatibility identity.
Partial or stale artifacts fail closed.

The calibrated blend ratio is a release asset. Changing the flow model, validity thresholds,
Depth Pro model, focal policy, depth range, window size, crop policy, or evaluation masks requires
recalibration.

## 6. Evaluation

The locked comparison matrix is:

1. raw Depth Pro;
2. same-pixel EMA;
3. conservative bracketing flow prior;
4. calibration-selected temporal prior.

Required depth metrics include:

- motion-compensated temporal log-inverse-depth error;
- metric log-depth error;
- metric relative error;
- boundary-gradient error;
- thin-structure recall;
- dynamic-object ghosting;
- unsupported-region coverage.

Required downstream stereo metrics include:

- right-eye disparity flicker;
- stereo warp-hole rate;
- collision and uncertainty-mask rate;
- boundary stability after rendering;
- headset comfort under the shot-stable baseline policy.

A candidate passes only when temporal improvement exceeds the locked minimum and metric and
boundary regressions remain below their limits. Aggregate temporal smoothness alone is
insufficient.

## 7. Qualification status

The retired first-generation prior selected $\alpha=0.8$ on the sequence-disjoint TartanAir
pilot. Its historical locked-validation measurements were:

| Method | Motion-compensated temporal error |
| --- | ---: |
| Raw Depth Pro | 0.108655 |
| Same-pixel EMA | 0.097840 |
| Flow-robust median | 0.080490 |
| Calibrated temporal prior | 0.080065 |

Those aggregate pilot metrics did not predict the observed full-resolution Savannah result: the
old prior introduced visible artifacts and did not produce a useful downstream stereo
improvement. That result invalidates the old deployment claim and its `0.8` blend calibration for
the repaired algorithm.

The production release therefore uses exact raw Depth Pro as a fail-safe while the repaired prior
is recalibrated. Promotion requires a new schema-compatible calibration plus locked validation,
full-resolution raw-versus-candidate diagnostics, and downstream stereo measurements of disparity
flicker, masks, boundaries, inpainting behavior, memory, and throughput. Old calibration reports
and cached stabilized frames fail closed by schema version.

## 8. Runtime and resource contract

Inference processes one target at a time and caches only the frames and local flow pairs that a
future target can still use. Memory is constant with video duration.

The implementation must:

- load each RGB/depth frame at most once per shot;
- compute each required unordered local flow pair at most once;
- evict frames and flow pairs as soon as no future target can use them;
- reset all state at hard cuts;
- execute depth and stereo geometry in FP32;
- emit deterministic results for identical inputs and configuration;
- preserve one output frame and timestamp per input frame.

The RTX 5090 release gate must measure 1080p peak memory and throughput including flow. End-to-end
conversion is measured separately because Depth Pro, stereo rendering, and M2SVid have independent
costs.

## 9. Stereo integration

The stabilized depth feeds the same-frame calibrated pinhole renderer:

```text
stabilized left-eye depth
          ↓
rectilinear left-to-right depth warp
          ↓
warped right RGB + disocclusion/uncertainty mask
          ↓
M2SVid fills only masked right-eye pixels
          ↓
trusted warped pixels copied back exactly
          ↓
[ LEFT | RIGHT ] full-SBS video
```

Temporal-depth support does not itself widen the inpainting mask. Renderer visibility,
disocclusion, collision, and narrow depth uncertainty determine the edit mask.

## 10. Required tests

1. unsupported pixels reproduce raw Depth Pro exactly;
2. identity flow with a one-frame depth outlier selects the robust temporal surface;
3. invalid and cycle-inconsistent correspondence contributes no evidence;
4. flow direction and pixel units remain correct after resize and crop;
5. target and output frame count, timestamps, and resolution match;
6. output depth is positive and finite on every valid pixel;
7. no cache or temporal evidence crosses a shot boundary;
8. complete-shot output is independent of cache eviction timing;
9. calibration selection uses no validation or test measurements;
10. the locked ratio passes metric, boundary, temporal, memory, and throughput gates;
11. stabilized depth improves downstream disparity flicker and warp-hole rate;
12. rectangular right-eye rendering and `[ LEFT | RIGHT ]` export remain unchanged.
