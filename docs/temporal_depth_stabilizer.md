# Temporal depth stabilization

## Training the RAFT-free smoother

The active research pilot learns a weight for each frame at each pixel. It takes five
shot-local RGB frames in [0, 1], their metric Depth Pro estimates, and boolean depth
validity masks. A small shared CNN sees the local color, depth, and differences from the
center frame. It adjusts the weights of the RGB-guided geometric mean described below.
Zero-initializing its final layer reproduces that baseline before the first optimizer step.
An invalid center pixel remains invalid.

With `symmetric_depth_weights: true`, the same CNN scores the measured neighbor-minus-center
log-depth differences and their sign reversal. The average of the two bounded scores sets
the weight. RGB, center depth, validity, and the actual depths being averaged are identical
in both passes. Missing measurements contribute zero to the depth-difference feature.
The checkpoint records this weighting rule for inference and resume.

From the repository root, run the two-step GPU check or the four-epoch pilot.
The single training entry point defaults to `configs/temporal_depth/rgbd_pilot.yaml`.

```bash
OMP_NUM_THREADS=2 .venv/bin/python scripts/temporal_depth/run_training.py --smoke
OMP_NUM_THREADS=2 .venv/bin/python scripts/temporal_depth/run_training.py
```

The config points to the corrected pilot manifest and the prepared TartanAir root.
Training and validation need RGB, verified raw Depth Pro artifacts, metric ground truth,
and aligned simulator cameras. Each sample contains two overlapping five-frame windows from
one shot. Only the supervision path uses camera poses and ground-truth depth, to track
visible surfaces between the two center frames. Flow caches and RAFT weights are unnecessary.

Training uses random 256 × 384 crops. The loss sums log-depth MAE, inverse-depth MAE near
ground-truth edges, and four times the error in log-depth change along visible surfaces.
After each epoch, full-frame validation compares the learned weights with raw Depth Pro,
the fixed temporal average, and the initial RGB-guided average. Selection requires a lower
temporal error than the RGB control and the previous best (absolute tolerance of 0.000001),
edge error at most that of the RGB control, and log-depth MAE within 0.01 above raw. Epoch
zero is the fallback. A separate product decision requires comparing against the published
flow-guided benchmark on the same split and inspecting stereo output on fresh footage.

`artifacts/temporal_depth/rgbd_symmetric_pilot/` holds one atomic checkpoint (`training.pt`) with
latest and selected weights, optimizer state, and epoch history. `training_report.json`
records the scores and selected epoch. The smoke check uses its own `smoke/` subdirectory.
Add `--resume` to the same command to resume from the last completed epoch. For prediction
on a five-frame window, `load_rgbd_smoother(checkpoint)` in `temporal_depth.rgbd_smoother`
loads the selected weights and returns a model callable as `model(rgb, depth_m, valid)`.
The directional pilot used `symmetric_depth_weights: false` and
`artifacts/temporal_depth/rgbd_pilot/`.

### Four-epoch symmetry experiment

The four epochs used the original seed (17), six training trajectories, 726 optimizer
steps per epoch, and the original loss and selection rules. All four epochs improved
HongKong's pooled temporal and edge errors relative to the fixed RGB-weighted average.
Epoch one had the lowest eligible temporal error. We then froze that checkpoint and
evaluated the first 128 frames each from Office P000 and OldBrickHouseDay P001, two
environments outside every pilot split. Each environment provided 124 scored center frames.
Lower values are better.

| Method | HongKong temporal | HongKong edge (1/m) | Fresh environments temporal | Fresh environments edge (1/m) |
| --- | ---: | ---: | ---: | ---: |
| Fixed RGB-weighted average | 0.055222 | 0.165531 | 0.035289 | 0.112929 |
| Original directional epoch four | 0.057149 | 0.171299 | 0.033995 | 0.107192 |
| Symmetry applied after directional training | 0.054173 | 0.162846 | 0.033563 | 0.106480 |
| Trained with symmetry, selected epoch one | 0.054130 | 0.164367 | 0.033463 | 0.108331 |

Compared with the fixed RGB-weighted average, the selected model reduced flicker error
by 7.35% on Office and 3.50% on OldBrickHouseDay. Edge error fell 7.76% on Office and
rose 0.63% on OldBrickHouseDay. The post-training symmetry experiment retained the best
pooled edge accuracy among these four methods. The measurements concern synthetic depth;
stereo output quality on ordinary video remains unmeasured in this experiment.

The following sections document the flow-guided benchmark, including the earlier geometry
pilot and the measured controls used to design the RGB-D experiment.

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

Each accepted symmetric pair contributes two distinct neighbors. For an off-center target, only
offsets with frames on both sides participate. Positive pair weights are normalized by their
actual sum, including for very weak evidence. Their absolute confidence still scales the final
blend toward raw depth.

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

The corrected-label local-only pilot reduced validation temporal error by 0.10% over the
calibrated prior at its final epoch. Local matches allowed changes to 10.2% of valid
validation pixels.

### Frame-wide correction experiment

With `frame_correction: true` and `frame_correction_start: zero`, the model can also apply one multiplicative depth scale to all
valid pixels in each input window's target image. During the pilot, that image is a 256×384 crop.
The head uses the median and mean signed log-inverse-depth correction proposed by bracketing
neighbors, mean absolute deviation from the median, and coverage. A learned signed gain and confidence scale the
median. The gain starts at zero. A zero median, fewer than 16 supported pixels, or support below
1% of valid pixels disables the shared adjustment. The established local head still requires
local evidence. The shared scale applies to the raw contribution to the blend, so a local
estimate that already incorporated the same evidence receives a proportionally smaller change.
The combined log-depth adjustment is bounded by the existing residual limit.

The fixed median comparator measures a different, fully specified rule. It keeps the calibrated
prior on supported pixels and scales raw depth elsewhere by the median prior-to-raw depth ratio
of supported pixels (computed in log depth). The model and the comparator use only inference
inputs. Promotion requires beating the best quality-eligible baseline on validation. Checkpoint
version 8 records the initialization. Version 7 uses the zero-start behavior. Versions 5 and 6
load as local-only models.

The four-epoch frame-correction pilot completed 728 optimizer updates. The table gives
relative reductions in motion-compensated temporal error against the calibrated prior on the
same 248 validation windows. Each column uses the prior evaluated at that image size.

| Method | Center crop (256×384) | Full frame (640×640) |
| --- | ---: | ---: |
| Previous local-only model | 0.10% | 0.10% |
| Frame-correction model at epoch 4 | 3.60% | 2.94% |
| Same weights with the frame head disabled | 0.11% | 0.09% |
| Fixed frame median | 11.40% | 8.31% |
| Same-pixel moving average | 14.51% | 15.17% |

The learned model stayed within the depth and boundary limits. Its validation gain fell below
the 5% checkpoint-selection requirement in every epoch, so the pilot selected the calibrated
prior. These are development-set measurements on two validation sequences. The component
comparisons and per-sequence measurements are in
`artifacts/temporal_depth/pilot_frame_correction/reports/component_validation_{crop,full}.json`.

### Median-initialized pilot

With `frame_correction_start: median`, the local head starts at zero and the frame head starts at
a multiplier of one. It uses the same signed log-depth observations and median convention as the
fixed comparator. On eligible frames the initial prediction keeps the calibrated prior at locally
supported pixels and extends the median correction to the other valid pixels, subject to the
configured residual bound. The same coverage and minimum-count requirements apply as in the
zero-start pilot. With insufficient evidence the initial prediction equals the calibrated prior.

Training can reduce the multiplier to zero or increase it to two. The confidence output is
trained separately from this multiplier. The frame and local corrections retain the existing
depth range and residual bounds. A rejected run's fallback checkpoint still returns the
calibrated prior. The two experiments use separate output directories and the same optimizer,
schedule, splits, seed and selection criteria.

The median-initialized pilot selected epoch four (728 updates). On the same 248 validation
windows, temporal error fell by the following percentages relative to the calibrated prior.

| Method | Center crop (256×384) | Full frame (640×640) |
| --- | ---: | ---: |
| Previous trained frame head | 3.60% | 2.94% |
| Median-initialized model before training | 10.79% | 8.24% |
| Median-initialized model after training | 11.48% | 8.90% |
| Fixed median rule | 11.40% | 8.31% |
| Same-pixel moving average | 14.51% | 15.17% |

The initial model exactly reproduced the fixed rule on eligible frames and retained the prior
on the others. Training reduced temporal error by 0.78% relative to its own initialization on
crops and 0.72% on full frames. The typical learned multiplier was 0.85 in both evaluations.
The two validation sequences differed in whether the trained head beat the fixed rule.
The selected checkpoint passed the metric-depth, boundary and confidence criteria. The
moving average had the lowest eligible temporal error, so the pilot rejected deployment of
the learned model. The measurements, checkpoint digests and per-sequence results are in
`artifacts/temporal_depth/pilot_median_start/reports/comparison_{crop,full}.json`.

### Static-scene correspondence experiment

The optional TartanAir training variant uses metric optical-axis depth, pinhole intrinsics,
and frame-aligned camera-to-world poses. For a source pixel, back-project using its depth,
transform by the inverse destination pose times the source pose, and project into the destination.
Subtracting the source pixel yields the target-to-neighbor displacement used by the existing
attention, prior and temporal objectives. Each direction uses its own source depth.

Projection requires positive depths, a visible destination inside the training crop, and agreement
between projected Z and all destination depths contributing to bilinear sampling. The tolerance
is 2 cm plus 1% of projected depth. Accepted correspondences receive weight one. This binary
visibility check can reject occlusions and some moving surfaces. Independently moving objects can
still violate rigid geometry, especially when their motion preserves depth.

Only training entries can carry these cameras. Validation still exercises the same RAFT-based
inputs as ordinary video inference. The experiment measures transfer from simulator-derived
training correspondences to ordinary RGB video.

The four-epoch pilot used the same six training sequences, seed, optimizer and crop schedule as
the RAFT-trained pilot. It selected epoch three (step 546 of 728). Both checkpoints were
evaluated with RAFT on 248 validation windows from two trajectories. Lower motion-compensated
temporal-gradient mean absolute error is better.

| Method | 256 × 384 center crop | 640 × 640 full frame |
| --- | ---: | ---: |
| Calibrated temporal prior | 0.051826 | 0.050609 |
| RAFT-trained model | 0.045877 | 0.046104 |
| Geometry-trained model | 0.045853 | 0.046081 |
| Exponential moving average | 0.044306 | 0.042934 |

Geometry removed the need to prepare RAFT caches for the training split. In a spot-check of
36 training pairs, median accepted coverage rose from 31.6% to 73.8%. On pixels accepted by
both methods, the median of the per-pair median displacement differences was 0.21 pixels.
The geometry-trained checkpoint reduced full-frame temporal error by 0.05% relative to
the RAFT-trained checkpoint and by 8.95% relative to the calibrated prior. One seed and two
validation trajectories provide limited evidence about differences this small. The deployment
gate retained the calibrated prior because the learned checkpoint missed the required temporal
improvement over the strongest baseline. The experiment reports are in
`artifacts/temporal_depth/pilot_static_geometry/reports/`.

### Using geometry to supervise a smoother for ordinary video

A wall 5 m in front of a camera becomes 4 m away after the camera moves 1 m straight toward
it. The temporal objective follows visible points and compares their predicted change in log
depth with their ground-truth change. This allows real depth changes while penalizing excess
frame-to-frame variation. The camera pose alone gives the relative rotation and translation.
Metric depth and camera intrinsics locate each observed surface in 3D.

The five-frame filter experiment uses simulator matches to score candidate smoothers on
732 center crops (256 × 384) from six training trajectories. At prediction time, the filters
average log depth at the same image pixel across the five frames. One family fits a single
temporal decay. The other keeps the original temporal decay and gives less weight to a
neighbor when its RGB differs from the center frame at that pixel. Both can run on video
using Depth Pro's estimates. Neither requires a camera pose or RAFT to make a prediction.

For each family, choose the lowest training temporal error among candidates whose log-depth
and spatial gradient errors each stay within 0.01 of raw Depth Pro. Freeze both choices
before evaluating the 248 full-size validation windows. Score the **same predictions** twice,
once with the historical RAFT matches and once with simulator matches on visible surfaces.
The two scorers cover different sets of pixels. Compare methods within each scorer. A third
metric measures inverse-depth error near ground-truth depth discontinuities, where stereo
disparity is especially sensitive to mixing near and far surfaces.

The two validation trajectories are HongKong P000 and P001. Lower is better in every column.

| Method | Temporal error, RAFT matches | Temporal error, simulator matches | Log-depth error | Edge inverse-depth error (1/m) |
| --- | ---: | ---: | ---: | ---: |
| Raw Depth Pro | 0.061536 | 0.072311 | 0.534724 | 0.161257 |
| Original five-frame average | 0.042934 | 0.055031 | 0.537278 | 0.168500 |
| Fitted temporal decay (2) | 0.048934 | 0.059382 | 0.534900 | 0.164360 |
| RGB-weighted average (bandwidth 0.12 on 0–1 RGB) | 0.043073 | 0.055222 | 0.535309 | 0.165531 |
| RAFT-trained neural smoother | 0.046104 | 0.061449 | 0.532449 | 0.160877 |
| Geometry-trained neural smoother | 0.046081 | 0.061421 | 0.532630 | 0.160868 |

The RGB-weighted smoother retained nearly all of the original average’s temporal benefit
and reduced its edge inverse-depth error by 1.8%. Both neural checkpoints preserved edges
better than the averages. Geometry training reduced temporal error by roughly 0.05% under
either scorer relative to RAFT training. This is a trade-off on previously used validation
footage, with no measurement of final stereo video quality.

Reproduce the comparison, including both frozen neural checkpoints, with the pilot artifacts.

```bash
OMP_NUM_THREADS=2 .venv/bin/python scripts/experiments/fit_geometry_smoother.py \
  --manifest manifests/temporal_depth/tartanairv2_pilot_geometry.json \
  --prepared-root /mnt/vrdata/depth_ground_truth/tartanairv2_prepared \
  --raft-trained-checkpoint artifacts/temporal_depth/pilot_median_start/stabilizer_best_constrained.pt \
  --geometry-trained-checkpoint artifacts/temporal_depth/pilot_static_geometry/stabilizer_best_constrained.pt \
  --device cuda --output artifacts/temporal_depth/geometry_smoother_report.json
```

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

The learned model uses encoder strides 4, 8, and 16. At stride $s$, feature $(i,j)$ is centered
on input pixel $(si,sj)$. Attention reads the vector, confidence, and validity at that pixel and
divides the displacement by $s$. Decoding interpolates between the same centers and extends the
last sample to the frame edge. Flow coordinates use at least float32 precision so subpixel
displacements survive near the edges of wide frames.

The calibrated blend ratio is a release asset. Changing the flow model, validity thresholds,
Depth Pro model, focal policy, depth range, window size, crop policy, or evaluation masks requires
recalibration.

## 6. Evaluation

The locked comparison matrix is:

1. raw Depth Pro;
2. same-pixel EMA;
3. conservative bracketing flow prior;
4. calibration-selected temporal prior;
5. fixed frame-median correction.

Required depth metrics include:

- motion-compensated temporal log-inverse-depth error;
- metric log-depth error;
- metric relative error;
- boundary-gradient error;
- thin-structure recall;
- dynamic-object ghosting;
- unsupported-region coverage.

Training, the calibration blend sweep, and checkpoint selection compute the same temporal error.
For each valid correspondence, bilinearly sample the neighbor's log inverse depth for both
prediction and ground truth, then compare the predicted change with the true change. Average the
absolute difference using correspondence confidence. Both target depths and every neighbor with
positive interpolation weight must be valid, positive, and finite. At an integer coordinate only
the sampled pixel contributes. Evaluation requires at least one adjacent pair with positive total
weight across the split.

During training, normalize each image or adjacent-window pair by its own valid pixel or
confidence mass. A pair with no support for a term contributes zero to that term. Average
pairs equally across the optimizer update, including a short final microbatch. The scale-invariant
term estimates each image's log-depth offset independently. Checkpoint evaluation pools
correspondence-weighted temporal errors across the validation split.

For same-target context consistency, the full window supplies a detached target. The model
learns to match it with one context frame dropped at pixels where both windows support a
correction. Spatial confidence supervision also requires an active correction gate. These masks
keep the fixed fallback out of the gradients and support counts for those objectives.

For encoder depth-gradient inputs and thin-boundary supervision, each spatial difference requires two valid
endpoints. The other axis can still supply evidence. The prediction, raw depth, and ground truth
use the same supported axes when selecting and scoring an edge.

Required downstream stereo metrics include:

- right-eye disparity flicker;
- stereo warp-hole rate;
- collision and uncertainty-mask rate;
- boundary stability after rendering;
- headset comfort under the shot-stable baseline policy.

A candidate passes only when temporal improvement exceeds the locked minimum and metric and
boundary regressions remain below their limits. Equal errors score zero improvement, including
a tie at zero. A regression from a perfect baseline has no defined percentage and fails the
improvement gate.

## 7. Qualification status

The original TartanAir pilot calibration and scores are retired. Its prepared ground truth used
the wrong packed-PNG channel order and applied a ray-distance conversion to native optical-axis
depth. Rebuild the labels and manifest from the raw PNGs before recalibration. Separately, the
first-generation prior introduced visible artifacts in the full-resolution Savannah evaluation.
The earlier GPU overfit check also produced different pass/fail decisions at the same seed. The
replacement uses strict deterministic operations and separately tests learning with supported
evidence and exact fallback when bracketing observations disagree. Its pass thresholds are
unchanged. Re-run calibration and checkpoint selection under the revised temporal metric.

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
