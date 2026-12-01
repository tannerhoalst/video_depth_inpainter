# Evaluation and release gates

Evaluation is hierarchical. A downstream visual score cannot excuse a broken geometry convention,
and lower temporal flicker cannot excuse worse metric depth or stereo discomfort.

## 1. Dataset policy

Maintain disjoint train, calibration, validation, and test sets. Split by environment or source
video, not by neighboring clips from the same sequence.

- **Training:** optimization only.
- **Calibration:** uncertainty, probability, and runtime threshold fitting.
- **Validation:** architecture and hyperparameter selection.
- **Test:** final locked evaluation.

Use synthetic data for exact geometry, real monocular video for domain robustness, and real
calibrated stereo video for right-eye quality. Report each domain separately.

Right-eye evaluation requires synchronized calibrated rectangular stereo targets. Include static,
dynamic, low-motion, thin-structure, reflective, transparent, and one-sided-visibility subsets.

## 2. Geometry tests

The analytic suite in `geometry.md` is a hard gate. Additionally measure:

- temporal and stereo reprojection error;
- z-buffer visibility precision/recall;
- disocclusion-mask precision/recall against real stereo;
- hole area and crack rate;
- signed horizontal disparity error;
- vertical disparity error for the rectified rig.

No learned component is evaluated until coordinate-frame, depth-unit, and visibility tests pass.

## 3. Depth quality

Report at least:

- absolute relative error;
- RMSE and log RMSE;
- threshold accuracy;
- scale drift within a shot;
- depth-boundary precision, recall, and F1;
- thin-structure recall;
- error by depth range and motion class.

Compare raw Depth Pro and refined depth on identical valid masks.

## 4. Temporal depth quality

Use motion-compensated metrics with ground-truth correspondence where available and validated flow
otherwise:

- inverse-depth temporal error;
- temporal gradient error;
- edge boiling;
- low-frequency scale breathing;
- long-shot drift;
- dynamic-object ghosting;
- shot-reset behavior.

Report static background, dynamic foreground, occlusion boundary, and unsupported regions
separately. A raw same-pixel frame difference is not a motion-compensated flicker metric.

## 5. Temporal correspondence quality

Report:

- optical-flow EPE and outlier rate where ground truth exists;
- forward/backward cycle-consistency error and accepted-match coverage;
- directional occlusion precision, recall, and boundary F1;
- confidence Brier score, reliability curves, accepted coverage, and empirical failure rate;
- flow direction and resize-scaling correctness;
- direct versus composed longer-offset correspondence;
- rejection recall on cuts, corrupt pairs, and out-of-bounds motion;
- downstream temporal-depth error conditioned on accepted correspondence.

Include static, dynamic, small-motion, large-motion, blur, compression, illumination change,
repeated texture, image-boundary, and shot-boundary subsets. Report ground-truth and frozen runtime
providers separately.

## 6. Stabilizer confidence quality

Report:

- correction-benefit Brier score and reliability;
- expected calibration error;
- sparsification error/AUSE;
- accepted correction coverage;
- correction magnitude by confidence bin;
- failure-region rejection precision and recall;
- calibration slices by motion, boundary, occlusion, depth range, and dataset.

A model that predicts uniformly low confidence can appear safe but is not useful. Always report
coverage alongside risk on accepted pixels. Confidence is calibrated on a dedicated split after
model selection and before final validation. The confidence fit records the checkpoint and manifest
digests. Promotion applies its frozen temperature and bias to validation observations from the same
checkpoint and manifest. The promotion report gives validation ECE and Brier score. The fit
artifact gives the corresponding in-sample scores. Each split uses a reproducible uniform sample
of up to 262,144 valid pixels across all its frames.

## 7. Stereo warp and mask quality

Before M2SVid, evaluate the same-frame right-eye render:

- disocclusion-mask precision and recall against calibrated target-eye visibility;
- hole fraction and boundary crack rate;
- target-depth and signed disparity error;
- foreground leakage, double edges, and wrong-surface z-buffer errors;
- precision and coverage of occluder attribution for disocclusion depth bounds;
- depth-bound violation rate against calibrated target-right depth;
- edit-mask area by disocclusion, confidence, collision, and edge reason;
- source-supported RGB error;
- runtime and peak memory.

The mask should cover genuine holes and unreliable boundaries without unnecessarily hiding
source-supported texture from M2SVid conditioning.

## 8. Right-eye image quality

Against real calibrated rectangular stereo targets, report:

- PSNR, SSIM, and perceptual distance;
- hole-region reconstruction;
- boundary-seam error;
- source-supported-region quality and change relative to the warp;
- temporal perceptual consistency;
- generated depth-order violation rate where an occluder bound is valid;
- identity consistency for people and salient objects;
- text and repeated-pattern failure rates.

Separate geometric holes, uncertainty bands, and source-supported pixels.

## 9. Stereo geometry and comfort

Measure on the final encoded rectangular side-by-side output after separating the two eye images:

- signed horizontal and absolute vertical disparity;
- binocular angular parallax percentiles by depth and image region;
- angular disparity velocity and acceleration through time;
- violations at image and packed-eye boundaries;
- depth-order reversals;
- left/right luminance and color mismatch;
- effective baseline stability and zero-parallax-at-infinity error;
- per-eye dimensions, orientation, and agreement with side-by-side metadata.

Raw disparity alone is not a universal comfort metric. The release report records both rectangular
disparity and binocular angular parallax under the declared display/viewing profile.

## 10. Human evaluation

Run blinded pairwise comparisons on representative shots. Ask separately about:

- right-eye realism;
- temporal stability;
- stereo depth naturalness;
- eye strain or discomfort;
- preference relative to baselines.

Tests are performed in a headset or calibrated stereoscopic player using the declared rectangular
SBS mode. A monoscopic desktop preview is not a substitute for binocular validation.

Include a geometry-only warp, the chosen published stereo-conversion baseline, and the previous
system checkpoint.

## 11. Performance

Measure end-to-end wall time and peak memory, plus each stage independently:

- decode and preprocessing;
- Depth Pro;
- bidirectional optical flow and validity;
- RGB-D temporal depth stabilizer;
- stereo rendering;
- video inpainting;
- encoding.

Record resolution, frame count, precision, compiler settings, GPU, warmup, and whether model loading
is included. Quality comparisons use equivalent stereo strength and output resolution.

## 12. Determinism and robustness

Required tests include:

- repeated runs under deterministic settings;
- cached versus uncached stabilizer execution;
- target-window-position and tile seam checks;
- temporal-window, spatial-tile, and packed-eye isolation checks;
- complete-prediction consistency across overlapping windows, plus exact preservation in the
  `masked-exact` comparison profile;
- cross-shot reset of depth and M2SVid state;
- hard cuts, dissolves, and abrupt zoom;
- invalid and missing metadata;
- NaN, infinity, zero, and extreme depth;
- static camera, pure rotation, weak parallax, and fast translation;
- large dynamic foregrounds;
- textureless, reflective, transparent, and fine-detail regions.

## 13. Release criteria

A checkpoint is releasable only if:

1. all analytic geometry and finite-tensor tests pass;
2. uncertainty calibration meets locked validation tolerances;
3. refined depth improves temporal stability without exceeding the allowed accuracy regression;
4. edge and dynamic-object guardrails pass;
5. rectilinear stereo rendering satisfies disparity, vertical-alignment, visibility, and
   angular-comfort profiles;
6. the renderer-derived edit mask covers holes without unnecessary known-region removal;
7. occluder-relative depth bounds meet locked attribution precision, coverage, and violation
   tolerances;
8. depth-conditioned M2SVid improves the masked regions over the frozen base checkpoint without
   unacceptable known-region, binocular, temporal, or depth-order regression;
9. full-shot processing has no visible fusion, temporal-window, spatial-tile, or packing seams;
10. left-first side-by-side layout and eye dimensions round-trip through target players and
   headsets;
11. a complete machine-readable evaluation report is archived with the checkpoint.

### Locked temporal-depth matrix

The pilot compares raw Depth Pro (`raw_depth_pro`), same-pixel EMA (`ema`), the
full-strength bracketing prior (`flow_robust`), the calibration-selected prior
(`temporal_prior`), and the learned output (`stabilizer`) on the same adjacent frames.

The matrix requires finite scores from all five methods. Spatial metrics use the same raw-depth
and ground-truth support for every method. An invalid prediction on a scored pixel fails
evaluation. Boundary scoring requires at least one adjacent pair of valid pixels in the split.

The checkpoint temporal score is the correspondence-confidence-weighted MAE between predicted and
ground-truth changes in log inverse depth. Compute each change by sampling the neighbor in log
space. Require valid target depth and valid depth at every neighbor with positive bilinear weight
for all compared methods and ground truth. Pool weighted errors over the split before dividing
by total confidence. A split with zero total confidence cannot qualify a checkpoint.
Equal baseline and candidate errors yield zero relative improvement. A positive error against a
zero-error baseline fails the comparison and the report records a null percentage.

Regenerate the prior calibration and validation reports, both checkpoint evaluations, confidence
fit, and promotion decision when migrating from the previous scoring rules. Existing learned
weights can be evaluated directly. Resumed training selects checkpoints using the current scoring
rules.

The required promotion metrics are motion-compensated inverse-depth stability, right-eye disparity
flicker in pixels, depth-boundary F1, thin-structure recall, dynamic ghosting, stereo warp-hole
ratio, inverse-depth MAE, peak memory, and 1080p throughput.

The promotion command must fail closed when any quality gate fails. Temporal, disparity, and hole
metrics must beat the best non-learned baseline; boundary F1 and thin-structure recall must not
regress; MAE may regress only within the locked budget. Dynamic ghosting must not increase.
Training must remain below 30 GB, inference below 28 GB, and the implementation must achieve at
least 3 output frames/s at 1080p on the reference RTX 5090.
