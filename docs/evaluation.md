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

## 5. Temporal geometry quality

Report:

- optical-flow EPE and outlier rate where ground truth exists;
- forward/backward cycle-consistency error and accepted-match coverage;
- static/dynamic segmentation precision, recall, F1, and boundary F1;
- rotation geodesic error;
- translation magnitude and direction error;
- relative pose error;
- absolute trajectory error after declaring alignment policy;
- drift per distance and per unit time;
- reprojection error;
- PnP inlier precision, ratio, and spatial coverage;
- rejection recall on synthetic degeneracy and corrupt-correspondence cases;
- pair and pixel geometry-reliability Brier score, reliability curves, accepted coverage, and
  empirical failure rate;
- raw pairwise versus pose-graph-refined trajectory quality.

Include static, dynamic, low-parallax, pure-rotation, planar, blur, compression, zoom, and
shot-boundary subsets. Report ground-truth, explicit runtime, accepted external, and optional
foundation-proposal providers separately. Because PnP consumes metric Depth Pro points, evaluate
translation in metres without post-hoc per-clip scale alignment; any trajectory alignment used for
diagnostic ATE must be declared separately.

## 6. Confidence quality

Report:

- metric and reprojection NLL;
- expected calibration error or reliability curves;
- empirical coverage of risk quantiles;
- `p_safe` Brier score and reliability at production tolerances;
- sparsification error/AUSE;
- directional covisibility precision, recall, F1, and boundary F1;
- support mass and failure-region precision.

A model that predicts uniformly low confidence can appear safe but is not useful. Always report
coverage/support fraction alongside risk on accepted pixels.

## 7. Stereo warp and mask quality

Before M2SVid, evaluate the same-frame right-eye render:

- disocclusion-mask precision and recall against calibrated target-eye visibility;
- hole fraction and boundary crack rate;
- target-depth and signed disparity error;
- foreground leakage, double edges, and wrong-surface z-buffer errors;
- edit-mask area by disocclusion, confidence, collision, and edge reason;
- source-supported RGB error;
- runtime and peak memory.

The mask should cover genuine holes and unreliable boundaries without unnecessarily exposing
trusted texture to generation.

## 8. Right-eye image quality

Against real calibrated rectangular stereo targets, report:

- PSNR, SSIM, and perceptual distance;
- hole-region reconstruction;
- boundary-seam error;
- known-region preservation;
- temporal perceptual consistency;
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
- optical flow and temporal geometry engine;
- ConfidenceNet;
- Refiner SSM;
- stereo rendering;
- video inpainting;
- encoding.

Record resolution, frame count, precision, compiler settings, GPU, warmup, and whether model loading
is included. Quality comparisons use equivalent stereo strength and output resolution.

## 12. Determinism and robustness

Required tests include:

- repeated runs under deterministic settings;
- full-shot versus chunked state execution;
- overlap-window and tile seam checks;
- temporal-window, spatial-tile, and packed-eye isolation checks;
- exact trusted-pixel preservation across overlapping windows;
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
7. M2SVid completion improves the masked regions without unacceptable known-region,
   binocular, or temporal regression;
8. full-shot processing has no visible fusion, temporal-window, spatial-tile, or packing seams;
9. left-first side-by-side layout and eye dimensions round-trip through target players and
   headsets;
10. a complete machine-readable evaluation report is archived with the checkpoint.

### Locked temporal-depth matrix

`scripts/refiner_ssm/eval_ssm_refiner.py` evaluates these four frozen alternatives in one pass:

- `raw_depth_pro`;
- `simple_ema`, with `ema_alpha` from the evaluation config;
- `geometry_aware_robust`, with fixed neighbor weight and log-residual scale;
- `refiner_ssm`.

The required promotion metrics are motion-compensated inverse-depth stability, right-eye disparity
flicker in pixels, depth-boundary F1, stereo warp-hole ratio, and inverse-depth MAE. Run:

```bash
python scripts/refiner_ssm/check_refiner_promotion.py \
  --evaluation reports/refiner_ssm/metrics_val.json \
  --out reports/refiner_ssm/promotion_val.json
```

The command fails closed with exit code 2 when any quality gate fails. Temporal, disparity, and
hole metrics must beat the best non-learned baseline; boundary F1 must exceed the best
non-learned baseline; MAE may regress by at most two percent relative to raw Depth Pro. The
production training workflow records the promotion stage only after this command succeeds.
