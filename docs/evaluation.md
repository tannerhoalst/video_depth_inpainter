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

## 2. Geometry tests

The analytic suite in `geometry.md` is a hard gate. Additionally measure:

- temporal and stereo reprojection error;
- z-buffer visibility precision/recall;
- disocclusion-mask precision/recall against real stereo;
- unsupported-periphery mask accuracy against the calibrated source angular footprint;
- hole area and crack rate;
- spherical pixel/ray round-trip error and unit-ray error;
- target-eye range visibility accuracy;
- pole-cap consistency and atlas-seam disagreement;
- viewer-tangent horizontal and vertical angular disparity error on calibrated VR180 data.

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

## 7. Right-eye image quality

Against real calibrated stereo or VR180 targets, report solid-angle-weighted and viewport-sliced:

- PSNR, SSIM, and perceptual distance;
- hole-region reconstruction;
- boundary-seam error;
- spherical atlas-seam and pole-cap error;
- known-region preservation;
- temporal perceptual consistency;
- identity consistency for people and salient objects;
- text and repeated-pattern failure rates.
- generated-periphery binocular consistency and provenance fraction.

Separate geometric holes, unsupported periphery, uncertainty bands, and source-supported pixels.

## 8. Stereo geometry and comfort

Measure on the final encoded VR180 output after decoding its declared projection metadata:

- signed horizontal and absolute vertical angular disparity in viewer-local tangent planes;
- binocular angular parallax percentiles by latitude, longitude, depth, and viewport;
- angular disparity velocity and acceleration through time;
- violations at the front-hemisphere rear boundary and headset viewport boundaries;
- depth-order reversals;
- left/right luminance and color mismatch;
- effective baseline stability and zero-parallax-at-infinity error;
- per-eye ray/orientation agreement with metadata;
- pole and atlas-seam visibility during head rotation.

Raw equirectangular pixel displacement is not a comfort metric. Comfort thresholds are headset,
player, projection, and viewing-profile settings validated by viewing studies. The release report
records the exact profile rather than claiming a universal angular threshold.

## 9. Human evaluation

Run blinded pairwise comparisons on representative shots. Ask separately about:

- right-eye realism;
- temporal stability;
- stereo depth naturalness;
- eye strain or discomfort;
- preference relative to baselines.

Tests are performed in a headset with scripted center, off-axis, boundary, and pole-directed head
poses. A desktop equirectangular preview is not a substitute for immersive validation.

Include a geometry-only warp, the chosen published stereo-conversion baseline, and the previous
system checkpoint.

## 10. Performance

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

## 11. Determinism and robustness

Required tests include:

- repeated runs under deterministic settings;
- full-shot versus chunked state execution;
- overlap-window and tile seam checks;
- spherical-atlas overlap, pole-cap, rear-boundary, and packed-eye isolation checks;
- hard cuts, dissolves, and abrupt zoom;
- invalid and missing metadata;
- NaN, infinity, zero, and extreme depth;
- static camera, pure rotation, weak parallax, and fast translation;
- large dynamic foregrounds;
- textureless, reflective, transparent, and fine-detail regions.

## 12. Release criteria

A checkpoint is releasable only if:

1. all analytic geometry and finite-tensor tests pass;
2. uncertainty calibration meets locked validation tolerances;
3. refined depth improves temporal stability without exceeding the allowed accuracy regression;
4. edge and dynamic-object guardrails pass;
5. spherical stereo rendering satisfies per-eye ray, range, angular-disparity, pole, and atlas-seam
   profiles;
6. completion improves holes and periphery without unacceptable known-region, binocular, or
   temporal regression;
7. full-shot processing has no visible temporal, atlas, tile, pole, or packing seams;
8. VR180 projection and eye metadata round-trip through the target players and headsets;
9. a complete machine-readable evaluation report is archived with the checkpoint.
