# Simple Robust Offline Pipeline (Log-Median Focal Lock)

Goal: temporally consistent, flicker-free depth on in-the-wild video (no external poses).

Assumptions:
- Principal point is centered: cx = W/2, cy = H/2
- Zoom is rare → we lock a single focal for the whole clip (no need to predict cx, cy)

---

## 1) Depth Pro (per-frame)

Run Depth Pro normally (with FOV/focal head enabled).

Save per frame `t`:
- `depth_pred[t]` : predicted metric depth (meters)
- `focal_pred[t]` : predicted focal length in pixels (from Depth Pro)

---

## 2) Compute a single focal for the whole clip (log-median focal lock)

Choose one global focal `focal_clip` for the entire video using a robust statistic:

- collect `focal_pred[t]` across frames (optionally subsample)
- filter invalid values: `focal_pred[t] > 0`
- compute:

  focal_clip = exp( median_t( log(focal_pred[t]) ) )

(Optional but recommended):
- clamp to a plausible range: `focal_clip ∈ [0.5*W, 2.0*W]`
- round to integer pixels: `focal_clip = round(focal_clip)`

Outputs:
- `focal_clip` : single focal length (pixels) used everywhere in the pipeline

Notes:
- Use log-median (not mean) because focal noise behaves multiplicatively (scale-like).
- This step assumes zoom is uncommon; if zoom is common, switch back to per-segment focal.

---

## 3) Rescale Depth Pro depth to the locked focal (make depth scale consistent)

Depth Pro metric scaling is proportional to focal. Convert each frame’s depth to the same focal:

depth_focal_scaled[t] = depth_pred[t] * ( focal_clip / (focal_pred[t] + eps) )

Equivalently in inverse depth:
- invdepth_pred[t] = 1 / (depth_pred[t] + eps)
- invdepth_focal_scaled[t] = invdepth_pred[t] * ( (focal_pred[t] + eps) / focal_clip )

Recommended to carry forward:
- `invdepth_focal_scaled[t] = 1 / (depth_focal_scaled[t] + eps)` (keeps it consistent with depth scaling)

Outputs:
- `depth_focal_scaled[t]`   : depth in meters, normalized to a single focal for the whole clip
- `invdepth_focal_scaled[t]`: corresponding inverse depth

---

## 4) PoseSSM (relative pose per frame)

Inputs (pairwise for each t):
- `RGB[t-1]`, `RGB[t]`
- `invdepth_focal_scaled[t-1]`, `invdepth_focal_scaled[t]`
- `focal_clip` (global focal for the clip)

Build intrinsics (center principal point, global focal):
K = [[focal_clip, 0,         W/2],
     [0,          focal_clip, H/2],
     [0,          0,          1  ]]

Outputs:
- `T_hat[t-1 -> t]` : relative camera transform (R, t)
- `q_pose[t]`       : pose reliability in [0,1]

---

## 5) ConfidenceNet (with motion-compensated residual features)

Build MC residual channels using `T_hat` and the locked intrinsics `K`:
- warp depth / invdepth between frames (t-1 -> t and t+1 -> t)
- compute depth residuals and (optional) photometric residuals

Inputs (triplet context):
- `RGB[t-1], RGB[t], RGB[t+1]`
- `invdepth_focal_scaled[t-1], invdepth_focal_scaled[t], invdepth_focal_scaled[t+1]`
- MC residual features built using `T_hat` and `K`

Outputs per frame `t`:
- `c_depth[t]`       : depth accuracy confidence
- `c_covis_prev[t]`  : covisibility (t-1 -> t)
- `c_covis_next[t]`  : covisibility (t+1 -> t)
- `b_covis[t]`       : occlusion boundary probability
- `e_u[t]`           : expected reprojection error (pixels)
- (optional) other cues used by refiner

---

## 6) Refiner SSM (offline bidirectional refinement)

Inputs per frame `t`:
- `invdepth_focal_scaled[t]` (or `invdepth_pred[t]` if you prefer, but keep scaling consistent throughout)
- Confidence outputs: `c_depth, c_covis_*, b_covis, e_u`
- Pose outputs: `T_hat`, `q_pose`
- Intrinsics: `K` (built from `focal_clip`)

Compute temporal disagreement channel for refiner:
- `r_temporal[t]` from warping with `T_hat` + `K`
  (keep `q_pose` separate; don’t multiply it into `r_temporal`)

Run refiner offline with:
- bidirectional temporal context
- overlapping windows + deterministic blending to avoid seams

Output:
- `depth_final[t]` (or `invdepth_final[t]`): flicker-free, temporally consistent depth
