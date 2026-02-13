# pose_ssm_todo.md — MambaPose (RGB-D Visual Odometry for Geometry Grounding)

A lightweight, stateful RGB-D pose estimator that predicts relative camera motion and provides
geometry-grounded temporal disagreement to the depth refinement pipeline.

This is a separate module from ConfidenceNet and the SSM Refiner:
- ConfidenceNet: per-pixel reliability and error prediction
- MambaPose: global camera trajectory estimation
- SSM Refiner: dense residual depth correction

It is not a different refiner type; it is the geometry engine that conditions the same refiner.

---

## 0. Goals and constraints

Goals:
1) Predict relative 6-DoF camera pose `T̂_{t-1→t}` for each frame pair.
2) Remove scale ambiguity by using Depth Pro inverse depth together with RGB.
3) Improve temporal stability by carrying state through a Mamba temporal core.
4) Provide robust fallback geometry (`r_warp_hat`) when external poses are unavailable.
5) Predict a pose reliability scalar `q̂_pose` to suppress damage from bad pose estimates.
6) Keep runtime efficient for streaming VR pipelines.

Constraints:
- Must run in streaming mode with low latency.
- Inputs are RGB + Depth Pro inverse depth + normalized coordinate channels.
- Outputs must align with the repository geometry contracts (`r_temporal`, `r_warp_raw`, `r_warp`).
- No GT leakage at inference time.

---

## 1. Notation

Per frame:
- `RGB_t`: RGB image at time `t`
- `D_pro_t`: Depth Pro depth (meters)
- `ρ_pro_t = 1 / (D_pro_t + ε)`: inverse depth

Pose:
- `T_{wc,t}`: world-from-camera pose at frame `t`
- `T_{t-1→t} = inv(T_{wc,t}) @ T_{wc,t-1}`: relative transform
- `ξ = [tx, ty, tz, rx, ry, rz]`: translation + axis-angle rotation vector
- `q̂_pose(t) in [0,1]`: predicted reliability of `T̂_{t-1→t}`
- `q_pose_star(t) in [0,1]`: teacher reliability target from reprojection quality

Warp disagreement:
- `ρ̂_{t-1→t} = W(ρ_{t-1}; T̂_{t-1→t}, K)`
- `r_warp_hat = |ρ_t - ρ̂_{t-1→t}|` with visibility/frustum masking
- `r_temporal = r_warp_hat` (disagreement magnitude; do not shrink by reliability)
- `q_pose = q̂_pose` (separate reliability channel consumed by the refiner)

---

## 2. Architecture (RGB-D Mamba Pose)

Input tuple (required):
- `RGB_{t-1}`: 3 channels
- `ρ_pro_{t-1}`: 1 channel (normalized)
- `RGB_t`: 3 channels
- `ρ_pro_t`: 1 channel (normalized)
- `Coords`: 2 channels (normalized pixel coordinates `u, v` in `[-1,1]`)

Total inputs: 10 channels.

Why coordinates are required:
- Standard ConvNets are translation invariant.
- To distinguish camera rotation (near-uniform image shift) from camera translation (parallax-dependent shift), the model must know pixel position relative to the principal point.

Core design:
1) Spatial encoder: strided conv stack to compact global motion cues.
2) Temporal core: Mamba block over per-step features (stateful in streaming).
3) Pose head: linear projection to 6-DoF vector `ξ̂_{t-1→t}`.
4) Pose-quality head: scalar sigmoid output `q̂_pose`.

Recommended output parameterization:
- translation in meters
- rotation as axis-angle (`R^3`) or continuous 6D rotation representation.

---

## 3. Data strategy (TartanAir v2)

Supervision source:
- TartanAir v2 `poses.npy` and `K.npy`
- Depth Pro inverse depth from precompute pipeline

Precompute and training setup:
- derive relative pose targets from consecutive absolute poses
- train on short-to-medium clips first, then longer clips for state stabilization
- keep RGB and depth augmentations temporally consistent across the clip

Augmentation guidance:
- RGB: blur/noise/exposure/compression shifts
- inverse depth: mild noise/scale jitter to simulate Depth Pro instability
- crop/resize requires intrinsics update for geometric losses

---

## 4. Losses

Total:
`L_pose_total = λ_trans L_trans + λ_rot L_rot + λ_warp L_warp + λ_q L_q (+ λ_cycle L_cycle optional) (+ λ_photo L_photo optional)`

### 4.1 Translation regression
- `L_trans = SmoothL1(t̂, t_gt)`

### 4.2 Rotation regression
- axis-angle mode: `L_rot = SmoothL1(r̂, r_gt)`
- matrix/geodesic mode (optional): angle distance between `R̂` and `R_gt`

### 4.3 Warp consistency (required)
- compute `r_warp_hat` from predicted pose and Depth Pro inverse depth
- supervise against geometry teacher `r_warp_teacher` in log/robust space
- apply covisibility/validity masks during supervision

### 4.4 Photometric reprojection (optional)
- SSIM/L1 blend between `I_t` and warped `I_{t-1}`
- use as auxiliary consistency signal, not the only supervisory term

### 4.5 Pose-quality supervision (required for robust fallback)
- build teacher pose reprojection error on static/high-confidence pixels:
  - `E_u_pose(x)`: pixel reprojection error from predicted pose vs GT pose
- define scalar teacher target:
  - `q_pose_star = exp(-median(E_u_pose(x)) / q_scale)`
- supervise:
  - `L_q = BCE(q̂_pose, q_pose_star)` (or SmoothL1)

### 4.6 Optional cycle consistency
If both directions are predicted:
- `T_hat_{t-1→t}` and `T_hat_{t→t-1}`
- enforce near-identity composition:
  - `L_cycle = norm(logSE3(T_hat_{t-1→t} * T_hat_{t→t-1}))`

---

## 5. Inference and integration contracts

At runtime per frame pair:
1) run MambaPose to get `pose_rel = ξ̂_{t-1→t}`
2) convert `ξ̂` to transform `T̂_{t-1→t}`
3) compute `r_warp_hat` from inverse-depth warp
4) emit fallback temporal disagreement `r_temporal = r_warp_hat` and reliability `q_pose = q̂_pose`
5) emit artifacts:
   - `<prefix>_pose_rel_<frame>.npy`
   - `<prefix>_q_pose_<frame>.npy`
   - `<prefix>_r_warp_hat_<frame>.npy`

SSM integration:
- if external poses are available: use geometry-derived `r_warp`
- else: use fallback pair from MambaPose:
  - `r_temporal = r_warp_hat`
  - `q_pose = q̂_pose`
- keep SSM input interface stable through unified `r_temporal`

ConfidenceNet MC-feature integration:
- In addition to producing `r_warp_hat` for the SSM refiner, `T̂_{t-1→t}` can be used to build
  motion-compensated residual feature maps for ConfidenceNet when external poses are unavailable.

---

## 6. Implementation notes

- Input normalization (critical):
  - RGB: `[0,1]`
  - Coords: `[-1,1]`
  - Inverse depth `ρ`: must be normalized; raw `ρ` can span very wide ranges (e.g., `0.1` to `100+`).
  - Valid forms:
    - `ρ_norm = tanh(ρ_pro / scale)`
    - `ρ_norm = ρ_pro / max_expected`
  - Recommended input form:
    - `ρ_norm = clamp(ρ_pro, 0, 10.0) / 10.0`
- Pose output scaling:
  - Translation targets are often small (e.g., `0.05 m`), while networks optimize more stably around `O(1)` targets.
  - Scale translation targets during training (e.g., `×10` or `×100`), then descale at inference.
- Keep pose branch independent from per-pixel confidence heads.
- Maintain strict artifact schema in `confidence/pred/` for SSM ingestion.

---

## 7. Evaluation

Pose metrics:
- translation MAE / RMSE
- rotation MAE / geodesic error

Geometry metrics:
- agreement between `r_warp_hat` and `r_warp_teacher`
- temporal stability impact in downstream SSM metrics

Behavior checks:
- jitter over long trajectories
- robustness to thin structures, occlusions, motion blur, exposure flicker

Evaluation checklist:
- [x] Verify `r_warp_hat` (predicted) correlates with `r_warp` (true) on static scenes.
- [ ] Verify `r_warp_hat` spikes on dynamic objects. (The Refiner relies on high `r_warp_hat` on moving people/objects to trigger `m_dyn`; if MambaPose hallucinates motion that minimizes error on dynamic actors, the Refiner will fail to mask them.)

---

## TODO checklist

Data
- [x] Add/validate `poses.npy` + `K.npy` requirements in pose-training manifests
- [x] Precompute/verify Depth Pro inverse depth coverage for pose branch
- [x] Add relative-pose target utility in dataset path

Model
- [x] Implement `MambaRGBDPose` (RGB + inverse depth + required normalized coordinates)
- [x] Split pose ownership into standalone `src/pose_ssm` module
- [ ] Add explicit streaming state API for long-run pose inference if needed

Losses
- [x] Add supervised translation + rotation losses in PoseSSM training
- [x] Add explicit warp-consistency loss term in PoseSSM training loop
- [x] Add optional photometric reprojection auxiliary term
- [ ] Add pose-quality head + supervision (`q̂_pose`, `L_q`)
- [ ] Add optional cycle-consistency loss (`L_cycle`)

Pipeline
- [x] Add dedicated PoseSSM manifest builder + schema
- [x] Emit `pose_rel` and `r_warp_hat` in pose_ssm precompute outputs
- [ ] Emit `q_pose` artifact in pose_ssm precompute outputs
- [x] Migrate SSM fallback contract from `r_warp_proxy` to `r_warp_hat`
- [ ] Update fallback contract to emit both `r_temporal = r_warp_hat` and `q_pose`
- [x] Add strict checks for missing `pose_rel`/`r_warp_hat` artifacts in precompute validation

Evaluation
- [x] Add pose-specific evaluation script/report
- [x] Add long-sequence jitter benchmark for pose branch
- [x] Add regression tests for pose artifact schema and shape contracts
