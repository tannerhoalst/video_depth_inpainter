
the datasets im using are virtual simulated enviorments. meaning the camera poses and the depth ground truth are basically perfect. 

for the flicker loss idea we are developing, i think we should do two things:

since we have the camera's pose for every frame (position and direction), we should matmatically be able the which pixels mathematically cannot be seen in one image frame, and not its next frame, im specifically talking about the edge here. so for example if you move the camera to the left between frames, there should be some pixels in the left side of the next frame that exist, but couldnt be seen in the previous frame. likewise if you were to keep the camera in the same position, but tilt it upwards between frames, that means there should be some pixels in the top of the next frame that exist, but cannot be seen in the previous frame. so i think in preprocessing we can use linear algebra and computer graphics techniques to determine which pixels can be seen in one frame but not the next.

likewise there may be some pixels that can be seen in one frame but not the next because of camera movement and the difference between objects in the foreground/background. for example if there is an object in the foreground and the camera moves, there may be some pixels that were behind that foreground object that can be seen in one frame, but not the frame before/after it. to solve this, we can also run another test in preprocessing: 

we reproject the geometry from one view into the other. we take every pixel in the source frame (Frame A) and converting it into a 3D point in space using its depth ground truthvalue and the camera's intrinsic parameters. Once these 3D points are established, you apply a rigid body transformation—consisting of the rotation and translation matrices—to move them from the first camera's coordinate system into the second camera's (Frame B) coordinate system.

After transforming the points, you project them onto the image plane of the second camera to calculate their new 2D pixel coordinates. The final step is a depth comparison: you check the "projected depth" of the point from Frame A against the actual ground truth depth value stored at those specific coordinates in Frame B. If the projected depth is significantly greater than the ground truth depth, it indicates that the point lies behind the visible surface in the second frame and is therefore occluded by a foreground object.

So in pre-processing, we can basically make a dense map to determine which pixels correspond to the previous frame and which ones cannot be seen. For all frames after the first frame, we can calculate this mapping because every frame is the same resolution, every frame has the same simulated camera with the same camera intrinsics, and we have the camera poses for every frame.

So for every frame after the first, we can basically create a 3-channel tensor map for each pixel. Instead of using NaNs or null objects, we simply use the third channel as a "validity flag." The first two channels will always store the mathematically calculated coordinates of where that point was in the previous frame (even if it was technically behind something), and the third channel tells us if that history is actually valid to use.

For example, if a pixel is occluded (or went off-screen), the vector at that location would look like this:

pixel(width, height) = (calculated_prev_w, calculated_prev_h, 0) (0 = Invalid)

And if it is not occluded (visible), the vector would look like this:

pixel(width, height) = (prev_w, prev_h, 1) (1 = Valid)


___________________________________________________________________________


need to ensure that we are predicting covis, and then feeding that to the ssm...

would it be better to train the ssm on true covis, or the ground truth covis?


Need to ensure that we are not "inversing" a depth that is already inverse. confirm if depth pro already outputs depth in inverse or not: 
- ρ_pro(x,t) = 1 / (D_pro(x,t) + ε)


___________________________________________________________________________

Details and where:

- Outputs/notation expanded to include b̂_covis, b*_covis, and d_covis in docs/confidence_todo_updated.md.
- Phase 2 now optionally caches Depth Pro inverse‑depth gradients for faster training in docs/confidence_todo_updated.md.
- Phase 4.2 now defines boundary targets + distance maps and saves them alongside c*_covis in docs/confidence_todo_updated.md.
- Phase 5 notes that gρ channels are explicit depth‑edge cues derived from Depth Pro (train + inference) in docs/confidence_todo_updated.md.
- Phase 6 adds the boundary head and a lightweight sharpening formula in docs/confidence_todo_updated.md.
- Phase 7 replaces the plain BCE with class + boundary‑weighted BCE and adds L_boundary with suggested weights (w_pos=3, λ=2, σ=max(1, covis_band_px/2)) in docs/
confidence_todo_updated.md.
- TODO list updated to reflect new label/model/loss items in docs/confidence_todo_updated.md.

___________________________________________________________________________


- Y_diff_prev, Y_diff_next: appearance flicker → detects lighting/exposure or non‑rigid changes.


and is this even necessary: 

  - x_norm, y_norm, r_norm: encode position in the image.
  - Why: lens distortion, vignetting, and FOV‑related depth bias tend to be radial; the net can learn location‑dependent behavior.

it seems like this could be adding unnecessary complexity to the model that doesnt really make a difference?

___________________________________________________________________________

› because the tartanairv2 dataset comes with known camera intrinsics:

  Camera Model: PinholeResolution: 640 x 640 pixelsFocal Length (\(f_{px}\)): 320 pixelsField of View (FOV): 90 degreesPrincipal Point (\(c_{x},c_{y}\)): (320, 320)Distortion
  Coefficients: (0, 0, 0, 0) — no radial distortion 

  we can delete this code, and all other code that relates to radial bais:

  Global context channels (address radial bias / FOV effects):
  11) x_norm (horizontal position -> learn left/right bias, [-1, 1])
  12) y_norm (vertical position -> learn top/bottom bias, [-1, 1])
  13) r_norm = sqrt(x_norm^2 + y_norm^2) / sqrt(2)  (radial position -> FOV/lens bias cue)

  also please update the depth precompute part, so that we specify that we need to pass in these camera intrinsics, so that we can remove all radial bias in the precompute

  "[x] Add CoordConv channels (x_norm, y_norm, r_norm) to address radial bias"

___________________________________________________________________________

can you help me implement these changes to the codebase (specifically the confidence module) so that it is in alignment with my upgraded confidence docs: docs/confidence_todo_updated.md

• Core logic changes

  - Depth Pro precompute must use known K for TartanAir v2: f=320, cx=cy=320 at 640x640, zero distortion.
      - Remove any radial‑bias mitigation (CoordConv/x_norm/y_norm/r_norm).
  - Phase 2 preprocessing
      - Always precompute Depth Pro inverse‑depth gradients: g_invdepth = |∇ρ_pro| and store it.
  - Phase 3 geometry preprocessing
      - Replace simple binary covisibility mask with a dense prev‑frame correspondence map:
          - M_prev(x,t) = (u_prev, v_prev, vflag)
          - vflag from strict frustum + occlusion (depth test).
      - Save m_covis_prev as a binary mask from vflag.
      - After preprocessing, each sequence includes geometry/maps (M_prev) and geometry/masks (m_covis_prev).
  - Phase 4 label generation
      - Covisibility labels use M_prev.vflag as base.
      - Add boundary target b*_covis (occlusion boundary band).
      - Add distance‑to‑boundary map d_covis for loss weighting.
      - Save covis_boundary_t.npy, covis_dist_t.npy.
  - Phase 5 features
      - Feature stack is now C_in = 10 (CoordConv removed).
      - gρ_t, gρ_{t-1}, gρ_{t+1} are explicit edge cues derived from Depth Pro.
      - Use precomputed g_invdepth (don’t recompute gradients in dataloader).
  - Phase 6 architecture
      - Add boundary head: b̂_covis.
      - Add post‑process: c_covis_sharp = clamp(ĉ_covis - β*b̂_covis, 0, 1).
  - Phase 6b low‑res packing
      - ĉ_depth_low uses Average Pooling (not nearest) to preserve uncertainty.
      - ĉ_covis_low uses Min Pooling or Average Pooling to strictly propagate occlusions.
  - Phase 7 training losses
      - Covisibility loss now weighted:
          - Class weight for occluded pixels (w_pos = 3).
          - Boundary emphasis w_bnd = 1 + λ*exp(-d_covis/σ).
      - Add boundary loss L_boundary = BCE(b̂_covis, b*_covis).
      - Include λ_boundary in total loss.
  - Phase 8 training strategy
      - Augmentations folded into default training strategy.
  - Runtime gating
      - Default gating uses c_covis_sharp.

  ———

  Codebase touchpoints

  - configs/confidence/manifest.yaml: drop Hypersim paths; keep only TartanAir v2 root/splits/baseline.
  - configs/confidence/train.yaml: point to TartanAir v2 manifest only; remove dataset_weights; add lambda_boundary and boundary‑weight defaults.
  - configs/confidence/calibrate.yaml: use TartanAir v2 val manifest.
  - scripts/build_confidence_manifest.py: remove Hypersim CLI args and split logic; keep only TartanAir v2.
      - Functions: parse_args, _sequence_entry, collect*, main.
  - scripts/build_stage_manifests.py: delete (Hypersim‑only).
  - src/confidence/data/init.py: remove Hypersim exports and alias.
  - src/confidence/data/hypersim.py: delete.
  - scripts/confidence/precompute_dataset_depthpro.py:
      - In process_dataset_dir: pass fixed intrinsics (f_px=320) to model.infer.
      - Compute + save g_invdepth = |∇ρ_pro| for every frame.
      - Emit depthpro/<prefix>g_invdepth*.npy.
  - scripts/confidence/precompute_dataset_geometry.py:
      - Replace mask‑only output with dense M_prev map (u_prev, v_prev, vflag).
      - Write m_covis_prev as binary vflag.
      - Remove Hypersim conventions and Euclidean‑depth conversions.
      - Key functions: project_and_mask (or replace), new per‑pixel backproject/transform/reproject loop.
  - scripts/confidence/precompute_confidence_sequence.py:
      - Update geometry output paths (geometry/maps + geometry/masks).
      - Remove Hypersim conventions in args/config.
      - Ensure Depth Pro step uses fixed intrinsics.
  - scripts/confidence/precompute_confidence_corpus.py:
      - Remove Hypersim convention logic and args.
      - Pass new geometry/label options through.
  - scripts/confidence/precompute_dataset_confidence_labels.py:
      - Load M_prev (or m_covis_prev) instead of legacy masks.
      - Compute c_covis from vflag.
      - Add b_covis (boundary band) + d_covis (distance map) outputs.
      - Save labels/<prefix>covis_boundary.npy and labels/<prefix>covis_dist.npy.
  - src/confidence/utils/conf_features.py:
      - Remove CoordConv channels.
      - Accept precomputed g_invdepth inputs (don’t recompute gradients).
  - src/confidence/dataset_confidence.py:
      - Load g_invdepth for t‑1/t/t+1.
      - Load b_covis + d_covis labels.
      - Remove coordconv config flags.
      - Include new labels in the sample dict.
  - src/confidence/data/collate.py:
      - Add labels_b_covis and labels_covis_dist to _SPATIAL_KEYS.
  - src/confidence/network/confidence_net.py:
      - Add head_boundary and return b_covis.
      - Keep in_channels=10.
  - scripts/train_confidence_net.py:
      - Add weighted covis loss (w_class, w_bnd) using m_covis_prev + d_covis.
      - Add boundary loss (L_boundary) using b_covis.
      - Add CLI/config for lambda_boundary, w_pos, λ, σ.
      - Remove coordconv args.
  - scripts/confidence/precompute_confidence_predictions.py:
      - Save b_covis predictions and c_covis_sharp.
  - scripts/confidence/eval_confidence_net.py:
      - Add boundary head eval (F1 / precision / recall vs b*_covis).
      - Evaluate c_covis_sharp for warp gating.
  - scripts/ssm/precompute_ssm_inputs.py and src/ssm/precompute_inputs.py:
      - Load c_covis_sharp instead of c_covis.

  ———

  Patch Plan (order of operations)

  1. Dataset cleanup: configs + manifest builder (TartanAir v2 only); remove Hypersim loaders/scripts.
  2. DepthPro precompute: fixed intrinsics + emit g_invdepth.
  3. Geometry precompute: implement M_prev + vflag outputs.
  4. Label precompute: switch to M_prev, add b_covis + d_covis.
  5. Feature pipeline: use g_invdepth, load new labels.
  6. Model + training: add boundary head + weighted covis + boundary loss.
  7. Predictions/eval: save b_covis, evaluate boundary; use c_covis_sharp in SSM.
___________________________________________________________________________

are there any other updates we should make to this document? would you say all the sections and the overall strategy flows well together now? are there any other changes / updates / upgrades you would recomend?

can you basically analyze docs/ssm_todo_updated.md holistically and give me you analysis.

just to ensure that it is now optimal with the new updates that we have made. and that there is no legacy strategies that are sub-optimal with these new changes we have made?

basically ensuring that docs/ssm_todo_updated.md is optimal with the updates we have just made so that everything works well together. and ensuring that docs/ssm_todo_updated.md is optimal for the updates we have made to docs/confidence_todo_updated.md as well


___________________________________________________________________________

can you help me implement these changes to the codebase (specifically the ssm module) so that it is in alignment with my upgraded confidence docs: docs/ssm_todo_updated.md


• Core logic changes

  - Replace all uses of raw ĉ_covis in SSM with c_covis_sharp, and define c_final = ĉ_depth * c_covis_sharp everywhere (training, inference, eval).
  - Add a new motion‑compensated flicker loss L_flicker_mc that uses M_prev (u_prev, v_prev, vflag), with weights gated by vflag, r_warp_low, b̂_covis, and normalized ê_u.
  - Replace the legacy edge stability loss with a visibility‑aware version that warps gρ_{t-1} using M_prev and weights by vflag, r_warp_low, and b̂_covis.
  - Use b̂_covis_full as geometric guidance for the upsampler (alongside full‑res luma) to avoid texture‑edge snapping.
  - Use b̂_covis_full (or d_covis) to define flat regions for L_edge_align instead of RGB gradients.
  - Ensure M_prev is loaded in SSM datasets and passed through the training pipeline (it is required for the new losses).
  - Standardize r_warp_low as the weighting field in losses to match the model’s low‑res inputs (upsample to full‑res for loss weighting).
  - Update SSM precompute and data loading to read c_covis_sharp and b̂_covis from ConfidenceNet outputs.
  - Lock stride strategy: default stride 8; reduce to 4 only if upsampled edges are blurry in qualitative eval.
  - Enforce low‑res pooling behavior: ĉ_depth_low must be avg‑pooled, ĉ_covis_low must be min‑pooled (avoid nearest neighbor).
  - Explicitly set Stage‑1 runtime matching: state decay + keyframe anchoring schedules are fixed, not optional.
  - Remove any TartanAir‑agnostic assumptions (no Hypersim; no no‑pose branches).

  ———

  Codebase touchpoints

  Configs / manifests

  - configs/ssm/train.yaml and configs/ssm/train_tuned.yaml: add lambda_flicker + flicker weight params (τ_warp, β, γ, w_max); ensure confidence_subdir points to sharpened covis outputs; add stride/
    low_res_factor notes.
  - configs/ssm/eval.yaml: compute c_final from c_covis_sharp (eval uses sharpened covis in gating).
  - manifests/ssm/*: prune to TartanAir‑only manifests.

  SSM data loading + inputs

  - src/ssm/data.py:
      - load c_covis_sharp instead of c_covis.
      - load b_covis for loss weights + upsampler guidance.
      - load M_prev from geometry/maps.
      - include M_prev + b_covis in batch dict.
      - downsample ĉ_depth_low with avg‑pool; ĉ_covis_low with min‑pool.
  - src/ssm/training.py: pass M_prev + b_covis into loss computation (no model input changes needed).
  - scripts/ssm/precompute_ssm_inputs.py and src/ssm/precompute_inputs.py:
      - ensure any flicker precompute uses c_covis_sharp.
      - keep r_warp_low as canonical weighting field.

  Losses

  - src/ssm/losses.py:
      - add L_flicker_mc (uses M_prev, vflag, r_warp_low, b_covis, ê_u).
      - replace edge stability with M_prev‑warped gρ.
      - replace L_edge_align mask with b̂_covis_full (or d_covis) instead of gY.
      - add lambda_flicker + flicker weight params to SSMLossConfig.
      - normalize ê_u using u_scale in loss.

  Model + upsampling

  - src/ssm/model.py:
      - ensure conf_covis input reflects c_covis_sharp.
      - feed b̂_covis_full into upsampler guidance along with luma.
  - src/ssm/guided_upsample.py (if needed):
      - accept an extra guidance channel for b̂_covis.

  Runtime gating

  - src/ssm/runtime.py: compute c_final using c_covis_sharp; update keyframe anchoring to use it.

  Evaluation

  - scripts/ssm/eval_ssm_refiner.py:
      - use c_covis_sharp in runtime gating for refined output.
      - keep metrics; optionally log flicker loss components for sanity.
  - src/ssm/metrics.py: no change required unless you want a motion‑compensated flicker metric.

  ———

  Patch plan (order of operations)

  1. Confidence integration in SSM
     Update SSM data loading to read c_covis_sharp + b_covis, and rewire c_final everywhere.
     Files: src/ssm/data.py, src/ssm/runtime.py, scripts/ssm/eval_ssm_refiner.py.
  2. Geometry dependencies
     Add M_prev loading to SSM datasets and pass through batch objects.
     Files: src/ssm/data.py, src/ssm/training.py.
  3. New losses
     Implement L_flicker_mc, visibility‑aware L_edge_static, and b̂‑based L_edge_align; add config knobs.
     Files: src/ssm/losses.py, scripts/ssm/train_ssm_refiner_streaming.py, configs/ssm/train*.yaml.
  4. Upsampler guidance
     Feed b̂_covis_full into the upsampler guidance path.
     Files: src/ssm/model.py, src/ssm/guided_upsample.py (if needed).
  5. r_warp_low weighting convention
     Standardize weighting to low‑res r_warp and upsample for loss weighting.
     Files: src/ssm/losses.py, src/ssm/data.py.
  6. Pooling + stride discipline
     Enforce avg‑pool for ĉ_depth_low and min‑pool for ĉ_covis_low; lock stride strategy (8 default, 4 if upsample blur).
     Files: src/ssm/data.py, configs/ssm/train*.yaml.
  7. Precompute updates
     Ensure SSM precompute uses c_covis_sharp and matches new inputs.
     Files: scripts/ssm/precompute_ssm_inputs.py, src/ssm/precompute_inputs.py.
  8. Stage 1/2 training schedule
     Hard‑code state decay + keyframe anchoring defaults in configs.
     Files: configs/ssm/train*.yaml, scripts/ssm/train_ssm_refiner_streaming.py.

___________________________________________________________________________


  1) M_prev / m_covis_prev must align with r_warp_low (same geometry + sampling)
  These three signals are used together to decide where flicker should be penalized:

  - M_prev tells you which pixel in t−1 corresponds to pixel in t.
  - m_covis_prev is the validity mask from that correspondence.
  - r_warp_low tells you how much the DepthPro geometry disagrees with the warp (parallax/occlusion).

  If they’re built at different resolutions or with different intrinsics/sampling, then:

  - M_prev might say “valid”, but r_warp_low might still be large because it’s computed on a mismatched grid.
  - That means your flicker loss weights will contradict each other (validity says “trust”, r_warp says “don’t trust”).

  Consequence: The loss becomes noisy and the model can’t learn consistent smoothing.
  Fix: Use consistent intrinsics + bilinear sampling, and if r_warp_low is low‑res, either:

  - compute M_prev at the same low‑res grid, or
  - upsample r_warp_low to match full‑res before weighting.

  ———

  2) c_covis_sharp must be used everywhere (no raw ĉ_covis leak)
  c_covis_sharp = clamp(ĉ_covis − β·b̂_covis, 0, 1) is the clean mask that removes boundary noise.

  If the pipeline sometimes uses raw ĉ_covis and sometimes c_covis_sharp, you get:

  - different masks for training vs inference, and
  - unstable gating at occlusion edges (exactly where flicker is worst).

  Consequence: Training sees a “soft” mask, inference uses a “harder” one → flicker reappears.
  Fix: Always compute c_final = ĉ_depth * c_covis_sharp and always pass c_covis_sharp to SSM, eval, and runtime gating.

  ———

  3) ê_u normalization must be fixed (single u_scale everywhere)
  ê_u is used as a weight in flicker loss: w *= clamp(1 − ê_u_norm, 0, 1).

  If you normalize ê_u differently across datasets or stages (e.g., percentile from train vs recalculated each clip), then:

  - the same pixel can be weighted very differently,
  - which makes flicker loss strength inconsistent across sequences.

  Consequence: training stability is inconsistent; loss weights “float” between runs.
  Fix: Compute u_scale once from training data and reuse it everywhere (precompute, SSM input pack, and flicker loss).


___________________________________________________________________________



Ltotal​=Lgt​+λflicker​+λtemp​+λanchor​+λres_gate​+λdrift​+λsmooth​+λedge_align​+λedge_static​