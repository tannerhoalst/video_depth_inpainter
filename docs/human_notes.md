add determerminism tests for confidence module. (we already have one for the ssm module)

remaining improvements that can be made to the videomamba repo: 
  - Determinism: seed control + torch/cudnn determinism flags in training scripts.
  - Performance: optional fused kernels gating + profile notes for chunk size tradeoffs.

___________________________________________________________________________

can you help me compare reports/confidence to reports/confidence_old

each of these reports is for the evaluation of the confidence model ive been training.

can you tell me if the new report (report/confidence) has achieved better results than the old report/evlaution (reports/confidence_old) ? basically help me get a solid understanding of the state of quality of the latest confidence model i have trained.

do you think these results are good enough to move on to the next stage of this pipeline (training the ssm module using the latest confidence model) ?


___________________________________________________________________________

mnt/vrdata/video_depth_inpainter/scripts/confidence/precompute_dataset_depthpro.py:77: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at /pytorch/torch/csrc/utils/tensor_numpy.cpp:213.)
  arr = torch.from_numpy(np.array(img, copy=False)).to(device)



___________________________________________________________________________


  - Dataset shift: TartanAir v2 scenes, motion, depth ranges, and occlusions are tougher than v1. That alone
    can worsen ECE/Brier/AUSE even when the model ranks errors correctly (which it does).
  - Calibration mismatch: calibrations/confidence.json was likely fit on the old distribution. ECE/Brier are
    very sensitive to this. Recalibrating on v2 val can recover a lot without retraining.


  1. Intrinsics fallback: prepare_tartanairv2.py falls back to --fov-x-deg if no camera_model_params_*.json
     exists. If JSONs are missing for some scenes, K could be wrong → planar conversion wrong → labels wrong.
  2. Depth units: If any v2 depth is in cm/mm, E_rho/E_u blow up. Quick check: compare median GT depth vs
     DepthPro median; should be same order (meters).
  3. Label strictness drift: If delta_u_tol, lowres_factor, or strictness_scale changed between old/new runs,
     the target distribution changes and ECE/Brier will shift even if the model hasn’t.
  4. Pose convention/geometry masks: If pose conversion or camera axis conventions are off, m_covis gets
     noisy. That will drag c_covis ECE/Brier and can influence c_final.






• I’d proceed to SSM with a conservative gating setup. The ranking check showed c_final
  and ê_u are still meaningful on v2, so the confidence maps are usable; the evaluation
  drop looks dominated by harder v2 data + calibration mismatch, not a broken model.
  Keep the SSM “do‑no‑harm” posture tight (higher anchor weight, smaller residuals) and
  monitor artifacts.

  For future reference, if you need to adjust evaluation/calibration, here are the exact
  changes I’d make and why:

  - Use domain‑matched calibration files
      - Maintain separate calibrations (e.g., calibrations/confidence_hs_ta_val.json,
        calibrations/confidence_v2.json).
      - Point configs/confidence/calibrate.yaml to a manifest that matches your eval
        distribution (e.g., v2‑only or v2‑heavy).
      - Paths: configs/confidence/calibrate.yaml, manifests/confidence/
        hypersim_tartanair_val.json, manifests/confidence/hypersim_tartanair_test.json.
  - Record calibration provenance
      - In scripts/confidence/calibrate_confidence_net.py, write the manifest path/hash
        + key args into the output JSON. This avoids silent mismatches later.
      - File: scripts/confidence/calibrate_confidence_net.py, output: calibrations/
        confidence.json.
  - Expose raw vs calibrated metrics in eval
      - In scripts/confidence/eval_confidence_net.py, optionally compute ECE/Brier on
        both raw outputs and calibrated outputs and report both.
      - This makes it obvious when calibration is the source of a “regression.”
      - File: scripts/confidence/eval_confidence_net.py.
  - Keep config in sync with label generation
      - Ensure delta_u_tol, lowres_factor, strictness_scale, rho_scale, and coordconv
        flags match the precompute settings.
      - Paths: configs/confidence/precompute_geometry.yaml, scripts/confidence/
        eval_confidence_net.py.

  If you want, I can create a v2‑only calibration manifest + run calibration + re‑eval
  so we can separate “model quality” from “calibration mismatch” cleanly.





















  source /mnt/vrdata/video_depth_inpainter/.venv/bin/activate
thoalst@computer:/mnt/vrdata/video_depth_inpainter$ source /mnt/vrdata/video_depth_inpainter/.venv/bin/activate
(.venv) thoalst@computer:/mnt/vrdata/video_depth_inpainter$ python scripts/data_prep_tartanairv2/download.py \
  --config configs/data_prep/tartanairv2_download.yaml
Failed: Downtown/Data_easy/image_lcam_front.zip | Error: ('Connection broken: IncompleteRead(5654407350 bytes read, 9491711103 more expected)', IncompleteRead(5654407350 bytes read, 9491711103 more expected))                                                                                                                                                              
idle: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 2.57G/2.57G [05:13<00:00, 8.83MB/s]
idle: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 3.32G/3.32G [04:04<00:00, 14.5MB/s]
idle: 100%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 896M/896M [06:26<00:00, 2.43MB/s]
idle:  37%|██████████████████████████████████████████████████▍                                                                                    | 5.27G/14.1G [11:43<19:41, 8.04MB/s]
Scenes:  96%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████▍     | 23/24 [33:22<01:27, 87.08s/scene]
(.venv) thoalst@computer:/mnt/vrdata/video_depth_inpainter$ 


























___________________________________________________________________________
  1) Recompute u_scale (if you changed training data or want it refreshed)

  source .venv/bin/activate
  python scripts/confidence/compute_u_scale.py \
    --config configs/confidence/precompute_u_scale.yaml

  2) Recompute geometry + labels (required because delta_u_tol/covis_band/u_scale_path changed)

  source .venv/bin/activate
  python scripts/confidence/precompute_confidence_geometry_labels_corpus.py \
    --config configs/confidence/precompute_geometry.yaml

  3) Train (longer + new lambdas)

  source .venv/bin/activate
  python scripts/confidence/train_confidence_net.py \
    --config configs/confidence/train.yaml

  4) Calibrate

  source .venv/bin/activate
  python scripts/confidence/calibrate_confidence_net.py \
    --config configs/confidence/calibrate.yaml

  5) Evaluate

  source .venv/bin/activate
  python scripts/confidence/eval_confidence_net.py \
    --config configs/confidence/eval.yaml

  Optional (only if SSM uses new confidence outputs):
  6) Precompute confidence predictions for SSM

  source .venv/bin/activate
  python scripts/confidence/precompute_confidence_predictions_splits.py \
    --config configs/confidence/precompute_confidence_predictions_splits.yaml