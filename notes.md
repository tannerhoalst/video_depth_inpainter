  You are working in /mnt/vrdata/ml-depth-pro (workspace-write, no network). Build
  a new inference module that runs the full pipeline on a video:

  1. Depth Pro per frame
  2. ConfidenceNet per frame (using pre-trained checkpoint + optional calibration)
  3. SSM refiner full‑sequence refinement
  4. Output per‑frame depth as .npy or .npz, and a visualization .mp4 (inferno
     colormap)

  Use visualization_scripts/video_depth_infer.py as a reference for MP4 encoding
  (NVENC) and inferno colormap.

  Requirements:

  - Create a new folder, e.g. inference/ssm_refine_video/ with a single CLI script
    (e.g. run_ssm_refiner_video.py) and any helpers.
  - The script should accept:
      - --video, --out-dir, --gpu-id
      - Depth Pro options (precision/compile)
      - ConfidenceNet checkpoint path (--confnet-ckpt) and optional calibration
        JSON (--confnet-calibration)
      - SSM refiner checkpoint path (--ssm-ckpt)
      - output format choice (--format npy|npz|mp4|both)
      - option to save intermediate maps (depth, confidence)
  - Pipeline:
      - Decode video (reuse VPF in visualization_scripts/video_depth_infer.py or
        fall back to frame extraction).
      - Run Depth Pro on each frame → depth (meters) and invdepth.
      - For ConfidenceNet: build features using
        confidence.utils.conf_features.build_confidence_feature_stack (needs
        triplets t-1,t,t+1). Use border handling by duplicating edge frames.
      - Run ConfidenceNet → c_depth/c_covis/e_u; apply calibration if provided
        using confidence.utils.conf_calibration.apply_calibration.
      - Build SSMInputs with rho_pro, conf_depth, conf_covis, err_u (from e_u),
        f_flicker and r_warp as zeros (unless you want to compute them).
      - Run SSMRefiner on full sequence (no chunking) using the new full‑sequence
        training/inference behavior.
      - Save refined depth (meters) per frame to .npy or .npz.
      - Create an inferno MP4 visualization of refined depth (like
        video_depth_infer.py does).

  Notes:

  - Inputs for SSM are in inverse depth rho (1/(depth+eps)).
  - For visualization, use refined depth 1/(rho+eps) to get meters.
  - Use SSMRefinerConfig() and load from checkpoint.
  - Keep it explicit: no auto inference without flags.
  - Keep non‑streaming (full sequence) logic.

  Deliverables:

  - New folder + script.
  - Any minimal helper functions or reuse of existing code.
  - Update docstring/comments if needed.



________________________________________________________________________________________________________



  Remaining work / improvements to hit objectives
- Add motion‑compensated temporal stability metric (goal 1/2) and baseline comparisons (Depth Pro, EMA).
- Add state decay + reset logic (goal 4/10).


Implement a streaming dataset + new script scripts/ssm/train_ssm_refiner_streaming.py, keep full‑sequence in the existing script, and remove --clip-len

________________________________________________________________________________________________________

q: 
so if we train on clips that are only 100 frames, or approximatly 3.x seconds, do you think that will still be able to generalize 
to longer clips, when we want to run video depth estimation on clips that are multiple minutes? or should i look into finding longer 
datasets?

a:
Short clips can still generalize to long videos for local temporal refinement (flicker reduction, residual correction) because most cues are short‑range. But long‑run stability (drift, slow bias, state
  saturation) is not guaranteed if you never train on long sequences.

  What to expect with 100‑frame training:

  - Good at short‑term smoothing and motion consistency.
  - Risk of long‑term drift or state “memory effects” over minutes.

  You don’t necessarily need longer GT datasets, but you should add long real‑video self‑training (Stage 3 in docs/ssm_todo.md) to teach stability over minutes:

  - Use unlabeled long clips.
  - Losses: L_static, L_edge_static, strong anchor/res‑gate.
  - This specifically targets edge boiling and drift over long runs.

  So: training on 100‑frame Hypersim is fine for core behavior, but I’d still add long real‑video self‑training and long‑run evals before trusting multi‑minute outputs. If you want, I can help set up a
  long‑clip evaluation script or a self‑training loop that streams through real footage.



  __________________________________________________________________________________________________________

things left to implement:

interiornet dataset download and prep scripts

qualitative inference comparsions in the evaluation ending