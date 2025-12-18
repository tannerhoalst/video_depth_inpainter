```shell
codex --model gpt-5.1-codex-max \
  --dangerously-bypass-approvals-and-sandbox \
  --search

python3 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip setuptools wheel
pip install --no-build-isolation -U --pre --extra-index-url https://download.pytorch.org/whl/nightly/cu130 "torch==2.10.0.dev20251210" "torchvision==0.25.0.dev20251210+cu130"
pip install --no-build-isolation -U --pre --extra-index-url https://download.pytorch.org/whl/nightly/cu130 .

source get_pretrained_models.sh

python scripts/depth_infer.py \
  /home/thoalst/Pictures/Screenshots/savannah-bond-4.jpg \
  --out /mnt/vrdata/depth_maps/depth_pro/savannah.png \
  --device cuda \
  --precision auto \
  --compile 

LD_LIBRARY_PATH=/home/thoalst/ffmpeg-8.0/lib:/home/thoalst/ffmpeg-8.0/lib64:$LD_LIBRARY_PATH \
PATH=/home/thoalst/ffmpeg-8.0/bin:$PATH \
python scripts/video_depth_infer.py \
  --video /home/thoalst/Videos/kendra.mp4 \
  --out-dir /mnt/vrdata/depth_maps/depth_pro \
  --format mp4 \
  --gpu-id 0 \
  --bitrate 10M \
  --gop 30 \
  --preset P5 \
  --surface-count 8 \
  --precision float16 \
  --compile
```

Project Title: Temporal Refinement of Metric Depth for VR via State-Space Models (Mamba)

Bullet Points for your Resume:

 - Designed a modular pipeline to convert SOTA monocular depth (Depth Pro) into temporally stable video depth for VR, eliminating flicker while preserving metric scale.

 - Engineered a custom "Confidence Discriminator" using texture-weighted stereo supervision to detect geometric anomalies in featureless regions (eg. white walls).

 - Implemented a Mamba (SSM) residual generator with state-passing for infinite-context inference, outperforming standard sliding-window approaches.

 - Solved "Identity Collapse" using a synthetic noise injection strategy and self-distillation, reducing temporal flicker energy (Eflicker​) by X% while maintaining <1% metric error.


```shell
source .venv/bin/activate

python scripts/data_prep_hypersim/prepare_hypersim.py \
  --hypersim-root /mnt/vrdata/depth_ground_truth/hypersim \
  --all-scenes \
  --cams cam_00 \
  --out-root /mnt/vrdata/depth_ground_truth/hypersim_prepared_cam00 \
  --write-poses \
  --workers 4 \
  --skip-existing

python scripts/precompute_dataset_depthpro.py \
  --rgb-dir /path/images \
  --gt-dir /path/gt_depth \
  --out-dir data/tartanair/depthpro \
  --prefix left \
  --save-invdepth \
  --format npy

python scripts/precompute_dataset_geometry.py \
  --depth-dir data/tartanair/depth_gt \
  --poses-npz data/tartanair/poses.npy \
  --intrinsics-npy data/tartanair/K.npy \
  --out-dir data/tartanair/depthpro \
  --prefix left \
  --also-next

python scripts/precompute_dataset_confidence_labels.py \
  --rgb-dir data/tartanair/rgb_left \
  --depth-pro-dir data/tartanair/depthpro \
  --gt-depth-dir data/tartanair/depth_gt \
  --mgt-dir data/tartanair/depthpro/m_gt \
  --mcovis-dir data/tartanair/depthpro/masks \
  --intrinsics-npy data/tartanair/K.npy \
  --baseline 0.12 \
  --out-dir data/tartanair/depthpro \
  --prefix left \
  --delta-u-tol 1.0 --tau-low 0.02 --tau-high 0.10 --d-low 0.25 --d-high 2.0

  Notes:
  - If covis masks are absent, c_covis defaults to ones.
  - GT depth file naming is expected as {prefix}_depth_XXXXXX.npy or same stem as RGB; adjust dirs to your layout.

python scripts/train_confidence_net.py \
  --rgb-dir data/tartanair/rgb_left \
  --depthpro-dir data/tartanair/depthpro \
  --labels-dir data/tartanair/depthpro/labels \
  --mgt-dir data/tartanair/depthpro/m_gt \
  --mcovis-dir data/tartanair/depthpro/masks \
  --intrinsics-npy data/tartanair/K.npy \
  --baseline 0.12 \
  --batch-size 4 --epochs 5 --lr 1e-3 \
  --save-dir checkpoints/confidence
```

dataprep scripts:
```shell
python scripts/data_prep/improved_hypersim_download.py

python scripts/data_prep/prepare_hypersim_unidepth.py \
  --in-root /mnt/vrdata/depth_ground_truth/hypersim \
  --out-root /mnt/vrdata/depth_ground_truth/hypersim_prepared \
  --target-size 518 \
  --low-factor 2
```

  - Build a TartanAir confidence dataset loader (src/confidence/data/
    tartanair_confidence.py): return triples (t−1,t,t+1) with RGB,
    DepthPro inv‑depth, GT depth mask, m_covis, and the label maps you just
    precomputed. Include intrinsics/B in the sample dict so calibration stays
    consistent.
  - Implement the Phase‑5 feature stack helper (src/confidence/utils/conf_features.py): given the loader outputs, produce the 10‑channel tensor
    (ρ_norm, gρ, temporal diffs, Y, gY, Y_diffs, gρ neighbors). Keep ρ_scale configurable.
  - Add the multi‑head ConfidenceNet (Phase‑6) in src/confidence/network/
    confidence_net.py: light UNet trunk with four heads (ĉ_depth, ĉ_stereo,
    ĉ_covis via sigmoid; ê_u via softplus/relu). Expose a small config
    dataclass for channel widths and dilations.
  - Write a training script (scripts/train_confidence_net.py): wire the
    loader, feature stack, losses from Phase‑7 (masked L1 for depth/stereo,
    BCE for covis, Huber for ê_u, smoothness + prior terms), and logging/ckpt
    hooks. Start with λ values from the doc.
  - Add quick eval/vis utilities: AUSE/calibration plots plus overlay
    renderings for confidence maps; optionally a temperature‑scaling script
    for Phase‑10.



  - Phase 1: Full TartanAir data setup/loader for intrinsics/baseline/poses
    (beyond the dataset stub); ensure multi-environment splits.
  - Phase 7 extras: Data augmentations (compression, exposure flicker, blur/
    noise/sharpen) and any covisibility masking options not yet wired.
  - Phase 8: Domain‑gap augmentation (corrupt RGB and optionally recompute
    DepthPro on augmented frames).
  - Phase 9: Evaluation utilities (AUSE/sparsification, calibration plots,
    downstream VR warp proxy metrics/visualizations).
  - Phase 10: Post‑hoc calibration/temperature scaling scripts for depth/
    stereo/covis heads (and optional ê_u scaling).
  - Runtime integration: hook c_final = ĉ_depth · ĉ_stereo · ĉ_covis into the
    VR warping/inpainting pipeline.



    › does our confidence_todo.md talk about right camera support? because it
  seems like that could be useful... (to not just generalize to the left)

  and also can you explain more about the multi sequence sampler? is that in
  our confidence_todo.md ? would that be useful to add?




ok, so i think we should make some updates to our confidence_todo.md docs.
i think we should make these improvements:
 
since we only need to use one camera (since we are no longer using stereo
warping between eyes) i think we should change our dataset to use apple's
hypersim dataset, instead of tartan air dataset.


codex resume 019b2af6-da71-7be0-a3ed-c587522a60bb

codex resume 019b303c-3484-7143-9755-14ba082220a9

  - Data/sampling (Phase 1 + Phase 8b)
      - Multi-sequence/multi-dataset sampler: interleave environments uniformly and balance TartanAir vs Hypersim in Stage 2 to avoid overfitting a single scene. (Phase 1 setup + Phase 8b training strategy)
      - Right-view support: add optional right-camera loading if you want stereo warps/left→right supervision; otherwise keep left-only. (Phase 1 data setup; optional extension)
  - Training loop upgrades (Phase 7 + Phase 8 + Phase 8b)
      - Augmentations: implement Phase 8 corruption (compression, exposure flicker, blur/noise/sharpen) applied before Y/gY/Y_diffs. (Phase 8)
      - Per-dataset loss routing: enable λ_stereo only for TartanAir batches; keep depth/covis on for all, down-weight in Stage 2. (Phase 8b strategy; uses Phase 7 losses)
      - Virtual vs real baseline config: allow virtual B for Hypersim label loading and real B for TartanAir. (Phase 1/4 setup + Phase 8b strategy)
      - Validation loop + best-checkpoint saving. (Phase 7 training loop hygiene)
  - Evaluation/metrics (Phase 9)
      - AUSE/sparsification + calibration plots (reliability/ECE) for ĉ_depth, ĉ_stereo, ĉ_covis; report per-dataset. (Phase 9)
      - VR proxy metrics: c_final gating → hole/occlusion area, artifact proxy, overlays/histograms. (Phase 9)
  - Calibration (Phase 10)
      - Temperature scaling for depth/stereo/covis logits; simple scale/bias fit for ê_u. (Phase 10)
  - Runtime integration (Phase 9 runtime usage)
      - Wire c_final = ĉ_depth · ĉ_stereo · ĉ_covis into the VR warping/inpainting pipeline and expose thresholds.
  - Docs/code sync (cross-cutting; Phase 8b narrative)
      - Reflect staged training (Hypersim pretrain → TartanAir fine-tune) in scripts/configs/README and keep notes aligned with the implemented flow.











  What’s aligned / implemented:

  - DepthPro → training IO contract matches the doc
      - scripts/precompute_dataset_depthpro.py:1 writes left_depth_%06d.npy (+ optional invdepth/
        left_invdepth_%06d.npy and m_gt/left_m_gt_%06d.npy), which is what src/confidence/
        dataset_confidence.py:155 loads.
      - scripts/precompute_dataset_confidence_labels.py:1 writes labels/
        left_{c_depth,c_stereo,c_covis,w_text,w_disp,e_u}_%06d.npy + meta/left_sigma_rho.npy, which is what src/
        confidence/dataset_confidence.py:179 loads (and _load_sigma_rho reads from labels_dir.parent/meta/...).
  - Multi-sequence + multi-dataset sampling + batch tagging for Stage 2 is implemented
      - src/confidence/data/multi_sampler.py:117 does “dataset by weight → env uniformly → frames uniformly”.
      - scripts/train_confidence_net.py:80 gates stereo loss to only the datasets you list in --stereo-datasets
        (so Hypersim batches get λ_stereo=0 automatically when mixed).

  What was missing and is now added (but still needs your layout/manifest to actually run Hypersim pretrain):

  - Hypersim support (raw loader parallel to TartanAir)
      - Added src/confidence/data/hypersim.py with HypersimSequence/HypersimFrameDataset (intrinsics + poses +
        virtual baseline; optional right view).
  - “Right-view optionality” hooks
      - Extended src/confidence/dataset_confidence.py:47 to optionally load rgb_right_seq and (center-frame)
        depth_right_gt.
      - Exposed this through training args/manifest parsing in scripts/train_confidence_net.py:147 and scripts/
        train_confidence_net.py:245.

  What is still not implemented (so I cannot claim “Hypersim is fully implemented” yet):

  - No Hypersim manifest generator / no canonical Hypersim preprocessed folder convention in code.
      - The trainer supports a manifest, but you still need to create it.
  - No Hypersim-specific precompute orchestration.
      - The precompute scripts are generic (good), but there’s no wrapper that walks Hypersim scenes and runs
        them consistently into your chosen data/{dataset}/{env}/... structure.
  - No Stage 1/Stage 2 “scheduler” logic baked into training.
      - You run Stage 1 vs Stage 2 by changing --dataset-weights, LR, and which sequences are in the manifest.

  If you tell me your intended Hypersim prepared layout (per scene: where RGB left/right, GT depth, K, poses
  live) and your desired output layout for depthpro_dir/labels_dir/mcovis_dir, I can:

  - generate a manifest.json automatically, and
  - add a small “precompute all scenes” driver for Hypersim + TartanAir so everything exactly matches the doc paths you updated.






$ .venv/bin/pip install h5py




   Precompute everything for all prepared sequences

  - scripts/precompute_confidence_corpus.py runs DepthPro precompute + geometry masks + label
    generation for every sequence folder under a root (parallel workers, skip-existing).

  Example (Hypersim prepared root):

  PYTHONPATH=src .venv/bin/python scripts/precompute_confidence_corpus.py \
    --root /mnt/vrdata/depth_ground_truth/hypersim_prepared_cam00 \
    --workers 4 \
    --skip-existing

   Generate Stage 1 / Stage 2 manifests automatically

  - scripts/build_stage_manifests.py writes:
      - stage1_hypersim.json (Hypersim only)
      - stage2_mix.json (TartanAir + optional Hypersim)

  Example:

  PYTHONPATH=src .venv/bin/python scripts/build_stage_manifests.py \
    --out-dir manifests/confidence \
    --hypersim-root /mnt/vrdata/depth_ground_truth/hypersim_prepared_cam00 \
    --tartanair-root /mnt/vrdata/depth_ground_truth/tartanair_prepared \
    --stage2-include-hypersim

  I added these scripts:

  - scripts/precompute_confidence_sequence.py
  - scripts/precompute_confidence_corpus.py
  - scripts/build_stage_manifests.py


