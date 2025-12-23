Setup and installation:
```shell
python3 -m venv .venv
source .venv/bin/activate

pip install ninja setuptools wheel packaging
pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu130 -U
pip install --no-build-isolation -U --pre --extra-index-url https://download.pytorch.org/whl/nightly/cu130 -e .

source get_pretrained_models.sh
pip install tartanair
```
Visualization:
```shell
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

ConfidenceNet pipeline commands

Data prep (Hypersim scenes):
```shell
source .venv/bin/activate

python scripts/data_prep_hypersim/improved_hypersim_download.py \
  --root /mnt/vrdata/depth_ground_truth/hypersim \
  --scenes ai_001_001,ai_001_002 \
  --workers 8

python scripts/data_prep_hypersim/prepare_hypersim.py \
  --hypersim-root /mnt/vrdata/depth_ground_truth/hypersim \
  --all-scenes \
  --cams cam_00 \
  --out-root /mnt/vrdata/depth_ground_truth/hypersim_prepared_cam00 \
  --write-poses \
  --workers 4 \
  --skip-existing
```

Data prep (TartanAir sequences):
```shell
source .venv/bin/activate
pip install tartanair

python scripts/data_prep_tartanair/download_tartanairv2.py \
  --root /mnt/vrdata/depth_ground_truth/tartanair \
  --scenes ArchVizTinyHouseDay,Office \
  --difficulties easy \
  --modalities image,depth \
  --cameras lcam_front \
  --workers 8

python scripts/prepare_tartanair.py \
  --tartanair-root /mnt/vrdata/depth_ground_truth/tartanair \
  --out-root /mnt/vrdata/depth_ground_truth/tartanair_prepared \
  --camera lcam_front \
  --workers 4 \
  --skip-existing \
  --fx 320 --fy 320 --cx 320 --cy 320
```


Precompute (corpus of prepared sequences):
```shell
source .venv/bin/activate

python scripts/confidence/precompute_confidence_corpus.py \
  --root /mnt/vrdata/depth_ground_truth/hypersim_prepared_cam00 \
  --pattern "*" \
  --workers 4 \
  --prefix left \
  --delta-u-tol 1.0 \
  --gpu-id 0 \
  --precision auto \
  --occlusion-tol 0.01 \
  --min-depth 0.0001 \
  --tau-low 0.02 \
  --tau-high 0.10 \
  --d-low 0.25 \
  --d-high 2.0 \
  --eps 1e-8 \
  --skip-existing

# Optional toggles:
# --also-next
# --compile
# --no-save-invdepth
# --no-depthpro
# --no-geometry
# --no-labels
# --dry-run
# --fail-fast
```

Build Stage 1/Stage 2 manifests:
```shell
source .venv/bin/activate

python scripts/build_stage_manifests.py \
  --out-dir manifests/confidence \
  --hypersim-root /mnt/vrdata/depth_ground_truth/hypersim_prepared_cam00 \
  --tartanair-root /mnt/vrdata/depth_ground_truth/tartanair_prepared \
  --stage2-include-hypersim
```

Train Stage 1 (Hypersim pretrain):
```shell
source .venv/bin/activate

python scripts/train_confidence_net.py \
  --manifest manifests/confidence/stage1_hypersim.json \
  --batch-size 4 --epochs 5 --lr 1e-3 \
  --lambda-stereo 0.0 \
  --augment \
  --save-dir checkpoints/confidence_stage1
```

Train Stage 2 (TartanAir fine-tune):
```shell
source .venv/bin/activate

python scripts/train_confidence_net.py \
  --manifest manifests/confidence/stage2_mix.json \
  --batch-size 4 --epochs 5 --lr 5e-4 \
  --stereo-datasets tartanair \
  --augment \
  --save-dir checkpoints/confidence_stage2
```

Calibrate (temperature scaling + e_u scale/bias):
```shell
source .venv/bin/activate

python scripts/confidence/calibrate_confidence_net.py \
  --ckpt checkpoints/confidence_stage2/confnet_epoch004.pt \
  --manifest manifests/confidence/stage2_mix.json \
  --out calibrations/confidence_stage2.json
```

Evaluate (metrics + plots):
```shell
source .venv/bin/activate

python scripts/confidence/eval_confidence_net.py \
  --ckpt checkpoints/confidence_stage2/confnet_epoch004.pt \
  --manifest manifests/confidence/stage2_mix.json \
  --calibration calibrations/confidence_stage2.json \
  --plot-dir reports/confidence/plots \
  --curves-out reports/confidence/curves.npz \
  --out reports/confidence/metrics.json
```

• Viewed Image
  └ reports/confidence/plots/hist_c_final.png

─ Worked for 5s ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

• Here’s how I read it:

  - Almost all mass is between ~0.02 and ~0.18, with the peak around ~0.10–0.12.
  - There’s essentially nothing above ~0.2, which explains the tiny warp_fraction at a 0.5 threshold.
  - This is expected for a product of three confidences; even moderately high per‑head scores collapse to a much lower product.

  Interpretation: if you want a meaningful gating rate, you’ll likely need a much lower --c-final-threshold (e.g., 0.1–0.2). You can tune this based on the histogram so that the right tail matches the
  fraction of frames you’re willing to warp. If you want, I can add a line to the histogram showing the chosen threshold and the fraction above it.


codex resume 019b4653-1247-7252-b45c-2b3f67555ac6

right now you evaluated on the same manifest you trained/calibrated on, so these numbers are probably optimistic.

  - set up a clean train/val/test manifest split and pick a sensible c_final threshold from the histogram.
  - Sweep thresholds (e.g., 0.02 → 0.5) and record warp_fraction, mean_eu_warp, and mean_covis_in_warp from
    scripts/confidence/eval_confidence_net.py.
  - Pick the threshold at the knee of the curve where warp_fraction rises but mean_eu_warp is still
    acceptable.



