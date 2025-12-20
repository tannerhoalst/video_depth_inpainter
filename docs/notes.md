Setup and installation:
```shell
python3 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip setuptools wheel
pip install --no-build-isolation -U --pre --extra-index-url https://download.pytorch.org/whl/nightly/cu130 "torch==2.10.0.dev20251210" "torchvision==0.25.0.dev20251210+cu130"
pip install --no-build-isolation -U --pre --extra-index-url https://download.pytorch.org/whl/nightly/cu130 .

source get_pretrained_models.sh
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

python scripts/prepare_tartanair.py \
  --tartanair-root /mnt/vrdata/depth_ground_truth/tartanair \
  --out-root /mnt/vrdata/depth_ground_truth/tartanair_prepared \
  --camera lcam_front \
  --include-right \
  --workers 4 \
  --skip-existing
```

Precompute (single prepared sequence, wrapper pipeline):
```shell
source .venv/bin/activate

python scripts/confidence/precompute_confidence_sequence.py \
  --seq-dir /mnt/vrdata/depth_ground_truth/hypersim_prepared_cam00/ai_001_002_cam_00 \
  --prefix left \
  --delta-u-tol 1.0 \
  --skip-existing
```

Precompute (corpus of prepared sequences):
```shell
source .venv/bin/activate

python scripts/confidence/precompute_confidence_corpus.py \
  --root /mnt/vrdata/depth_ground_truth/hypersim_prepared_cam00 \
  --pattern "*" \
  --workers 4 \
  --skip-existing
```

Precompute (manual per-step scripts):
```shell
source .venv/bin/activate

python scripts/confidence/precompute_dataset_depthpro.py \
  --rgb-dir /path/images \
  --gt-dir /path/gt_depth \
  --out-dir data/tartanair/depthpro \
  --prefix left \
  --save-invdepth \
  --format npy

python scripts/confidence/precompute_dataset_geometry.py \
  --depth-dir data/tartanair/depth_gt \
  --poses-npz data/tartanair/poses.npy \
  --intrinsics-npy data/tartanair/K.npy \
  --out-dir data/tartanair/depthpro \
  --prefix left

python scripts/confidence/precompute_dataset_confidence_labels.py \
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
