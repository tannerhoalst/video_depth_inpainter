```shell
codex --model gpt-5.2-codex-max \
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
```


can you help me review my plan to turn apple's depth pro model (per frame depth estimation) into a video depth estimation model? please review this plan as if i am a junior ai researcher and you are a senior researcher. imagine i am submitting this plan... do you think it will work? do you think there are any improvements that need to be made? :

part 1: docs/confidence_todo.md

part 2: docs/ssm_todo.md

please read the full files for both part 1 and part 2, so you can get the full understanding. 