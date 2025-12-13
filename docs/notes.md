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
python scripts/precompute_depthpro_vr.py \
  --video path/to/input.mp4 \
  --out-dir tmpdepthpro_phase0 \
  --gpu-id 0
```


can you help me review my plan to turn apple's depth pro model (per frame depth estimation) into a video depth estimation model? please review this plan as if i am a junior ai researcher and you are a senior researcher. imagine i am submitting this plan... do you think it will work? do you think there are any improvements that need to be made? :

part 1: docs/confidence_todo.md

part 2: docs/ssm_todo.md

please read the full files for both part 1 and part 2, so you can get the full understanding. 