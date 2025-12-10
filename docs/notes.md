```shell
codex --model gpt-5.1-codex-max \
  --dangerously-bypass-approvals-and-sandbox \
  --search 

python3 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip setuptools wheel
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






 so i have made some changes to out pyproject.toml that the repo was originally using.

 before pyproject.toml only had this: 

 dependencies = [
    "torch",
    "torchvision",
    "timm",
    "numpy<2",
    "pillow_heif",
    "matplotlib",
]

but now ive updated it has some of these new changes: 

dependencies = [
    "torch>=2.10.0.dev",
    "torchvision>=0.25.0.dev",
    "xformers",
]

im wondering if we should make any changes to the depth pro repo, so that it can leverage these new requirements we have, so that it can run much faster and much more efficient? for example using xformers attention, making use of the latest version of pytorch, etc. 

normally i run the scripts using these commands: 

python3 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip setuptools wheel
pip install --no-build-isolation -U --pre --extra-index-url https://download.pytorch.org/whl/nightly/cu130 .

source get_pretrained_models.sh

python scripts/depth_infer.py /home/thoalst/Pictures/Screenshots/savannah-bond-4.jpg --out /mnt/vrdata/depth_maps/depth_pro/savannah.png


could you help me make these changes to the depth pro repo, so that it runs much more efficently, and makes use of the latest utilities/requirements we now have available to us