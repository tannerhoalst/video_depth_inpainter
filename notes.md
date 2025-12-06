```shell
codex --model gpt-5.1-codex-max \
  --dangerously-bypass-approvals-and-sandbox \
  --search 

python3 -m venv .venv
source .venv/bin/activate

pip install -e . --extra-index-url https://download.pytorch.org/whl/cu130
pip install pycuda --no-build-isolation
pip install PyNvVideoCodec --no-build-isolation


source get_pretrained_models.sh   # Files will be downloaded to `checkpoints` directory.

python scripts/depth_infer.py /home/thoalst/Pictures/Screenshots/savannah-bond-4.jpg --out /mnt/vrdata/depth_maps/depth_pro/savannah.png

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
    --surface-count 8
```