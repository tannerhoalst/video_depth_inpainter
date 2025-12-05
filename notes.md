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

LD_LIBRARY_PATH=/home/thoalst/ffmpeg-8.0/lib:$LD_LIBRARY_PATH \
python scripts/video_depth_infer.py \
    --video /mnt/vrdata/clips/natngfkenziedan_8kvr265/natngfkenziedan_8kvr265_left_flat_2880x2688_h265_clip10.mp4 \
    --out-dir /mnt/vrdata/depth_maps/depth_pro \
    --format mp4 \
    --hwaccel cuda



LD_LIBRARY_PATH=/home/thoalst/ffmpeg-8.0/lib:/home/thoalst/ffmpeg-8.0/lib64:$LD_LIBRARY_PATH \
PATH=/home/thoalst/ffmpeg-8.0/bin:$PATH \
python scripts/video_depth_infer.py \
    --video /mnt/vrdata/clips/natngfkenziedan_8kvr265/natngfkenziedan_8kvr265_left_flat_2880x2688_h265_clip10.mp4 \
    --out-dir /mnt/vrdata/depth_maps/depth_pro \
    --format mp4 \
    --gpu-id 0 \
    --bitrate 10M \
    --gop 30 \
    --preset P4 \
    --surface-count 8


LD_LIBRARY_PATH=/home/thoalst/ffmpeg-8.0/lib:/home/thoalst/ffmpeg-8.0/lib64:$LD_LIBRARY_PATH \
/home/thoalst/ffmpeg-8.0/bin/ffmpeg \
    -f hevc -r 59.94 -fflags +genpts \
    -i /mnt/vrdata/depth_maps/depth_pro/natngfkenziedan_8kvr265_left_flat_2880x2688_h265_clip10_depth.mp4 \
    -c copy /mnt/vrdata/depth_maps/depth_pro/natngfkenziedan_8kvr265_left_flat_2880x2688_h265_clip10_depth_muxed.mp4
```

 "scale_npp=format=rgb24,hwdownload,format=rgb24",

LD_LIBRARY_PATH=/home/thoalst/ffmpeg-8.0/lib:$LD_LIBRARY_PATH \
ffmpeg -hide_banner -h filter=scale_npp | grep -i outfmt -A3


switch the script back to the GPU-only colorspace path.


LD_LIBRARY_PATH=$HOME/ffmpeg-8.0/lib:$LD_LIBRARY_PATH \
ffmpeg -hide_banner -filters | grep scale_npp

LD_LIBRARY_PATH=$HOME/ffmpeg-8.0/lib:$LD_LIBRARY_PATH \
ffmpeg -hide_banner -h filter=scale_npp | grep -i -E 'out|output|formats' -A3



LD_LIBRARY_PATH=$HOME/ffmpeg-8.0/lib:$LD_LIBRARY_PATH \
ffmpeg -v error \
    -init_hw_device cuda=cuda -filter_hw_device cuda \
    -f lavfi -i testsrc2=s=64x64 \
    -frames:v 1 \
    -vf "format=nv12,hwupload,scale_npp=format=rgba,hwdownload,format=rgba" \
    -f null -
echo $?