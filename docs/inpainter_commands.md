Z-based depth warping:
```shell
# (left → right):
python -m warping.warp_video \
    --left-video /path/to/left.mp4 \
    --depth-npz /path/to/depth.npy \
    --output-dir /path/to/out \
    --baseline 0.065 \
    --device cuda

# (right → left):
python -m warping.warp_video \
    --right-video /path/to/right.mp4 \
    --depth-npz /path/to/depth.npz \
    --output-dir /path/to/out \
    --baseline 0.065 \
    --device cuda
```
