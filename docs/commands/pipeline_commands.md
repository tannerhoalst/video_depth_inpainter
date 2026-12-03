# Convert a video

Run from the repository root after installing the CUDA environment and model weights. The converter treats the decoded video as the left eye, renders a second view, and uses M2SVid to complete it. [Installation](installation_commands.md)

```bash
.venv/bin/python scripts/run_stereo_pipeline.py \
  --input clip.mp4 --output clip_Full_SBS.mp4 \
  --release configs/pipeline/production.yaml --video-backend pyav
```

Open the MP4 in a stereo player and select **Full Side-by-Side, left eye first**. Each eye has the full working resolution. The PyAV backend writes H.264 MP4 and carries compatible source audio. The FFmpeg backend also supports archival MKV output and an additional viewable MP4.

## Select depth and outputs

| Option | Effect |
| --- | --- |
| `--depth-smoother rgbd-symmetric` | Apply the bundled five-frame smoother to metric Depth Pro estimates. Raw Depth Pro is the default. |
| `--depth-smoother rgbd-posthoc` | Use the second frozen checkpoint for comparison. |
| `--right-output clip_right.mp4` | Also export the generated right eye on its own. |
| `--save-stages` | Save synchronized stage videos, their manifest, and the raw working files. |
| `--max-frames 48` | Process the first 48 frames for a short preview. |
| `--working-width 0` | Keep the source width. The default working width is 1280 pixels. |
| `--resume` | Reuse verified stages from an interrupted run with matching input and settings. |

With `--save-stages`, the example writes `clip_Full_SBS_stages/` beside the output. Watch `left_depth.mp4` for flicker, `right_warp.mp4` for holes after the viewpoint shift, `inpaint_mask.mp4` for the pixels marked for completion, and `right_inpainted.mp4` for the finished eye. `left.mp4` provides the synchronized source. The depth video is colorized for viewing. The raw work directory contains depth values in metres.

The default release uses M2SVid’s full predicted frame. For an experiment that retains the warped pixels outside the edit mask, select `configs/pipeline/masked_exact_right_ablation.yaml` and give the output a separate filename. [Smoother results](../temporal_depth_stabilizer.md) · [Composition modes](../inpainter.md)

## Generate a stereo video from a text prompt

On a workstation with H3 and its ComfyUI environment installed, generate the left video and pass it directly to the converter.

```bash
.venv/bin/python scripts/generate_vr_video.py \
  --prompt "A slow camera move along a garden path, with gently moving leaves." \
  --output garden_Full_SBS.mp4 --save-stages
```

The command starts the local H3 service if needed, releases its GPU memory after generation, and then runs stereo conversion. Use `--h3-root` if H3 is installed outside `~/AI/minimax-h3`. Use `--prompt-file scene.txt` for a longer description or `--dry-run` to inspect the settings. To continue the same job, repeat the command with `--resume`. The prompt, settings and generated source are stored beside the output in a hidden run directory.

For alternative depth or right-eye models, see the [backend comparisons](../benchmarks/video_backends.md).
