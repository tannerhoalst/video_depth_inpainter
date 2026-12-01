# Video Depth Inpainter · 2D video to stereoscopic 3D

Convert an ordinary 2D video into a **side-by-side 3D video** for a VR headset or 3D player. The original footage becomes the left-eye view. The pipeline generates a second view from a few centimeters to the right, then saves the synchronized pair in **[ LEFT | RIGHT ]** order.

![Four synchronized views of a moving forest shot. Top left is the input video (left eye), top right is estimated left-eye depth, bottom left is the warped right eye, and bottom right is the inpainted right eye.](docs/media/forest-stages.webp)

**Watch the edges of the nearest trunks.** In the depth map, warmer colors mark closer surfaces. Shifting the left-eye pixels to the right-eye viewpoint exposes gaps along the trunks. The bottom row shows those gaps before and after M2SVid fills them.

The four panels share the same center crop. The stereo download preserves the full width of each eye. [Download the silent stereo MP4](docs/media/forest-stereo.mp4?raw=true) · [Original forest footage on Mixkit](https://mixkit.co/free-stock-video/forest-with-rugged-and-mossy-tree-trunks-50853/)

## How it works

1. **Estimate distance.** Depth Pro estimates how far each pixel is from the camera.
2. **Render the right eye.** A virtual camera shifts the viewpoint slightly to the right. Nearby objects shift farther across the image than distant ones. That difference gives the viewer a sense of depth.
3. **Fill newly visible regions.** Imagine the camera moving just far enough to see behind a fence post. The renderer marks the newly exposed strip of background. M2SVid uses the surrounding video frames to fill regions like this, and its complete prediction becomes the right-eye frame.

The garden example shows the original video, estimated depth, and finished stereo pair together. [View the garden walkthrough](docs/media/garden-preview.webp) · [Download the garden stereo video](docs/media/garden-stereo.mp4?raw=true)

## Convert a video

After installing the models, run this command from the repository root with your own video. [Installation and model downloads](docs/commands/installation_commands.md)

```bash
.venv/bin/python scripts/run_stereo_pipeline.py \
  --input clip.mp4 \
  --output clip_3d.mp4 \
  --release configs/pipeline/production.yaml \
  --video-backend pyav
```

Open `clip_3d.mp4` in your player and select **Full Side-by-Side (left eye first)**. To see how the conversion works on your clip, add `--save-stages` to export the depth map, the first right-eye render, the regions marked for filling, and the completed right eye as videos.

## The PyTorch training project

When a frame-by-frame depth estimate changes between frames, a stationary object can appear to move toward and away from the viewer. This repository includes a **temporal depth smoother** trained in PyTorch to correct that flicker. It learns from short video clips with ground-truth depth and is evaluated against simple smoothers on held-out camera trajectories.

The default converter uses Depth Pro directly. The learned smoother is a separate experiment you can explore in the [model code](src/temporal_depth/model.py), [training losses](src/temporal_depth/losses.py), and [evaluation notes](docs/temporal_depth_stabilizer.md).

For more detail on how a frame becomes a stereo pair, see the [system architecture](docs/architecture.md) and [stereo rendering geometry](docs/geometry.md).
