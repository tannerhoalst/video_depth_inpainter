# Documentation

Start with [Convert a video](commands/pipeline_commands.md) to turn a rectangular left-eye video into a full side-by-side stereo MP4. For a finished example, download the [forest stereo clip](media/forest-stereo.mp4?raw=true) and select **Full Side-by-Side, left eye first** in your player.

## Run the project

| Task | Guide |
| --- | --- |
| Set up Python, CUDA, and model weights | [Installation](commands/installation_commands.md) |
| Convert a video, select a depth smoother, or save intermediate frames | [Video conversion](commands/pipeline_commands.md) |
| Use a text prompt as the video source | [Prompt-to-stereo workflow](commands/pipeline_commands.md#generate-a-stereo-video-from-a-text-prompt) |
| Convert a photograph or illustration | [Still images](images.md) |
| Prepare data, train the PyTorch smoother, and interpret its results | [Temporal depth training](temporal_depth_stabilizer.md) |

## Understand the implementation

- [Architecture](architecture.md) follows a frame from depth estimation to the generated right eye.
- [Stereo geometry](geometry.md) defines camera coordinates, disparity, visibility, and masks.
- [Inpainting](inpainter.md) describes M2SVid conditioning, frame composition, and temporal overlap.
- [Data and artifacts](data.md) defines the training inputs and cache contracts.
- [Implementation status](implementation_status.md) tracks what ships and the open research questions. [Evaluation](evaluation.md) defines the quality criteria.

## Inspect the evidence

- [Smoother experiments](temporal_depth_stabilizer.md#four-epoch-symmetry-experiment) compare learned and fixed weights on synthetic depth and real stereo renders.
- [Video backend comparisons](benchmarks/video_backends.md) cover DepthDirector, Metric Video Depth Anything, StereoCrafter2, and depth-estimation performance.
- [Inpainting spatial-context audit](benchmarks/inpainting_spatial_context.md) compares tile sizes, overlap, and mask dilation.
- [Stereo dataset audit](benchmarks/stereo_dataset_audit.md) documents the calibration and synchronization checks on the paired recordings.
- [Garden walkthrough](media/garden-preview.webp) and [garden stereo MP4](media/garden-stereo.mp4?raw=true) provide a second viewing example.
