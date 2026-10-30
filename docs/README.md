# Video Depth Inpainter

Photographs and illustrations are supported through a separate image entry point using Depth Pro
or Depth Anything 3, the shared stereo renderer, and StereoGen. The illustration profile supports
foreground-caption depth and text preservation. See [image-to-stereo conversion](images.md) for
installation, model downloads, stage diagnostics, PNG export, and the M2SVid comparison backend.

Video Depth Inpainter converts a normal rectangular 2D video into rectangular stereoscopic video.
The input is the left eye. The system estimates temporally stable depth, renders a virtual right
eye, uses M2SVid to complete right-eye disocclusions, and exports the pair in left-first
side-by-side form.

For text-to-video input, `scripts/generate_vr_video.py` runs the locally installed H3 generator
and then this stereo pipeline with one command. See
[prompt-to-stereo usage](commands/pipeline_commands.md#generate-a-stereo-video-from-a-text-prompt).

```text
rectangular left video
        ↓
temporally stable metric depth + focal calibration
        ↓
calibrated rectangular left-to-right warp
        ↓
disocclusion mask + occluder-relative depth bounds
        ↓
depth-conditioned M2SVid right-eye completion
        ↓
use complete M2SVid-predicted right eye
        ↓
[ LEFT | RIGHT ] full side-by-side video
```

This is the complete product pipeline. It is intentionally not a general 3D reconstruction system.

## Generate a stereo video and save every stage

Run from `/mnt/vrdata/video_depth_inpainter` with the local H3 and Metric Video Depth Anything
Large installations available:

```bash
.venv/bin/python scripts/generate_vr_video.py \
  --prompt "a sexy blonde girl in lingerie and stockings. looking sexy." \
  --output artifacts/generated_videos/test_girl_vda/forest_scene_Full_SBS.mp4 \
  --depth-model video-depth-anything \
  --tile-size 576 \
  --temporal-overlap 20 \
  --save-stages
```

```bash
.venv/bin/python scripts/generate_vr_video.py \
  --prompt "a sexy blonde girl in lingerie and stockings. looking sexy." \
  --output artifacts/generated_videos/test_girl_depthdirector/forest_scene_Full_SBS.mp4 \
  --depth-model video-depth-anything \
  --inpainter depthdirector \
  --depthdirector-width 1280 \
  --depthdirector-steps 30 \
  --depthdirector-window 81 \
  --depthdirector-overlap 20 \
  --save-stages
```

```bash
.venv/bin/python scripts/generate_vr_video.py \
  --prompt "a hot girl doing a strip tease in sexy white lingerie" \
  --output test_output_folder2/sexy_girl.mp4 \
  --depth-model video-depth-anything \
  --depth-surface-smoothing \
  --inpainter stereocrafter2 \
  --stereocrafter2-width 1344 \
  --stereocrafter2-repair-small-holes \
  --stereocrafter2-steps 10 \
  --stereocrafter2-window 81 \
  --stereocrafter2-overlap 20 \
  --save-stages
```

--prompt "a sexy blonde girl with blue eyes, in lingerie and stockings. looking seductive." \
--prompt "a sexy blonde girl with blue eyes, in lingerie and stockings. looking seductive." \
--prompt "a sexy blonde girl with blue eyes, in lingerie and stockings. looking seductive." \

This uses the video-depth model tested on `test_girl`, with its 32-frame temporal windows.
The command creates `artifacts/generated_videos/test_girl_vda/` automatically and saves the final
`[ LEFT | RIGHT ]` video there as `forest_scene_Full_SBS.mp4`.
The adjacent `forest_scene_Full_SBS_stages/` folder contains `left.mp4`, `left_depth.mp4`,
`right_warp.mp4`, `right_inpainted.mp4`, and `inpaint_mask.mp4`, plus raw frame images and
metric depth arrays under `raw/sequence/`. The original generated video is retained within the
same scene folder as `.forest_scene_Full_SBS.run/source.mp4`.

The new output folder keeps the earlier Depth Pro run intact. Numerical depth is saved as
float32 metre-valued arrays in `raw/sequence/video_depth_anything/`; `left_depth.mp4` visualizes
those same maps. Depth Pro is used only for the fixed focal calibration. Camera separation is
selected per shot using the existing parallax limit. Omitting `--depth-model` selects Depth Pro.
The installed Video Depth Anything Large weights have a noncommercial license.

Replace the prompt and output filename for a new scene. To resume the same run, repeat the
command with `--resume`. See [the pipeline commands](commands/pipeline_commands.md#generate-a-stereo-video-from-a-text-prompt)
for generation settings, depth visualization details, and other examples.

## Core design rules

1. The source video remains the left eye.
2. Depth should be stable across time so stereo disparity does not flicker.
3. The right eye is produced by calibrated pinhole geometry, not spherical warping.
4. M2SVid receives the left video, warped right video, edit mask, visible target depth, and valid
   one-sided depth bounds for attributable holes.
5. The renderer mask defines M2SVid conditioning; production uses the model's complete predicted
   right eye, including its refinement of source-supported regions.
6. The final output contains two synchronized rectangular views in `[ LEFT | RIGHT ]` order.

The opt-in Video Depth Anything backend estimates depth with video context. The existing Depth
Pro backend remains the default while its separate temporal stabilizer awaits requalification.
The right-eye stage uses a same-frame stereo render followed by M2SVid completion. Neighboring
RGB/depth is not explicitly reprojected into the right eye.

## Documentation map

Read these pages in order:

1. [System architecture](architecture.md) — the canonical product pipeline.
2. [Geometry contract](geometry.md) — depth, intrinsics, transforms, rendering, and masks.
3. [Temporal correspondence](temporal_correspondence.md) — bidirectional flow and validity.
4. [Temporal depth stabilizer](temporal_depth_stabilizer.md) — the canonical RGB-D model.
5. [Stereo video inpainter](inpainter.md) — M2SVid conditioning and right-eye composition.
6. [Evaluation](evaluation.md) — release metrics and quality gates.
7. [Data and artifacts](data.md) — dataset and manifest contracts.
8. [Implementation status](implementation_status.md) — what exists and what remains.
9. [Implementation TODO](todo.md) — ordered work and definitions of done.
10. [Pipeline commands](pipeline_commands.md) — workflow and command contracts.

`geometry.md` is normative for projection, depth, transform direction, visibility, and mask
semantics. `implementation_status.md` is normative for claims about existing code and checkpoints.
For a first training experiment, use the isolated pilot in `pipeline_commands.md`; do not begin
with the full production corpus.

## Product output

For decoded source frame $I_t$, the result is a synchronized pair $(I^L_t,I^R_t)$:

- $I^L_t=I_t$, apart from declared resize, color conversion, and encoding;
- $I^R_t$ is a virtual rectangular right-eye view;
- both eyes have the same per-eye resolution, timing, orientation, and color treatment;
- stereo strength uses one comfort-bounded baseline per shot;
- export is full side-by-side with the left eye first;
- the generated right eye may also be exported separately.

A headset or stereoscopic player presents one rectangle to each eye. The binocular difference
creates the depth effect. This does not turn the source into VR180, 360-degree media, or a freely
navigable 3D scene.

## Current implementation summary

| Stage | Status |
| --- | --- |
| Depth Pro initialization | Implemented |
| Metric Video Depth Anything Large | Implemented as an explicit video-depth option; tested on the generated portrait clip |
| Temporal depth stabilizer | Repaired conservative prior implemented but not yet requalified; production currently uses exact raw-depth fail-safe |
| Bidirectional flow correspondence and caching | Frozen provider plus bounded runtime and resumable corpus caches implemented |
| Rectilinear right-eye renderer | Implemented and unit-tested |
| Renderer-derived edit mask | Implemented |
| Occluder-relative disocclusion depth bounds | Implemented and unit-tested |
| Released M2SVid adapter | Implemented |
| M2SVid geometry-conditioning adapter | Runtime architecture and strict checkpoint contract implemented; calibrated-stereo training and promotion pending |
| Temporal/spatial overlap for M2SVid | Implemented |
| Full-frame M2SVid right-eye composition | Implemented and production-default |
| Exact masked warp/prediction composition | Implemented comparison mode |
| Full-SBS and standalone right-eye export | Implemented |
| Explicit neighboring-frame right-view recovery | Removed from product scope |
| LDI, scene-flow recovery, spherical/VR180 rendering | Out of scope |

## Scope

The system targets offline high-quality conversion. It may use future frames for depth refinement
and M2SVid context, but all temporal state and overlap reset at shot boundaries.

The first production release does not promise:

- a complete 3D scene or arbitrary viewpoint navigation;
- exact reconstruction of surfaces never visible in the source;
- perfect behavior on transparency, reflections, or severe motion blur;
- causal or real-time execution;
- spherical, fisheye, equirectangular, or VR180 projection conversion.

## Future-work policy

Do not add right-eye multi-view recovery, scene-flow rendering, layered depth, or a different
generator merely because it is theoretically useful. First establish the canonical RGB-D
stabilizer and depth-conditioned M2SVid pipeline on calibrated rectangular stereo. Add complexity
only when an ablation demonstrates a specific quality gain that outweighs its runtime and failure
modes.
