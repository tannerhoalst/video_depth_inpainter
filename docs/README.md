# Video Depth Inpainter documentation

Video Depth Inpainter converts an ordinary 2D video into a left-first, side-by-side stereo video.
The [project overview](../README.md) explains how it works and shows how to convert an existing clip.

## Generate a stereo video and save every stage

If you also want to generate the source footage, the optional H3 workflow can produce a clip
from a text prompt and pass it through the stereo converter. On a workstation with H3 and
Metric Video Depth Anything installed, run the following command from the repository root.

```bash
.venv/bin/python scripts/generate_vr_video.py \
  --prompt "A camera moves slowly along a woodland path in morning sunlight." \
  --output artifacts/generated_videos/forest/forest_Full_SBS.mp4 \
  --depth-model video-depth-anything \
  --save-stages
```

The adjacent `forest_Full_SBS_stages/` folder contains videos of the left view, estimated depth,
warped right view, edit mask, and completed right view. See the [prompt-to-stereo guide](commands/pipeline_commands.md#generate-a-stereo-video-from-a-text-prompt)
for generation settings and backend comparisons. For still photographs or illustrations, use
the separate [image-to-stereo workflow](images.md).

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
