# Video Depth Inpainter

Photographs and illustrations are supported through a separate image entry point using Depth Pro
or Depth Anything 3, the shared stereo renderer, and StereoGen. The illustration profile supports
foreground-caption depth and text preservation. See [image-to-stereo conversion](images.md) for
installation, model downloads, stage diagnostics, PNG export, and the M2SVid comparison backend.

Video Depth Inpainter converts a normal rectangular 2D video into rectangular stereoscopic video.
The input is the left eye. The system estimates temporally stable depth, renders a virtual right
eye, uses M2SVid to complete right-eye disocclusions, and exports the pair in left-first
side-by-side form.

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

## Core design rules

1. The source video remains the left eye.
2. Depth should be stable across time so stereo disparity does not flicker.
3. The right eye is produced by calibrated pinhole geometry, not spherical warping.
4. M2SVid receives the left video, warped right video, edit mask, visible target depth, and valid
   one-sided depth bounds for attributable holes.
5. The renderer mask defines M2SVid conditioning; production uses the model's complete predicted
   right eye, including its refinement of source-supported regions.
6. The final output contains two synchronized rectangular views in `[ LEFT | RIGHT ]` order.

Temporal depth stabilization and temporal video inpainting are both required. The depth stage uses
short-window RGB-D feature correspondence; the right-eye stage remains a same-frame stereo render
followed by masked M2SVid completion. Neighboring RGB/depth is not explicitly reprojected into the
right eye.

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
