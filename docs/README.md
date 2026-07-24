# Video Depth Inpainter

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
disocclusion and narrow uncertainty mask
        ↓
M2SVid right-eye completion
        ↓
preserve trustworthy warped pixels
        ↓
[ LEFT | RIGHT ] full side-by-side video
```

This is the complete product pipeline. It is intentionally not a general 3D reconstruction system.

## Core design rules

1. The source video remains the left eye.
2. Depth should be stable across time so stereo disparity does not flicker.
3. The right eye is produced by calibrated pinhole geometry, not spherical warping.
4. M2SVid receives the left video, warped right video, and renderer-derived edit mask.
5. The generator may change only masked holes and narrowly declared unreliable boundaries.
6. The final output contains two synchronized rectangular views in `[ LEFT | RIGHT ]` order.

Temporal depth stabilization and temporal video inpainting are both required. Explicitly
reprojecting neighboring RGB/depth into each right-eye frame is not required and is not implemented.
It may be reconsidered only if the simple pipeline exhibits a measured failure that M2SVid cannot
solve.

## Documentation map

Read these pages in order:

1. [System architecture](architecture.md) — the canonical product pipeline.
2. [Geometry contract](geometry.md) — depth, intrinsics, transforms, rendering, and masks.
3. [Temporal geometry engine](geometry_engine.md) — camera motion used by depth stabilization.
4. [ConfidenceNet](confidence.md) — uncertainty and temporal support for depth refinement.
5. [Refiner SSM](refiner_ssm.md) — temporally stable metric-depth refinement.
6. [Stereo video inpainter](inpainter.md) — M2SVid conditioning and exact compositing.
7. [Evaluation](evaluation.md) — release metrics and quality gates.
8. [Data and artifacts](data.md) — dataset and manifest contracts.
9. [Implementation status](implementation_status.md) — what exists and what remains.
10. [Pipeline commands](pipeline_commands.md) — runnable workflows.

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
| Temporal geometry, ConfidenceNet, and Refiner SSM | Implemented; release checkpoints still require validation |
| Rectilinear right-eye renderer | Implemented and unit-tested |
| Renderer-derived edit mask | Implemented |
| Released M2SVid adapter | Implemented |
| Temporal/spatial overlap for M2SVid | Implemented |
| Exact trusted-pixel composition | Implemented |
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

Do not add multi-view reprojection, scene flow, layered depth, or a different generator merely
because it is theoretically useful. First establish the simple M2SVid baseline on calibrated
rectangular stereo. Add complexity only when an ablation demonstrates a specific quality gain that
outweighs its runtime and failure modes.
