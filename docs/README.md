# Video Depth Inpainter

Video Depth Inpainter converts a monocular video into immersive stereoscopic VR180. A temporally
stable metric-depth sequence and calibrated source projection are used to render per-eye spherical
views. A video model fills true stereo disocclusions and any peripheral hemisphere not covered by
the source camera.

The project is organized around one invariant:

> Geometry determines where source evidence exists; the generative model is used only where
> geometry is missing or demonstrably unreliable.

## Documentation map

Read these documents in order:

1. [System architecture](architecture.md) — complete product pipeline and module boundaries.
2. [Geometry contract](geometry.md) — coordinate frames, depth, warping, visibility, and stereo.
3. [Immersive VR180 target](vr180.md) — spherical product workflow, input coverage, seams, and
   export profiles.
4. [Temporal geometry engine](geometry_engine.md) — flow, metric PnP, motion separation, and
   solver-derived reliability.
5. [ConfidenceNet](confidence.md) — metric uncertainty, covisibility, and temporal support.
6. [Refiner SSM](refiner_ssm.md) — temporally stable metric-depth refinement.
7. [VR180 completion](inpainter.md) — peripheral and right-eye disocclusion synthesis.
8. [Evaluation](evaluation.md) — geometry, temporal, stereo, visual, and comfort gates.
9. [Data and artifacts](data.md) — dataset, manifest, split, and artifact contracts.
10. [Implementation status](implementation_status.md) — known gaps between code and target design.
11. [Pipeline commands](pipeline_commands.md) — supported repository workflows.

The equations and conventions in `geometry.md` are normative. A module document may add a
stricter local rule, but may not redefine a coordinate frame, depth convention, transform
direction, mask semantic, or unit.

## Current implementation status

| Stage | Workflow | Design conformance | Primary code |
| --- | --- | --- | --- |
| Depth Pro inference | Exists | Audit required | `src/depth_pro`, `scripts/confidence` |
| Dataset geometry and labels | Exists | Implemented | `scripts/confidence` |
| Temporal geometry engine | Exists | Implemented and unit-tested | `src/geometry_engine` |
| ConfidenceNet | Exists | Directional contract implemented | `src/confidence`, `scripts/confidence` |
| Refiner SSM | Exists | 15-channel contract implemented | `src/refiner_ssm`, `scripts/refiner_ssm` |
| Rectilinear stereo renderer | Exists | Implemented and unit-tested | `src/warping/stereo_renderer.py` |
| Rectilinear video inpainting | Exists | Renderer integration implemented; weights require validation | `src/inpainter` |
| Rectilinear side-by-side export | Exists | Implemented; release assets require validation | `scripts/run_stereo_pipeline.py` |
| Immersive VR180 renderer | Exists | Geometry and CUDA path implemented; GPU quality validation remains | `src/warping` |
| Immersive VR180 completion | Missing | Target design specified | `inpainter.md` |
| VR180 metadata/export validation | Missing | Target design specified | architecture and evaluation docs |

A workflow existing does not mean it conforms to the target design or has met the quality gates.
See `implementation_status.md` before using a module as a production dependency.

## Product definition

Given decoded frames $I_t$, the production output is a synchronized pair of front-hemisphere
spherical views $(I^L_t, I^R_t)$:

- Source-supported left-eye samples preserve $I_t$ after calibrated reprojection. The remaining
  hemisphere is generated only under an explicit unsupported-periphery mask.
- $I^R_t$ is rendered at a configurable virtual baseline from refined geometry and then completed
  by the VR180 video inpainter.
- Both eyes have identical resolution, frame rate, timing, color space, and orientation.
- Both eyes use the same declared half-equirectangular or mesh-based VR180 ray mapping.
- Stereo strength is bounded by angular comfort limits evaluated in viewer tangent space rather
  than by raw equirectangular pixel disparity.

This is stereoscopic immersive-video conversion, not full scene reconstruction. A single source
view does not observe surfaces hidden behind foreground objects. Conventional narrow-FOV video
also does not observe most of the VR180 hemisphere. Stereo disocclusions and unsupported periphery
are distinct generated estimates and remain tracked by provenance and uncertainty masks.

## Scope and non-goals

The system targets offline, high-quality conversion. It may use future frames, overlapping
windows, bidirectional temporal models, and multi-pass processing.

The initial product does not promise:

- geometrically complete 3D assets;
- view synthesis far outside a human-scale stereo baseline;
- exact metric reconstruction from every monocular video;
- factual recovery of peripheral content outside a conventional source camera's field of view;
- causal or real-time inference;
- reliable reconstruction through cuts, heavy zoom, reflections, transparency, or extreme
  motion without conservative fallback.

## Normative terminology

- **Depth** $Z$: positive camera-axis depth in metres, never Euclidean ray length.
- **Range** $R$: positive distance from an eye origin along a spherical ray, used by VR180 targets
  and never stored under the `depth` field name.
- **Source angular footprint**: the subset of VR180 rays observed by the calibrated source image.
- **Unsupported periphery**: target rays outside that footprint; distinct from stereo
  disocclusion.
- **Inverse depth** $\rho=1/Z$: in $\mathrm{m}^{-1}$.
- **Validity**: a binary statement that an operation produced a geometrically meaningful sample.
- **Confidence**: a calibrated probability or risk-derived weight; it is not validity.
- **Covisibility**: whether a surface point visible at time $t$ is visible in another temporal
  frame. It is distinct from left/right stereo visibility.
- **Disocclusion**: a target-view pixel with no visible source-view sample after stereo rendering.
- **Support**: the canonical temporal trust weight defined in `confidence.md`.
- **Geometry reliability**: a calibrated probability derived from correspondence and solver
  diagnostics; it is directional and is never a learned pose token.
- **Artifact provenance**: whether a per-eye pixel was source-supported, temporally fused, blended,
  peripheral-generated, or stereo-generated.

## Source-of-truth policy

- Active architecture belongs in the documents linked above.
- Runnable commands belong in `pipeline_commands.md`.
- Configuration values belong in `configs/`; documentation should explain semantics, not duplicate
  every default.
- Historical prompts, copied upstream READMEs, and superseded design alternatives are not kept in
  `docs/` because they create ambiguous contracts.
