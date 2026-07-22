# Video Depth Inpainter

Video Depth Inpainter converts a monocular video into a stereoscopic video suitable for VR.
The left eye remains the original video. A temporally stable metric-depth sequence is used to
render a virtual right eye, and a video model fills disocclusions that cannot be recovered from
the source view.

The project is organized around one invariant:

> Geometry determines where source evidence exists; the generative model is used only where
> geometry is missing or demonstrably unreliable.

## Documentation map

Read these documents in order:

1. [System architecture](architecture.md) — complete product pipeline and module boundaries.
2. [Geometry contract](geometry.md) — coordinate frames, depth, warping, visibility, and stereo.
3. [Temporal geometry engine](geometry_engine.md) — flow, metric PnP, motion separation, and
   solver-derived reliability.
4. [ConfidenceNet](confidence.md) — metric uncertainty, covisibility, and temporal support.
5. [Refiner SSM](refiner_ssm.md) — temporally stable metric-depth refinement.
6. [Stereo inpainting](inpainter.md) — right-eye refinement and disocclusion synthesis.
7. [Evaluation](evaluation.md) — geometry, temporal, stereo, visual, and comfort gates.
8. [Data and artifacts](data.md) — dataset, manifest, split, and artifact contracts.
9. [Implementation status](implementation_status.md) — known gaps between code and target design.
10. [Pipeline commands](pipeline_commands.md) — supported repository workflows.

The equations and conventions in `geometry.md` are normative. A module document may add a
stricter local rule, but may not redefine a coordinate frame, depth convention, transform
direction, mask semantic, or unit.

## Current implementation status

| Stage | Workflow | Design conformance | Primary code |
| --- | --- | --- | --- |
| Depth Pro inference | Exists | Audit required | `src/depth_pro`, `scripts/confidence` |
| Dataset geometry and labels | Exists | Implemented | `scripts/confidence` |
| Legacy PoseSSM | Removed | Replaced by explicit geometry | — |
| Temporal geometry engine | Exists | Implemented and unit-tested | `src/geometry_engine` |
| ConfidenceNet | Exists | Directional contract implemented | `src/confidence`, `scripts/confidence` |
| Refiner SSM | Exists | 15-channel contract implemented | `src/refiner_ssm`, `scripts/refiner_ssm` |
| Production stereo renderer | Exists | Implemented and unit-tested | `src/warping/stereo_renderer.py` |
| Video inpainting | Exists | Renderer integration implemented; weights require validation | `src/inpainter` |
| End-to-end stereo export | Missing | Specified | architecture and inpainting docs |

A workflow existing does not mean it conforms to the target design or has met the quality gates.
See `implementation_status.md` before using a module as a production dependency.

## Product definition

Given decoded frames \(I_t\), the production output is a synchronized pair
\((I^L_t, I^R_t)\):

- \(I^L_t = I_t\), except for deterministic color-management or packing operations.
- \(I^R_t\) is rendered at a configurable virtual baseline from refined depth and then completed
  by the stereo video inpainter.
- Both eyes have identical resolution, frame rate, timing, color space, and orientation.
- Vertical disparity is zero after rectification, up to a measured tolerance.
- Stereo strength is bounded by explicit disparity-comfort limits rather than by baseline alone.

This is stereoscopic video conversion, not full scene reconstruction. A single source view does
not observe surfaces hidden behind foreground objects. Those pixels are generated estimates and
must remain tracked by provenance and uncertainty masks.

## Scope and non-goals

The system targets offline, high-quality conversion. It may use future frames, overlapping
windows, bidirectional temporal models, and multi-pass processing.

The initial product does not promise:

- geometrically complete 3D assets;
- view synthesis far outside a human-scale stereo baseline;
- exact metric reconstruction from every monocular video;
- causal or real-time inference;
- reliable reconstruction through cuts, heavy zoom, reflections, transparency, or extreme
  motion without conservative fallback.

## Normative terminology

- **Depth** \(Z\): positive camera-axis depth in metres, never Euclidean ray length.
- **Inverse depth** \(\rho=1/Z\): in \(\mathrm{m}^{-1}\).
- **Validity**: a binary statement that an operation produced a geometrically meaningful sample.
- **Confidence**: a calibrated probability or risk-derived weight; it is not validity.
- **Covisibility**: whether a surface point visible at time \(t\) is visible in another temporal
  frame. It is distinct from left/right stereo visibility.
- **Disocclusion**: a target-view pixel with no visible source-view sample after stereo rendering.
- **Support**: the canonical temporal trust weight defined in `confidence.md`.
- **Geometry reliability**: a calibrated probability derived from correspondence and solver
  diagnostics; it is directional and is never a learned pose token.
- **Artifact provenance**: whether a right-eye pixel was copied, warped, blended, or generated.

## Source-of-truth policy

- Active architecture belongs in the documents linked above.
- Runnable commands belong in `pipeline_commands.md`.
- Configuration values belong in `configs/`; documentation should explain semantics, not duplicate
  every default.
- Historical prompts, copied upstream READMEs, and superseded design alternatives are not kept in
  `docs/` because they create ambiguous contracts.
