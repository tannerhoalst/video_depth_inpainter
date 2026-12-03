# Inpainting spatial context

`scripts/inpainter/audit_spatial_context.py` reconstructs conditioning from a completed,
identity-matched `generated-full` / raw-depth run. It retains the original shot baseline,
intrinsics, renderer mask settings, frame numbers, and checkpoint. It exports synchronized source,
fixed-scale depth, warp, edit mask, completed eye, and actual spatial/temporal boundary overlays.
Preparation refuses mismatched cached render reports or clips spanning a shot cut.

The experimental sweep compares native 320-, 384-, and 512-pixel tiles, an eight-pixel-aligned
320-pixel control, and a reduced-resolution pair. Both members of the reduced-resolution pair
use the same aspect-preserving resize, conservative mask reduction, replicate padding to a
384-pixel square, and final crop. One uses four overlapping 320-pixel tiles; the other uses one
384-pixel window. This avoids confusing a resolution change with the effect of removing tiling.
These diagnostics do not change production configuration.

Blurring or erasing detail can lower a temporal residual even when stereo quality suffers. Compare
source-supported appearance and image gradients, inspect named failures, and distinguish
same-resolution controls from downsampled diagnostics. A newly generated 320-pixel control is
included because reproductions of older cached outputs are not bit-exact across execution paths
and environments. Runtime figures are diagnostic, not isolated throughput benchmarks.

Example (run from the repository root with the pinned environment and GPU access):

```bash
.venv/bin/python scripts/inpainter/audit_spatial_context.py prepare \
  --work artifacts/stereo_smoke/savannah_portrait_production_work \
  --report artifacts/stereo_smoke/savannah_portrait_production_sbs.report.json \
  --cache /tmp/stereo_context_audit/savannah_event.npz --start 182 --frames 77

.venv/bin/python scripts/inpainter/audit_spatial_context.py sweep \
  --cache /tmp/stereo_context_audit/savannah_event.npz \
  --output artifacts/context_audit_20261023/savannah_event

.venv/bin/python scripts/inpainter/audit_spatial_context.py overview \
  --cache /tmp/stereo_context_audit/savannah_event.npz \
  --output artifacts/context_audit_20261023/savannah_event

.venv/bin/python scripts/inpainter/export_context_comparison.py \
  --cache /tmp/stereo_context_audit/savannah_event.npz \
  --output artifacts/context_audit_20261023/savannah_event
```

Each variant preserves its input/checkpoint identity, exact tile/window layout, completion or
allocation-failure status, peak GPU memory, lossless predicted frames, and overlapping-window
disagreement. The exporter writes native and reduced-resolution comparison videos, a
`masked-exact` diagnostic, native `[ LEFT | RIGHT ]` SBS clips, temporal plots, and JSON tables.
The reported seven-second event also has separate pre-blend predictions for selected frames.
All video exports use the installed PyAV codecs rather than an external FFmpeg executable.

### Measured findings: 2026-10-24

Artifacts are under `artifacts/context_audit_20261023/`. The audit uses Savannah frames 26–102
and 182–258, plus a second portrait video at frames 26–76. The complete 286-frame Savannah
stage overview is also exported. The user-identified MP4 and the cached production MP4 have
the same SHA-256. These are small diagnostic excerpts, not a release qualification set.

The reported foreground disappearance is reproducible at frame 218 (7.27 seconds): source RGB
and the fixed warp preserve detail that the 320-pixel full-frame prediction removes. Two
inspection regions (`x=90:210,y=500:620` and `x=300:420,y=500:620`) contain no edit-mask pixels.
Both independently generated windows starting at 195 and 208 already contain the error, before
their temporal blend. The failure therefore starts in M2SVid's reconstruction of valid content;
it is not introduced by the video encoder or solely by overlap blending. The aligned 320-pixel
control still shows the failure. Native 384- and 512-pixel tiles preserve this detail substantially
better while retaining the complete-prediction composition policy.

In the fixed foreground inspection box `x=80:440,y=480:640`, averaged over frames 216–226 and
excluding edit-mask pixels, RGB MAE against the unchanged warp is 0.02473 for the newly run
320-pixel control, 0.01198 for 384, and 0.01093 for 512: reductions of 52% and 56%. Aligned 320
achieves 0.02285 and does not resolve the visual failure. This is a post hoc localization metric
against the warp, not a ground-truth right-eye score.

The broader temporal results are mixed. Motion-compensated temporal change in the model's
source-supported edits, relative to the freshly run 320-pixel baseline (lower is better), is:

| Excerpt | Native 384 | Native 512 |
| --- | ---: | ---: |
| Savannah, early | +1.6% | −6.7% |
| Savannah, reported event | −4.6% | −13.8% |
| Second portrait | +6.6% | +1.5% |

The second portrait's 512-pixel output changes source-supported appearance less than 320 and
retains stronger gradients, but does not reduce every temporal metric. Smaller temporal residuals
alone would have missed the foreground erasure. The reduced-resolution whole-frame control does
not provide a consistent improvement over its equally resized tiled counterpart. The unsupported
right border also has no consistent improvement from larger native tiles.

Observed peak allocated/reserved GPU memory on the RTX 5090 is approximately 11.5/16.8 GiB for
320, 14.0/21.5 GiB for 384, and 20.3/29.8 GiB for 512 on the Savannah excerpts. The 512-pixel
run completed after a recoverable convolution-workspace allocation retry. These observations do
not guarantee that every resolution or mask density fits. Larger tiles are useful quality
candidates for the named failure; no production-default promotion follows from this audit.

The full 286-frame Savannah 512-pixel run completed in 329.9 seconds with 22.3/28.6 GiB peak
allocated/reserved memory. Its SBS export is
`artifacts/stereo_smoke/savannah_portrait_512_full/savannah_portrait_512_Full_SBS.mp4`.

A subsequent 576-pixel test covers frames 182–258 at the same native resolution, seed, frozen
conditioning, and 25-frame context. The audit-only `--pad-to-tile` flag replicates the rightmost
36 columns of RGB and masks before inference, then crops the prediction to 540×960. This avoids
the normal short-dimension clamp to 512. The layout changes from four 512-pixel tiles to two
576-pixel tiles, so the comparison tests both context and tile layout; padding adds no new scene
information. Production defaults are unchanged.

The first 576 attempt exhausted GPU memory. Retrying with the expandable CUDA allocator completed
in 68.2 seconds, with 24.1/29.3 GiB peak allocated/reserved memory. Reproduce the successful run:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python \
  scripts/inpainter/audit_spatial_context.py generate \
  --cache /tmp/stereo_context_audit/savannah_event.npz \
  --output artifacts/context_audit_20261023/savannah_event/native576_expandable \
  --tile 576 --pad-to-tile
```

That directory contains the 576 right eye, SBS excerpt, and normal/quarter-speed 512-versus-576
comparisons. This establishes that this excerpt fits, not that 576 is universally better or that
every clip fits. Remaining work is headset comparison, continued diagnosis of unsupported-border
completion, and qualified temporal-depth evaluation. The audit does not justify a new model or
a new geometry pipeline by itself.

The full 576-pixel Savannah baseline subsequently completed all 286 frames in 232.4 seconds,
with 26.3/29.3 GiB peak allocated/reserved memory. Its SBS export is
`artifacts/stereo_smoke/savannah_portrait_576_full/savannah_portrait_576_Full_SBS.mp4`.

For the temporal-overlap comparison, keep that baseline's frozen conditioning, 576-pixel tiles,
padding, seed, and 25-frame context, and vary only the overlap:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python \
  scripts/inpainter/audit_spatial_context.py generate \
  --cache /tmp/stereo_context_audit/savannah_full.npz \
  --output artifacts/stereo_smoke/savannah_portrait_576_overlap20_full \
  --tile 576 --pad-to-tile --temporal-overlap 20
```

The audit's `--temporal-overlap` defaults to 12 and accepts 0–24. Overlap 20 advances by five
frames and produces 54 windows for this clip instead of 22; it does not increase the 25-frame
context seen by a single prediction. The final window is anchored to the clip's end, so its
overlap can exceed the requested value. Complete predictions use the same sequential temporal
blend as the baseline. The run report records the exact window starts, overlap, and allocator.

The overlap-20 run completed in 517.2 seconds with 26.3/30.1 GiB peak allocated/reserved memory.
Four inspected raw predictions from the shared window starting at frame 195 matched the
overlap-12 baseline byte for byte, confirming unchanged inference for that shared window.
Headset comparison is still needed to determine whether the increased overlap reduces the
reported background shimmer without introducing visible softness or other artifacts.

### H3 source-frame-rate comparison: 2026-10-27

The first H3 garden conversion used the backend's default 30 fps conditioning despite a 24 fps
source. Production now passes the source rate explicitly and records it in the render identity.
The complete 124-frame clip was rerun at 24 fps conditioning with the same native 1344×768 RGB,
raw Depth Pro maps, calibration, selected baseline, seed 17, 576-pixel tiles, 25-frame windows,
20-frame temporal overlap, and complete-prediction composition. The 30 fps baseline was retained.

The corrected output and validation artifacts are under
`artifacts/stereo_smoke/h3_garden_576_overlap20_fps24_full/`. The run completed in 681.6 seconds.
Both MP4 exports decode all 124 frames at 24 fps and retain the source AAC packets exactly.
The SBS contains equal 1344×768 eyes in left/right order. Comparison verified 249 unchanged
RGB/depth/calibration file checksums, identical remaining render settings, and identical left-eye
pixels across every lossless output frame.

The mean absolute right-eye difference from the 30 fps baseline is 0.04634 on an 8-bit 0–255
scale; the maximum channel difference is 13. The sampled comparison frames look very similar.
These are change measurements, not quality scores: this clip does not demonstrate a substantial
quality gain from correcting the conditioning, and headset comparison remains subjective.


## Mask radius comparison

When the diagnostic warped right eye contains a thin contaminated contour immediately outside the
edit mask, compare final mask dilations without changing depth, baseline, M2SVid weights, global
noise, tiling, or any other release setting:

```bash
python scripts/inpainter/run_mask_radius_ablation.py \
  --input clips/savannah.mp4 \
  --release configs/pipeline/production.yaml \
  --work-dir artifacts/stereo_smoke/savannah_work \
  --output-dir artifacts/stereo_smoke/savannah_mask_ablation \
  --working-width 960 \
  --radii 1 2 3 \
  --resume
```

Each variant produces an ordinary `mask_radius_<N>_Full_SBS.mp4`, right-eye video, immutable
release snapshot, and report. `mask_radius_ablation.json` compares generated-region temporal
change, generated-region sharpness, edit-boundary gradients, mask coverage, tile seams, and
source-supported-region change. Select the narrowest radius that removes the visible warped
contour without a material detail, temporal, or boundary regression. This is a renderer-mask
calibration, not permission to expand masks around unrelated depth edges.

The current production release locks a two-pixel final dilation. In the recorded masked-exact
1/2/3-pixel ablation it removed the residual contour, preserved all known pixels exactly, and used
a narrower generated region with a better boundary metric than the three-pixel variant. New
production calibration must additionally evaluate complete-frame predictions.
