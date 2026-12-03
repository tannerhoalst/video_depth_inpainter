# Video backend comparisons

These experiments use the same left input and compare depth estimates or generated right eyes. Run the examples from the repository root. Commands that use saved runs require their original inputs and reports.

## Experimental DepthDirector backend

Install the pinned upstream source, Wan2.2-TI2V-5B base, and DepthDirector checkpoint:

```bash
.venv/bin/python scripts/setup_depthdirector.py
```

The isolated runtime and weights live in
`~/.local/share/video_depth_inpainter/depthdirector`, outside the project's environment.
Installation verifies checkpoint hashes and records source/model revisions in `installation.json`.
Inference uses those local files without downloading anything implicitly.

Generate a new left video, estimate Metric Video Depth Anything depth, and synthesize the right view:

```bash
.venv/bin/python scripts/generate_vr_video.py \
  --prompt "A photorealistic forest in warm morning sunlight. The camera moves slowly along a woodland path. Leaves sway gently. No cuts or text." \
  --output artifacts/generated_videos/forest_depthdirector/forest_Full_SBS.mp4 \
  --depth-model video-depth-anything \
  --inpainter depthdirector \
  --depthdirector-width 1280 \
  --depthdirector-steps 30 \
  --depthdirector-window 81 \
  --depthdirector-overlap 20 \
  --save-stages
```

The raw work directory is on the home drive because the project's data drive is almost full.
MP4 previews, final SBS, and manifests remain under the requested artifacts directory.
Use a fresh output **and work directory** when changing settings; use `--resume` for the same run.
DepthDirector settings are independent of M2SVid's `--tile-size` and `--temporal-overlap`.
`--depthdirector-width` is a maximum whole-frame inference width. Dimensions are rounded to
multiples of 32 and the generated right is resized to the original left's dimensions for export.
The report records both sizes. VAE tiling only controls memory; the diffusion model sees the
whole frame. The 81-frame model window includes one temporary reference anchor and up to 80
source frames. Windows never cross detected cuts and are crossfaded in overlapping regions.
The anchor and tail padding are removed. Playback retains the source frame rate;
upstream DepthDirector has no explicit FPS conditioning parameter.

All ordinary stage videos are retained. Two extra previews, `right_depth_condition.mp4` and
`right_visibility.mp4`, show the target-depth encoding and white-valid coverage mask. The
visibility mask has the opposite meaning from the white-edit `inpaint_mask.mp4`. Raw rendered
right-depth arrays, lossless conditioning images, per-window predictions, and model/runtime
reports are retained in the work directory referenced by the stage manifest.

DepthDirector receives original left RGB, rendered target depth, and visibility. The RGB warp
is saved for diagnosis but is not a model input. Its complete prediction becomes the right eye.
This is an experimental novel-view generator: it can change scene detail, and depth conditioning
does not guarantee pixel-exact stereo geometry. Each window prepends a copy of its first left
frame, with source-view depth and visibility, to supply the upstream first-image conditioning.
That reference anchor is discarded after inference so it never replaces a real right-eye frame.
All exported source frames are retained in their original order and timing. This adaptation
to a constant stereo offset needs visual validation against the M2SVid baseline.
The default M2SVid pipeline remains available without `--inpainter depthdirector`.

To process an existing left video instead of generating another:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
.venv/bin/python scripts/run_stereo_pipeline.py \
  --input path/to/left.mp4 \
  --output artifacts/generated_videos/depthdirector_existing/scene_Full_SBS.mp4 \
  --release configs/pipeline/depthdirector.yaml \
  --work-dir ~/.local/share/video_depth_inpainter/runs/depthdirector_existing \
  --working-width 0 --video-backend pyav --no-viewable-mp4 --save-stages --resume
```

For an exact-depth comparison against a retained, single-shot M2SVid run, use
`scripts/experiments/run_depthdirector_comparison.py --help`. It reuses the original decoded
left frames, metric depth, intrinsics, and selected baseline, and exports a labeled 2D comparison.
The new backend does not change the installed metric depth model's noncommercial license.

### Local evaluation, 2026-10-28

The installed model runs on the RTX 5090 with CPU offload. The full existing 124-frame,
24 fps H3 clip was processed with its retained Metric Video Depth Anything maps, intrinsics,
and exact 0.02301263 m baseline. Whole-frame inference used 1280×736, 30 steps, and two
81-frame model windows (80 real frames plus a discarded reference anchor). Worker time was
about 10.1 minutes; peak allocated GPU memory was 16.31 GiB, with 19.28 GiB reserved.
All 124 original left frames were preserved exactly before video encoding. All seven stage
videos and the final 2688×768 SBS passed frame-count, frame-rate, dimension, and timing checks.

**This is not a recommended replacement for M2SVid yet.** It can reduce the obvious dark band,
but the full-clip test changed subject scale and background details and did not retain calibrated
stereo correspondence. On 615 shared, forward/backward-consistent feature observations, median
horizontal deviation from the depth-derived warp was 24.92 px for DepthDirector versus 0.37 px
for M2SVid; median vertical displacement was 11.88 versus 0.27 px. This is a sparse tracking
diagnostic against estimated geometry, not ground-truth depth or a general quality benchmark.

Artifacts are in `artifacts/generated_videos/test_girl/depthdirector/full_1280/`:

- `DepthDirector_Full_SBS.mp4`: full experimental output.
- `DepthDirector_Full_SBS_comparison_2D.mp4`: original left, M2SVid right, DepthDirector right.
- `DepthDirector_Full_SBS_stages/`: every stage video and raw-artifact manifest.
- `geometry_audit.json` and `validation.json`: measured correspondence and export checks.

Short diagnostics also tested reference images from the actual warped right view and the
previous M2SVid right view. These improved horizontal placement (approximately 2.5 and 2.4 px
median error on their respective shared feature tracks), but vertical error remained roughly
5.1 and 4.2 px and visible edge artifacts persisted. They are diagnostics, not alternate production
modes. Reproduce them with `scripts/experiments/probe_depthdirector_anchor.py --help`; the
M2SVid-reference variant requires an existing M2SVid output. Disabling first-image conditioning
entirely produced severe distortion and is not used by the integrated backend.

The complete prompt command was also exercised with a newly generated forest scene: 39 frames
at 768×576, four H3 steps, fresh metric video-depth inference, and 20 DepthDirector steps.
H3 GPU release, focal calibration, depth inference, rendering, completion, all seven stage
exports, 24 fps timing, and source audio preservation passed. These are functional smoke-test
settings, not a high-quality H3 generation preset. Files are retained under
`artifacts/generated_videos/depthdirector_pipeline_smoke/`.

## Experimental metric Video Depth Anything comparison

`scripts/experiments/evaluate_video_depth.py` compares a saved `--save-stages` run with
Metric Video Depth Anything Large. It reuses the decoded left frames and fixed intrinsics,
then runs the existing renderer and M2SVid with the reference completion settings.
This is an experiment; the production depth backend remains Depth Pro.

The local installation is under
`~/.local/share/video_depth_inpainter/video-depth-anything`. Its
`installation.json` records the upstream revision, model revision, and verified checkpoint
SHA-256. The installed upstream revision is `4f5ae23172ba60fd7bc11ef671cca678842c7072`;
the model revision is `607fcdbd454b95c3bd39abbd3054142869a527d3`. The only additional Python
dependency is `easydict==1.13`, declared in the `video-depth` extra. The existing PyTorch
installation is retained. The Large checkpoint is licensed CC-BY-NC-4.0, not for commercial use.

```bash
.venv/bin/python scripts/experiments/evaluate_video_depth.py \
  --reference-output artifacts/generated_videos/test_girl/forest_scene_Full_SBS.mp4 \
  --release artifacts/generated_videos/test_girl/.forest_scene_Full_SBS.run/release.yaml \
  --output artifacts/generated_videos/test_girl/video_depth_anything/test_girl_VDA_Full_SBS.mp4 \
  --resume
```

Omit `--resume` when starting a new output directory. Add `--depth-only` to stop after depth
estimation; rerun with `--resume` to finish rendering. The experiment saves all stage videos,
float32 depth maps, camera calibration, model provenance, and the complete stereo report.
The official 32-frame temporal windows and 10-frame overlap are unchanged. The spatial encoder
processes four frames at a time to reduce memory, before the temporal head processes the whole
window. The default depth input size is 518, with aspect ratio preserved.

The reference's actual camera separation is requested, and its angular-parallax limit is retained.
Different metric scale estimates can cause that limit to select a different actual separation;
read `shot_baselines` in the report. Depth predictions are not rescaled. Compare disparity spread
and scale-independent tracked depth change as well as image motion, rather than assuming that
equal camera separation produces equal stereo strength across depth models.

For the `test_girl` comparison, the depth-only background audit is reproducible with:

```bash
.venv/bin/python scripts/experiments/audit_depth_temporality.py \
  --reference-report artifacts/generated_videos/test_girl/forest_scene_Full_SBS.report.json \
  --candidate-depth-dir artifacts/generated_videos/test_girl/video_depth_anything/test_girl_VDA_Full_SBS_stages/raw/sequence/metric_depth \
  --candidate-baseline 0.0230126298346617 \
  --output-dir artifacts/generated_videos/test_girl/video_depth_anything/diagnostics
```

This audit uses the same tracked points for both models and background bands specific to this
portrait clip. It is a temporal-instability diagnostic, not ground-truth depth evaluation.

## Experimental StereoCrafter2 comparison (research and education only)

```bash
.venv/bin/python scripts/generate_vr_video.py \
  --prompt "A photorealistic forest in warm morning sunlight. The camera moves slowly along a woodland path. Leaves sway gently. No cuts or text." \
  --output artifacts/generated_videos/forest_stereocrafter2_smoothed/forest_scene_Full_SBS.mp4 \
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

```bash
.venv/bin/python scripts/run_stereo_pipeline.py \
  --input artifacts/generated_videos/test_girl/.forest_scene_Full_SBS.run/source.mp4 \
  --output artifacts/generated_videos/test_girl/stereocrafter2/pipeline_896/StereoCrafter2_Full_SBS.mp4 \
  --release configs/pipeline/stereocrafter2.yaml \
  --work-dir ~/.local/share/video_depth_inpainter/runs/stereocrafter2_pipeline_896 \
  --working-width 0 \
  --video-backend pyav \
  --no-viewable-mp4 \
  --save-stages \
  --resume
```

```bash
.venv/bin/python scripts/setup_stereocrafter2.py

.venv/bin/python scripts/experiments/run_stereocrafter2_comparison.py \
  --reference-report artifacts/generated_videos/test_girl/video_depth_anything/test_girl_VDA_Full_SBS.report.json \
  --output artifacts/generated_videos/test_girl/stereocrafter2/full_896/StereoCrafter2_Full_SBS.mp4 \
  --work-dir ~/.local/share/video_depth_inpainter/runs/stereocrafter2_full_896 \
  --width 896 \
  --window 81 \
  --overlap 20 \
  --steps 10
```

## Prompt generation smoke runs

A complete command smoke test on 2026-10-27 generated and converted 39 frames at 768×576 using
four H3 sampling steps. It exercised automatic server startup/shutdown, GPU release, all stereo
stages, audio preservation, and completed-run resume. Artifacts are retained under
`artifacts/stereo_smoke/prompt_to_stereo_smoke/`; this short low-step run validates execution,
not the default generation quality.

A second 39-frame end-to-end smoke test verified `--save-stages`: all five stage videos and
the SBS decoded with identical 24 fps timestamps, all retained raw sequences contained 39 frames,
RGB/SBS audio packets matched the H3 source, and completed-run resume skipped model execution.
Validation records are in `artifacts/stereo_smoke/prompt_to_stereo_save_stages_smoke/`.

The Video Depth Anything integration was also checked on three full-resolution source frames:
focal-only calibration, temporal metric depth, M2SVid, all stage exports, and completed depth/render
cache reuse passed. Records are in `artifacts/stereo_smoke/video_depth_backend_smoke/`. This checks
backend integration; the full portrait comparison above supplies the visual trial.

## Reproducible Depth Pro performance benchmark

Benchmark the production precision and fixed-focal inference path independently of model loading:

```bash
python scripts/benchmark_depth_pro.py \
  --output artifacts/benchmarks/depth_pro_bf16.json \
  --width 1920 \
  --height 1080 \
  --warmup 10 \
  --iterations 50 \
  --precision bfloat16
```

The JSON report records synchronized upload, preprocessing, inference, download, and end-to-end
timings; peak allocated and reserved VRAM; GPU, driver, CUDA, cuDNN, PyTorch, torchvision, timm,
Python, platform, and Git state; and every benchmark setting. Model loading and warmup are reported
separately from steady-state throughput. Use `--input IMAGE` to replace seeded RGB noise with a
locked source frame, `--compile` to benchmark the compiled inference graph, and
`--focal-length-px 0` to include Depth Pro's FOV head.

Export an operator-level PyTorch Chrome trace with:

```bash
python scripts/benchmark_depth_pro.py \
  --output artifacts/benchmarks/depth_pro_profile.json \
  --torch-trace artifacts/benchmarks/depth_pro_trace.json
```

When Nsight Systems is installed, the command can re-execute itself under `nsys`:

```bash
python scripts/benchmark_depth_pro.py \
  --output artifacts/benchmarks/depth_pro_nsys.json \
  --nsight-output artifacts/benchmarks/depth_pro_nsys
```

The fixed-focal dataset/video pass uses bounded parallel RGB loading, pinned host memory, dedicated
upload/download CUDA streams, and bounded asynchronous artifact writers. It emits
`mono_performance.json` beside the depth maps with per-stage service times and achieved pipeline
throughput. Focal calibration remains a separate measured prepass, and fixed-focal inference skips
the unused FOV network. Use `--no-pipelined-io` as the controlled synchronous I/O baseline when
measuring the pipeline-throughput improvement.

The production release setting `depth_compile: true` opts the full stereo command into the same
compiled Depth Pro forward graph. Compilation has a material cold-start cost, so it remains false
in the default release profile until a representative full-video A/B run justifies enabling it.
