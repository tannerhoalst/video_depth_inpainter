# Pipeline command contract

This page defines the command-line workflow the implementation must expose. The source of truth
for command availability is [Implementation status](../implementation_status.md). Commands whose
stage is not yet implemented are interface requirements for the implementation phase, not claims
that a script already exists.

Run commands from the repository root after activating `.venv`. Every long-running command must
support resumable atomic artifacts, visible progress, a machine-readable report, and `--help`.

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

## Generate a stereo video from a text prompt

On the workstation with H3 installed under `/home/thoalst/AI/minimax-h3`, run:

```bash
cd /mnt/vrdata/video_depth_inpainter
.venv/bin/python scripts/generate_vr_video.py \
  --prompt "A realistic botanical garden in warm afternoon light. A slow camera move along a stone path, with gently moving leaves. Audio: quiet birdsong. No cuts or text." \
  --output ~/Videos/garden_Full_SBS.mp4
```

This starts the local H3/ComfyUI service if needed, generates the source video, releases the
generator's GPU memory, and runs Depth Pro, calibrated forward warping, and M2SVid completion.
The output is a flat stereoscopic H.264 MP4 in `[ LEFT | RIGHT ]` order with the generated audio.
Select **Full SBS / left-right / flat 3D** in the headset player.

Defaults match the validated H3 garden setup: 1344×768 per eye, 124 frames at 24 fps
(5.17 seconds), 30 H3 sampling steps, seed 20261026, 576-pixel M2SVid tiles, and 20-frame temporal
overlap with 25-frame windows. The stereo stage uses the source frame rate for conditioning.
The complete default job took roughly 18 minutes across the separately measured generation and
stereo runs on the RTX 5090; runtime varies with the scene and other GPU use.

To use the tested **Metric Video Depth Anything Large** model and retain every stage:

```bash
.venv/bin/python scripts/generate_vr_video.py \
  --prompt "A realistic botanical garden in warm afternoon light. A slow camera move along a stone path, with gently moving leaves. No cuts or text." \
  --output artifacts/generated_videos/garden_vda/garden_Full_SBS.mp4 \
  --depth-model video-depth-anything \
  --tile-size 576 \
  --temporal-overlap 20 \
  --save-stages
```

This selects the installed metric video model at 518 input size, using 32-frame depth windows,
10-frame depth overlap, and four-frame spatial-encoder batches. These depth settings are separate
from M2SVid's 576-pixel tiles and 20-frame overlap. Depth Pro supplies only the locked focal
calibration from at most 32 source samples; the full framewise Depth Pro depth pass is skipped.
Temporal model state resets at shot cuts. Raw metric predictions are not rescaled, and the
existing angular-parallax limit selects camera separation independently for each shot.

The default model installation is
`~/.local/share/video_depth_inpainter/video-depth-anything`; override it with
`--video-depth-model-root`. It must include the verified `installation.json` and checkpoint.
The model's CC-BY-NC-4.0 license restricts commercial use. Omitting `--depth-model` retains the
existing Depth Pro default. Use a new output filename or folder when switching depth models;
`--resume` requires the same model and settings.

For a longer prompt, use `--prompt-file scene.txt` instead of `--prompt`. Add `--seed 1234`
for another reproducible sample. `--help` lists the other controls; `--dry-run` prints the plan
without starting models. H3 frame counts must follow `5 + 17*k` (e.g. 124 or 243), and dimensions
must be multiples of 64 and at least 128 pixels. Larger jobs have not been qualified for the
workstation's VRAM budget.

To continue after an interruption, repeat the same command with `--resume`. Prompt, generation
settings, and stereo settings must match the saved run. The command reattaches to an existing H3
job, reuses its completed source video, or resumes the stereo stages as appropriate. It refuses
to overwrite an unrelated output. A new scene or changed setting needs a new output filename.

The source video, exact API workflow, release configuration, and run record are retained in
`.garden_Full_SBS.run/` beside the example output; the stereo report is
`garden_Full_SBS.report.json`. Temporary decoded RGB/depth/stereo frames are removed after a
successful export unless `--save-stages` is supplied. The command serializes its own GPU jobs and
refuses to unload H3 while another ComfyUI job is queued or running. Existing ComfyUI services
stay running; services started by this command stop after successful generation and GPU release.

To retain every stage for inspection, add `--save-stages`:

```bash
.venv/bin/python scripts/generate_vr_video.py \
  --prompt "A realistic botanical garden in warm afternoon light. A slow camera move along a stone path, with gently moving leaves. Audio: quiet birdsong. No cuts or text." \
  --output ~/Videos/garden_Full_SBS.mp4 \
  --save-stages
```

The final SBS remains `garden_Full_SBS.mp4`. The adjacent `garden_Full_SBS_stages/` folder contains:

| File | Contents |
| --- | --- |
| `left.mp4` | The decoded working left-eye video, with source audio |
| `left_depth.mp4` | Depth visualization with one fixed inverse-depth color scale for the whole clip |
| `right_warp.mp4` | Right-eye render captured before inpainting, with source audio |
| `inpaint_mask.mp4` | White where inpainting is requested, black elsewhere |
| `right_inpainted.mp4` | Final right eye after temporal overlap blending, with source audio |
| `manifest.json` | Frame rate/count, depth scale, units, and artifact locations |
| `raw/sequence/` | Lossless decoded RGB, warp/mask/SBS PNGs, float32 metric depth, calibration, and reports |

All stage videos use the same frame count and timing as the final SBS. Depth MP4 colors are for
viewing, not numerical depth; use `raw/sequence/depthpro/mono_depth_*.npy` for depth in metres
under the default release. The manifest points to the depth actually used for warping if another
depth mode is selected. With `--depth-model video-depth-anything`, the numerical maps are in
`raw/sequence/video_depth_anything/000000.npy`, etc., and their cache manifest records model,
source-frame, timing, and shot identities. The original H3 file is still preserved without re-encoding as
`.garden_Full_SBS.run/source.mp4`. Raw artifacts require more disk space than the MP4s.

The flag also works directly with `run_stereo_pipeline.py`. It implies retaining the work
directory; an explicit `--work-dir` controls where raw artifacts are stored. The prompt command
places them inside the stage folder. Keep `--save-stages` on subsequent `--resume` commands.
Missing stage videos are re-exported from the retained render without generating a new H3 scene.

The installation is separate from this project's environment. Override `--h3-root` or `--server`
if its location or local port differs. No model download or installation happens implicitly.

The prompt command uses `run_stereo_pipeline.py --video-backend pyav`. This exports the primary
output directly as H.264 MP4 with compatible source audio copied, avoiding a dependency on the
host FFmpeg executable. Existing FFmpeg-based stereo commands retain their usual encoding path.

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
backend integration; the full portrait comparison described below supplies the visual trial.

## 1. Environment

```bash
source .venv/bin/activate
```

Use [Reproducible installation](installation_commands.md) for the complete environment.

## 2. Build the canonical pilot manifest

The implemented manifest builder consumes the prepared TartanAir v2 sequence layout and an
existing source split. It assigns complete source groups to train, calibration, validation, and
test before any five-frame windows are extracted:

```bash
python scripts/temporal_depth/build_manifests.py \
  --config configs/temporal_depth/manifests.yaml

python scripts/temporal_depth/validate_manifests.py \
  --manifest manifests/temporal_depth/tartanairv2_pilot.json
```

The first pilot is deliberately bounded to 6 training, 2 calibration, 2 validation, and 2 test
sequences, capped at 128 available frames per sequence. Selection remains source-group-disjoint.
The manifest records ordered RGB and metric-ground-truth paths, per-file SHA-256 digests, shot
boundaries, source groups, frame rate, artifact directories, and exact Depth Pro/RAFT provider
identities. Discovery pairs RGB and depth by frame ID. The loader checks those IDs and rejects
duplicate sequences and source groups crossing split boundaries. Each training, resume, or
evaluation run verifies the source checksums for the splits it opens before loading windows.
Virtual KITTI 2, Dynamic Replica, and real-video adapters are not implemented yet.

## 3. Precompute the exact raw-depth input

Run the pinned Depth Pro checkpoint on every RGB frame. For the prepared TartanAir corpus, the
preprocessor reads `K.npy` from each sequence and passes its known `fx` to Depth Pro. It does not
estimate focal length independently per frame:

```bash
python scripts/temporal_depth/precompute_depthpro.py \
  --config configs/temporal_depth/depthpro.yaml \
  --resume
```

Ground-truth depth is never used as model input. Every output records the RGB frame checksum,
known focal length, Depth Pro checkpoint, preprocessing, optical-axis convention, metres unit,
resolution, and finite validity. A changed focal length invalidates the affected Depth Pro
artifacts. It does not invalidate RGB-only RAFT correspondence.

### Reproducible Depth Pro performance benchmark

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

## 4. Precompute temporal correspondence

Run the frozen bidirectional optical-flow provider for offsets required by the five-frame window:

```bash
python scripts/temporal_depth/precompute_correspondence.py \
  --config configs/temporal_depth/correspondence.yaml \
  --resume
```

The stage computes full-resolution bidirectional flow and its validation evidence, then writes one
compact artifact per unordered pair. Each artifact contains both flow directions, calibrated
confidence, and conservative validity at quarter resolution. This avoids duplicate ordered files
and excludes unused full-resolution diagnostics from the training cache. The loader checks the
stored grids against the source RGB dimensions before cropping. When expanding compact flow,
every coarse sample with positive bilinear weight must be valid. The cropped validity mask also
requires the destination to lie inside the crop. Resume reuses correctly shaped artifacts and
recomputes incompatible ones. After both precomputes, require complete compatible artifacts:

```bash
python scripts/temporal_depth/validate_manifests.py \
  --manifest manifests/temporal_depth/tartanairv2_pilot.json \
  --require-artifacts
```

Manifest validation fails on split leakage, changed/missing source files, stale provider or
source-frame identities, missing windows, and incomplete artifacts. Independent RAFT quality
evaluation and complete non-finite corpus scanning remain release work.

After changing only the Depth Pro focal policy, rerun this correspondence command with `--resume`.
Every compatible RAFT pair should be reported as reused rather than recomputed.

### Use simulator geometry for TartanAir training

Generate a separate manifest from the corrected labels and the matching prepared TartanAir
camera trajectories. The command verifies the RGB digest for each numbered camera row and
embeds the selected poses and intrinsics in the training manifest.

```bash
python scripts/temporal_depth/build_geometry_manifest.py \
  --manifest manifests/temporal_depth/tartanairv2_pilot.json \
  --prepared-root /mnt/vrdata/depth_ground_truth/tartanairv2_prepared \
  --output manifests/temporal_depth/tartanairv2_pilot_geometry.json
```

Use a copy of the pilot configuration with `training.manifest` pointing to this file and with
separate `training.output_dir` and `report_dir`. The normal trainer computes both directions
from ground-truth depth and the recorded camera poses as it loads each training window.
The correspondence precompute command skips those training sequences. Calibration, validation
and test entries retain the RGB-derived correspondence provider. Depth Pro inputs and the
production stereo pipeline use the existing paths.

## 5. Analytic overfit gate

Before corpus training, overfit a deterministic sequence containing known camera-space depth
change, a thin foreground structure, and injected structured framewise depth flicker:

```bash
python scripts/temporal_depth/run_analytic_overfit.py \
  --config configs/temporal_depth/analytic_overfit.yaml \
  --report artifacts/temporal_depth/analytic.json
```

The default 500-step gate uses a fixed seed, strict PyTorch deterministic algorithms, and a
bilinear sampler with deterministic CUDA backward. The synthetic clip contains real depth change,
a thin foreground stripe, and flicker on two time scales. The report records the fraction of
pixels where the model can make a correction. A separate probe supplies conflicting bracketing
observations and requires the model to preserve the raw depth exactly.

Passing requires positive correction support, successful rejection of the conflicting observations,
at least 50% flicker reduction, at least 5% improvement over the configured prior's temporal
error, and mean absolute log-depth error at or below 0.03. Failure blocks corpus training.
Repeatability is tested on the same device and software stack.

After locked prior validation, the pilot runs one optimizer update, saves the training state,
and resumes for a second update. Both updates must produce finite, nonzero gradients in the
depth correction head and change its parameters. The smoke report includes both gradient norms.
To run this check independently after a successful pilot:

```bash
python scripts/temporal_depth/run_training_smoke.py \
  --config configs/temporal_depth/train.yaml \
  --report artifacts/temporal_depth/smoke.json
```

## 6. Pilot training

The median-initialized frame-wide pilot uses the corrected, sequence-disjoint TartanAir manifest. To start it with fresh weights, run

```bash
python scripts/temporal_depth/run_pilot.py \
  --config configs/temporal_depth/pilot.yaml
```

Results are written to `artifacts/temporal_depth/pilot_median_start/`. Add `--resume` to
continue an interrupted run with the same configuration and manifest.

The runner performs:

1. calibration-only raw/conservative-prior log-depth blend sweep;
2. one locked validation evaluation of the selected ratio;
3. deterministic analytic overfit of the prior-conditioned model;
4. exact one-batch forward/backward/checkpoint/resume smoke;
5. bounded BF16 pilot training on paired overlapping target windows;
6. calibration-split learned-model evaluation;
7. validation evaluation under the same baseline matrix and masks;
8. correction-confidence calibration;
9. fail-closed promotion decision.

Prior selection rejects calibration candidates outside the metric and boundary limits, then chooses
the smallest blend ratio within 1% of the best eligible calibration temporal score. This
conservative plateau rule is fixed in configuration and favors retaining raw Depth Pro when several
ratios are effectively tied.

The runner also evaluates the learned residual candidate. A learned checkpoint qualifies only
when it improves the fixed prior by at least 5% while satisfying the same metric and boundary
constraints. Training, blend selection, and checkpoint comparison score the confidence-weighted
mean absolute error in the change of log depth along flow. Every neighbor with positive
bilinear weight must have valid depth. The historical pilot used incorrectly decoded labels and
an incompatible scoring rule. Regenerate the labels, calibration, locked validation, analytic
report, and training checkpoints before comparing candidates again. Training and inference
checkpoints and qualification reports carry new schema versions for these changes. Start a fresh
training run on the corrected manifest before using `--resume` with the new checkpoints.

Until this workflow produces a new passing calibration and downstream qualification, the
production release config uses `temporal_depth_mode: raw-depth`. A zero-residual checkpoint
remains only as an evaluation fixture for comparing the learned interface with the fixed prior.

Checkpoint selection evaluates the final learned weights whenever a run reaches its epoch or
optimizer-step limit, including a mid-epoch finish. An intentional mid-run pause preserves the
validation schedule. In FP16, an overflow replays the full gradient accumulation group at the
reduced loss scale. Only a successful optimizer update advances the step and learning rate.

The learning-rate schedule uses the number of optimizer updates available across the configured
epochs, capped by `maximum_steps`. The Python trainer treats `stop_after_steps` as an absolute
update count, so repeating a pause at the same step preserves optimizer and sampler state.

The resume checkpoint records the manifest fingerprint used at startup, the latest update's
metrics, the selected validation checkpoint, and the zero-step fallback digest. Each qualifying
best model has a step-specific weights file. Resume verifies its digest and can restore the
`stabilizer_best_constrained.pt` alias. One trainer at a time can write to a run directory.

Update metrics cover the whole gradient accumulation group. Losses and coverage average over
the sampled window pairs, denominators add across the group, and an empty flag means the
entire group lacked support for that term. A nonfinite objective or an unrecoverable gradient
failure stops training before the optimizer changes the weights.

The encoder-aligned model uses training checkpoint v10, analytic report v9, and resume-smoke
report v6. Start fresh optimizer state and regenerate both gates for training with this alignment.
Inference checkpoints record their feature grid. The loader evaluates v5 inference weights using
their original feature alignment. Regenerate prior calibration and locked validation reports
using v7 for the updated confidence normalization.

The smoke report records peak CUDA allocation. A separate production-resolution throughput gate
is still required. The pilot qualifies the temporal-depth method on its development corpus; it
cannot approve the complete stereo product.

## 7. Learned temporal-depth research

The current RGB-D pilot trains and validates without RAFT. Use the existing training
entry point with its default configuration. [Setup, selection and resume instructions](../temporal_depth_stabilizer.md#training-the-raft-free-smoother)

```bash
OMP_NUM_THREADS=2 .venv/bin/python scripts/temporal_depth/run_training.py
```

To reproduce the earlier flow-guided training configuration, use its explicit config.

```bash
python scripts/temporal_depth/run_training.py \
  --config configs/temporal_depth/train.yaml \
  --resume
```

This command is not required for the current production path. Use it only for a locked experiment
whose candidate must beat the calibrated prior. Training uses BF16, 384- or 512-pixel crops,
gradient accumulation, precomputed Depth Pro and flow, and peak-memory guards for one 32 GB RTX
5090.

No stage may silently restart from an incompatible checkpoint or accept a partial cache.

## 8. Broader temporal-depth qualification

Evaluate the repaired prior on diverse real videos and additional sequence-disjoint synthetic
data before promotion. A more complex learned candidate is justified only by a measured failure
and must beat both raw depth and the repaired prior under identical masks and constraints.

## 9. Calibration and locked evaluation

```bash
python scripts/temporal_depth/evaluate.py \
  --manifest manifests/temporal_depth/tartanairv2_pilot.json \
  --checkpoint artifacts/temporal_depth/production/stabilizer_latest.pt \
  --split calibration \
  --output reports/temporal_depth/metrics_calibration.json

python scripts/temporal_depth/calibrate.py \
  --evaluation reports/temporal_depth/metrics_calibration.json \
  --output reports/temporal_depth/calibration.json

python scripts/temporal_depth/evaluate.py \
  --manifest manifests/temporal_depth/tartanairv2_pilot.json \
  --checkpoint artifacts/temporal_depth/production/stabilizer_latest.pt \
  --split validation \
  --output reports/temporal_depth/metrics_validation.json

python scripts/temporal_depth/check_promotion.py \
  --evaluation reports/temporal_depth/metrics_validation.json \
  --calibration reports/temporal_depth/calibration.json \
  --analytic artifacts/temporal_depth/analytic.json \
  --smoke artifacts/temporal_depth/smoke.json \
  --thresholds configs/temporal_depth/promotion.yaml \
  --output reports/temporal_depth/promotion_validation.json
```

The evaluator compares raw Depth Pro, EMA, geometry-aware robust filtering, the locked temporal
prior, and the RGB-D temporal stabilizer under identical frames and masks. Promotion fails closed
unless every quality,
calibration, memory, determinism, and throughput gate in `docs/evaluation.md` passes. Evaluation
uses the model's declared metric-depth range consistently and stores a deterministic bounded
calibration sample instead of serializing every valid pixel into JSON. Memory-bounded pilot
evaluation uses the same center crop for every target in a shot so adjacent predictions remain in
one coordinate system; random crops are training-only.

## 10. Stabilize a video

The standalone temporal-depth CLI remains to be extracted from the end-to-end runner. The
implemented inference path in `scripts/run_stereo_pipeline.py`:

1. decodes RGB and detects shots;
2. estimates one recording-level focal from at most 32 evenly distributed decoded source frames,
   then loads or computes every Depth Pro map with that focal locked;
3. loads or computes frozen bidirectional flow;
4. computes one calibrated robust-prior target at a time from a cached five-frame window;
5. loads no temporal-depth model checkpoint;
6. writes stabilized depth, correction, confidence, and provenance;
7. verifies constant-memory and shot-reset behavior.

It supports `--max-frames` for smoke tests and fails clearly on incompatible assets.

### Export viewable diagnostics

After a conversion run retained with `--keep-work-dir`, export ordinary H.264 MP4 diagnostics
without rerunning Depth Pro or temporal stabilization:

```bash
python scripts/export_stereo_diagnostics.py \
  --work-dir artifacts/stereo_smoke/people_walking_work \
  --report artifacts/stereo_smoke/people_walking_sbs.report.json \
  --output-dir artifacts/stereo_smoke/people_walking_diagnostics \
  --device cuda:0 \
  --batch-size 8
```

The exporter writes raw Depth Pro, stabilized depth, warped-right RGB, warped-right target depth,
the renderer-derived inpainting mask, and a labeled six-panel overview as broadly playable H.264
MP4 files. Raw and stabilized depth use one locked inverse-depth color range for the complete clip,
so frame-to-frame color changes represent depth changes rather than per-frame normalization.

For a pipeline run configured with `temporal_depth_mode: raw-depth`, render diagnostics directly
from the raw Depth Pro frames and omit stabilized depth from the outputs:

```bash
python scripts/export_stereo_diagnostics.py \
  --work-dir artifacts/stereo_smoke/savannah_raw_depth_work_v1 \
  --report artifacts/stereo_smoke/savannah_raw_depth_sbs.report.json \
  --output-dir artifacts/stereo_smoke/savannah_raw_depth_comparison \
  --depth-source raw \
  --device cuda:0 \
  --batch-size 8
```

In this mode, both bottom-row warped-right views and the inpainting mask are derived from raw depth.

To A/B the repaired prior against that raw run while holding the renderer, mask, and inpainter
settings fixed, run the diagnostic-only maximum-strength candidate:

```bash
python scripts/run_stereo_pipeline.py \
  --input /home/thoalst/Downloads/savannah.mp4 \
  --output artifacts/stereo_smoke/savannah_repaired_prior_sbs.mkv \
  --right-output artifacts/stereo_smoke/savannah_repaired_prior_right.mkv \
  --viewable-output artifacts/stereo_smoke/savannah_repaired_prior_Full_SBS.mp4 \
  --release configs/pipeline/savannah_repaired_prior_ablation.yaml \
  --work-dir artifacts/stereo_smoke/savannah_repaired_prior_work_v1 \
  --working-width 960 \
  --keep-work-dir \
  --resume

python scripts/export_stereo_diagnostics.py \
  --work-dir artifacts/stereo_smoke/savannah_repaired_prior_work_v1 \
  --report artifacts/stereo_smoke/savannah_repaired_prior_sbs.report.json \
  --output-dir artifacts/stereo_smoke/savannah_repaired_prior_comparison \
  --device cuda:0 \
  --batch-size 8
```

This config uses blend ratio `1.0` to expose the repaired prior's full bounded effect; it is an
ablation, not a calibrated release. Compare its `overview.mp4` with the raw overview before
promoting any nonzero blend.

### Locked boundary-cleanup ablation

When the diagnostic warped right eye contains a thin contaminated contour immediately outside the
edit mask, compare final mask dilations without changing depth, baseline, M2SVid weights, global
noise, tiling, or any other release setting:

```bash
python scripts/inpainter/run_mask_radius_ablation.py \
  --input /home/thoalst/Downloads/savannah.mp4 \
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

## 11. Rectilinear stereo rendering

`warping.RectilinearStereoRenderer` consumes the selected raw or stabilized metric depth and
calibrated pinhole intrinsics. It emits warped right RGB, target depth, coverage, disocclusion,
collision, edge uncertainty, confidence, source coordinates, and valid occluder-relative depth
bounds for attributable disocclusions.

The right-eye stage uses only the current left frame and its selected depth. Temporal
correspondence is not used to copy neighboring RGB or depth into the right eye.

## 12. Train the M2SVid geometry adapter

Initialize the base network from the pinned released M2SVid checkpoint and train only the declared
geometry adapter and explicitly unfrozen blocks:

```bash
python scripts/inpainter/train_m2svid_geometry_adapter.py \
  --config configs/inpainter/geometry_adapter_train.yaml \
  --resume
```

Training consumes calibrated rectangular stereo. Runtime conditioning fields are left RGB, warped
right RGB, edit mask, visible target depth and validity, renderer confidence, and valid
occluder-relative depth bounds. Real target-right RGB/depth are labels only. The training report
records depth-bound coverage, depth-order loss coverage, generated-region quality, known-region
preservation, temporal consistency, peak memory, and exact base/adapter checkpoint identities.

The adapter is promoted only if it beats the frozen base M2SVid ablation on locked calibrated
stereo without unacceptable source-supported detail changes, stereo-geometry regressions,
temporal seams, or memory beyond the declared budgets.

## 13. M2SVid validation

Validate renderer-to-inpainter integration on a calibrated prepared sequence:

```bash
python scripts/inpainter/evaluate_m2svid.py \
  --sequence /path/to/prepared-sequence \
  --output artifacts/inpainter_smoke_real/evaluation.json \
  --frames 25 \
  --resolution 512
```

This test checks finite complete-frame output, source-supported-region change, temporal behavior,
overlap tile boundaries, and depth-order compliance where an occluder-relative bound is valid.
Release still requires calibrated real-stereo metrics.

## 14. Rectilinear end-to-end conversion

After every checkpoint and compatibility gate passes:

```bash
python scripts/run_stereo_pipeline.py \
  --input /path/to/input.mp4 \
  --output /path/to/output-sbs.mkv \
  --right-output /path/to/output-right.mkv \
  --release configs/pipeline/production.yaml \
  --work-dir /path/to/resumable-work \
  --keep-work-dir \
  --resume
```

The tested 200-frame RTX 5090 smoke conversion is:

```bash
python scripts/run_stereo_pipeline.py \
  --input /home/thoalst/Downloads/savannah.mp4 \
  --output artifacts/stereo_smoke/savannah_inpainted_sbs.mkv \
  --right-output artifacts/stereo_smoke/savannah_inpainted_right.mkv \
  --release configs/pipeline/production.yaml \
  --work-dir artifacts/stereo_smoke/savannah_work \
  --working-width 960 \
  --keep-work-dir \
  --resume
```

In addition to the archival MKV and optional right-eye video, this command automatically writes
`artifacts/stereo_smoke/savannah_inpainted_Full_SBS.mp4`. This viewable adapter is encoded directly
from the final composed frames as H.264/YUV420p with AAC audio, fast-start metadata, and
`left_right` stereo signaling. Its `Full_SBS` filename also enables automatic full-SBS recognition
in compatible headset players. Pass `--viewable-output /path/to/name_Full_SBS.mp4` to select a
different path or `--no-viewable-mp4` to disable this adapter.

Every work directory is bound to the canonical input path, source file identity, decode width, and
frame limit. Never reuse a work directory for a different input video: the runner fails closed
before decoding so `--resume` cannot mix RGB, depth, flow, or inpainting artifacts across videos.

The production release uses 320-pixel M2SVid tiles with 64-pixel overlap. On unusually large
portrait frame areas, cuDNN may reject optional high-workspace convolution plans and continue with
a lower-workspace fallback. This warning is recoverable when tile progress continues; a fatal OOM
instead raises an exception and stops the process. Remove `--max-frames` to process the complete
input video.

Production now uses M2SVid's complete predicted right eye without restoring warped pixels. The
standard `production.yaml` command above therefore generates every spatial tile and blends the
complete prediction across temporal windows. The warp and true disocclusion mask remain M2SVid
conditioning; production does not replace them with an all-masked, out-of-distribution input.

To compare against the former exact-composition policy, run this profile after the corresponding
production run has finished:

```bash
python scripts/run_stereo_pipeline.py \
  --input /home/thoalst/Videos/bj.mp4 \
  --output artifacts/stereo_smoke/bj_masked_exact_right_sbs.mkv \
  --right-output artifacts/stereo_smoke/bj_masked_exact_right.mkv \
  --viewable-output artifacts/stereo_smoke/bj_masked_exact_right_Full_SBS.mp4 \
  --release configs/pipeline/masked_exact_right_ablation.yaml \
  --work-dir artifacts/stereo_smoke/bj_raw_depth_work \
  --working-width 960 \
  --keep-work-dir \
  --resume
```

Reusing this work directory with `--resume` retains decoded RGB, raw Depth Pro, and the
recording-locked focal calibration. The changed render-stage identity deliberately reruns M2SVid
and replaces only the work directory's intermediate stereo frames; already encoded production
outputs remain untouched. Do not run two pipelines against the same work directory concurrently.
The masked-exact profile may skip tiles with no holes, then restores warped pixels outside the
edit mask exactly.

With a qualified temporal-prior release, the command performs:

```text
decode and shot detection
→ Depth Pro
→ bidirectional correspondence
→ RGB-D temporal depth stabilization
→ shot-stable rectilinear stereo rendering
→ renderer-derived edit mask and depth-bound metadata
→ depth-conditioned M2SVid completion
→ complete M2SVid-predicted right eye
→ [ LEFT | RIGHT ] full-SBS encoding
→ viewable H.264/AAC Full-SBS MP4 adapter
```

Omit `--right-output` when only SBS is needed. Use `--skip-inpaint` only for geometry diagnostics
and `--max-frames` only for smoke tests. The current fail-safe `production.yaml` skips
bidirectional correspondence and temporal stabilization and routes raw Depth Pro directly into
the same renderer and inpainter stages.

### Experimental metric Video Depth Anything comparison

`scripts/experiments/evaluate_video_depth.py` compares a saved `--save-stages` run with
Metric Video Depth Anything Large. It reuses the decoded left frames and fixed intrinsics,
then runs the existing renderer and M2SVid with the reference completion settings.
This is an experiment; the production depth backend remains Depth Pro.

The local installation is under
`/home/thoalst/.local/share/video_depth_inpainter/video-depth-anything`. Its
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

### Experimental StereoCrafter2 comparison (research and education only)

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

## 15. Repository checks

```bash
ruff check .
pytest -q
```

Before expensive training, run the targeted temporal correspondence, stabilizer, geometry,
inpainting, and end-to-end smoke suites. Documentation and implementation changes are incomplete
until both Ruff and Pytest pass.
