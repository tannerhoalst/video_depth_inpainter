# Pipeline command contract

This page defines the command-line workflow the implementation must expose. The source of truth
for command availability is [Implementation status](../implementation_status.md). Commands whose
stage is not yet implemented are interface requirements for the implementation phase, not claims
that a script already exists.

Run commands from the repository root after activating `.venv`. Every long-running command must
support resumable atomic artifacts, visible progress, a machine-readable report, and `--help`.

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
identities. The loader rejects duplicate sequences and any source group crossing split boundaries.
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
and excludes unused full-resolution diagnostics from the training cache. It does not write
corrected depth. After both precomputes, require complete compatible artifacts:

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

## 5. Analytic overfit gate

Before corpus training, overfit a deterministic sequence containing known camera-space depth
change, a thin foreground structure, and injected structured framewise depth flicker:

```bash
python scripts/temporal_depth/run_analytic_overfit.py \
  --config configs/temporal_depth/analytic_overfit.yaml \
  --report artifacts/temporal_depth/analytic.json
```

The gate requires:

- direct refined-frame `t` to refined-frame `t+1` temporal supervision;
- substantial motion-compensated flicker reduction;
- correct changing camera-space depth;
- retained thin-boundary detail;
- overfit completion within the declared step budget.

Failure blocks larger training.

The pilot proves an actual training checkpoint can resume exactly after one optimizer step after
the temporal prior has passed its locked validation gate. To rerun that smoke independently after a
successful pilot:

```bash
python scripts/temporal_depth/run_training_smoke.py \
  --config configs/temporal_depth/train.yaml \
  --report artifacts/temporal_depth/smoke.json
```

## 6. Pilot training

The pilot uses small sequence-disjoint subsets from every supervised dataset:

```bash
python scripts/temporal_depth/run_pilot.py \
  --config configs/temporal_depth/pilot.yaml \
  --resume
```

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
constraints. The historical first-generation pilot selected blend ratio `0.8`; the fixed prior
passed locked validation, while the learned candidate did not improve on it. That prior later
failed full-resolution downstream inspection; its reports are schema-incompatible with the
repaired algorithm and must not be reused.

Until this workflow produces a new passing calibration and downstream qualification, the
production release config uses `temporal_depth_mode: raw-depth`. A zero-residual checkpoint
remains only as an evaluation fixture for comparing the learned interface with the fixed prior.

The smoke report records peak CUDA allocation. A separate production-resolution throughput gate
is still required. The pilot qualifies the temporal-depth method on its development corpus; it
cannot approve the complete stereo product.

## 7. Optional learned temporal-depth research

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

## 15. Repository checks

```bash
ruff check .
pytest -q
```

Before expensive training, run the targeted temporal correspondence, stabilizer, geometry,
inpainting, and end-to-end smoke suites. Documentation and implementation changes are incomplete
until both Ruff and Pytest pass.
