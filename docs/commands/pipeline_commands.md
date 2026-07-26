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

Run the pinned Depth Pro checkpoint on every RGB frame:

```bash
python scripts/temporal_depth/precompute_depthpro.py \
  --config configs/temporal_depth/depthpro.yaml \
  --resume
```

Ground-truth depth is never used as model input. Every output records the RGB frame checksum,
Depth Pro checkpoint, preprocessing, optical-axis convention, metres unit, resolution, and finite
validity.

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

## 5. Analytic overfit gate

Before corpus training, overfit a deterministic sequence containing known camera-space depth
change, a thin foreground structure, and injected structured framewise depth flicker:

```bash
python scripts/temporal_depth/run_analytic_overfit.py \
  --config configs/temporal_depth/analytic_overfit.yaml \
  --report artifacts/temporal_depth/analytic.json
```

The gate requires:

- substantial motion-compensated flicker reduction;
- correct changing camera-space depth;
- retained thin-boundary detail;
- overfit completion within the declared step budget.

Failure blocks larger training.

Then prove an actual training checkpoint can resume exactly after one optimizer step:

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

1. deterministic analytic overfit;
2. exact one-batch forward/backward/checkpoint/resume smoke;
3. bounded BF16 pilot training;
4. calibration-split evaluation;
5. validation evaluation under the same baseline matrix and masks;
6. correction-confidence calibration;
7. fail-closed promotion decision.

The smoke report records peak CUDA allocation. A separate production-resolution throughput gate
is still required. The pilot proves learnability and infrastructure health; it cannot approve a
production release.

## 7. Production training

```bash
python scripts/temporal_depth/run_training.py \
  --config configs/temporal_depth/train.yaml \
  --resume
```

Training uses BF16, 384- or 512-pixel crops, gradient accumulation, precomputed Depth Pro and flow,
and peak-memory guards for one 32 GB RTX 5090. It writes per-epoch validation, loss-mask coverage,
gradient health, correction statistics, confidence coverage, memory, throughput, and checkpoint
identity.

No stage may silently restart from an incompatible checkpoint or accept a partial cache.

## 8. Future real-video temporal adaptation

Real-video adaptation is approved future work, but its command is not implemented. Its intended
scope is to freeze the flow provider and most spatial encoder weights, then adapt temporal
attention, fusion, gate, and decoder using raw Depth Pro anchoring, validated flow consistency,
cross-window consistency, and do-no-harm validation. It cannot replace supervised metric
evaluation.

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

The evaluator compares raw Depth Pro, EMA, geometry-aware robust filtering, and the RGB-D temporal
stabilizer under identical frames and masks. Promotion fails closed unless every quality,
calibration, memory, determinism, and throughput gate in `docs/evaluation.md` passes.

## 10. Stabilize a video

The standalone temporal-depth CLI remains to be extracted from the end-to-end runner. The
implemented inference path in `scripts/run_stereo_pipeline.py`:

1. decodes RGB and detects shots;
2. loads or computes framewise Depth Pro;
3. loads or computes frozen bidirectional flow;
4. encodes each RGB-D frame once;
5. predicts one target at a time from a cached five-frame window;
6. writes stabilized depth, correction, confidence, and provenance;
7. verifies constant-memory and shot-reset behavior.

It supports `--max-frames` for smoke tests and fails clearly on incompatible assets.

## 11. Rectilinear stereo rendering

`warping.RectilinearStereoRenderer` consumes stabilized metric depth and calibrated pinhole
intrinsics. It emits warped right RGB, target depth, coverage, disocclusion, collision, edge
uncertainty, confidence, source coordinates, and valid occluder-relative depth bounds for
attributable disocclusions.

The right-eye stage uses only the current left frame and its stabilized depth. Temporal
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
stereo without regressing trusted-pixel preservation, stereo geometry, temporal seams, or memory
beyond the declared budgets.

## 13. M2SVid validation

Validate renderer-to-inpainter integration on a calibrated prepared sequence:

```bash
python scripts/inpainter/evaluate_m2svid.py \
  --sequence /path/to/prepared-sequence \
  --output artifacts/inpainter_smoke_real/evaluation.json \
  --frames 25 \
  --resolution 512
```

This test checks finite output, exact trusted-pixel preservation, temporal behavior, overlap tile
boundaries, and depth-order compliance where an occluder-relative bound is valid. Release still
requires calibrated real-stereo metrics.

## 14. Rectilinear end-to-end conversion

After every checkpoint and compatibility gate passes:

```bash
python scripts/run_stereo_pipeline.py \
  --input /path/to/input.mp4 \
  --output /path/to/output-sbs.mkv \
  --right-output /path/to/output-right.mkv \
  --work-dir /path/to/resumable-work \
  --config configs/pipeline/production.yaml \
  --resume
```

The command performs:

```text
decode and shot detection
→ Depth Pro
→ bidirectional correspondence
→ RGB-D temporal depth stabilization
→ shot-stable rectilinear stereo rendering
→ renderer-derived edit mask and depth-bound metadata
→ depth-conditioned M2SVid completion
→ exact trusted-pixel composition
→ [ LEFT | RIGHT ] full-SBS encoding
```

Omit `--right-output` when only SBS is needed. Use `--skip-inpaint` only for geometry diagnostics
and `--max-frames` only for smoke tests.

## 15. Repository checks

```bash
ruff check .
pytest -q
```

Before expensive training, run the targeted temporal correspondence, stabilizer, geometry,
inpainting, and end-to-end smoke suites. Documentation and implementation changes are incomplete
until both Ruff and Pytest pass.
