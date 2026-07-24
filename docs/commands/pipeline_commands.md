# Pipeline commands

Run every command from the repository root after activating `.venv`. Configuration files contain
machine-specific dataset and checkpoint paths; inspect them before launching a job.

The implemented workflow produces rectangular side-by-side stereoscopic video for VR-headset and
3D-player playback through
explicit temporal geometry, directional ConfidenceNet predictions, the fifteen-channel Refiner
contract, the rectilinear stereo renderer, and the released mask-aware M2SVid model. This is the
primary product workflow. New model contracts require newly trained checkpoints; production
commands deliberately refuse incompatible assets.

The temporal geometry stack stabilizes depth. Right-eye generation itself remains simple:
same-frame rectangular warping, a renderer-derived edit mask, M2SVid completion, and exact
trusted-pixel composition.

## 1. Environment

```bash
source .venv/bin/activate
```

Installation and extension rebuild instructions are in
[installation_commands.md](installation_commands.md).

## 2. Prepare TartanAir v2

Review these files first:

- `configs/data_prep/tartanairv2_download.yaml`
- `configs/data_prep/tartanairv2_prepare.yaml`
- `configs/data_prep/tartanairv2_splits.yaml`

```bash
python scripts/data_prep_tartanairv2/download.py \
  --config configs/data_prep/tartanairv2_download.yaml

python scripts/data_prep_tartanairv2/prepare_tartanairv2.py \
  --config configs/data_prep/tartanairv2_prepare.yaml

python scripts/data_prep_tartanairv2/build_splits.py \
  --config configs/data_prep/tartanairv2_splits.yaml
```

Before continuing, verify the prepared depth convention, intrinsics, and pose convention against
`geometry.md`. Dataset preparation is not considered valid merely because files were produced.

## 3. Precompute Depth Pro and teacher labels

Run Depth Pro on the prepared corpus:

```bash
python scripts/confidence/precompute_dataset_depthpro.py \
  --config configs/confidence/precompute_depthpro.yaml
```

Compute the global reprojection-error scale from the training split:

```bash
python scripts/confidence/compute_u_scale.py \
  --config configs/confidence/precompute_u_scale.yaml
```

Generate ground-truth correspondence, visibility, and confidence labels. These are teacher-only;
runtime motion-compensated features must come from the temporal geometry engine.

```bash
python scripts/confidence/precompute_confidence_geometry_labels_corpus.py \
  --config configs/confidence/precompute_geometry.yaml
```

Build split manifests:

```bash
python scripts/confidence/build_confidence_manifest.py \
  --config configs/confidence/manifest.yaml
```

Check label health before training:

```bash
python scripts/confidence/label_health_check.py \
  --manifest manifests/confidence/tartanairv2_train.json \
  --out reports/confidence/label_health.json \
  --plot-dir reports/confidence/label_plots
```

## 4. Precompute temporal geometry

First generate a held-out calibration corpus and evaluate it against metric poses:

```bash
python scripts/geometry_engine/precompute_geometry.py \
  --manifest manifests/confidence/tartanairv2_val.json \
  --config configs/geometry_engine/precompute.yaml \
  --fps 10 \
  --artifact-id geometry-v2-calibration \
  --resume

python scripts/geometry_engine/evaluate_geometry.py \
  --manifest manifests/confidence/tartanairv2_val.json \
  --artifact-id geometry-v2-calibration \
  --output artifacts/geometry_calibration/evaluation.json \
  --calibration-jsonl artifacts/geometry_calibration/rows.jsonl

python scripts/geometry_engine/calibrate_reliability.py \
  --input artifacts/geometry_calibration/rows.jsonl \
  --output artifacts/geometry_calibration/calibration.json \
  --minimum-samples 1000 \
  --target-precision 0.95 \
  --base-config configs/geometry_engine/precompute.yaml \
  --config-output configs/geometry_engine/precompute.production.yaml
```

Reliability calibration uses only the calibration split. Require `"locked": true` in the resulting
JSON. Then rerun geometry with `precompute.production.yaml` and the immutable
`geometry-v2-production` artifact ID on every downstream split. Pair artifacts are the canonical
storage; directional per-frame tensors are derived on demand. A successful run writes explicit
records for rejected and shot-boundary pairs before ConfidenceNet or Refiner training.

For a first end-to-end experiment, run the isolated pilot before committing to the full corpus:

```bash
python scripts/run_pilot_training.py
```

The pilot deterministically selects one short sequence per scene before filling any remaining
slots: six train sequences, two validation sequences, and one test sequence by default. The
current selection contains 4,185 frames rather than roughly 90,000. It uses the locked production
geometry configuration and `geometry-v2-production` artifact ID, so compatible completed geometry
is resumed and remains useful to production. Model-dependent outputs are isolated:

- manifests under `manifests/pilot/`;
- ConfidenceNet predictions under each sequence's `confidence/pred_pilot/`;
- Refiner packs under each sequence's `refiner_ssm_pilot/`;
- checkpoints, calibration, reports, state, and logs under pilot-specific paths.

The pilot trains ConfidenceNet for five epochs and the Refiner for four epochs, evaluates the same
raw Depth Pro, EMA, robust geometry filter, and learned Refiner baselines, and writes the promotion
decision in report-only mode. A pilot promotion is evidence that the approach is worth scaling,
not a release approval: final thresholds must still pass on the complete locked splits. Pilot
selection and stage completion are recorded in `artifacts/pilot_release/`. The same `--start-at`,
`--stop-after`, and `--dry-run` controls are available.

Only after the pilot executes correctly and its temporal metrics justify scaling, run the complete,
restartable geometry-to-model workflow:

```bash
python scripts/run_production_training.py
```

It validates the locked calibration, processes train/validation/test geometry with bounded
128-frame chunks, first bootstraps source-only manifests, regenerates labels and the declared
runtime/teacher geometry mixture, then rebuilds strict training manifests. It trains and calibrates
ConfidenceNet, precomputes directional predictions and Refiner inputs, then trains and evaluates
the Refiner. Its final stage applies the locked four-system promotion gate and refuses to mark the
Refiner releasable on a partial or regressed report.
Long geometry stages display an outer sequence bar plus per-sequence shot-scan and geometry-pair
bars. A third active-chunk bar reports frame and depth loading, RAFT batches, pair geometry,
bundle-adjustment windows, geometry refresh, and artifact writes. The pair bar reports the active
chunk, its frame interval, cached versus newly computed pairs, throughput, elapsed time, and ETA.
Progress output is streamed live through the production runner and copied into the stage log; the
runner also prints the current stage number out of the selected stages. Pass `--no-progress`
directly to
`precompute_geometry.py` only when machine-readable output is required.
Successful stages and exact commands are recorded in
`artifacts/production_release/training_state.json`; logs are written beside it. `--start-at`,
`--stop-after`, and `--dry-run` support controlled operation. A completed stage is skipped only
when its recorded command exactly matches the current command.

## 5. Train and calibrate ConfidenceNet

```bash
python scripts/confidence/train_confidence_net.py \
  --config configs/confidence/train.yaml

python scripts/confidence/calibrate_confidence_net.py \
  --config configs/confidence/calibrate.yaml

python scripts/confidence/eval_confidence_net.py \
  --config configs/confidence/eval.yaml
```

Calibration must precede downstream prediction precompute. Do not fit calibration on the test
manifest.

## 6. Precompute calibrated ConfidenceNet predictions

```bash
python scripts/confidence/precompute_confidence_predictions_splits.py \
  --config configs/confidence/precompute_confidence_predictions_splits.yaml
```

The output used by the Refiner must reference the locked ConfidenceNet calibration, training-split
normalization statistics, and exact frozen geometry-engine artifact version.

## 7. Train the Refiner SSM

Build joint manifests and validate required upstream artifacts:

```bash
python scripts/refiner_ssm/build_joint_ssm_manifest.py \
  --config configs/refiner_ssm/build_joint_manifest.yaml
```

Precompute temporal Refiner inputs:

```bash
python scripts/refiner_ssm/precompute_ssm_corpus.py \
  --config configs/refiner_ssm/precompute.yaml
```

Train and evaluate:

```bash
python scripts/refiner_ssm/train_ssm_refiner_streaming.py \
  --config configs/refiner_ssm/train.yaml

python scripts/refiner_ssm/eval_ssm_refiner.py \
  --config configs/refiner_ssm/eval.yaml

python scripts/refiner_ssm/check_refiner_promotion.py \
  --evaluation reports/refiner_ssm/metrics_val.json \
  --out reports/refiner_ssm/promotion_val.json
```

The evaluation report contains raw Depth Pro, EMA, geometry-aware robust filtering, and Refiner
SSM under the same geometry and masks. A nonzero promotion-check exit is a release rejection, not
an infrastructure warning.

Run the state/determinism check after changes to temporal execution:

```bash
python scripts/refiner_ssm/check_ssm_streaming_determinism.py \
  --help
```

Select the concrete arguments appropriate to the checkpoint and comparison mode. The canonical
state semantics are defined in `refiner_ssm.md`; a script passing does not override that contract.

## 8. In-the-wild depth visualization

Per-frame Depth Pro visualization:

```bash
python scripts/visualization/video_depth_infer.py \
  --config configs/visualization/video_depth_infer.yaml \
  --video /path/to/input.mp4 \
  --out-dir /path/to/output
```

The obsolete all-in-one PoseSSM visualization wrapper was removed. Use checkpoint, calibration,
normalization, and geometry artifacts from one compatible model release when adding the final
video orchestration command.

## 9. Rectilinear stereo rendering

`warping.RectilinearStereoRenderer` is the calibrated planar implementation. It accepts general
intrinsics and (T_{R\leftarrow L}), and emits the warped right eye, target depth, coverage,
disocclusion, collision, edge uncertainty, confidence, and source coordinates.

This renderer is the production target for conventional rectangular left/right stereo. It does
not convert the source projection into a sphere.

The obsolete flow-only preview warper was removed. Use
`inpainter.StereoVideoPipeline` for renderer-to-video-inpainter integration. It composites
generated content only under the renderer-derived mask and preserves all known warped pixels
exactly.

`inpainter.StereoVideoPipeline` converts this output into M2SVid conditioning and preserves all
pixels outside the renderer-derived edit mask exactly.

## 10. Production M2SVid inpainter

Required runtime assets are declared in `configs/pipeline/production.yaml`. Validate the actual
renderer-to-model path on a prepared real sequence:

```bash
python scripts/inpainter/evaluate_m2svid.py \
  --sequence /path/to/prepared-sequence \
  --output artifacts/inpainter_smoke_real/evaluation.json \
  --frames 25 \
  --resolution 512
```

This test requires CUDA and checks finite output, exact known-pixel preservation, temporal change,
and gradients at the real overlap-tile edges. Promotion still requires calibrated real-stereo
metrics from `evaluation.md`.

## 11. Optional inpainter fine-tuning

Use these scripts only when the released M2SVid baseline misses a locked quality gate. Ordinary SVD
is not a drop-in inpainting model.

Precompute a real stereo dataset:

```bash
python scripts/data_prep_inpainter/preprocess_real_data.py \
  --manifest /path/to/stereo-manifest.json \
  --run-ssm \
  --ssm-checkpoint /path/to/refiner.pt
```

Train the experimental model:

```bash
python scripts/inpainter/train_real.py \
  --manifest /path/to/stereo-manifest.json \
  --svd-model /path/to/compatible-inpainting-model \
  --phase 1 \
  --amp \
  --save-dir checkpoints/inpainter
```

Do not promote an experimental checkpoint until all gates in `evaluation.md` pass.

## 12. Rectilinear end-to-end conversion

After the production geometry configuration and both new checkpoints have passed their gates:

```bash
python scripts/run_stereo_pipeline.py \
  --input /path/to/input.mp4 \
  --output /path/to/output-sbs.mkv \
  --right-output /path/to/output-right.mkv \
  --work-dir /path/to/resumable-work \
  --config configs/pipeline/production.yaml \
  --resume
```

The command decodes video, preserves shot boundaries through every temporal stage, runs Depth Pro,
geometry, ConfidenceNet, Refiner, same-frame stereo rendering, and M2SVid. It applies the
configured rectilinear angular-parallax limit and runs overlapping 25-frame generation windows
within each shot. Overlaps blend only editable pixels; trusted warped pixels are copied exactly.
The Refiner writes a per-frame calibrated confidence artifact, which the renderer propagates into
the right view and thresholds as part of the edit mask.
The command then encodes side-by-side stereo, optionally encodes the standalone rectangular right
eye, copies audio, and remuxes source metadata. Omit `--right-output` when only side-by-side stereo
is needed. Use `--skip-inpaint` only for a geometry-only diagnostic and `--max-frames` only for
smoke tests.

The full side-by-side output contains the source-derived left eye followed by the generated right
eye. Each eye is an ordinary rectangular pinhole view with matching dimensions, so the packed
output is twice the per-eye width. Select the player's `3D SBS`, `SBS`, or `left/right` projection
mode if it does not recognize the `stereo_mode=left_right` stream metadata automatically.

This is the primary and only VR playback workflow supported by this repository.

## 13. Repository checks

Documentation-only changes do not alter Python behavior, but the standard repository checks are:

```bash
ruff check .
pytest
```

Run targeted geometry, state, and model tests before expensive corpus precompute or training.
