# Pipeline commands

Run every command from the repository root after activating `.venv`. Configuration files contain
machine-specific dataset and checkpoint paths; inspect them before launching a job.

The implemented workflow reaches refined monocular depth through explicit temporal geometry,
directional ConfidenceNet predictions, and the fifteen-channel Refiner contract. The calibrated
stereo renderer and renderer-to-inpainter Python integration are implemented; final video decode,
encode, and release-check orchestration remains to be added.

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

```bash
python scripts/geometry_engine/precompute_geometry.py \
  --manifest manifests/refiner_ssm/tartanair_ssm_train.json \
  --config configs/geometry_engine/precompute.yaml \
  --fps 10

python scripts/geometry_engine/calibrate_reliability.py \
  --input reports/geometry/reliability_calibration.jsonl \
  --output reports/geometry/reliability_calibrator.json
```

Reliability calibration uses only the calibration split. Geometry precompute must be rerun with the
locked calibrator to produce immutable train, validation, and test artifacts. A successful run must
write explicit records for rejected pairs and pass the geometry tests before ConfidenceNet or
Refiner training.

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
```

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

## 9. Stereo rendering

`warping.StereoRenderer` is the canonical implementation. It accepts general calibrated
intrinsics and (T_{R\leftarrow L}), and emits the warped right eye, target depth, coverage,
disocclusion, collision, edge uncertainty, confidence, and source provenance. The legacy command
below remains useful for quick rectified previews but does not expose the complete artifact set.

Left to virtual right:

```bash
python -m warping.warp_video \
  --left-video /path/to/left.mp4 \
  --depth-npz /path/to/depth.npz \
  --output-dir /path/to/warp-output \
  --baseline 0.065 \
  --device cuda
```

The depth file must contain positive optical-axis depth in metres. Use
`inpainter.StereoVideoPipeline` for renderer-to-video-inpainter integration. It composites
generated content only under the renderer-derived mask and preserves all known warped pixels
exactly.

## 10. Experimental inpainter

These scripts correspond to the current experimental implementation, not the production target in
`inpainter.md`. In particular, use only a genuinely compatible masked-video architecture; ordinary
SVD is not a drop-in inpainting model.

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

## 11. Repository checks

Documentation-only changes do not alter Python behavior, but the standard repository checks are:

```bash
ruff check .
pytest
```

Run targeted geometry, state, and model tests before expensive corpus precompute or training.
