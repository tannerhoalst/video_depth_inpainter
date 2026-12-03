# TartanAir v2 data preparation

This folder contains small helpers to download, customize, and prepare TartanAir v2 for the
canonical RGB-D temporal-depth pipeline.

## Requirements

Use the [project environment](../../docs/commands/installation_commands.md) for downloading and preparing sequences. The optional camera-customization step also imports the TartanAir toolbox.

```bash
.venv/bin/python scripts/data_prep_tartanairv2/download.py --help
```

## 1) Download a subset (recommended)

Download only what is needed for temporal-depth training: RGB and metric depth for a small set of
cameras.

```bash
.venv/bin/python scripts/data_prep_tartanairv2/download.py \
  --root /data/tartanairv2 \
  --env ArchVizTinyHouseDay \
  --difficulty easy \
  --modalities image,depth \
  --cameras lcam_front \
  --num-workers 4
```

Downloads extract automatically. Pass `--keep-zips` to retain the archives. The single-environment example is suitable for checking preparation. For the multi-environment pilot, use the checked-in selection and set the storage path to your dataset directory.

```bash
.venv/bin/python scripts/data_prep_tartanairv2/download.py \
  --config configs/data_prep/tartanairv2_download.yaml --root /data/tartanairv2
```

## 2) Optional: customize camera models

If you want a standardized pinhole camera model (consistent intrinsics across envs), you can resample the 6-view raw data into a single camera model.

```bash
.venv/bin/python scripts/data_prep_tartanairv2/customize.py \
  --root /data/tartanairv2 \
  --env ArchVizTinyHouseDay \
  --difficulty easy \
  --trajectory-id P000 \
  --modality image,depth \
  --model pinhole \
  --raw-side left \
  --width 640 --height 640 \
  --fx 320 --fy 320 --cx 320 --cy 320 \
  --num-workers 4 \
  --device cuda
```

This writes folders like:

```
<root>/<env>/Data_easy/<traj>/image_lcam_custom0_pinhole/
<root>/<env>/Data_easy/<traj>/depth_lcam_custom0_pinhole/
```

Each customized folder also contains `camera_model_params_*` with intrinsics; the prepare script will use those automatically.

## 3) Prepare sequences for training

The temporal-depth loaders use a simple layout with `image/`, `depth/`, `K.npy`, and `poses.npy`.
The script below saves optical-axis depth in metres as float32 `.npy`. Native TartanAir
pinhole cameras already supply this depth. For customized pinhole cameras, the script converts
the resampled ray distance to optical-axis depth using the camera intrinsics.

Preparation matches RGB files, depth files, and pose rows by source frame number before
applying stride or a frame limit. In `000123_lcam_custom0_pinhole.png`, frame 123 uses pose row
123. Duplicate, ambiguous, and unpaired frame IDs stop preparation. Choose a fresh output
directory when a different selection would leave old frames alongside the new ones.

For datasets prepared with the older decoder, rerun preparation from the original files and
rebuild the training manifest so its ground-truth checksums match the corrected labels.

```bash
.venv/bin/python scripts/data_prep_tartanairv2/prepare_tartanairv2.py \
  --tartanair-root /data/tartanairv2 \
  --out-root /data/tartanairv2_prepared \
  --camera-name lcam_front \
  --difficulty easy \
  --stride 1
```

Notes:
- Default intrinsics assume 640x640 with 90 deg HFOV (fx=fy=320). Override with `--fx/--fy/--cx/--cy` if needed.
- If a `camera_model_params_*.json` exists in the image folder (customized data), its intrinsics are used automatically.

## 4) Split the prepared trajectories

Once the environments are prepared, assign whole source groups to splits.

```bash
.venv/bin/python scripts/data_prep_tartanairv2/build_splits.py \
  --config configs/data_prep/tartanairv2_splits.yaml --root /data/tartanairv2_prepared
```

This writes `splits/tartanairv2_splits.json` under the prepared root. Use that split file to [build the pilot manifest and train the smoother](../../docs/temporal_depth_stabilizer.md#prepare-the-pilot-inputs).
