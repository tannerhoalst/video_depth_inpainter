# TartanAir v2 data prep (SSM + Depth Pro pipeline)

This folder contains small helpers to download, customize, and prepare TartanAir v2 into the sequence layout used by the SSM refiner and ConfidenceNet.

## Requirements

- `pip install tartanair` (already installed in `.venv` per project notes)
- Use the venv when running these scripts:

```bash
.venv/bin/python scripts/data_prep_tartanairv2/download.py --help
```

## 1) Download a subset (recommended)

Download only what you need for SSM training: RGB + depth for a small set of cameras.

```bash
.venv/bin/python scripts/data_prep_tartanairv2/download.py \
  --root /data/tartanairv2 \
  --env ArchVizTinyHouseDay \
  --difficulty easy \
  --modalities image,depth \
  --cameras lcam_front \
  --unzip \
  --num-workers 4
```

To download everything:

```bash
.venv/bin/python scripts/data_prep_tartanairv2/download.py \
  --root /data/tartanairv2 \
  --all \
  --unzip \
  --num-workers 8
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

The SSM loaders expect a simple layout with `image/`, `depth/`, `K.npy`, and `poses.npy`.
The script below prepares that structure and converts depth to float32 `.npy`.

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

## 4) Build SSM manifests (optional)

```bash
.venv/bin/python scripts/data_prep_tartanairv2/build_ssm_manifests.py \
  --tartanair-root /data/tartanairv2_prepared \
  --out-dir /data/manifests \
  --out-prefix tartanairv2_ssm
```

## 5) Next steps in this repo

After preparing sequences:
1) `scripts/confidence/precompute_dataset_depthpro.py`
2) `scripts/confidence/precompute_dataset_geometry.py`
3) `scripts/confidence/precompute_dataset_confidence_labels.py`
4) Train the SSM refiner with `scripts/refiner_ssm/train_ssm_refiner_streaming.py` (manifest or `--seq-dir`)
