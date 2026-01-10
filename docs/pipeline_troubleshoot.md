Precompute (Hypersim + TartanAir v2 corpus: DepthPro + geometry + confidence labels; required before training):
```shell
source .venv/bin/activate

# Hypersim-only refresh (geometry + labels, skips DepthPro; do NOT use this flag for TartanAir v2).
python scripts/confidence/precompute_confidence_corpus.py \
  --root /mnt/vrdata/depth_ground_truth/hypersim_prepared_cam00 \
  --pattern "*" \
  --no-depthpro \
  --hypersim-convention

# Hypersim geometry-only recompute (fixes camera convention + Euclidean depth).
python scripts/confidence/precompute_dataset_geometry.py \
  --depth-dir /mnt/vrdata/depth_ground_truth/hypersim_prepared_cam00/ai_022_010_cam_00/depth \
  --intrinsics-npy /mnt/vrdata/depth_ground_truth/hypersim_prepared_cam00/ai_022_010_cam_00/K.npy \
  --poses-npz /mnt/vrdata/depth_ground_truth/hypersim_prepared_cam00/ai_022_010_cam_00/poses.npy \
  --out-dir /mnt/vrdata/depth_ground_truth/hypersim_prepared_cam00/ai_022_010_cam_00/geometry \
  --prefix mono \
  --hypersim-convention
```