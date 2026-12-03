# Temporal depth stabilization

## Training the RGB-D smoother

The active research pilot learns a weight for each frame at each pixel. It takes five
shot-local RGB frames in [0, 1], their metric Depth Pro estimates, and boolean depth
validity masks. A small shared CNN sees the local color, depth, and differences from the
center frame. It adjusts the weights of the RGB-guided geometric mean described below.
Zero-initializing its final layer reproduces that baseline before the first optimizer step.
An invalid center pixel remains invalid.

With `symmetric_depth_weights: true`, the same CNN scores the measured neighbor-minus-center
log-depth differences and their sign reversal. The average of the two bounded scores sets
the weight. RGB, center depth, validity, and the actual depths being averaged are identical
in both passes. Missing measurements contribute zero to the depth-difference feature.
The checkpoint records this weighting rule for inference and resume.

Once the [pilot inputs](#prepare-the-pilot-inputs) are ready, run the two-step GPU check or the four-epoch pilot from the repository root.
The single training entry point defaults to `configs/temporal_depth/rgbd_pilot.yaml`.

```bash
OMP_NUM_THREADS=2 .venv/bin/python scripts/temporal_depth/run_training.py --smoke
OMP_NUM_THREADS=2 .venv/bin/python scripts/temporal_depth/run_training.py
```

The config points to the corrected pilot manifest and the prepared TartanAir root.
Training and validation need RGB, verified raw Depth Pro artifacts, metric ground truth,
and aligned simulator cameras. Each sample contains two overlapping five-frame windows from
one shot. Only the supervision path uses camera poses and ground-truth depth, to track
visible surfaces between the two center frames.

Training uses random 256 × 384 crops. The loss sums log-depth MAE, inverse-depth MAE near
ground-truth edges, and four times the error in log-depth change along visible surfaces.
After each epoch, full-frame validation compares the learned weights with raw Depth Pro,
the fixed temporal average, and the initial RGB-guided average. Selection requires a lower
temporal error than the RGB control and the previous best (absolute tolerance of 0.000001),
edge error at most that of the RGB control, and log-depth MAE within 0.01 above raw. Epoch
zero is the fallback. A separate product decision requires comparing against the published
flow-guided benchmark on the same split and inspecting stereo output on fresh footage.

`artifacts/temporal_depth/rgbd_symmetric_pilot/` holds one atomic checkpoint (`training.pt`) with
latest and selected weights, optimizer state, and epoch history. `training_report.json`
records the scores and selected epoch. The smoke check uses its own `smoke/` subdirectory.
Add `--resume` to the same command to resume from the last completed epoch. For prediction
on a five-frame window, `load_rgbd_smoother(checkpoint)` in `temporal_depth.rgbd_smoother`
loads the selected weights and returns a model callable as `model(rgb, depth_m, valid)`.
The directional pilot used `symmetric_depth_weights: false` and
`artifacts/temporal_depth/rgbd_pilot/`.

## Prepare the pilot inputs

Prepare corrected RGB and optical-axis depth and assign complete source trajectories to splits.
Point `root` and `split_file` in the manifest config at those data. Set `prepared_root` in the
pilot config to the directory containing the aligned simulator cameras, and use the same directory
for `--prepared-root` below. [Dataset preparation](../scripts/data_prep_tartanairv2/README.md) · [Manifest config](../configs/temporal_depth/manifests.yaml) · [Pilot config](../configs/temporal_depth/rgbd_pilot.yaml)

```bash
camera_root=/path/to/tartanairv2_prepared
python scripts/temporal_depth/build_manifests.py --config configs/temporal_depth/manifests.yaml
python scripts/temporal_depth/precompute_depthpro.py --config configs/temporal_depth/depthpro.yaml --resume
python scripts/temporal_depth/build_geometry_manifest.py \
  --manifest manifests/temporal_depth/tartanairv2_pilot.json --prepared-root "$camera_root" \
  --output manifests/temporal_depth/tartanairv2_pilot_geometry.json
python scripts/temporal_depth/validate_manifests.py --require-artifacts \
  --manifest manifests/temporal_depth/tartanairv2_pilot_geometry.json --prepared-root "$camera_root"
```

### Simulator correspondence

The temporal loss follows a visible point between the two center frames of overlapping RGB-D
windows. TartanAir supplies metric optical-axis depth, integer-center pinhole intrinsics, and a
camera-to-world pose for each frame. To map a pixel from frame A to B, back-project it using
A’s depth, transform the 3D point by the inverse of B’s pose times A’s pose, and project with
B’s intrinsics. Subtracting the original pixel gives displacement in pixels. Cropping shifts
the principal point by the crop origin.

A match must project in front of the camera, land inside the crop, and agree with each
contributing destination depth within 2 cm plus 1% of projected depth. This rejects many
occlusions and newly revealed surfaces. Independently moving objects can violate the rigid-scene
assumption even when their depth agrees. The loss compares predicted and labeled changes in log
depth along accepted matches. The converter evaluates the trained CNN directly on RGB and
metric depth. [Projection code](../src/temporal_depth/rigid_flow.py)

## Four-epoch symmetry experiment

The four epochs used the original seed (17), six training trajectories, 726 optimizer
steps per epoch, and the original loss and selection rules. All four epochs improved
HongKong's pooled temporal and edge errors relative to the fixed RGB-weighted average.
Epoch one had the lowest eligible temporal error. We then froze that checkpoint and
evaluated the first 128 frames each from Office P000 and OldBrickHouseDay P001, two
environments outside every pilot split. Each environment provided 124 scored center frames.
Lower values are better.

| Method | HongKong temporal | HongKong edge (1/m) | Fresh environments temporal | Fresh environments edge (1/m) |
| --- | ---: | ---: | ---: | ---: |
| Fixed RGB-weighted average | 0.055222 | 0.165531 | 0.035289 | 0.112929 |
| Original directional epoch four | 0.057149 | 0.171299 | 0.033995 | 0.107192 |
| Symmetry applied after directional training | 0.054173 | 0.162846 | 0.033563 | 0.106480 |
| Trained with symmetry, selected epoch one | 0.054130 | 0.164367 | 0.033463 | 0.108331 |

Compared with the fixed RGB-weighted average, the selected model reduced flicker error
by 7.35% on Office and 3.50% on OldBrickHouseDay. Edge error fell 7.76% on Office and
rose 0.63% on OldBrickHouseDay. The post-training symmetry experiment retained the best
pooled edge accuracy among these four methods. The measurements concern synthetic depth;
the real-video stereo comparison below uses separate footage.

## Using the smoother in the converter

```bash
python scripts/run_stereo_pipeline.py --release configs/pipeline/production.yaml \
  --input clip.mp4 --output clip_Full_SBS.mp4 --depth-smoother rgbd-symmetric
```

Use `rgbd-symmetric` for opt-in smoothing. Its bundled weights are the selected epoch one
of symmetric training. The comparison preset `rgbd-posthoc` uses the directional pilot’s
epoch-four weights and symmetrizes its scores at inference. Both run at the converter’s working
resolution. At a cut or video endpoint only available frames receive weight. Invalid center
depth stays invalid. Raw Depth Pro remains the default.

### Real-video stereo comparison

We rendered 48 frames from each clip at 512 pixels wide with raw Depth Pro and each finalist.
Every run used the same decoded left frames, raw depth, camera intrinsics, M2SVid settings and
per-frame noise seed. The [Mixkit forest clip](https://mixkit.co/free-stock-video/forest-with-rugged-and-mossy-tree-trunks-50853/) starts at source frame 72 (23.976 fps). The pedestrian
segment starts at frame 545 (10 fps) and uses the 512 × 320 crop beginning at (0, 240) of
[OpenCV’s pedestrian sample](https://github.com/opencv/opencv/blob/4.x/samples/data/vtest.avi).
The production baseline selector chose 61.0–62.5 mm in the forest and 65 mm for all pedestrian runs.

| Clip and metric (lower is steadier or closer) | Raw Depth Pro | Symmetric training | Post-training symmetry |
| --- | ---: | ---: | ---: |
| Forest background disparity change (px) | 0.09370 | 0.05256 | 0.05282 |
| Forest right-eye brightness change (8-bit levels) | 3.895 | 3.483 | 3.511 |
| Pedestrian background disparity change (px) | 0.11870 | 0.05381 | 0.05370 |
| Pedestrian right-eye brightness change (8-bit levels) | 1.100 | 1.007 | 1.005 |
| Pedestrian outline distance (px) | 1.125 | 1.103 | 1.120 |

We tracked the same input features in background regions across adjacent frames and measured
absolute disparity changes and brightness changes at their projections into the generated right
eye. The mean outline distance uses 8,179 projected foreground contour samples and their nearest
generated-right edges, with distances capped at five pixels. It is a proxy because these clips
have no recorded right eye. The tracked background grew steadier with either smoother. Both
preserved the near trunk and the crossing pedestrians’ coat outlines on inspection. The visible
difference between the finalists was small. Symmetric training had the best forest stability
and pedestrian outline score. Longer, higher-resolution clips and calibrated stereo would give
a stronger basis for changing the default. [Per-clip measurements](benchmarks/temporal_depth/real_stereo.json)

## Archived flow-guided benchmark

On 248 full-frame HongKong validation windows, the following frozen predictions were evaluated
twice. One scorer used image correspondences estimated from the video. The other projected
visible points using simulator depth and camera poses. Each scored a different set of pixels,
so compare methods within each column.

| Method | Temporal error on estimated matches | Temporal error on simulator matches | Log-depth error | Edge inverse-depth error (1/m) |
| --- | ---: | ---: | ---: | ---: |
| Raw Depth Pro | 0.061536 | 0.072311 | 0.534724 | 0.161257 |
| Five-frame average | 0.042934 | 0.055031 | 0.537278 | 0.168500 |
| Fitted temporal decay | 0.048934 | 0.059382 | 0.534900 | 0.164360 |
| RGB-weighted average | 0.043073 | 0.055222 | 0.535309 | 0.165531 |
| Model trained on estimated matches | 0.046104 | 0.061449 | 0.532449 | 0.160877 |
| Geometry-trained model using estimated matches at inference | 0.046081 | 0.061421 | 0.532630 | 0.160868 |

The full-frame calibrated prior scored 0.050609 on estimated matches. Geometry-supervised training
reduced this error by 8.95%, and the fixed average still had lower temporal error. [Full validation report](benchmarks/temporal_depth/geometry_training_full_validation.json) · [Filter comparison report](benchmarks/temporal_depth/geometry_smoother_report.json)

The benchmark tag preserves the original code, configurations and reproduction instructions.
To run it with the original data and checkpoints, create a separate worktree.

```bash
git worktree add --detach ../depth-benchmark temporal-depth-benchmark-v1
```
