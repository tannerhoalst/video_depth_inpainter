Setup and installation:
```shell
python3 -m venv .venv
source .venv/bin/activate

pip install ninja setuptools wheel packaging
pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu130 -U
pip install --no-build-isolation -U --pre --extra-index-url https://download.pytorch.org/whl/nightly/cu130 -e .

#when reinstalling a certain package, eg:
pip install --force-reinstall --no-deps "video-mamba @ git+https://github.com/tannerhoalst/VideoMamba@main"
#example two:
python -m pip install --no-build-isolation -e ".[dev]"

source get_pretrained_models.sh
```
Visualization:
```shell
python scripts/depth_infer.py \
  /home/thoalst/Pictures/Screenshots/savannah-bond-4.jpg \
  --out /mnt/vrdata/depth_maps/depth_pro/savannah.png \
  --device cuda \
  --precision auto \
  --compile 

LD_LIBRARY_PATH=/home/thoalst/ffmpeg-8.0/lib:/home/thoalst/ffmpeg-8.0/lib64:$LD_LIBRARY_PATH \
PATH=/home/thoalst/ffmpeg-8.0/bin:$PATH \
python scripts/video_depth_infer.py \
  --video /home/thoalst/Videos/kendra.mp4 \
  --out-dir /mnt/vrdata/depth_maps/depth_pro \
  --format mp4 \
  --gpu-id 0 \
  --bitrate 10M \
  --gop 30 \
  --preset P5 \
  --surface-count 8 \
  --precision float16 \
  --compile
```

Project Title: Temporal Refinement of Metric Depth for VR via State-Space Models (Mamba)

Bullet Points for your Resume:

 - Designed a modular pipeline to convert SOTA monocular depth (Depth Pro) into temporally stable video depth for VR, eliminating flicker while preserving metric scale.

 - Engineered a custom "Confidence Discriminator" using depth accuracy + covisibility supervision to detect geometric anomalies in featureless regions (eg. white walls).

 - Implemented a Mamba (SSM) residual generator with state-passing for infinite-context inference, outperforming standard sliding-window approaches.

 - Solved "Identity Collapse" using a synthetic noise injection strategy and self-distillation, reducing temporal flicker energy (Eflicker​) by X% while maintaining <1% metric error.

ConfidenceNet pipeline commands (linear runbook)

Data prep (Hypersim scenes):
```shell
source .venv/bin/activate

python scripts/data_prep_hypersim/improved_hypersim_download.py \
  --root /mnt/vrdata/depth_ground_truth/hypersim \
  --total-scenes 80 \
  --val-scenes 10 \
  --test-scenes 10 \
  --skip-existing-scenes \
  --split-out /mnt/vrdata/depth_ground_truth/hypersim/splits/hypersim_80_scenes.json

# Splits are written to the JSON above plus train.txt/val.txt/test.txt in the same folder.
# The script excludes known missing cam_00 scenes and can replace any missing cam_00 entries to keep counts.
# Use --required-cams for a different camera or --no-fill-missing to disable replacement.

python scripts/data_prep_hypersim/prepare_hypersim.py \
  --hypersim-root /mnt/vrdata/depth_ground_truth/hypersim \
  --all-scenes \
  --cams cam_00 \
  --out-root /mnt/vrdata/depth_ground_truth/hypersim_prepared_cam00 \
  --write-poses \
  --workers 4 \
  --skip-existing
```
Recommended dataset size: 40-80 total Hypersim scenes split across train/val/test to balance diversity and disk usage.

Data prep (TartanAir v2, longer sequences; optional but recommended for domain gap coverage):
```shell
source .venv/bin/activate

# Smoke test (single env to verify pipeline):
python scripts/data_prep_tartanairv2/download.py \
  --root /mnt/vrdata/depth_ground_truth/tartanairv2 \
  --env ArchVizTinyHouseDay \
  --difficulty easy \
  --modalities image,depth \
  --cameras lcam_front \
  --unzip \
  --num-workers 4

# Full training (curated multi-env subset for diversity):
python scripts/data_prep_tartanairv2/download.py \
  --root /mnt/vrdata/depth_ground_truth/tartanairv2 \
  --env ArchVizTinyHouseDay,Downtown,ModernCityDowntown,ForestEnv,GreatMarsh,ConstructionSite,AbandonedFactory,OldTownSummer \
  --difficulty easy \
  --modalities image,depth \
  --cameras lcam_front \
  --unzip \
  --num-workers 4

python scripts/data_prep_tartanairv2/prepare_tartanairv2.py \
  --tartanair-root /mnt/vrdata/depth_ground_truth/tartanairv2 \
  --out-root /mnt/vrdata/depth_ground_truth/tartanairv2_prepared \
  --camera-name lcam_front \
  --difficulty easy \
  --stride 1 \
  --workers 4
```

Precompute (Hypersim corpus: DepthPro + geometry + confidence labels; required before training):
```shell
source .venv/bin/activate

python scripts/confidence/precompute_confidence_corpus.py \
  --root /mnt/vrdata/depth_ground_truth/hypersim_prepared_cam00 \
  --pattern "*" \
  --workers 4 \
  --prefix mono \
  --delta-u-tol 1.5 \
  --lowres-factor 4 \
  --covis-band-px -1 \
  --covis-smooth-eps 0.02 \
  --covis-depth-edge-quantile 0.9 \
  --u-scale-percentile 95 \
  --u-scale-max-samples 2000000 \
  --seed 0 \
  --gpu-id 0 \
  --precision auto \
  --occlusion-tol 0.01 \
  --min-depth 0.0001 \
  --eps 1e-8 \
  --skip-existing

# covis-band-px=-1 auto-uses 2 * lowres-factor (so 8 px when lowres-factor=4).
# If c_final mass is too low, loosen labels further: increase --delta-u-tol and/or set a larger --covis-band-px.
# If DepthPro/geometry are already computed, you can relabel only:
#   --no-depthpro --no-geometry

# Other toggles:
# --also-next
# --compile
# --no-save-invdepth
# --no-depthpro
# --no-geometry
# --no-labels
# --dry-run
# --fail-fast
```

Precompute (TartanAir v2 corpus; optional):
```shell
source .venv/bin/activate

python scripts/confidence/precompute_confidence_corpus.py \
  --root /mnt/vrdata/depth_ground_truth/tartanairv2_prepared \
  --pattern "*" \
  --workers 4 \
  --prefix mono \
  --delta-u-tol 1.5 \
  --lowres-factor 4 \
  --covis-band-px -1 \
  --covis-smooth-eps 0.02 \
  --covis-depth-edge-quantile 0.9 \
  --u-scale-percentile 95 \
  --u-scale-max-samples 2000000 \
  --seed 0 \
  --gpu-id 0 \
  --precision auto \
  --occlusion-tol 0.01 \
  --min-depth 0.0001 \
  --eps 1e-8 \
  --skip-existing
```

Build manifest (Hypersim):
```shell
source .venv/bin/activate

python scripts/build_stage_manifests.py \
  --out-dir manifests/confidence \
  --hypersim-root /mnt/vrdata/depth_ground_truth/hypersim_prepared_cam00 \
  --split-json /mnt/vrdata/depth_ground_truth/hypersim/splits/hypersim_80_scenes.json \
  --out-prefix hypersim
```

Build manifest (TartanAir v2; optional):
```shell
source .venv/bin/activate

python scripts/data_prep_tartanairv2/build_confidence_manifests.py \
  --out-dir manifests/confidence \
  --tartanair-root /mnt/vrdata/depth_ground_truth/tartanairv2_prepared \
  --out-prefix tartanairv2
```

Train (Hypersim):
```shell
source .venv/bin/activate

python scripts/train_confidence_net.py \
  --manifest manifests/confidence/hypersim_train.json \
  --batch-size 4 --epochs 5 --lr 1e-3 \
  --lambda-eu 1.0 \
  --lambda-smooth 0.02 \
  --lambda-prior 0.01 \
  --augment \
  --depth-loss bce \
  --eu-log-eps 1e-3 \
  --prior-anneal-epochs 5 \
  --save-dir checkpoints/confidence
```
If c_final mass is still low after retrain, try reducing --lambda-prior/--lambda-smooth in addition to loosening labels.

Calibrate (temperature scaling + e_u scale/bias):
```shell
source .venv/bin/activate

python scripts/confidence/calibrate_confidence_net.py \
  --ckpt checkpoints/confidence/confnet_epoch004.pt \
  --manifest manifests/confidence/hypersim_val.json \
  --out calibrations/confidence.json \
  --eu-log-eps 1e-3 \
  --covis-calibration isotonic \
  --max-pixels 3000000 \
  --log-interval 20 \
  --seed 0
```
Keep --eu-log-eps identical across train/calibrate/eval.

Evaluate (metrics + plots):
```shell
source .venv/bin/activate

python scripts/confidence/eval_confidence_net.py \
  --ckpt checkpoints/confidence/confnet_epoch004.pt \
  --manifest manifests/confidence/hypersim_test.json \
  --calibration calibrations/confidence.json \
  --plot-dir reports/confidence/plots \
  --curves-out reports/confidence/curves.npz \
  --out reports/confidence/metrics.json \
  --per-seq-csv reports/confidence/metrics_per_sequence.csv \
  --c-final-sweep-steps 19 \
  --c-final-target-warp 0.1 \
  --eu-log-eps 1e-3 \
  --ause-max-pixels 3000000 \
  --seed 0
```
Note: --ause-max-pixels only affects AUSE/curves; ECE/Brier/VR/hist are streaming-exact.


SSM refiner pipeline commands (linear runbook)

Prereqs:
- Run the ConfidenceNet precompute steps above on the same sequences (DepthPro + geometry + confidence labels).
- Optional: precompute SSM inputs (r_warp/f_flicker) per sequence for faster training/eval.

Stage 1 (Hypersim, supervised streaming):

Precompute SSM inputs (per prepared sequence, optional but recommended):
```shell
source .venv/bin/activate

python scripts/ssm/precompute_ssm_inputs.py \
  --seq-dir /mnt/vrdata/depth_ground_truth/hypersim_prepared_cam00/ai_001_001_cam_00 \
  --prefix mono \
  --confidence-subdir labels \
  --rho-diff-scale 0.1 \
  --compute-r-warp \
  --compute-f-flicker \
  --compute-c-final \
  --occlusion-tol 0.01 \
  --min-depth 0.0001
```
This writes to `<seq>/ssm/` and is consumed only when you pass `--use-precomputed-ssm` at train/eval time.
`--compute-c-final` is optional and not required for training.

Build manifest (Hypersim):
```shell
source .venv/bin/activate

python scripts/ssm/build_ssm_manifests.py \
  --out-dir manifests/ssm \
  --hypersim-root /mnt/vrdata/depth_ground_truth/hypersim_prepared_cam00 \
  --split-json /mnt/vrdata/depth_ground_truth/hypersim/splits/hypersim_80_scenes.json \
  --out-prefix hypersim_ssm
```

Train (streaming windows with state carry):
```shell
source .venv/bin/activate

python scripts/ssm/train_ssm_refiner_streaming.py \
  --seq-dir /mnt/vrdata/depth_ground_truth/hypersim_prepared_cam00/ai_055_007_cam_00 \
  --epochs 1 \
  --batch-size 1 \
  --chunk-len 0 \
  --amp \
  --amp-dtype bf16 \
  --use-precomputed-ssm \
  --corrupt-inputs \
  --corruption-seed 0 \
  --state-dropout-prob 0.1 \
  --save-dir checkpoints/ssm
```
The streaming trainer auto-sizes the window from available GPU memory (probe on the first sequence).
Keep --chunk-len 0 for full temporal gradients; increase only when memory constrained.

Evaluate (streaming inference metrics + curves):
```shell
source .venv/bin/activate

python scripts/ssm/eval_ssm_refiner.py \
  --seq-dir /mnt/vrdata/depth_ground_truth/hypersim_prepared_cam00/ai_001_001_cam_00 \
  --checkpoint checkpoints/ssm/ssm_refiner_epoch_001.pt \
  --use-precomputed-ssm \
  --device cuda \
  --streaming \
  --streaming-chunk-len 64 \
  --curves-out reports/ssm/ai_001_001_cam_00_curves.npz \
  --keyframe-interval 120 \
  --keyframe-weight 0.8 \
  --state-decay 0.05 \
  --state-decay-interval 256
```

Aggregate/plot curves (per-sequence + dataset summary):
```shell
source .venv/bin/activate

python scripts/ssm/plot_ssm_curves.py \
  --curves-dir reports/ssm \
  --plot-dir reports/ssm/curve_plots \
  --summary-dir reports/ssm/curve_summary
```

Determinism check (full-sequence vs state-streaming):
```shell
source .venv/bin/activate

python scripts/ssm/check_ssm_streaming_determinism.py \
  --seq-dir /mnt/vrdata/depth_ground_truth/hypersim_prepared_cam00/ai_001_001_cam_00 \
  --checkpoint checkpoints/ssm/ssm_refiner_epoch_001.pt \
  --use-precomputed-ssm \
  --device cuda \
  --streaming-chunk-len 64
```

Benchmark sweep (determinism/throughput/memory + regression metrics):
```shell
source .venv/bin/activate

python scripts/ssm/benchmark_streaming.py \
  --checkpoint checkpoints/ssm/ssm_refiner_epoch_001.pt \
  --manifest manifests/ssm/hypersim_ssm_val.json \
  --device cuda \
  --use-precomputed-ssm \
  --determinism-chunks 1,4,16,64,0 \
  --throughput-chunks 1,4,16,64,0 \
  --state-decay 0.05 \
  --state-decay-interval 256 \
  --state-reset-interval 0 \
  --curves-out-dir reports/ssm/benchmarks/curves \
  --output-dir reports/ssm/benchmarks
```

Stage 2 (TartanAir v2, long sequences; optional but recommended for long-run stability):

Data prep (TartanAir v2):
```shell
source .venv/bin/activate

# Smoke test (single env to verify pipeline):
python scripts/data_prep_tartanairv2/download.py \
  --root /mnt/vrdata/depth_ground_truth/tartanairv2 \
  --env ArchVizTinyHouseDay \
  --difficulty easy \
  --modalities image,depth \
  --cameras lcam_front \
  --unzip \
  --num-workers 4

# Full training (curated multi-env subset for diversity):
python scripts/data_prep_tartanairv2/download.py \
  --root /mnt/vrdata/depth_ground_truth/tartanairv2 \
  --env ArchVizTinyHouseDay,Downtown,ModernCityDowntown,ForestEnv,GreatMarsh,ConstructionSite,AbandonedFactory,OldTownSummer \
  --difficulty easy \
  --modalities image,depth \
  --cameras lcam_front \
  --unzip \
  --num-workers 4

# Optional: download everything (large).
# python scripts/data_prep_tartanairv2/download.py \
#   --root /mnt/vrdata/depth_ground_truth/tartanairv2 \
#   --all \
#   --unzip \
#   --num-workers 8

# Optional: resample to a standardized pinhole camera (writes image_lcam_custom0_pinhole/, depth_lcam_custom0_pinhole/).
# python scripts/data_prep_tartanairv2/customize.py \
#   --root /mnt/vrdata/depth_ground_truth/tartanairv2 \
#   --env ArchVizTinyHouseDay \
#   --difficulty easy \
#   --trajectory-id P000 \
#   --modality image,depth \
#   --model pinhole \
#   --raw-side left \
#   --width 640 --height 640 \
#   --fx 320 --fy 320 --cx 320 --cy 320 \
#   --num-workers 4 \
#   --device cuda

python scripts/data_prep_tartanairv2/prepare_tartanairv2.py \
  --tartanair-root /mnt/vrdata/depth_ground_truth/tartanairv2 \
  --out-root /mnt/vrdata/depth_ground_truth/tartanairv2_prepared \
  --camera-name lcam_front \
  --difficulty easy \
  --stride 1 \
  --workers 4

# If using the customized pinhole output, set --camera-name lcam_custom0_pinhole.
```

Build manifest (TartanAir v2):
```shell
source .venv/bin/activate

python scripts/data_prep_tartanairv2/build_ssm_manifests.py \
  --out-dir manifests/ssm \
  --tartanair-root /mnt/vrdata/depth_ground_truth/tartanairv2_prepared \
  --out-prefix tartanairv2_ssm
```

Precompute SSM inputs (TartanAir v2 sequences; optional but recommended):
```shell
source .venv/bin/activate

python scripts/ssm/precompute_ssm_inputs.py \
  --seq-dir /mnt/vrdata/depth_ground_truth/tartanairv2_prepared/<sequence_name> \
  --prefix mono \
  --confidence-subdir labels \
  --rho-diff-scale 0.1 \
  --compute-r-warp \
  --compute-f-flicker \
  --compute-c-final \
  --occlusion-tol 0.01 \
  --min-depth 0.0001
```

Stage 2 training uses the same `train_ssm_refiner_streaming.py` script; swap `--seq-dir` or pass a TartanAir manifest.
