Setup and installation:
```shell
# Create and activate the venv.
python3 -m venv .venv
source .venv/bin/activate

# Install core deps (CUDA nightly).
pip install scikit-build-core cmake ninja packaging
pip install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu130 -U
pip install --no-build-isolation -U --pre --extra-index-url https://download.pytorch.org/whl/nightly/cu130 -e .

# When reinstalling a specific package:
pip install --force-reinstall --no-deps "video-mamba @ git+https://github.com/tannerhoalst/VideoMamba@main"
# Example two:
python -m pip install --no-build-isolation -e ".[dev]"

# Fetch pretrained models.
source get_pretrained_models.sh
```

Visualization:
```shell
# Single image.
python scripts/visualization/depth_infer.py \
  /home/thoalst/Pictures/Screenshots/savannah-bond-4.jpg \
  --out /mnt/vrdata/depth_maps/depth_pro/savannah.png \
  --device cuda \
  --precision auto \
  --compile

# Video.
LD_LIBRARY_PATH=/home/thoalst/ffmpeg-8.0/lib:/home/thoalst/ffmpeg-8.0/lib64:$LD_LIBRARY_PATH \
PATH=/home/thoalst/ffmpeg-8.0/bin:$PATH \
python scripts/visualization/video_depth_infer.py \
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

Project Title:
```shell
# Temporal Refinement of Metric Depth for VR via State-Space Models (Mamba)
```

Bullet Points for your Resume:
```shell
# - Designed a modular pipeline to convert SOTA monocular depth (Depth Pro) into temporally stable video depth for VR, eliminating flicker while preserving metric scale.
# - Engineered a custom "Confidence Discriminator" using depth accuracy + covisibility supervision to detect geometric anomalies in featureless regions (eg. white walls).
# - Implemented a Mamba (SSM) residual generator with state-passing for infinite-context inference, outperforming standard sliding-window approaches.
# - Solved "Identity Collapse" using a synthetic noise injection strategy and self-distillation, reducing temporal flicker energy (Eflicker) by X% while maintaining <1% metric error.
```

ConfidenceNet pipeline commands (linear runbook)

Data prep:
```shell
source .venv/bin/activate

# Hypersim.
# Recommended dataset size: 40-100 total Hypersim scenes split across train/val/test to balance diversity and disk usage.
python scripts/data_prep_hypersim/improved_hypersim_download.py \
  --root /mnt/vrdata/depth_ground_truth/hypersim \
  --total-scenes 100 \
  --val-scenes 10 \
  --test-scenes 10 \
  --skip-existing-scenes \
  --split-out /mnt/vrdata/depth_ground_truth/hypersim/splits/hypersim_100_scenes.json

python scripts/data_prep_hypersim/prepare_hypersim.py \
  --hypersim-root /mnt/vrdata/depth_ground_truth/hypersim \
  --all-scenes \
  --cams cam_00 \
  --out-root /mnt/vrdata/depth_ground_truth/hypersim_prepared_cam00 \
  --write-poses \
  --workers 4 \
  --skip-existing

# TartanAir v2, longer sequences.
source .venv/bin/activate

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
  --workers 4 \
  --baseline 0.065
```

Precompute (Hypersim + TartanAir v2 corpus: DepthPro + geometry + confidence labels; required before training):
```shell
source .venv/bin/activate

# Edit configs/confidence/precompute.yaml for roots, label strictness, and compute flags.
python scripts/confidence/precompute_confidence_corpus.py \
  --config configs/confidence/precompute.yaml
```

Build TartanAir v2 splits (shared for ConfidenceNet + SSM):
```shell
source .venv/bin/activate

# Shared splits used by ConfidenceNet + SSM.
python scripts/data_prep_tartanairv2/build_splits.py \
  --root /mnt/vrdata/depth_ground_truth/tartanairv2_prepared \
  --group-by prefix \
  --seed 0 \
  --val-count 2 \
  --test-count 2
```

Build manifest (Hypersim + TartanAir v2):
```shell
source .venv/bin/activate

# Edit configs/confidence/manifest.yaml to point at your prepared roots and split JSONs.
python scripts/build_confidence_manifest.py \
  --config configs/confidence/manifest.yaml
```

Train (Hypersim + TartanAir v2):
```shell
source .venv/bin/activate

# Edit configs/confidence/train.yaml to tune dataset weights and loss terms.
python scripts/train_confidence_net.py \
  --config configs/confidence/train.yaml
```

Calibrate (temperature scaling + e_u scale/bias):
```shell
source .venv/bin/activate

# Keep eu_log_eps identical across train/calibrate/eval.
# Writes calibrations/confidence.json by default (used in eval below).
python scripts/confidence/calibrate_confidence_net.py \
  --config configs/confidence/calibrate.yaml
```

Evaluate (metrics):
```shell
source .venv/bin/activate

# Edit configs/confidence/eval.yaml to switch manifests, thresholds, and outputs.
python scripts/confidence/eval_confidence_net.py \
  --config configs/confidence/eval.yaml
```



SSM refiner pipeline commands:

Prereqs:
```shell
# Run the ConfidenceNet precompute steps above on the same sequences (DepthPro + geometry + confidence labels).
```

Precompute SSM inputs (corpus-level, optional but recommended):
```shell
source .venv/bin/activate

# Writes to <seq>/ssm/ and is consumed only when you pass --use-precomputed-ssm at train/eval time.
# Edit configs/ssm/precompute.yaml to point at your prepared roots and precompute flags.
python scripts/ssm/precompute_ssm_corpus.py \
  --config configs/ssm/precompute.yaml
```

Build joint ssm manifests (Hypersim + TartanAir v2):
```shell
source .venv/bin/activate

# Hypersim needs its own split-aware, scene/camera-aware manifest builder.
# TartanAir v2 is added directly in the joint manifest step from the prepared root + split JSON.
# Reuse the prepared TartanAir v2 data from the ConfidenceNet section; no re-download needed here.
# Use the TartanAir v2 splits generated above in the ConfidenceNet section.
python scripts/ssm/build_ssm_manifests.py \
  --out-dir manifests/ssm \
  --hypersim-root /mnt/vrdata/depth_ground_truth/hypersim_prepared_cam00 \
  --split-json /mnt/vrdata/depth_ground_truth/hypersim/splits/hypersim_100_scenes.json \
  --out-prefix hypersim_ssm

python scripts/ssm/build_joint_ssm_manifest.py \
  --manifests manifests/ssm/hypersim_ssm_{split}.json \
  --tartanair-root /mnt/vrdata/depth_ground_truth/tartanairv2_prepared \
  --tartanair-split-json /mnt/vrdata/depth_ground_truth/tartanairv2_prepared/splits/tartanairv2_splits.json \
  --splits train,val,test \
  --dataset-weights "hypersim=1.0,tartanairv2=1.0" \
  --dataset-weights-splits train \
  --out manifests/ssm/hypersim_tartanair_ssm_{split}.json \
  --shuffle-seed 0
```

Train (joint Hypersim + TartanAir v2, multi-sequence):
```shell
source .venv/bin/activate

# Prefer joint training over sequential fine-tuning unless you explicitly want domain adaptation.
# Edit configs/ssm/train.yaml if you change manifest paths or training hyperparameters.
python scripts/ssm/train_ssm_refiner_streaming.py \
  --config configs/ssm/train.yaml
```

Evaluate (manifest-driven):
```shell
source .venv/bin/activate

# Edit configs/ssm/eval.yaml to switch between val/test manifests or checkpoints.
python scripts/ssm/eval_ssm_refiner.py \
  --config configs/ssm/eval.yaml
```




• Yes—this run is clearly better for TartanAir.

  Key improvements vs the previous run:

  - TartanAir AUSE: ~0.45 now (was ~6.29).
  - TartanAir ECE/Brier are now in a reasonable range:
      - c_depth ECE ~0.034, Brier ~0.049
      - c_covis ECE ~0.014, Brier ~0.028
  - VR proxy looks sane: warp fraction ~0.23 at c_final=0.5 with strong separation in
    mean_eu_warp vs mean_eu_nowarp.

  Hypersim stayed consistent:

  - AUSE E_rho ~0.009, E_u ~0.662, ECE stable.

  So yes—results look meaningfully improved and much more balanced across datasets.
  Based on this, I’d say you’re in good shape to proceed to SSM training.

  If you want, I can summarize a “go/no‑go” checklist or recommend a target threshold
  for c_final based on the VR proxy sweep.
  
Troubleshooting notes:
```shell
# 1. Sanity-check TartanAir labels.
#    - Inspect a few sequences from different envs for:
#      - confidence/labels value ranges (especially e_u)
#      - confidence/meta/mono_u_scale.npy (watch for extreme values)
#      - geometry/masks sparsity
#    - If e_u is huge or u_scale is extreme in one env, you will get poor AUSE no matter what.
# 2. Normalize e_u behavior across datasets.
#    - Try a fixed u_scale (same for all TartanAir sequences) during precompute to see if AUSE stabilizes.
#    - This removes per-sequence scaling variability, which was a red flag.
# 3. Train with dataset-specific calibration.
#    - Calibrate Hypersim and TartanAir separately, then evaluate using the per-dataset calibration for each.
# 4. Check DepthPro quality on TartanAir.
#    - If DepthPro predictions are weak on TartanAir, confidence targets may be noisy.
#      That will cap achievable performance.
# 5. Revisit the loss weighting / dataset balance.
#    - Increase TartanAir weight, or run a short TartanAir-only finetune and compare metrics.
```


python - <<'PY'
import PyNvVideoCodec as nvc
import numpy as np

path = "/mnt/vrdata/clips/psexlaurenryan_8kvr265/psexlaurenryan_8kvr265_right_flat_2880x2688_h265_clip18.mp4"

dec = nvc.CreateSimpleDecoder(
    path,
    outputColorType=nvc.OutputColorType.RGB,
    useDeviceMemory=False
)
meta = dec.get_stream_metadata()
print("meta:", "num_frames=", meta.num_frames, "width=", meta.width, "height=",
meta.height, "avg_fps=", meta.average_fps)

frame0 = dec[0]
print("frame0 type:", type(frame0), "format:", frame0.format, "shape:",
getattr(frame0, "shape", None), "dtype:", getattr(frame0, "dtype", None))

try:
    arr = np.frombuffer(frame0, dtype=np.uint8)
    print("buffer ok:", arr.size)
except Exception as e:
    print("buffer fail:", e)

try:
    rgb = frame0.nv12_to_rgb()
    print("nv12_to_rgb type:", type(rgb), "shape:", getattr(rgb, "shape", None),
"dtype:", getattr(rgb, "dtype", None))
except Exception as e:
    print("nv12_to_rgb fail:", e)

batch = dec.get_batch_frames_by_index([0, 1, 2])
print("batch len:", len(batch), "batch[0] type:", type(batch[0]))
PY