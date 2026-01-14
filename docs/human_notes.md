add determerminism tests for confidence module. (we already have one for the ssm module)

remaining improvements that can be made to the videomamba repo: 
  - Determinism: seed control + torch/cudnn determinism flags in training scripts.
  - Performance: optional fused kernels gating + profile notes for chunk size tradeoffs.

___________________________________________________________________________

can you help me compare reports/confidence to reports/confidence_old

each of these reports is for the evaluation of the confidence model ive been training.

can you tell me if the new report (report/confidence) has achieved better results than the old report/evlaution (reports/confidence_old) ? basically help me get a solid understanding of the state of
quality of the latest confidence model i have trained.

do you think these results are good enough to move on to the next stage of this pipeline (training the ssm module using the latest confidence model) ?


___________________________________________________________________________

mnt/vrdata/video_depth_inpainter/scripts/confidence/precompute_dataset_depthpro.py:77: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at /pytorch/torch/csrc/utils/tensor_numpy.cpp:213.)
  arr = torch.from_numpy(np.array(img, copy=False)).to(device)