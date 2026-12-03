# Implementation status

| Component | Available now | Work remaining |
| --- | --- | --- |
| Metric depth | The converter uses recording-calibrated Depth Pro by default. Two trained RGB-D smoothing presets are bundled. | Compare frozen presets on longer, higher-resolution clips, fast foreground motion, and thin structures before changing the default. |
| Training | The PyTorch pilot uses corrected TartanAir depth, camera-derived supervision, and sequence-disjoint splits. It has been evaluated on held-out synthetic environments and two short real clips. | Broaden environment coverage and measure accuracy against recorded right-eye views. |
| Stereo rendering | A calibrated pinhole warp, shot-level baseline selection, and a depth-aware z-buffer produce a right view, disocclusion mask, and depth bounds for attributable holes. | Evaluate mask coverage and depth-bound accuracy on calibrated real stereo. |
| Inpainting | Production uses the frozen M2SVid model and its complete predicted right frame. Exact masked composition is available for comparisons. The optional geometry adapter has a runtime implementation. | Qualify calibrated stereo pairs, implement adapter training, and compare a trained checkpoint against the frozen base. |
| Export | The converter writes left-first full-SBS video, an optional standalone right eye, and synchronized stage videos. | Expand headset and player tests, viewing-comfort measurements, and full-resolution memory and throughput benchmarks. |

The paired recordings examined so far lack camera calibration metadata. Dense validation rejected the candidate segments for use as supervised stereo data. This limits what the project can claim about right-eye accuracy and prevents using those segments to train the geometry adapter. [Dataset audit](benchmarks/stereo_dataset_audit.md)

See the [smoother results](temporal_depth_stabilizer.md), [evaluation criteria](evaluation.md), [alternative video backends](benchmarks/video_backends.md), and [still-image workflow](images.md) for evidence and reproduction instructions.
