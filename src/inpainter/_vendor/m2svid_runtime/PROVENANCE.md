# M2SVid runtime provenance

This directory is a curated inference-only snapshot of
[`google-research/m2svid`](https://github.com/google-research/m2svid) at commit
`11b0133093d6abfcc6ff953890edf05457975318`.

Included:

- the M2SVid model, embedder, metric, and small utility modules required by the released weights;
- the Hi3D-derived `sgm` model runtime embedded by that upstream commit;
- the released inference model configuration;
- the upstream Apache-2.0 M2SVid license and MIT Hi3D license.

Excluded:

- nested Git repositories and submodules;
- demos, media, datasets, preprocessing, training launchers, and documentation;
- DepthCrafter, RAFT, BiDA, and the vendored `pytorch-msssim` checkout;
- Python bytecode, caches, and legacy `*_old.py` implementations.

Local compatibility patches:

1. M2SVid metrics are disabled by default during inference so the unused LPIPS network is not
   allocated or downloaded.
2. Hi3D attention falls back to PyTorch scaled-dot-product attention when xFormers has no SM120
   kernel for the requested head width.
3. The adapter disables training-only gradient checkpointing during inference.
4. The Hi3D autocast helper uses the current `torch.amp.autocast` API.
5. `VideoLDM.generate` accepts a caller-supplied initial latent so overlapping spatial tiles and
   temporal windows can share one global deterministic noise field.
6. Inference conditioning augmentation accepts caller-supplied deterministic noise instead of
   drawing independently inside each tile invocation.
7. `VideoUNet` accepts optional zero-initialized geometry residuals at explicitly indexed encoder
   blocks. The argument is inert when residuals are absent.

Do not update this snapshot by copying an arbitrary upstream checkout. Record a new commit, retain
licenses, reapply the compatibility patches, and rerun the real-footage CUDA validation.
