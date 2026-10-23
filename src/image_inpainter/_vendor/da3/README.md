# Depth Anything 3 monocular inference components

Source: https://github.com/ByteDance-Seed/Depth-Anything-3
Revision: `3d835ec1a5802d64a8b8b15f817a1ab54809bfe4`
License: Apache-2.0 (see LICENSE and individual file notices).

Only the DINOv2 backbone, DPT head, input processor, and their import dependencies
are included. Absolute `depth_anything_3` imports are namespaced under
`image_inpainter._vendor.da3`; empty package initializers were added. Network code
and preprocessing are otherwise unchanged. The reference-view helper is an import
dependency of the upstream backbone; this integration only supplies one image.

`image_inpainter.depth` constructs the released monocular configuration directly,
loads the complete checkpoint strictly, and retains upstream sky postprocessing
with an exact deterministic quantile instead of random subsampling. It does not
import the upstream export/API stack or install its conflicting NumPy dependency.
