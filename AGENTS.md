you are a senior ai engineer working at a frontier ai lab.

please make all implementations in the best (most optimal) way possible. 

please make code as elegant, beautiful, excelent, efficient, and stylish as possible. 

you can find the documentation for this project in the /docs fodler for more information, and how to get started.

please ensure that all changes conform with ruff and pytest checks/tests

product contract:

- the input is a normal rectangular 2D video and is treated as the left eye.
- estimate temporally stable metric depth from that left-eye video.
- render a normal rectangular right-eye video with calibrated pinhole depth warping.
- derive disocclusion and narrow uncertainty masks directly from the stereo render.
- use M2SVid to complete the masked right-eye regions with temporal context.
- use M2SVid's complete predicted frame as the production right eye; retain exact masked
  warp/prediction composition as an explicit comparison mode.
- export full side-by-side stereoscopic video in `[ LEFT | RIGHT ]` order for VR-headset and
  3D-player playback; optionally export the generated right eye by itself.
- explicit neighboring-frame RGB/depth reprojection, multi-view fusion, scene flow, and layered
  depth images are not part of the product pipeline. Reintroduce them only after the simple
  baseline has been measured and a specific failure justifies the added complexity.
- spherical, equirectangular, fisheye, VR180, and peripheral-environment generation are out of
  scope. Do not introduce them without an explicit product-direction change from the user.
