# Image-to-stereo conversion

The image path converts one normal rectangular photograph or illustration into a full
side-by-side PNG in `[ LEFT | RIGHT ]` order. The photo profile uses Depth Pro metric depth;
the illustration profile uses DA3 relative depth calibrated to an explicit virtual scene.
Both use the existing pinhole renderer, renderer-derived edit mask, and StereoGen image inpainter.
It does not run temporal depth refinement, optical flow, or video decoding. This produces a
stereoscopic photograph for compatible players, not a navigable 3D scene.

## Installation and weights

Use the project environment described in [installation commands](commands/installation_commands.md),
then add the optional image dependencies:

```bash
.venv/bin/python -m pip install --constraint constraints/py312-cu130.lock \
  --no-build-isolation -e '.[dev,inpainter,image]'
python3 scripts/download_stereogen.py
.venv/bin/python scripts/download_image_models.py
```

The download contains approximately 5 GB of model assets in ignored `checkpoints/stereogen/`.
It pins Hugging Face repository `Windsrain/ZeroStereo` at
`a03872e20378c51fc64358a67e31c70b9c9c8c1e`, verifies SHA-256 for model tensors and Git blob
hashes for configuration/tokenizer files, resumes partial downloads, and reuses verified files.
Run it again to verify an existing installation. Inference loads local files only and never
downloads code or substitutes a different model. Depth Pro must also be present at
`checkpoints/depth_pro.pt` for the photo profile; the existing `scripts/get_pretrained_models.sh`
downloads that asset. The illustration profile does not load Depth Pro.

`download_image_models.py` downloads approximately 1.43 GB of pinned, checksum-verified assets:

- `checkpoints/da3mono-large`: `depth-anything/DA3MONO-LARGE` at
  `f465978e618db8cc79c83b8bbf24964857db1875`;
- `checkpoints/pp-ocrv5`: `PaddlePaddle/PP-OCRV5_server_det_safetensors` at
  `cbea9f3c3254c6ff7b0016cfbf90549e1ad4c5bb`.

Use `--model da3` or `--model ocr` to download one model. Runtime inference uses only local
assets and does not execute Hugging Face remote code. The minimal DA3 network/preprocessing
sources are vendored under `src/image_inpainter/_vendor/da3`, with upstream license and revision.
This avoids installing DA3's full scene-export stack and its conflicting NumPy requirements.
PaddleOCR detection uses the existing Transformers/PyTorch stack; PaddlePaddle is not required.

The adapter follows the [official StereoGen implementation](https://github.com/Windsrain/ZeroStereo)
at `69b2f4a61fa46f6ee5353fe0665e2d77aa0bf06e`. Its MIT notice is included in
`src/image_inpainter/LICENSE-StereoGen`. The checkpoint derives from Stable Diffusion 2 Inpainting;
the upstream model terms also remain relevant when deploying it.

## Run

From the repository root, supply an image and one output folder for stage-by-stage inspection:

```bash
.venv/bin/python scripts/run_image_pipeline.py \
  --input /path/to/image.jpg \
  --output-dir /path/to/output_folder
```

All files are saved directly in that folder:

| File | Contents |
| --- | --- |
| `left.png` | Prepared original left eye |
| `depth.png` | Colored depth visualization: dark near, bright far |
| `depth.npy` | Render depth in estimated or virtual metres, including text overrides |
| `depth_raw.npy` | Model prediction before calibration/text edits, resized to processed dimensions |
| `disparity.npy` | Positive leftward source-pixel shift, `fx * baseline / depth`, in processed pixels |
| `geometry.png` | Depth and disparity panels with numeric colorbars and measured depth relief |
| `warped_right.png` | Right-eye RGB after depth warping, before inpainting |
| `mask.png` | White pixels indicate regions marked for completion |
| `right.png` | Final inpainted right eye under the selected composition policy |
| `stereo.png` | Full side-by-side pair in `[ LEFT | RIGHT ]` order |
| `right_generated.png` | Complete model prediction |
| `right_masked.png` | Exact warp/prediction composition for comparison |
| `text_mask.png` | Selected/refined source text pixels; black when text handling is off |
| `text_target_mask.png` | Visible warped text pixels restored in the final right eye |
| `report.json` | Model revisions, calibration, disparity statistics, text selection, and runtime metrics |

`depth.png` uses the inferno colormap with linear metric depth normalized between the 2nd and
98th percentiles. Outliers are clipped for display only; the raw depth and stereo geometry are
unchanged. Invalid depths display black, and a constant-depth image uses the colormap midpoint.
The actual near/far limits in metres are saved in `report.json`. Preview colors are normalized
per image, so compare the recorded limits when comparing different images. A colorful preview
does not imply substantial stereo depth. `geometry.png` shows the disparity scale from zero;
the CLI warns when p98 minus p2 disparity is below 0.2% of image width. `report.json` labels
DA3 geometry as virtual metres and records the raw prediction units separately.

Use `--overwrite` to rerun into the same folder. `--output-dir` cannot be combined with `--output`,
`--right-output`, or `--work-dir`. All existing backend, resolution, and stereo-strength options
remain available.

For separately named export files, use the original command form instead.
From the repository root:

```bash
.venv/bin/python scripts/run_image_pipeline.py \
  --input photograph.jpg \
  --output artifacts/images/photograph_sbs.png \
  --right-output artifacts/images/photograph_right.png
```

The installed `stereo-image` command exposes the same arguments. The default maximum side length
is 1024 pixels per eye, preserving aspect ratio without enlarging small inputs. Use `--max-size 0`
for native resolution or a smaller limit to reduce memory use. There is no implicit OOM-driven
downscaling or independent generative upscaling of the two eyes. Large native images can exceed
the GPU memory budget.

The source is oriented using EXIF, converted to sRGB, and composited against white when it has
transparency. The resulting image remains the left eye. Focal calibration uses a supplied
`--focal-px`, then 35 mm-equivalent EXIF information when available, otherwise Depth Pro's focal
estimate. A supplied focal length is in pixels at the oriented original resolution; resizing
scales the calibration. Monocular metric depth and inferred calibration remain estimates.

The default requested baseline is 0.065 metres, reduced by the shared angular-parallax selector
when necessary. `--baseline-m` and `--maximum-parallax-deg` control this policy. The latter
defaults to 2 degrees at the selector's 99.5th percentile; it is a rendering heuristic, not a
guarantee of comfort for every display or pixel.

The photo profile defaults to 50 StereoGen steps, seed 666, and `--composition generated-full`. Initial smoke
comparisons showed that restoring the warp reintroduced jagged contours, while the complete
prediction produced more coherent boundaries. This follows the video pipeline's composition
policy; it is not a claim that the image model has passed broad stereo-quality qualification.
It uses the checkpoint's PNDM scheduler, posterior-mean VAE encoding, an unpadded
empty CLIP prompt, nearest-neighbor latent masks, and symmetric replicate padding to multiples
of eight. The paper describes DDIM, but the released inference code loads PNDM from the checkpoint;
this adapter intentionally matches the code. It does not use classifier-free guidance. The
released image model consumes warped RGB and the mask, not the left image or metric-depth bounds.

Use `--composition masked-exact` to reproduce the released StereoGen composition and preserve
known warped pixels exactly. Image composition has not been qualified through headset comparisons.
The existing video default remains complete M2SVid
prediction. To compare the current video model on a single image:

```bash
.venv/bin/python scripts/run_image_pipeline.py \
  --input photograph.jpg \
  --output artifacts/images/photograph_m2svid_sbs.png \
  --backend m2svid
```

M2SVid pads the singleton frame to its 25-frame window and defaults to `generated-full` here.
It requires the existing M2SVid and OpenCLIP assets and the `inpainter` extra. All spatial tiles
are evaluated so the diagnostics also contain a complete prediction. This is a comparison
backend, not evidence that video padding adds information to a photograph.

## Illustrations and foreground captions

For anime or other illustrated images with prominent overlay captions:

```bash
.venv/bin/python scripts/run_image_pipeline.py \
  --input /path/to/image.webp \
  --output-dir /path/to/illustration_output \
  --profile illustration \
  --text-mode foreground
```

The illustration profile selects `--depth-backend da3`, `--composition masked-exact`, and
`--text-mode preserve` unless explicitly overridden. The command above changes text mode to
`foreground` so prominent captions occupy a consistent front plane. Small background lettering
retains its scene depth; it is not moved to the foreground. The photo profile remains the default
for backwards compatibility. `--depth-backend depth-pro` remains available for comparisons.

DA3 directly predicts relative depth, not metres or disparity. We normalize its inverse depth
between p2 and p98, clip outliers, and map that ordering into a virtual inverse-depth interval.
Defaults are `--virtual-near-m 1 --virtual-far-m 4 --depth-strength 1`. Strength ranges from 0
(a flat plane at the inverse-depth midpoint) to 1 (the full configured interval). For gentler
relief, try `--depth-strength 0.5`. Near-constant predictions stay flat and are recorded as such;
numerical noise is not stretched to the full range. These controls apply only to DA3.

The DA3 default inference long side is 1008 pixels (`--depth-resolution`, a multiple of 14).
504 is a faster comparison option. The full image is resized, not cropped. The virtual camera
uses `--focal-px` or EXIF when supplied, otherwise a 55-degree horizontal field of view
(`--virtual-fov-deg`). Neither its inferred ordering nor virtual scale constitutes physical
measurement of a drawing. The shared angular-parallax limiter still applies after text depth
overrides. Stronger requested geometry may therefore reduce the selected baseline.

Text modes:

- `off`: no detection, text-depth override, or explicit text restoration.
- `preserve`: detect/refine lettering and restore its visible warped RGB after inpainting;
  leave estimated scene depth unchanged. Useful for lettering that belongs on a surface.
- `foreground`: select prominent captions, give their mask one coherent depth plane, and
  preserve their visible warped RGB. Default depth is 90% of the nearest scene depth; set
  `--text-depth-m` explicitly to override it (virtual metres with DA3).

Foreground selection uses the rotated detection's short-side height, not text length. By default,
only detections at least 7% of image height are selected. This suits large overlay captions while
leaving smaller background text on the scene. Adjust `--foreground-min-text-height 0.07` as needed;
0 selects every detected text region. This is an adjustable size heuristic, not semantic knowledge
of which text is a caption. Selection decisions and scores are saved in `report.json`.

The detector locates text without recognizing/retyping it. A local GrabCut color refinement and
one-pixel dilation approximate lettering/outline masks inside the detected polygons. Refinement
can miss low-contrast or unusually styled lettering, include background pixels, or lose outlines.
It never silently substitutes a rectangular image patch when refinement fails. Inspect
`text_mask.png`; unresolved selected regions are reported. Background detections excluded by
the size rule are intentional, not refinement errors.

For exact control, supply a white-on-black glyph mask including outlines/shadows:

```bash
.venv/bin/python scripts/run_image_pipeline.py \
  --input /path/to/image.webp \
  --output-dir /path/to/manual_caption_output \
  --profile illustration --text-mode foreground \
  --text-mask /path/to/captions.png --text-depth-m 0.9
```

The mask must match the **oriented** original dimensions or processed dimensions. Original-size
masks resize with nearest-neighbor sampling. Values at least 128 select text. A manual mask
bypasses detection, refinement, and the size rule, and does not require the text-detector weights.
It should select just foreground captions if background lettering should retain scene depth.

Text protection uses the same depth-aware splat visibility as RGB. It restores fully text-covered,
visible target pixels, never copies lettering at its original left-eye position, and does not
restore text hidden by nearer geometry. Missing text pixels and mixed/occluded boundaries still
require completion; protection cannot recover lettering absent from the source view. All these
operations use a single depth map and the existing renderer, with no layered-scene machinery.

For illustrations, masked composition preserves known linework. Compare `right_generated.png`
and `right_masked.png` to assess diffusion changes versus warp seams. `right.png` applies the chosen
composition **plus** text protection, so it can differ from both comparison images.

The shared renderer ignores splat contributions below the larger of its minimum weight and
coverage threshold before depth testing. A barely overlapping foreground sample must not reject
a supported background sample and then fail coverage itself. Previously, this could create isolated
one-pixel false holes, expanded into 5×5 diffusion patches by the default mask dilation. This is a
geometry correction, not removal of small mask components: actual disocclusions remain editable.

## Diagnostic output

With `--output-dir`, diagnostics and exports share that folder. With `--output`, diagnostics go
to `<output_stem>_work/`, or the supplied `--work-dir`, containing:

- `left.png`: the oriented, color-converted and resized source;
- `depth.npy`: positive render depth, in estimated or virtual metres;
- `depth_raw.npy`: model output before calibration and text overrides;
- `disparity.npy` and `geometry.png`: pixel disparity and annotated geometry previews;
- `depth.png`: the colored depth preview described above;
- `warped_right.png`: the geometry-only right view;
- `mask.png`: white means editable, black means preserve;
- `right_generated.png`: the complete model prediction;
- `right_masked.png`: exact warp/prediction composition;
- `text_mask.png` and `text_target_mask.png`: selected source text and target restoration masks;
- `report.json`: source identity, calibration, effective baseline, backend, seed, composition,
  mask coverage, known-pixel error, timing, and peak allocated VRAM.

Input and output paths must be distinct. Existing output files require `--overwrite`. An empty
renderer mask still permits full-frame generation for comparison; masked composition preserves
the warp exactly. Every export uses the same per-eye dimensions and left-first eye order.

## Validation

```bash
.venv/bin/ruff check .
.venv/bin/python -m pytest -q
```

Image tests check analytic disparity, eye order, composition, odd-size padding, released-model
conditioning, local RNG isolation, calibration resizing, EXIF orientation, transparency, download
integrity, relative-depth ordering/strength, flat-depth detection, text selection/refinement,
target-coordinate preservation and occlusion, and output-path protection. They use small deterministic substitutes for diffusion
components and require no downloads. A real-checkpoint CLI run is a separate integration check.

Before choosing a production image model, compare StereoGen and M2SVid on identical geometry and
masks, including faces, text, thin structures, and large background reveals. The full and masked
exports enable composition comparisons. FLUX Fill remains a proposed comparison, not an installed
backend. No claim of superior image quality is made from unit tests or a single smoke run.
