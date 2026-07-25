# Reproducible installation

Run all commands from the repository root. The validated target is Linux x86-64, Python 3.12,
CUDA Toolkit 13.2, PyTorch 2.13.0+cu130, and an NVIDIA Blackwell GPU (SM120). The NVIDIA driver may
be newer than the toolkit. The repository-local renderer and temporal model use native PyTorch
operators; the toolkit is retained for the complete GPU video/visualization dependency set.

## 1. System prerequisites

Install Python 3.12 development headers, a C/C++ toolchain, Git, CMake, FFmpeg, and the CUDA 13.2
toolkit. Verify them before creating the environment:

```bash
python3.12 --version
git --version
cmake --version
ffmpeg -version
/usr/local/cuda-13.2/bin/nvcc --version
nvidia-smi
```

`CMakeLists.txt` is intentionally a minimal packaging project and does not compile a custom CUDA
kernel. PyTorch, torchvision, and xformers still must be the declared CUDA 13.0/SM120-compatible
wheels.

## 2. Create the complete environment

```bash
python3.12 -m venv .venv
source .venv/bin/activate

python -m pip install \
  --constraint constraints/py312-cu130.lock \
  'ninja==1.13.0' \
  'packaging==26.0' \
  'pip==24.0' \
  'scikit-build-core==1.0.3' \
  'setuptools==78.1.0' \
  'wheel==0.45.1'
```

The supported default is the complete editable development and production environment. It
includes the training stack, test/lint tools, and M2SVid runtime dependencies. A bare
`pip install -e .` is not the recommended setup for this repository.

Install the exact CUDA 13.0 PyTorch wheels from the official PyTorch index first. This prevents the
remaining dependency resolution from selecting a CPU or different-CUDA Torch wheel:

```bash
python -m pip install \
  --constraint constraints/py312-cu130.lock \
  'torch==2.13.0' \
  'torchvision==0.28.0' \
  'xformers==0.0.35' \
  --index-url https://download.pytorch.org/whl/cu130 \
  --extra-index-url https://pypi.org/simple
```

The extra index is required because the lock may contain newer compatible CUDA Python bindings
than the versions mirrored on the PyTorch wheel index. Torch, torchvision, and xformers still
resolve from the CUDA 13.0 PyTorch index because those exact CUDA wheels are unavailable on PyPI.

Now install everything else. This is the default project installation command; do not omit
`[dev,inpainter]`:

```bash
export CUDA_HOME=/usr/local/cuda-13.2
export CUDACXX=/usr/local/cuda-13.2/bin/nvcc
export TORCH_CUDA_ARCH_LIST=12.0
export MAX_JOBS=16

python -m pip install \
  --constraint constraints/py312-cu130.lock \
  --no-build-isolation \
  --no-cache-dir \
  --extra-index-url https://download.pytorch.org/whl/cu130 \
  -e '.[dev,inpainter]'
```

This final command installs:

- the repository in editable mode;
- Depth Pro, optical flow, RGB-D temporal stabilization, warping, and export dependencies;
- all M2SVid/OpenCLIP runtime dependencies from the `inpainter` extra;
- Ruff, Pytest, and Pyright from the `dev` extra.

All direct Python dependencies are exact-pinned in `pyproject.toml`; the complete transitive
resolution is frozen in `constraints/py312-cu130.lock`. Git dependencies are pinned to immutable
commit hashes.

The M2SVid inference source and both upstream licenses are packaged inside `src/inpainter`; a
separate clone or submodule is neither required nor supported.

`--no-build-isolation` keeps packaging on the already-installed Torch environment, and
`--no-cache-dir` prevents reuse of an incompatible locally built wheel.

## 3. Download all model assets

```bash
bash scripts/get_pretrained_models.sh
```

The script downloads the available base assets—Depth Pro, M2SVid, and OpenCLIP—into ignored
`checkpoints/` paths and verifies their SHA-256 digests. Existing verified files are reused. The
temporal-depth checkpoint is produced by this repository's training and promotion workflow; it is
not a downloadable pretrained asset. The placeholder path and all-zero digest in
`configs/pipeline/production.yaml` must be replaced by the promoted checkpoint and its real digest.
The production pipeline intentionally fails closed until that happens.

## 4. Verify the installation

```bash
python -m pip check

python -c '
import torch
import torchvision
from inpainter import M2SVideoInpainter
from temporal_depth import FullShotTemporalDepthRuntime, TemporalDepthStabilizer
from warping import RectilinearStereoRenderer
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("torchvision", torchvision.__version__)
print("gpu", torch.cuda.get_device_name(0))
print("Rectilinear renderer", RectilinearStereoRenderer)
print("M2SVid runtime", M2SVideoInpainter)
print("Temporal model", TemporalDepthStabilizer)
print("Full-shot runtime", FullShotTemporalDepthRuntime)
assert torch.cuda.is_available()
assert torch.cuda.get_device_capability(0) == (12, 0)
'

ruff check .
pytest -q
```

GPU integration tests must execute rather than report CUDA skips on the reference workstation.

## 5. Rebuild after a toolchain change

After changing Python, Torch, CUDA, or the compiler, reinstall the editable package and rerun the
full verification:

```bash
export CUDA_HOME=/usr/local/cuda-13.2
export CUDACXX=/usr/local/cuda-13.2/bin/nvcc
export TORCH_CUDA_ARCH_LIST=12.0
export MAX_JOBS=16

python -m pip install \
  --constraint constraints/py312-cu130.lock \
  --no-build-isolation \
  --no-cache-dir \
  --force-reinstall \
  --extra-index-url https://download.pytorch.org/whl/cu130 \
  -e '.[dev,inpainter]'
```

Then repeat the verification section. Archive `python -m pip freeze` and `nvidia-smi` with each
release benchmark report to prove that the environment matches the checked-in lock.
