# Reproducible installation

Run all commands from the repository root. The validated target is Linux x86-64, Python 3.12,
CUDA Toolkit 13.2, PyTorch 2.13.0+cu130, and an NVIDIA Blackwell GPU (SM120). The NVIDIA driver may
be newer than the toolkit, but `${CUDA_HOME}/bin/nvcc` must report CUDA 13.2 for extension builds.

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

`CMakeLists.txt` targets SM120, so CUDA 13.2 is required for the RTX 5090 build used by this
project. Do not compile the local extensions with a different toolkit and then reuse them with this
environment.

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

Install the exact CUDA 13.0 PyTorch wheels from the official PyTorch index first. This prevents an
isolated extension build from resolving a CPU or different-CUDA Torch wheel:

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
export CAUSAL_CONV1D_FORCE_BUILD=TRUE
export MAMBA_FORCE_BUILD=TRUE

python -m pip install \
  --constraint constraints/py312-cu130.lock \
  --no-build-isolation \
  --no-binary causal-conv1d,mamba-ssm \
  --no-cache-dir \
  --extra-index-url https://download.pytorch.org/whl/cu130 \
  -e '.[dev,inpainter]'
```

This final command installs:

- the repository in editable mode;
- Depth Pro, geometry, ConfidenceNet, Refiner SSM, warping, and export dependencies;
- the pinned VideoMamba, Mamba SSM, causal-conv1d, TileLang, and TVM-FFI stack;
- all M2SVid/OpenCLIP runtime dependencies from the `inpainter` extra;
- Ruff, Pytest, and Pyright from the `dev` extra.

All direct Python dependencies are exact-pinned in `pyproject.toml`; the complete transitive
resolution is frozen in `constraints/py312-cu130.lock`. Both Git dependencies are pinned to
immutable commit hashes. `mamba-ssm==2.3.2.post1`,
`causal-conv1d==1.6.2.post1`, TileLang 0.1.8, and `apache-tvm-ffi==0.1.9` are a tested unit;
TVM-FFI 0.1.10 and newer cause duplicate TileLang registrations during pytest collection.

The M2SVid inference source and both upstream licenses are packaged inside `src/inpainter`; a
separate clone or submodule is neither required nor supported.

The source-build controls are intentional. Both upstream setup scripts can download a prebuilt
extension during `bdist_wheel`, bypassing pip's `--no-binary` policy. The two `FORCE_BUILD`
variables prevent that behavior, `--no-build-isolation` builds against the already-installed
Torch ABI, and `--no-cache-dir` prevents reuse of an incompatible wheel.

## 3. Download all model assets

```bash
bash scripts/get_pretrained_models.sh
```

The script downloads Depth Pro, M2SVid, and OpenCLIP weights into ignored `checkpoints/` paths and
verifies their SHA-256 digests. Existing verified files are reused. Model weights are not packaged
in the wheel or committed to Git. This step is part of the complete setup; the production pipeline
will fail closed when any required model asset is absent.

## 4. Verify the installation

```bash
python -m pip check

python -c '
import torch
import torchvision
import causal_conv1d
import mamba_ssm
import tilelang
import tvm_ffi
from models.videomamba.videomamba import create_block
from inpainter import M2SVideoInpainter
from warping import RectilinearStereoRenderer
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("torchvision", torchvision.__version__)
print("gpu", torch.cuda.get_device_name(0))
print("VideoMamba block factory", create_block)
print("Rectilinear renderer", RectilinearStereoRenderer)
print("M2SVid runtime", M2SVideoInpainter)
assert torch.cuda.is_available()
assert torch.cuda.get_device_capability(0) == (12, 0)
'

ruff check .
pytest -q

pytest -q \
  tests/refiner_ssm/test_streaming_equivalence.py \
  tests/refiner_ssm/test_pipeline_bugfix_regressions.py::test_model_forward_ignores_c_final_for_soft_anchoring
```

The last command must execute on the GPU rather than report CUDA skips. The ordinary full-suite
command may skip those two tests in a sandbox that hides the NVIDIA device.

## 5. Rebuild after a toolchain change

Do not reuse compiled `.so` files after changing Python, Torch, CUDA, or the compiler. With the
environment activated, rebuild the two ABI-sensitive extensions from source:

```bash
export CUDA_HOME=/usr/local/cuda-13.2
export CUDACXX=/usr/local/cuda-13.2/bin/nvcc
export TORCH_CUDA_ARCH_LIST=12.0
export MAX_JOBS=16
export CAUSAL_CONV1D_FORCE_BUILD=TRUE
export MAMBA_FORCE_BUILD=TRUE

python -m pip install \
  --constraint constraints/py312-cu130.lock \
  --no-build-isolation \
  --no-binary causal-conv1d,mamba-ssm \
  --no-cache-dir \
  --force-reinstall \
  --no-deps \
  --extra-index-url https://download.pytorch.org/whl/cu130 \
  'causal-conv1d==1.6.2.post1' \
  'mamba-ssm==2.3.2.post1'
```

Then repeat the verification section. Archive `python -m pip freeze` and `nvidia-smi` with each
release benchmark report to prove that the environment matches the checked-in lock.
